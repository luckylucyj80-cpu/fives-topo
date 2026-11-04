"""
推理与阈值选择（任务 B6，SPEC 4.3、4.4）
"""
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

from fivestopo.common import io, paths
from fivestopo.data import sample
from fivestopo.eval import metrics

_DIV = 32  # 整图推理时补齐到 32 的倍数（4~5 次下采样）


def _gaussian_weight(patch: int, sigma_scale: float = 1 / 8) -> np.ndarray:
    """二维高斯权重，中心为 1；下限 1e-6，避免窗口角落权重为 0"""
    ax = np.arange(patch, dtype=np.float64) - (patch - 1) / 2
    g = np.exp(-ax ** 2 / (2 * (patch * sigma_scale) ** 2))
    w = np.outer(g, g)
    return np.maximum(w / w.max(), 1e-6).astype(np.float32)


def _starts(n: int, patch: int, stride: int) -> list[int]:
    """窗口起点；最后一个窗口贴齐边缘"""
    s = list(range(0, n - patch + 1, stride))
    if s[-1] != n - patch:
        s.append(n - patch)
    return s


def _forward(model, x: np.ndarray, device: str) -> np.ndarray:
    """x: float32 [B,1,h,w] → 概率 float32 [B,h,w]"""
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device)
    use_amp = str(device).startswith("cuda")
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        out = model(t)
    if isinstance(out, (list, tuple)):
        out = out[-1]
    return torch.sigmoid(out.float()).cpu().numpy()[:, 0]


@torch.no_grad()
def predict_image(model, image: np.ndarray, fov: np.ndarray,
                  patch: int = 512, overlap: float = 0.5,
                  out_size: int = 2048, device: str = "cuda",
                  batch: int = 4) -> np.ndarray:
    """
    Args:
        image: float32 [H,W]，已归一化（训练分辨率）
        fov: bool [H,W]
        out_size: 输出边长；等于 H 时不做插值（训练中验证用）
        batch: 每次前向的窗口数（configs 中的 infer.batch）

    Returns:
        float32 [out_size, out_size] 概率，FOV 外为 0
    """
    if image.ndim != 2 or image.shape != fov.shape:
        raise ValueError(f"image {image.shape} 与 fov {fov.shape} 必须是同形状的二维数组")
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap 必须在 [0, 1) 内，实际为 {overlap}")
    h, w = image.shape
    image = image.astype(np.float32, copy=False)

    was_training = model.training
    model.eval()
    try:
        if h <= patch and w <= patch:
            ph, pw = -(-h // _DIV) * _DIV, -(-w // _DIV) * _DIV
            x = np.zeros((1, 1, ph, pw), np.float32)
            x[0, 0, :h, :w] = image
            prob = _forward(model, x, device)[0, :h, :w]
        elif h >= patch and w >= patch:
            stride = max(1, int(patch * (1 - overlap)))
            coords = [(y, x) for y in _starts(h, patch, stride) for x in _starts(w, patch, stride)]
            weight = _gaussian_weight(patch)
            acc = np.zeros((h, w), np.float32)
            norm = np.zeros((h, w), np.float32)
            for i in range(0, len(coords), batch):
                chunk = coords[i:i + batch]
                x = np.stack([image[y:y + patch, x:x + patch] for y, x in chunk])[:, None]
                probs = _forward(model, x, device)
                for (y, x0), p in zip(chunk, probs):
                    acc[y:y + patch, x0:x0 + patch] += p * weight
                    norm[y:y + patch, x0:x0 + patch] += weight
            prob = acc / norm
        else:
            raise ValueError(f"图像 {image.shape} 一边小于 patch={patch}、一边大于，暂不支持")
    finally:
        model.train(was_training)

    fov_f = fov.astype(np.float32)
    if (h, w) != (out_size, out_size):
        prob = cv2.resize(prob, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        fov_f = cv2.resize(fov_f, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
    prob[fov_f < 0.5] = 0.0
    return prob

SPLITS = ("val", "test")


def threshold_grid(start: float = 0.05, stop: float = 0.95, step: float = 0.05) -> list[float]:
    """阈值网格（SPEC 4.3）；四舍五入去掉 0.15000000000000002 这类浮点误差"""
    n = int(round((stop - start) / step)) + 1
    return [round(start + i * step, 6) for i in range(n)]


def select_threshold(dice_table, grid) -> float:
    """dice_table: [n_images, len(grid)]；取平均 Dice 最高的阈值，并列时取较小的"""
    mean = np.asarray(dice_table, np.float64).mean(axis=0)
    return float(grid[int(np.argmax(mean))])


def _quantize(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 (写入 PNG 的 uint8, 评估时 io.read_prob 读回的 float32)"""
    q = np.round(np.clip(prob, 0.0, 1.0) * 255).astype(np.uint8)
    return q, q.astype(np.float32) / 255.0


def write_predictions(run_id: str, model, res: str, splits=SPLITS, *,
                      patch: int = 512, overlap: float = 0.5, batch: int = 8,
                      device: str | None = None, grid=None) -> dict:
    """
    对 val、test 全部图像推理，写入 results/runs/<run_id>/pred_<split>/<image_id>.png
    （2048×2048 uint8 概率图，FOV 外为 0），再在 val 上选阈值写 threshold.json（SPEC 4.3）

    Args:
        patch, overlap, batch: configs 中的 infer.*
        device: 默认取模型参数所在设备
        grid: 阈值网格，默认 0.05–0.95、步长 0.05

    Returns:
        dict: {"threshold": float | None, "val_dice": float | None,
               "infer_sec_per_image": float | None（test 上 predict_image 的平均秒数）}
    """
    bad = [s for s in splits if s not in SPLITS]
    if bad:
        raise ValueError(f"splits 只能包含 {SPLITS}，实际有 {bad}")
    if device is None:
        try:
            device = str(next(model.parameters()).device)
        except StopIteration:
            device = "cpu"
    grid = threshold_grid() if grid is None else [float(t) for t in grid]
    run = paths.run_dir(run_id)

    val_dice, test_secs = [], []
    for split in splits:
        out_dir = run / f"pred_{split}"
        for image_id in tqdm(sample.list_ids(split), desc=f"推理 {split}", leave=False):
            s = sample.load_sample(image_id, res)
            label, fov = sample.load_label_2048(image_id)
            fov = fov.astype(bool)
            if fov.shape[0] != fov.shape[1]:
                raise ValueError(f"{image_id}: 2048 FOV 不是方图 {fov.shape}")

            t0 = time.perf_counter()
            prob = predict_image(model, s["image"], s["fov"], patch=patch, overlap=overlap,
                                 out_size=fov.shape[0], device=device, batch=batch)
            if split == "test":
                test_secs.append(time.perf_counter() - t0)

            prob[~fov] = 0.0
            q, prob_read = _quantize(prob)
            io.write_gray(out_dir / f"{image_id}.png", q)

            if split == "val":
                g = label.astype(bool) & fov
                val_dice.append([metrics.dice(metrics.binarize(prob_read, t, fov), g) for t in grid])

    threshold = best_dice = None
    if "val" in splits:
        if not val_dice:
            raise RuntimeError("验证集没有图像，无法选阈值")
        threshold = select_threshold(val_dice, grid)
        best_dice = float(np.mean(val_dice, axis=0)[grid.index(threshold)])
        io.write_json(run / "threshold.json", {"threshold": threshold, "selected_on": "val",
                                               "criterion": "dice", "grid": grid})
        print(f"[infer] {run_id}: 阈值 {threshold}，验证集平均 Dice {best_dice:.4f}")

    return {"threshold": threshold, "val_dice": best_dice,
            "infer_sec_per_image": float(np.mean(test_secs)) if test_secs else None}