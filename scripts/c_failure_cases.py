"""
C6：失败样本分析 —— 把「漏断」和「桥接」找出来、裁图、归类

规格（TASKS_C C6）：
1. 对主实验每个配置的种子 1，取测试集 cldice 最差的 10 张图。
2. 两类候选：
   - 漏断：S(G) ∧ ¬dilate(P, 1) 的连通片段，长度 ≥ 15 像素；
   - 桥接：P ∧ ¬dilate(G, 2) 的连通片段，长度 ≥ 15 像素，且同时接触 G 的两个不同连通域。
3. 每张图每类取最长的 3 个，中心裁 160×160 拼图，存 cases/ 与 cases.csv。
4. 标签由人填写（C 填 labels_C.csv，A 独立填 labels_A.csv），本脚本只负责生成待标注清单。

用法：
    python scripts/c_failure_cases.py --run unet_dice_a0_k0_r2048_patch_s1
    python scripts/c_failure_cases.py --run <id> --top-images 10 --per-type 3
    python scripts/c_failure_cases.py --run <id> --dry-run        # 只找案例，不写图
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

from fivestopo.common import io, paths
from fivestopo.data import sample
from fivestopo.eval import metrics
from fivestopo.eval.evaluate_run import metrics_path
from fivestopo.eval.topology import skeleton
from fivestopo.viz.overlays import compose_case

# TASKS_C C6 的阈值
MIN_LENGTH_PX = 15
DEFAULT_TOP_IMAGES = 10
DEFAULT_PER_TYPE = 3
STRUCT8 = np.ones((3, 3), dtype=bool)

# 标签枚举（任务书原文）
LEAK_LABELS = ("thin_low_contrast", "lesion", "poor_quality", "crossing", "other")
BRIDGE_LABELS = ("unlabeled_vessel", "false_bridge", "unsure")


def output_dirs() -> tuple[Path, Path]:
    """results/failure/cases/ 与 results/failure/"""
    base = paths.results_root() / "failure"
    return base / "cases", base


def worst_images(run_id: str, top_n: int = DEFAULT_TOP_IMAGES) -> list[str]:
    """从已有的 test 指标 CSV 里取 clDice 最差的 N 张（test 指标须已由 A 评估）"""
    p = metrics_path(run_id, "test")
    if not p.exists():
        raise FileNotFoundError(
            f"{p} 不存在。先用 A 的脚本评估：python scripts/a_evaluate.py --run {run_id}")
    df = pd.read_csv(p)
    if "cldice" not in df.columns:
        raise ValueError(f"{p} 缺少 cldice 列")
    return list(df.sort_values("cldice").head(top_n)["image_id"])


def _long_enough(a: np.ndarray) -> bool:
    """「长度 ≥ 15 像素」按片段的最长边（外接框长边）判定，口径写在 docstring 里"""
    if not a.any():
        return False
    ys, xs = np.nonzero(a)
    return int(max(ys.max() - ys.min(), xs.max() - xs.min())) + 1 >= MIN_LENGTH_PX


def _components_with_bbox(mask: np.ndarray) -> list[dict]:
    """把 mask 拆成 8 邻域连通片段，返回每段的像素数、外接框和中心"""
    if not mask.any():
        return []
    lab, n = ndimage.label(mask, structure=STRUCT8)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        length = int(max(ys.max() - ys.min(), xs.max() - xs.min())) + 1
        out.append({
            "label": i, "n_px": int(len(ys)), "length_px": length,
            "y": int(ys.mean()), "x": int(xs.mean()),
            "y0": int(ys.min()), "y1": int(ys.max()), "x0": int(xs.min()), "x1": int(xs.max()),
        })
    return out


def find_missing(pred: np.ndarray, gt_skel: np.ndarray) -> list[dict]:
    """
    漏断：S(G) ∧ ¬dilate(P, 1) —— GT 中心线存在、而预测膨胀 1 像素后仍未覆盖的片段
    """
    if not pred.any():
        dil = pred
    else:
        dil = ndimage.binary_dilation(pred, structure=STRUCT8, iterations=1)
    cand = gt_skel.astype(bool) & ~dil
    return [c for c in _components_with_bbox(cand) if c["length_px"] >= MIN_LENGTH_PX]


def find_bridge(pred: np.ndarray, gt: np.ndarray) -> list[dict]:
    """
    桥接：P ∧ ¬dilate(G, 2) 的片段，且**把 G 的两个不同连通域连了起来**。

    关于「同时接触 G 的两个不同连通域」的字面读法：候选片段按定义已经离 GT 至少 3 像素
    （¬dilate(G,2)），所以它本身不可能「接触」GT。任务书的意图是判断这段预测把哪几个
    GT 连通域接成了一条——正确做法是把整幅预测做连通域分析，看某一段预测里包含了
    几个不同的 GT 连通域的像素。这里用「片段附近（外接框外扩 2 像素）的 GT 连通域编号
    ≥ 2」来判断，外扩量取 dilate(G,2) 的同一尺度。

    Args:
        pred: bool [H, W]，二值化后的预测
        gt: bool [H, W]，GT（已与 FOV 求交）

    Returns:
        list[dict]: 每个片段含 length_px / y / x / n_gt_touched；未连接两个 GT 域的不返回
    """
    dil_gt = ndimage.binary_dilation(gt.astype(bool), structure=STRUCT8, iterations=2)
    cand = pred.astype(bool) & ~dil_gt
    if not cand.any():
        return []
    gt_lab, _ = ndimage.label(gt.astype(bool), structure=STRUCT8)
    out = []
    for c in _components_with_bbox(cand):
        if c["length_px"] < MIN_LENGTH_PX:
            continue
        # 在片段的外接框上外扩 2 像素，看这个邻域里出现几个不同的 GT 连通域
        y0 = max(c["y0"] - 2, 0)
        y1 = min(c["y1"] + 3, gt.shape[0])
        x0 = max(c["x0"] - 2, 0)
        x1 = min(c["x1"] + 3, gt.shape[1])
        window = gt_lab[y0:y1, x0:x1]
        touched = np.unique(window[window > 0])
        if len(touched) >= 2:
            c["n_gt_touched"] = int(len(touched))
            out.append(c)
    return out


def analyse_image(run_id: str, image_id: str, per_type: int = DEFAULT_PER_TYPE
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """
    一张图的两类候选案例（含裁剪用的中心坐标）

    Args:
        run_id, image_id: 要分析的 run 与图
        per_type: 每类取最长的前 N 个；由 run() 透传，必须在这里生效，
                  否则 --per-type 会被这里的默认值静默截断
    """
    run = paths.run_dir(run_id)
    threshold = float(io.read_json(run / "threshold.json")["threshold"])
    prob = io.read_prob(run / "pred_test" / f"{image_id}.png")
    gt, fov = sample.load_label_2048(image_id)
    g = gt.astype(bool) & fov.astype(bool)
    p = metrics.binarize(prob, threshold, fov)
    skel_g = skeleton(g)
    cases = []
    for c in sorted(find_missing(p, skel_g), key=lambda d: -d["length_px"])[:per_type]:
        cases.append({"type": "missing", **{k: c[k] for k in ("length_px", "y", "x")}})
    for c in sorted(find_bridge(p, g), key=lambda d: -d["length_px"])[:per_type]:
        cases.append({"type": "bridge", **{k: c[k] for k in ("length_px", "y", "x")}})
    meta = sample.load_raw(image_id, "r2048")
    return meta["image"], g, p, cases


def run(run_id: str, top_n: int = DEFAULT_TOP_IMAGES, per_type: int = DEFAULT_PER_TYPE,
        dry_run: bool = False) -> Path:
    """主流程：选最差图 → 找案例 → 裁图 → 写 cases.csv"""
    cases_dir, base = output_dirs()
    cases_dir.mkdir(parents=True, exist_ok=True)
    images = worst_images(run_id, top_n)
    print(f"{run_id}: 取 clDice 最差的 {len(images)} 张")

    rows = []
    for image_id in tqdm(images, desc="失败案例"):
        image, g, p, cases = analyse_image(run_id, image_id, per_type)
        for ctype in ("missing", "bridge"):
            picked = [c for c in cases if c["type"] == ctype]
            for i, c in enumerate(picked, 1):
                case_id = f"{run_id}__{image_id}__{ctype}{i}"
                rows.append({
                    "case_id": case_id, "run_id": run_id, "image_id": image_id,
                    "type": ctype, "y": c["y"], "x": c["x"], "length_px": c["length_px"],
                })
                if not dry_run:
                    img = compose_case(image, g, p, c["y"], c["x"])
                    _write_rgb(cases_dir / f"{case_id}.png", img)

    csv_path = base / "cases.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "run_id", "image_id", "type", "y", "x", "length_px"])
        w.writeheader()
        w.writerows(rows)
    print(f"已写出 {csv_path}（{len(rows)} 个案例）")
    return csv_path


def _write_rgb(path: Path, rgb: np.ndarray) -> None:
    """写 RGB PNG（io 只提供灰度读写；这里用 cv2.imencode 绕开中文路径）"""
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"编码失败：{path}")
    buf.tofile(str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description="C6 失败样本分析：漏断 / 桥接候选与对照图")
    ap.add_argument("--run", nargs="+", required=True, help="run_id（主实验各配置的种子 1）")
    ap.add_argument("--top-images", type=int, default=DEFAULT_TOP_IMAGES,
                    help=f"取 clDice 最差的 N 张，默认 {DEFAULT_TOP_IMAGES}")
    ap.add_argument("--per-type", type=int, default=DEFAULT_PER_TYPE,
                    help=f"每张图每类取最长的 N 个，默认 {DEFAULT_PER_TYPE}")
    ap.add_argument("--dry-run", action="store_true", help="只找案例写 CSV，不生成图片")
    args = ap.parse_args()

    print(f"结果根目录: {paths.results_root()}")
    all_rows = []
    for rid in args.run:
        csv_path = run(rid, args.top_images, args.per_type, args.dry_run)
        all_rows.append(pd.read_csv(csv_path))
    if len(all_rows) > 1:
        combined = pd.concat(all_rows, ignore_index=True)
        cases_dir, base = output_dirs()
        combined.to_csv(base / "cases.csv", index=False, encoding="utf-8", lineterminator="\n")
        print(f"合并后 {base / 'cases.csv'}（{len(combined)} 行）")
    print("下一步：C 填 labels_C.csv，A 独立填 labels_A.csv，再算 Cohen's kappa")


if __name__ == "__main__":
    main()
