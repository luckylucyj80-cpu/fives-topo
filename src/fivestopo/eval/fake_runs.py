"""
假预测生成（任务 A7，SPEC 4.3、检查点 J2）
从 GT 出发人为制造断点，再模糊成概率图，写成与真 run 完全相同的目录格式，
让评估、统计、血管参数流水线在训练结束前就能打通。这些 run 的 is_fake 一律为 true
"""
import subprocess
import zlib
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from fivestopo.common import io, paths

BREAK_RADIUS = 4      # 擦除圆盘半径（r2048 像素）
BLUR_SIGMA = 1.0
JITTER = 10           # 每个种子的断点数在基准上随机 ±10
FAKE_RES = "r1024"    # 写进 run_meta，模仿主实验
FAKE_K = 7            # thresholds.json 中 skel_iter_k.r1024
SEEDS = (1, 2, 3)
# (model, loss 缩写, run_meta 里的 loss 全名, alpha, k, 断点数基准)
DESIGN = (
    ("unet", "dice", "dice", 0.0, 0, 80),
    ("unet", "dicecl", "dice_cldice", 0.5, FAKE_K, 50),
    ("frunet", "dice", "dice", 0.0, 0, 70),
    ("frunet", "dicecl", "dice_cldice", 0.5, FAKE_K, 45),
)
PERFECT_ID = "fake_perfect"


def _stable_seed(*parts) -> int:
    """由字符串得到与进程无关的随机种子（Python 的 hash() 每次启动都不同，不能用）"""
    return zlib.crc32("/".join(map(str, parts)).encode("utf-8"))


def fake_specs() -> list[dict]:
    """
    12 个假 run（2 结构 × 2 损失 × 3 种子）加 fake_perfect 的说明

    Returns:
        list[dict]: 每项含 run_id 和 run_meta 所需字段，以及 n_breaks（每张图的断点数，perfect 为 None）
    """
    specs = []
    for model, short, loss, alpha, k, base in DESIGN:
        for seed in SEEDS:
            run_id = f"fake_{model}_{short}_s{seed}"
            rng = np.random.default_rng(_stable_seed(run_id))
            specs.append({
                "run_id": run_id, "model": model, "loss": loss, "alpha": alpha, "k": k,
                "res": FAKE_RES, "mode": "patch", "seed": seed,
                "n_breaks": int(base + rng.integers(-JITTER, JITTER + 1)),
            })
    specs.append({"run_id": PERFECT_ID, "model": None, "loss": None, "alpha": None, "k": None,
                  "res": None, "mode": None, "seed": None, "n_breaks": None})
    return specs


def break_vessels(gt: np.ndarray, skel: np.ndarray, radius: np.ndarray,
                  n_breaks: int, rng: np.random.Generator) -> np.ndarray:
    """
    在骨架上随机取 n_breaks 个点，用半径 BREAK_RADIUS 的圆盘擦掉

    只在骨架半径 <= BREAK_RADIUS 的位置取点，保证每个圆盘都能真正切断血管
    （FIVES 的血管较粗，半径中位数约 6 像素，粗血管上的圆盘切不断，只会留下缺口）

    Args:
        gt: bool [H, W]
        skel: bool [H, W] GT 骨架
        radius: float32 [H, W] 骨架上的半径
        n_breaks: 断点个数（可取的位置不够时取全部）
        rng: 随机数生成器

    Returns:
        np.ndarray: bool [H, W]
    """
    ys, xs = np.nonzero(skel & (radius <= BREAK_RADIUS))
    out = gt.astype(bool).copy()
    if len(ys) == 0 or n_breaks <= 0:
        return out
    pick = rng.choice(len(ys), size=min(n_breaks, len(ys)), replace=False)
    canvas = out.astype(np.uint8)
    for i in pick:
        cv2.circle(canvas, (int(xs[i]), int(ys[i])), BREAK_RADIUS, 0, thickness=-1)
    return canvas.astype(bool)


def fake_prob(mask: np.ndarray, fov: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """
    二值图高斯模糊成概率图，FOV 外置 0

    Args:
        mask: bool [H, W]
        fov: bool [H, W]
        sigma: 高斯标准差；0 表示不模糊

    Returns:
        np.ndarray: float32 [H, W]，取值 [0, 1]
    """
    prob = mask.astype(np.float32)
    if sigma > 0:
        prob = cv2.GaussianBlur(prob, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)
    prob[~fov.astype(bool)] = 0
    return np.clip(prob, 0, 1)


def make_fake_prediction(gt: np.ndarray, fov: np.ndarray, skel: np.ndarray, radius: np.ndarray,
                         run_id: str, image_id: str, n_breaks: int | None) -> np.ndarray:
    """
    一张图的假概率图；n_breaks 为 None 时返回 GT 本身（fake_perfect）

    Returns:
        np.ndarray: float32 [H, W]，取值 [0, 1]
    """
    if n_breaks is None:
        return fake_prob(gt, fov, sigma=0)
    rng = np.random.default_rng(_stable_seed(run_id, image_id))
    return fake_prob(break_vessels(gt, skel, radius, n_breaks, rng), fov)


def git_commit() -> str | None:
    """当前仓库的短 commit 号；不在 git 仓库里时返回 None"""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_meta(spec: dict, commit: str | None = None) -> dict:
    """按 SPEC 4.3 填写假 run 的 run_meta.json"""
    perfect = spec["n_breaks"] is None
    notes = ("概率 = GT，用于检查指标满分" if perfect else
             f"假预测：GT 上 {spec['n_breaks']} 个断点（半径 {BREAK_RADIUS} 圆盘）+ 高斯模糊 σ={BLUR_SIGMA}")
    return {
        "run_id": spec["run_id"], "kind": "fake",
        "model": spec["model"], "loss": spec["loss"], "alpha": spec["alpha"], "k": spec["k"],
        "res": spec["res"], "mode": spec["mode"], "seed": spec["seed"],
        "is_fake": True,
        "git_commit": commit,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "done",
        "n_params": None,
        "infer_sec_per_image": None,
        "notes": notes,
    }


def write_run_files(spec: dict, commit: str | None = None) -> Path:
    """写 run_meta.json 和 threshold.json（阈值固定 0.5），返回 run 目录"""
    d = paths.run_dir(spec["run_id"])
    d.mkdir(parents=True, exist_ok=True)
    io.write_json(d / "run_meta.json", run_meta(spec, commit))
    io.write_json(d / "threshold.json", {"threshold": 0.5, "selected_on": None,
                                         "criterion": "fixed", "grid": None})
    return d
