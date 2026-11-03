"""
GT 拓扑分析与阈值文件（任务 A6，SPEC 3.7、5.4）
对每张 GT（r2048，已与 FOV 求交）统计拓扑和骨架上的血管半径；
半径分位数只用官方训练集，算出 thresholds.json 里的细血管阈值、半径分档和 clDice 骨架迭代次数 k
"""
import math
from pathlib import Path

import cv2
import numpy as np

from fivestopo.common import paths
from fivestopo.eval import topology as topo

SMALL_FRAG_PX = 50                        # 面积小于该值的连通域算"小碎片"（SPEC 5.4）
PERCENTILES = (10, 33, 50, 95, 99)
SCALE = {"r2048": 1, "r1024": 2, "r512": 4}  # 各分辨率相对 2048 的缩小倍数
MIN_SKEL_ITER = 3
BIN_STEP = 0.5                            # 半径分档边界取 0.5 的整数倍
BIN_TOP = 1000.0
GT_TOPOLOGY_COLUMNS = ["image_id", "split", "disease", "q_sum", "b0_gt", "b1_gt", "ep_gt",
                       "n_small_frag", "vessel_px", "fov_px", "r_p50", "r_p95"]


def small_fragments(mask: np.ndarray, max_px: int = SMALL_FRAG_PX) -> int:
    """
    面积小于 max_px 的 8 邻域连通域个数

    Args:
        mask: bool [H, W]
        max_px: 面积上限（不含）

    Returns:
        int
    """
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] < max_px).sum())


def analyze_gt(label: np.ndarray, fov: np.ndarray) -> dict:
    """
    单张 GT 的拓扑统计和骨架半径

    Args:
        label: bool [H, W]，已与 FOV 求交的 GT
        fov: bool [H, W]

    Returns:
        dict: {"stats": SPEC 5.4 中 b0_gt … r_p95 各列,
               "skel": bool [H, W], "radius": float32 [H, W]（非骨架处为 0）,
               "radius_values": float64 [K] 骨架半径的不同取值, "radius_counts": int64 [K] 对应像素数}
    """
    label = label.astype(bool)
    skel, radius = topo.skeleton_radius(label)
    r = radius[skel]
    values, counts = np.unique(r.astype(np.float64), return_counts=True)
    p50, p95 = (np.percentile(r, [50, 95]) if r.size else (math.nan, math.nan))
    stats = {
        "b0_gt": topo.betti0(label),
        "b1_gt": topo.betti1(topo.fill_small_holes(label)),  # 与 SPEC 5.1 相同，先填掉标注针孔
        "ep_gt": topo.endpoints(skel),
        "n_small_frag": small_fragments(label),
        "vessel_px": int(label.sum()),
        "fov_px": int(fov.astype(bool).sum()),
        "r_p50": float(p50),
        "r_p95": float(p95),
    }
    return {"stats": stats, "skel": skel, "radius": radius,
            "radius_values": values, "radius_counts": counts.astype(np.int64)}


def percentiles_from_counts(values: np.ndarray, counts: np.ndarray, qs) -> list[float]:
    """
    由"取值–个数"表计算分位数，结果与 np.percentile(np.repeat(values, counts), qs) 完全相同
    （线性插值）。用于把 600 张图的骨架半径合并，不必把几千万个像素放进内存

    Args:
        values: [K] 取值，可无序、可重复
        counts: [K] 每个取值的个数（非负整数）
        qs: 分位数（0–100）

    Returns:
        list[float]
    """
    values = np.asarray(values, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    order = np.argsort(values, kind="stable")
    values, counts = values[order], counts[order]
    keep = counts > 0
    values, counts = values[keep], counts[keep]
    n = int(counts.sum())
    if n == 0:
        raise ValueError("没有任何半径数据")
    cum = np.cumsum(counts)  # cum[i] = 排序后下标 < cum[i] 的元素都 <= values[i]

    def at(idx: int) -> float:
        return float(values[np.searchsorted(cum, idx, side="right")])

    out = []
    for q in np.atleast_1d(qs):
        pos = (n - 1) * float(q) / 100.0
        lo = math.floor(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        out.append(at(lo) + (at(hi) - at(lo)) * frac)
    return out


def merge_counts(pairs) -> tuple[np.ndarray, np.ndarray]:
    """
    合并多张图的"取值–个数"表

    Args:
        pairs: 可迭代的 (values, counts)

    Returns:
        tuple[np.ndarray, np.ndarray]: (不重复的取值 [K], 个数 [K])
    """
    pairs = list(pairs)
    if not pairs:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    v = np.concatenate([np.asarray(p[0], dtype=np.float64) for p in pairs])
    c = np.concatenate([np.asarray(p[1], dtype=np.int64) for p in pairs])
    uniq, inv = np.unique(v, return_inverse=True)
    return uniq, np.bincount(inv, weights=c, minlength=len(uniq)).astype(np.int64)


def make_bins(pct: dict) -> list[float]:
    """
    半径分档边界 [0, p10, p33, p50, p95, 1000]，中间 4 个边界四舍五入到 0.5 的整数倍；
    取整后若有相等的边界，后一个依次加 0.5，保证严格递增、分出 5 档

    Args:
        pct: {"p10": …, "p33": …, "p50": …, "p95": …}

    Returns:
        list[float]: 6 个边界
    """
    edges = [0.0]
    for key in ("p10", "p33", "p50", "p95"):
        e = round(pct[key] / BIN_STEP) * BIN_STEP
        edges.append(max(e, edges[-1] + BIN_STEP))
    edges.append(BIN_TOP)
    return [float(e) for e in edges]


def radius_bin_index(radius: np.ndarray, bins) -> np.ndarray:
    """
    半径落在哪一档（0–4）。约定区间左开右闭：第 i 档为 bins[i] < r <= bins[i+1]，
    与 thin_sens 的 R <= thin_radius_px 一致。A8 计算 rec_bin1…5 时用这个函数

    Args:
        radius: 任意形状的半径数组
        bins: 6 个边界

    Returns:
        np.ndarray: int，与 radius 同形状；超出范围的值截到 0 或 4
    """
    idx = np.digitize(radius, np.asarray(bins, dtype=np.float64)[1:-1], right=True)
    return np.clip(idx, 0, len(bins) - 2)


def make_thresholds(values: np.ndarray, counts: np.ndarray, computed_on: str = "train") -> dict:
    """
    由训练集骨架半径算出 thresholds.json 的内容（SPEC 3.7）

    - thin_radius_px.r2048 = p33；其他分辨率按比例缩小
    - skel_iter_k.r2048 = ceil(p95)；其他分辨率按比例缩小后向上取整，最少为 3
    - radius_bins_px_r2048 见 make_bins

    Args:
        values, counts: 合并后的"取值–个数"表（只能来自官方训练集）
        computed_on: 写进文件的说明

    Returns:
        dict
    """
    pv = percentiles_from_counts(values, counts, PERCENTILES)
    pct = {f"p{q}": round(v, 4) for q, v in zip(PERCENTILES, pv)}
    return {
        "computed_on": computed_on,
        "radius_percentiles_r2048": pct,
        "thin_radius_px": {res: round(pct["p33"] / s, 4) for res, s in SCALE.items()},
        "radius_bins_px_r2048": make_bins(pct),
        "skel_iter_k": {res: max(MIN_SKEL_ITER, math.ceil(pct["p95"] / s)) for res, s in SCALE.items()},
    }


def thresholds_path() -> Path:
    """data/processed/thresholds.json"""
    return paths.processed_dir() / "thresholds.json"


def gt_topology_path() -> Path:
    """results/metrics/gt_topology.csv"""
    return paths.results_root() / "metrics" / "gt_topology.csv"


def gt_cache_path(image_id: str) -> Path:
    """data/processed/gt_cache/<image_id>.npz（键 skel、radius）"""
    return paths.processed_dir() / "gt_cache" / f"{image_id}.npz"


def save_gt_cache(image_id: str, skel: np.ndarray, radius: np.ndarray) -> Path:
    """缓存一张 GT 的骨架和半径图，评估时复用"""
    path = gt_cache_path(image_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, skel=skel.astype(bool), radius=radius.astype(np.float32))
    return path


def load_gt_cache(image_id: str) -> tuple[np.ndarray, np.ndarray]:
    """
    读取缓存的骨架和半径图

    Returns:
        tuple[np.ndarray, np.ndarray]: (skel bool [2048, 2048], radius float32 [2048, 2048])
    """
    with np.load(gt_cache_path(image_id)) as z:
        return z["skel"], z["radius"]
