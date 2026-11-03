"""
指标库（任务 A8，SPEC 5.1）——全项目唯一的指标实现
所有指标在 2048×2048、FOV 内计算：G = GT ∧ F，P = (prob ≥ threshold) ∧ F，S(·) = 骨架
"""
import math

import numpy as np

from fivestopo.data.gt_analysis import radius_bin_index
from fivestopo.eval import topology as topo

METRIC_COLUMNS = ["dice", "sens", "spec", "cldice", "b0_pred", "b0_gt", "b0_err", "b1_pred", "b1_gt",
                  "b1_err", "bm_err", "ep_pred", "ep_gt", "ep_diff", "thin_sens",
                  "rec_bin1", "rec_bin2", "rec_bin3", "rec_bin4", "rec_bin5"]


def binarize(prob: np.ndarray, threshold: float, fov: np.ndarray) -> np.ndarray:
    """
    P = (prob ≥ threshold) ∧ F

    Args:
        prob: float32 [H, W]，取值 [0, 1]
        threshold: 阈值
        fov: bool [H, W]

    Returns:
        np.ndarray: bool [H, W]
    """
    return (prob >= threshold) & fov.astype(bool)


def _ratio(num: int, den: int, empty: float) -> float:
    return float(num) / float(den) if den > 0 else empty


def dice(p: np.ndarray, g: np.ndarray) -> float:
    """2|P∩G| / (|P|+|G|)；分母为 0 时返回 0"""
    return _ratio(2 * int((p & g).sum()), int(p.sum()) + int(g.sum()), 0.0)


def sens(p: np.ndarray, g: np.ndarray) -> float:
    """|P∩G| / |G|；G 为空时返回 nan"""
    return _ratio(int((p & g).sum()), int(g.sum()), math.nan)


def spec(p: np.ndarray, g: np.ndarray, fov: np.ndarray) -> float:
    """|¬P∩¬G∩F| / |¬G∩F|；分母为 0 时返回 nan"""
    neg = ~g & fov.astype(bool)
    return _ratio(int((~p & neg).sum()), int(neg.sum()), math.nan)


def cldice(p: np.ndarray, g: np.ndarray, skel_p: np.ndarray | None = None,
           skel_g: np.ndarray | None = None) -> float:
    """
    clDice = 2·Tprec·Tsens / (Tprec+Tsens)，Tprec = |S(P)∩G|/|S(P)|，Tsens = |S(G)∩P|/|S(G)|
    S(P) 或 S(G) 为空、或两者都为 0 时返回 0。可传入已算好的骨架以免重复计算

    Args:
        p, g: bool [H, W]
        skel_p, skel_g: 可选，bool [H, W]

    Returns:
        float
    """
    skel_p = topo.skeleton(p) if skel_p is None else skel_p
    skel_g = topo.skeleton(g) if skel_g is None else skel_g
    tprec = _ratio(int((skel_p & g).sum()), int(skel_p.sum()), 0.0)
    tsens = _ratio(int((skel_g & p).sum()), int(skel_g.sum()), 0.0)
    return _ratio(2 * tprec * tsens, tprec + tsens, 0.0) if tprec + tsens > 0 else 0.0


def thin_sensitivity(p: np.ndarray, skel_g: np.ndarray, radius_g: np.ndarray, thr: float) -> float:
    """
    细血管敏感度：T = S(G) 中半径 ≤ thr 的像素，返回 |T∩P| / |T|；T 为空时返回 nan

    Args:
        p: bool [H, W]
        skel_g: bool [H, W] GT 骨架
        radius_g: float32 [H, W] 骨架上的半径（非骨架处为 0）
        thr: thin_radius_px.r2048

    Returns:
        float
    """
    t = skel_g & (radius_g <= thr)
    return _ratio(int((t & p).sum()), int(t.sum()), math.nan)


def recall_by_radius(p: np.ndarray, skel_g: np.ndarray, radius_g: np.ndarray, bins) -> list[float]:
    """
    按半径分 5 档（左开右闭，见 gt_analysis.radius_bin_index），每档 GT 骨架被 P 覆盖的比例；
    某档没有骨架像素时为 nan

    Returns:
        list[float]: 长度 5
    """
    r = radius_g[skel_g]
    hit = p[skel_g]
    idx = radius_bin_index(r, bins)
    n_bins = len(bins) - 1
    total = np.bincount(idx, minlength=n_bins)
    covered = np.bincount(idx, weights=hit.astype(np.float64), minlength=n_bins)
    return [_ratio(covered[i], total[i], math.nan) for i in range(n_bins)]


def compute_all(prob: np.ndarray, threshold: float, gt: np.ndarray, fov: np.ndarray,
                thresholds_cfg: dict, gt_cache: tuple | None = None, with_bm: bool = True) -> dict:
    """
    一张图的全部指标

    Args:
        prob: float32 [2048, 2048] 概率，取值 [0, 1]
        threshold: run 的 threshold.json 中的阈值
        gt: bool [H, W] 标注（会再与 FOV 求交）
        fov: bool [H, W]
        thresholds_cfg: thresholds.json 的内容（用 thin_radius_px.r2048 和 radius_bins_px_r2048）
        gt_cache: 可选，gt_analysis.load_gt_cache 返回的 (skel, radius)，必须来自同一张 G
        with_bm: 是否计算 Betti matching 误差；False 或库不可用时 bm_err 为 nan

    Returns:
        dict: 键与 SPEC 5.1 的列名（METRIC_COLUMNS）完全一致
    """
    fov = fov.astype(bool)
    g = gt.astype(bool) & fov
    p = binarize(prob, threshold, fov)
    skel_g, radius_g = gt_cache if gt_cache is not None else topo.skeleton_radius(g)
    skel_g = skel_g.astype(bool)
    skel_p = topo.skeleton(p)

    b0_pred, b0_gt = topo.betti0(p), topo.betti0(g)
    # b1 和 bm_err 先填掉面积 < 10 像素的孔（SPEC 5.1：GT 里约一半的"环"是标注针孔）
    p_filled, g_filled = topo.fill_small_holes(p), topo.fill_small_holes(g)
    b1_pred, b1_gt = topo.betti1(p_filled), topo.betti1(g_filled)
    ep_pred, ep_gt = topo.endpoints(skel_p), topo.endpoints(skel_g)
    rec = recall_by_radius(p, skel_g, radius_g, thresholds_cfg["radius_bins_px_r2048"])
    out = {
        "dice": dice(p, g),
        "sens": sens(p, g),
        "spec": spec(p, g, fov),
        "cldice": cldice(p, g, skel_p, skel_g),
        "b0_pred": b0_pred, "b0_gt": b0_gt, "b0_err": abs(b0_pred - b0_gt),
        "b1_pred": b1_pred, "b1_gt": b1_gt, "b1_err": abs(b1_pred - b1_gt),
        "bm_err": topo.betti_matching_error(p_filled, g_filled) if with_bm else math.nan,
        "ep_pred": ep_pred, "ep_gt": ep_gt, "ep_diff": ep_pred - ep_gt,
        "thin_sens": thin_sensitivity(p, skel_g, radius_g, thresholds_cfg["thin_radius_px"]["r2048"]),
    }
    out.update({f"rec_bin{i + 1}": v for i, v in enumerate(rec)})
    return {k: out[k] for k in METRIC_COLUMNS}
