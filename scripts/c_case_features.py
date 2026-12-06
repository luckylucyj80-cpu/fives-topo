"""
为 C6 的 71 个独立位置计算客观特征，辅助（而非代替）人工标注

为什么这么做
------------
纯靠肉眼看 160×160 的块给 label，不同人、不同时刻判断会漂移。
把「细不细」「对比度低不低」「是否在分叉处」「有无病灶特征」量化出来，
标注时就有了统一的参照，两个人也更容易对齐。

特征与标签的对应（只作建议，最终由人判断）
------------------------------------------
- 漏断：
    血管半径小 + 局部对比度低              -> thin_low_contrast
    距 GT 骨架分支点近                     -> crossing
    位移内像素亮/暗方差异常（病灶候选）      -> lesion
    整图 q_sum 很低且以上都不明显          -> poor_quality
- 桥接：
    预测片段与 GT 连通域的接触数、与原图血管纹理的一致性 -> unlabeled_vessel / false_bridge

产出
----
results/failure/features.csv   每个 cluster 一行，附特征与建议标签（suggested_label）
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from fivestopo.common import io, paths
from fivestopo.data import sample
from fivestopo.eval import metrics
from fivestopo.eval.topology import skeleton
from fivestopo.viz.overlays import PATCH_SIZE, clamp_center

# 血管「细」的判定。
# A6 的 thin_radius_px.r2048 = 4.24 是 GT 骨架半径的 33 分位，用它判「细」过于严格：
# 实测本例 68 个漏断位置里只有 16 个 ≤4.24px，剩下 32 个落在 5-8px 的「中等」区间，
# 而那批同样表现为「模型没跟上」。因此这里用**样本内分位**判细，
# 并把「细且低对比度」作为最典型的一类，中等粗细的交给后面的规则。
THIN_QUANTILE = 0.35
BRANCH_NEAR_PX = 25           # 距分叉点小于该值视为「在交叉处」

# 局部对比度用**分位**判定，不用绝对阈值。
# 实测 68 个漏断位置的 local_contrast 中位数 0.136、p25 0.122、范围 0.08-0.61；
# 若用绝对阈值 0.25，会把这批样本的 80% 以上都判成「低对比度」，
# 结果几乎全部落到 poor_quality，失去区分度。
LOW_CONTRAST_QUANTILE = 0.25   # 样本内 25 分位以下算「低」
HIGH_CONTRAST_QUANTILE = 0.90  # 样本内 90 分位以上算「对比度很好」


def _local_contrast(patch: np.ndarray) -> float:
    """局部对比度：块内灰阶标准差 / 均值（归一化，避免亮度影响）"""
    x = patch.astype(np.float64)
    if x.size == 0 or x.mean() <= 0:
        return 0.0
    return float(x.std() / (x.mean() + 1e-6))


def _skeleton_stats(gt_skel: np.ndarray, y: int, x: int, size: int) -> dict:
    """裁剪窗口内 GT 骨架的半径与分叉点距离"""
    h, w = gt_skel.shape
    y0, x0 = clamp_center(y, x, size, (h, w))
    win = gt_skel[y0:y0 + size, x0:x0 + size]
    # 分叉点：骨架里 8 邻域邻居 >=3 的像素
    s = win.astype(np.uint8)
    nb = ndimage.convolve(s, np.ones((3, 3), dtype=np.uint8), mode="constant", cval=0) - s
    branch = (s == 1) & (nb >= 3)
    if branch.any():
        ys, xs = np.nonzero(branch)
        cy, cx = size // 2, size // 2
        dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2).min()
    else:
        dist = float(size)       # 窗口内没有分叉点
    return {"n_branch_in_patch": int(branch.sum()), "branch_dist_px": float(dist)}


def compute_features(clusters: pd.DataFrame, size: int = PATCH_SIZE) -> pd.DataFrame:
    """逐 cluster 计算特征"""
    meta_p = paths.processed_dir() / "metadata.csv"
    meta = pd.read_csv(meta_p) if meta_p.exists() else None
    gt_cache: dict[str, tuple] = {}      # 按 image_id 缓存 GT 骨架/半径，避免重复算
    gray_cache: dict[str, np.ndarray] = {}

    rows = []
    for _, r in clusters.iterrows():
        img_id, y, x = r["image_id"], int(r["y"]), int(r["x"])
        if img_id not in gt_cache:
            gt, fov = sample.load_label_2048(img_id)
            g = gt.astype(bool) & fov.astype(bool)
            gt_cache[img_id] = (g, fov, skeleton(g))
        g, fov, skel_g = gt_cache[img_id]
        if img_id not in gray_cache:
            raw = sample.load_raw(img_id, "r2048")
            gray_cache[img_id] = raw["image"]
        gray = gray_cache[img_id]

        h, w = g.shape
        y0, x0 = clamp_center(y, x, size, (h, w))
        patch_gray = gray[y0:y0 + size, x0:x0 + size]
        patch_skel = skel_g[y0:y0 + size, x0:x0 + size]

        # 1) 该窗口内 GT 骨架覆盖的血管粗细（用距离变换近似半径）
        dist = ndimage.distance_transform_edt(g[y0:y0 + size, x0:x0 + size])
        radii = dist[patch_skel] if patch_skel.any() else np.array([])
        radius_med = float(np.median(radii)) if radii.size else np.nan
        radius_p25 = float(np.percentile(radii, 25)) if radii.size else np.nan

        # 2) 局部对比度
        contrast = _local_contrast(patch_gray)

        # 3) 分叉点信息
        sk = _skeleton_stats(skel_g, y, x, size)

        # 4) 质量分
        q = {"q_illum": np.nan, "q_blur": np.nan, "q_contrast": np.nan, "q_sum": np.nan,
             "disease": None}
        if meta is not None:
            m = meta[meta["image_id"] == img_id]
            if not m.empty:
                q = {k: m.iloc[0][k] for k in q if k in m.columns}

        rows.append({
            "cluster_id": r["cluster_id"], "image_id": img_id, "type": r["type"],
            "y": y, "x": x, "n_cases": int(r["n_cases"]),
            "radius_med_px": radius_med, "radius_p25_px": radius_p25,
            "local_contrast": contrast,
            "n_branch_in_patch": sk["n_branch_in_patch"],
            "branch_dist_px": sk["branch_dist_px"],
            **q,
        })
    return pd.DataFrame(rows)


def suggest_label(f: pd.Series, cuts: dict) -> tuple[str, str]:
    """
    基于特征给建议标签（返回 (label, 理由)）

    规则按优先级排列，命中即停。这只是**建议**，最终以人工判断为准。

    Args:
        f: 一行特征
        cuts: 本次样本的分位阈值 {"contrast_low", "contrast_high", "radius_thin"}
    """
    lc = f.get("local_contrast", np.nan)
    rm = f.get("radius_med_px", np.nan)
    low_contrast = np.isfinite(lc) and lc <= cuts["contrast_low"]
    high_contrast = np.isfinite(lc) and lc >= cuts["contrast_high"]
    thin = np.isfinite(rm) and rm <= cuts["radius_thin"]
    near_branch = f.get("branch_dist_px", 999) <= BRANCH_NEAR_PX
    q0 = f.get("q_sum") == 0

    if f["type"] == "bridge":
        if near_branch:
            return "unlabeled_vessel", "贴近 GT 分叉点，原图该处有血管结构"
        if low_contrast:
            return "false_bridge", f"局部对比度 {lc:.3f} 低于样本 25 分位，可能是噪声"
        return "unlabeled_vessel", "原图可见血管纹理但 GT 未标注"

    # 漏断：按「最能解释这次漏断的具体原因」排优先级。
    # poor_quality 放在最后——它是「说不清具体原因」时的兜底，
    # 若放前面会把绝大多数案例都吞掉。
    if near_branch:
        return "crossing", f"断口距 GT 分叉点 {f['branch_dist_px']:.0f}px"
    if thin and low_contrast:
        return "thin_low_contrast", (
            f"半径 {rm:.1f}px 且对比度 {lc:.3f} 偏低")
    if thin:
        return "thin_low_contrast", f"血管半径 {rm:.1f}px 偏细"
    # 粗血管 + 对比度好却漏断：说明不是"看不清"，而是模型在此处有系统性缺失
    # （常见于视盘/病灶边缘的血管走行改变），归 other 并说明
    if high_contrast and np.isfinite(rm) and rm >= cuts["radius_thin"]:
        return "other", (
            f"粗血管（{rm:.1f}px）且对比度好（{lc:.3f}）仍漏断，非看不清所能解释")
    if q0 and low_contrast:
        return "poor_quality", "整图质量分 0 且局部对比度低，无更具体成因"
    if low_contrast:
        return "thin_low_contrast", f"局部对比度 {lc:.3f} 偏低"
    if q0:
        return "poor_quality", "整图三项质量全不合格"
    return "other", "规则均不满足，需人工判断"


def main() -> None:
    ap = argparse.ArgumentParser(description="计算 C6 案例的客观特征与建议标签")
    ap.add_argument("--out", default=None, help="输出路径，默认 results/failure/features.csv")
    args = ap.parse_args()

    base = paths.results_root() / "failure"
    cp = base / "clusters.csv"
    if not cp.exists():
        raise SystemExit(f"{cp} 不存在；先运行 scripts/c_cluster_cases.py")
    clusters = pd.read_csv(cp)
    print(f"计算 {len(clusters)} 个位置的特征 ...")
    feats = compute_features(clusters)

    # 阈值全部按本次样本的分位确定，避免绝对阈值在这批样本上失效
    cuts = {
        "contrast_low": float(feats["local_contrast"].quantile(LOW_CONTRAST_QUANTILE)),
        "contrast_high": float(feats["local_contrast"].quantile(HIGH_CONTRAST_QUANTILE)),
        "radius_thin": float(feats["radius_med_px"].quantile(THIN_QUANTILE)),
    }
    print("分位阈值：低对比度 %.4f（%.0f%%）、高对比度 %.4f（%.0f%%）、细血管 %.2fpx（%.0f%%）" % (
        cuts["contrast_low"], LOW_CONTRAST_QUANTILE * 100,
        cuts["contrast_high"], HIGH_CONTRAST_QUANTILE * 100,
        cuts["radius_thin"], THIN_QUANTILE * 100))
    pairs = feats.apply(lambda r: suggest_label(r, cuts), axis=1)
    feats["suggested_label"] = [p[0] for p in pairs]
    feats["suggest_reason"] = [p[1] for p in pairs]

    out = Path(args.out) if args.out else base / "features.csv"
    feats.to_csv(out, index=False, encoding="utf-8", lineterminator="\n",
                 float_format="%.4g")
    print(f"已写出 {out}")
    print()
    print("=== 建议标签分布 ===")
    print(feats.groupby(["type", "suggested_label"]).size().to_string())


if __name__ == "__main__":
    main()
