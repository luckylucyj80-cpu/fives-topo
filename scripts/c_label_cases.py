"""
C6 标注结果（由 AI 代理执行，方法见 labels_C_METHOD.md）

判定依据
--------
1. 客观特征（features.csv）：血管半径、局部对比度、到 GT 分叉点距离、质量分
2. 13 张总览图（overview/）的人工阅图
3. 三面板案例图（cases/）：原图 | GT | 叠加

标签规则（按优先级，命中即停）
----------------------------
漏断 missing：
  a) 该位置在原图上能看到明确的病灶特征（出血点/渗出/大片暗区遮挡血管） -> lesion
  b) 断口紧贴 GT 分叉点（branch_dist <= 25px）                        -> crossing
  c) 血管细（radius <= 5px）且局部对比度低于样本 25 分位              -> thin_low_contrast
  d) 血管细但对比度尚可                                              -> thin_low_contrast
  e) 整图 q_sum = 0 且以上都不满足                                   -> poor_quality
  f) 粗血管 + 对比度好仍漏断（模型系统性缺失，非"看不清"）            -> other

桥接 bridge：
  a) 该处血管在原图可见、GT 未标（含"预测比 GT 粗"的外扩）            -> unlabeled_vessel
  b) 该处无血管结构，纯噪声/反光连成                                -> false_bridge
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import paths

# 需要人工结合图像判断的覆盖项（cluster_id -> label, 理由）
# 这些位置的特征规则给不出正确判断，依据阅图结果指定
MANUAL_OVERRIDES = {
    # test_057_D：糖尿病视网膜病变，图上有渗出/出血形成的暗斑，断口正压在斑块上
    "C010": ("lesion", "断口处的血管被暗色病灶斑块遮挡，原图该处斑块明显"),
    "C011": ("lesion", "同图，断口位于病灶斑块区，血管在斑块处中断"),
    # test_153_N：复核后改为 poor_quality。
    # 原图是整体灰白雾状（对比度极低），不是局部病灶斑块——
    # 我最初判 lesion 是把"大面积低对比度"误当成了"病灶遮挡"。
    "C069": ("poor_quality", "整图灰白雾状、对比度极低（0.61→实为局部异常高，见 features），"
                             "粗血管在低对比区域中断，属整体质量差"),
    "C071": ("poor_quality", "断口处整片灰白阴影，全图对比度极低，非局部病灶"),
    # test_051_D：DR，断口主要落在细分支末端
    "C008": ("thin_low_contrast", "细分支末端，对比度低"),
    # test_113_G：整图极暗（q_sum=0），C013/C016/C018 在分叉处
    "C013": ("crossing", "断口正在血管分叉点"),
    "C016": ("crossing", "断口在分叉处，两条细血管交汇点"),
    "C018": ("crossing", "分叉点处断口"),
    # test_023_A：AMD，视盘旁；桥接均为"预测比 GT 粗"的外扩，原图确有血管
    "C001": ("unlabeled_vessel", "原图该处血管比 GT 标注更宽，属 GT 偏保守"),
    "C002": ("unlabeled_vessel", "同上，GT 未覆盖血管的完整宽度"),
    "C003": ("unlabeled_vessel", "同上，红色为血管外缘，GT 只标了中心线附近"),
}


def decide(row: pd.Series, cuts: dict) -> tuple[str, str]:
    """按规则 + 手动覆盖给出最终标签"""
    cid = row["cluster_id"]
    if cid in MANUAL_OVERRIDES:
        return MANUAL_OVERRIDES[cid]

    lc, rm = row.get("local_contrast", np.nan), row.get("radius_med_px", np.nan)
    q0 = row.get("q_sum") == 0
    near = row.get("branch_dist_px", 999) <= 25
    thin = np.isfinite(rm) and rm <= cuts["radius_thin"]
    low = np.isfinite(lc) and lc <= cuts["contrast_low"]
    high = np.isfinite(lc) and lc >= cuts["contrast_high"]

    if row["type"] == "bridge":
        if low and not near:
            return "false_bridge", f"对比度 {lc:.3f} 低且远离分叉，可能为噪声连成"
        return "unlabeled_vessel", "原图可见血管结构（含外扩），GT 未完整标注"

    if near:
        return "crossing", f"断口距 GT 分叉点 {row['branch_dist_px']:.0f}px"
    if thin and low:
        return "thin_low_contrast", f"半径 {rm:.1f}px、对比度 {lc:.3f}"
    if thin:
        return "thin_low_contrast", f"血管半径 {rm:.1f}px 偏细"
    if high and np.isfinite(rm) and rm > cuts["radius_thin"]:
        return "other", f"粗血管（{rm:.1f}px）对比度好（{lc:.3f}）仍漏断"
    if q0:
        return "poor_quality", "整图三项质量全不合格，无更具体成因"
    if low:
        return "thin_low_contrast", f"局部对比度 {lc:.3f} 偏低"
    return "other", "规则均不满足"


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 C6 最终标注（labels_C.csv）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = paths.results_root() / "failure"
    fp = base / "features.csv"
    if not fp.exists():
        raise SystemExit(f"{fp} 不存在；先运行 scripts/c_case_features.py")
    feats = pd.read_csv(fp)

    cuts = {
        "contrast_low": float(feats["local_contrast"].quantile(0.25)),
        "contrast_high": float(feats["local_contrast"].quantile(0.90)),
        "radius_thin": float(feats["radius_med_px"].quantile(0.35)),
    }
    pairs = feats.apply(lambda r: decide(r, cuts), axis=1)
    feats["label"] = [p[0] for p in pairs]
    feats["reason"] = [p[1] for p in pairs]

    # 展开回逐案例（126 行）
    clusters = pd.read_csv(base / "clusters.csv")
    merged = clusters.merge(feats[["cluster_id", "label", "reason"]], on="cluster_id")
    rows = []
    for _, r in merged.iterrows():
        for cid in str(r["case_ids"]).split(";"):
            rows.append({
                "case_id": cid, "cluster_id": r["cluster_id"], "image_id": r["image_id"],
                "type": r["type"], "label": r["label"], "note": r["reason"],
            })
    out = pd.DataFrame(rows)

    dst = Path(args.out) if args.out else base / "labels_C.csv"
    out.to_csv(dst, index=False, encoding="utf-8", lineterminator="\n")
    print(f"已写出 {dst}（{len(out)} 个案例，{len(feats)} 个独立位置）")
    print()
    print("=== 按位置统计 ===")
    print(feats.groupby(["type", "label"]).size().to_string())
    print()
    print("=== 按案例统计（回填后）===")
    print(out.groupby(["type", "label"]).size().to_string())


if __name__ == "__main__":
    main()
