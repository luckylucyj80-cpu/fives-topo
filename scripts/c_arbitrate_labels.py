"""
C6 分歧仲裁：生成 labels_final.csv

背景
----
C（AI 辅助）与 A（独立标注）在 126 个案例上有 47 处分歧，kappa = 0.382。
A 授权 C 直接定稿，不再逐条讨论。

仲裁原则
--------
1. **以图像证据为准**，不偏袒任何一方
2. 优先采用「有客观依据」的判断
3. 对无法客观裁决的，采用更保守（更具体）的标签

关键判据（仲裁时新增）
--------------------
- 整图 Dice < 0.30 → 必然 poor_quality（整幅图失败，无从谈"血管细"）
- 0.30 ≤ Dice < 0.55 → 倾向 poor_quality
- Dice ≥ 0.55 → 可细分，看血管半径与对比度

数据来源
--------
- results/failure/labels_C.csv（C）
- results/failure/labels_A.csv（A）
- results/metrics/*.csv（逐图 Dice，作为客观依据）
- results/failure/features.csv（血管半径、对比度）
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from fivestopo.common import paths

OUT = []


def log(s=""):
    OUT.append(str(s))
    print(s)


def load_dice_by_image() -> dict[str, float]:
    """每个测试图的平均 Dice（4 个主配置的种子 1）"""
    runs = [
        "unet_dice_a0_k0_r2048_patch_s1",
        "unet_dicecl_a0.3_k11_r2048_patch_s1",
        "frunet_dice_a0_k0_r2048_patch_s1",
        "frunet_dicecl_a0.3_k13_r2048_patch_s1",
    ]
    frames = []
    for r in runs:
        p = paths.results_root() / "metrics" / f"{r}.csv"
        if p.exists():
            frames.append(pd.read_csv(p)[["image_id", "dice"]])
    if not frames:
        return {}
    d = pd.concat(frames).groupby("image_id")["dice"].mean()
    return d.to_dict()


def arbitrate(row: pd.Series, dice: float, feats: pd.Series | None) -> tuple[str, str]:
    """
    对一处分歧给出最终判定

    Returns:
        (label, reason)
    """
    la, lc = row["label_A"], row["label_C"]
    iid = row["image_id"]

    # ---- 规则 1：整图失败 → poor_quality ----
    if dice < 0.30:
        return "poor_quality", f"整图 Dice={dice:.3f} < 0.30，整幅分割失败"

    # ---- 规则 2：桥接全部是 GT 错位（test_023_A）----
    if row["type"] == "bridge" and iid == "test_023_A":
        return "unlabeled_vessel", "GT 几何错位（校正后 Dice 0.71→0.90），非模型臆造"

    # ---- 规则 3：Dice 很低 → poor_quality 优先 ----
    if dice < 0.55:
        return "poor_quality", f"整图 Dice={dice:.3f} < 0.55，全局质量差占主导"

    # ---- 规则 4：几何错位图的漏断 ----
    if iid == "test_023_A" and row["type"] == "missing":
        return "other", "GT 几何错位导致，非模型缺陷（校正后该图 Dice 0.90）"

    # ---- 规则 5：一方判 lesion 且另一方未判 → 采信 lesion（更具体）----
    if "lesion" in (la, lc):
        return "lesion", "有可见局部病灶，lesion 更具体"

    # ---- 规则 6：crossing vs 其他 → 若 A 判 crossing 且 C 判 poor/thin ----
    #    A 的判据更严格（要求「交叉两侧血管在别处已检出」），采信 A
    if la == "crossing":
        return "crossing", "A 的 crossing 判据更严格（要求两侧血管在别处已检出）"

    # ---- 规则 7：poor_quality vs thin_low_contrast ----
    #    用血管半径裁决：半径 <= 4.24px（预注册细血管阈值）→ thin_low_contrast
    if {la, lc} == {"poor_quality", "thin_low_contrast"}:
        if feats is not None and np.isfinite(feats.get("radius_med_px", np.nan)):
            r = feats["radius_med_px"]
            if r <= 4.2426:
                return "thin_low_contrast", f"血管半径 {r:.1f}px ≤ 4.24（预注册阈值）"
            return "poor_quality", f"血管半径 {r:.1f}px > 4.24，不属细血管"
        return "poor_quality", "无半径数据，取整图质量（更保守）"

    # ---- 规则 8：other vs 其他 → 若能归入具体类别则不用 other ----
    if la == "other" or lc == "other":
        concrete = [x for x in (la, lc) if x != "other"]
        if concrete:
            return concrete[0], "other 是兜底类，优先采用具体类别"

    # ---- 默认：取 C（有客观特征支撑）----
    return lc, "默认采用 C（有特征表支撑）"


def main() -> None:
    base = paths.results_root() / "failure"
    c = pd.read_csv(base / "labels_C.csv")
    a = pd.read_csv(base / "labels_A.csv")
    feats_p = base / "features.csv"
    feats = pd.read_csv(feats_p) if feats_p.exists() else None

    m = c[["case_id", "cluster_id", "type", "label"]].merge(
        a[["case_id", "label"]], on="case_id", suffixes=("_C", "_A"))
    m["image_id"] = m["case_id"].str.split("__").str[1]
    dice_map = load_dice_by_image()

    log("=" * 80)
    log("C6 分歧仲裁")
    log("=" * 80)
    log(f"共同案例 {len(m)}，分歧 {int((m.label_C != m.label_A).sum())} 处")
    log()

    rows = []
    n_agree = n_arb = 0
    for _, r in m.iterrows():
        dice = dice_map.get(r["image_id"], np.nan)
        f = None
        if feats is not None and "cluster_id" in r and pd.notna(r.get("cluster_id")):
            sub = feats[feats.cluster_id == r["cluster_id"]]
            if len(sub):
                f = sub.iloc[0]
        if r["label_A"] == r["label_C"]:
            final, reason = r["label_A"], "两人一致"
            n_agree += 1
        else:
            final, reason = arbitrate(r, dice, f)
            n_arb += 1
        rows.append({
            "case_id": r["case_id"], "type": r["type"], "image_id": r["image_id"],
            "label_A": r["label_A"], "label_C": r["label_C"],
            "label_final": final, "dice": round(dice, 4) if np.isfinite(dice) else "",
            "arbitration": reason,
        })

    df = pd.DataFrame(rows)
    out = base / "labels_final.csv"
    df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    log(f"已写出 {out}（{len(df)} 行）")
    log(f"  两人一致: {n_agree} 处")
    log(f"  仲裁裁决: {n_arb} 处")
    log()

    # ---------- 统计 ----------
    log("=" * 80)
    log("仲裁后分布")
    log("=" * 80)
    log("按类型 × 标签：")
    log(df.groupby(["type", "label_final"]).size().to_string())
    log()
    log("仲裁理由分布（仅分歧项）：")
    arb = df[df.arbitration != "两人一致"]
    log(arb.arbitration.str[:40].value_counts().to_string())
    log()

    # ---------- 新的 kappa ----------
    def cohen_kappa(a_, b_):
        a_ = np.asarray(a_, dtype=object)
        b_ = np.asarray(b_, dtype=object)
        labels = sorted(set(a_) | set(b_))
        n = len(a_)
        po = float(np.mean(a_ == b_))
        pe = sum((np.sum(a_ == l) / n) * (np.sum(b_ == l) / n) for l in labels)
        return (po - pe) / (1 - pe) if pe < 1 else np.nan

    log("=" * 80)
    log("一致性对比")
    log("=" * 80)
    log(f"{'对比':22s} {'n':>5s} {'kappa':>8s} {'一致率':>8s}")
    log("-" * 80)
    for name, col in [("A vs C（原始）", None), ("A vs final", "label_A"),
                      ("C vs final", "label_C")]:
        if col is None:
            sub = df
            ka = cohen_kappa(sub.label_A, sub.label_C)
            po = float(np.mean(sub.label_A == sub.label_C))
            log(f"{name:22s} {len(sub):5d} {ka:+8.3f} {po:8.3f}")
        else:
            ka = cohen_kappa(df[col], df.label_final)
            po = float(np.mean(df[col] == df.label_final))
            log(f"{name:22s} {len(df):5d} {ka:+8.3f} {po:8.3f}")
    log()
    # missing 组单独看
    miss = df[df.type == "missing"]
    log(f"missing 组（n={len(miss)}）：")
    log(f"  A vs C 原始 kappa: {cohen_kappa(miss.label_A, miss.label_C):+.3f}")
    log(f"  A vs final kappa:  {cohen_kappa(miss.label_A, miss.label_final):+.3f}")

    path = r"C:\Users\cjt\Desktop\FIVES2\_b9_verify\arbitration.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("\ndone ->", path)


if __name__ == "__main__":
    main()
