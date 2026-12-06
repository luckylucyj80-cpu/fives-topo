"""
把 C6 的 126 个案例按「同一张图 + 同一类型 + 相近坐标」归并成独立标注点

为什么归并
----------
同一张失败图会被 4 个配置同时选中，且断口位置几乎重合（坐标差常 < 10 px）。
逐条标 126 次，其实只有约 35-45 个不同的「位置」需要判断。
归并后：判一次，批量回填到该位置的所有 case。

产出
----
results/failure/clusters.csv    每个独立位置一行，含回填所需的 case_id 列表
results/failure/annotate_sheet.csv  按图片分组的审查清单（人工填写 label 用）
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import paths

# 两个案例的裁剪中心距离小于该值，视为同一位置
CLUSTER_RADIUS = 30


def load_cases() -> pd.DataFrame:
    p = paths.results_root() / "failure" / "cases.csv"
    if not p.exists():
        raise SystemExit(f"{p} 不存在；先运行 scripts/c_failure_cases.py")
    return pd.read_csv(p)


def cluster_cases(cases: pd.DataFrame, radius: int = CLUSTER_RADIUS) -> pd.DataFrame:
    """
    贪心聚类：按 (image_id, type) 分组，组内按坐标排序后逐个吞并邻近点

    Returns:
        DataFrame：cluster_id, image_id, type, y, x, n_cases, n_configs,
                   length_max, case_ids（用 ; 连接）
    """
    rows = []
    for (img, typ), g in cases.groupby(["image_id", "type"]):
        g = g.sort_values(["y", "x"]).reset_index(drop=True)
        used = set()
        for i in range(len(g)):
            if i in used:
                continue
            base = g.iloc[i]
            # 找所有与 base 距离在 radius 内的点（含自己）
            d2 = ((g["y"] - base["y"]) ** 2 + (g["x"] - base["x"]) ** 2) ** 0.5
            members = [j for j in range(len(g)) if d2.iloc[j] <= radius and j not in used]
            if not members:
                members = [i]
            used |= set(members)
            sub = g.iloc[members]
            rows.append({
                "image_id": img,
                "type": typ,
                "y": int(sub["y"].mean()),
                "x": int(sub["x"].mean()),
                "n_cases": len(sub),
                "n_configs": int(sub["run_id"].nunique()),
                "length_max": int(sub["length_px"].max()),
                "case_ids": ";".join(sub["case_id"].tolist()),
            })
    out = pd.DataFrame(rows)
    out.insert(0, "cluster_id", [f"C{i:03d}" for i in range(1, len(out) + 1)])
    return out


def annotate_sheet(clusters: pd.DataFrame) -> pd.DataFrame:
    """人工标注用的清单：每个位置一行，附质量分与图路径"""
    meta_p = paths.processed_dir() / "metadata.csv"
    out = clusters.copy()
    if meta_p.exists():
        meta = pd.read_csv(meta_p)[["image_id", "disease",
                                    "q_illum", "q_blur", "q_contrast", "q_sum"]]
        out = out.merge(meta, on="image_id", how="left")
    # 用该位置第一个 case 的图作为代表图（同一位置的裁剪几乎一样）
    out["case_png"] = out["case_ids"].map(
        lambda s: str(paths.results_root() / "failure" / "cases" / f"{s.split(';')[0]}.png"))
    out["locator_png"] = out["image_id"].map(
        lambda i: str(paths.results_root() / "failure" / "locator" / f"{i}.png"))
    out["label_options"] = out["type"].map(
        lambda t: ("thin_low_contrast|lesion|poor_quality|crossing|other"
                   if t == "missing" else "unlabeled_vessel|false_bridge|unsure"))
    out["label"] = ""
    out["note"] = ""
    return out


def expand_labels(clusters: pd.DataFrame) -> pd.DataFrame:
    """把已标注的 cluster 展开回逐 case 的 labels 表（供后续 kappa 与汇总使用）"""
    rows = []
    for _, r in clusters.iterrows():
        for cid in str(r["case_ids"]).split(";"):
            rows.append({"case_id": cid, "type": r["type"], "label": r["label"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="把 C6 案例归并成独立标注点")
    ap.add_argument("--radius", type=int, default=CLUSTER_RADIUS,
                    help=f"同一位置的判定半径（像素），默认 {CLUSTER_RADIUS}")
    args = ap.parse_args()

    base = paths.results_root() / "failure"
    cases = load_cases()
    clusters = cluster_cases(cases, args.radius)
    clusters_path = base / "clusters.csv"
    clusters.to_csv(clusters_path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"已写出 {clusters_path}")
    print(f"  {len(cases)} 个案例 -> {len(clusters)} 个独立位置"
          f"（压缩到 {len(clusters) / len(cases) * 100:.0f}%）")

    sheet = annotate_sheet(clusters)
    sheet_path = base / "annotate_sheet.csv"
    sheet.to_csv(sheet_path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"已写出 {sheet_path}（{len(sheet)} 行，label 列待填）")

    # 更新 labels_C.csv 模板为「按位置」的结构
    lbl_path = base / "labels_C.csv"
    tpl = sheet[["cluster_id", "image_id", "type", "y", "x", "n_cases", "label", "note"]].copy()
    tpl.to_csv(lbl_path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"已写出 {lbl_path}（{len(tpl)} 行，按位置标注）")

    print("\n=== 分布 ===")
    print("按图片:")
    print(clusters.groupby("image_id").size().to_string())
    print("\n按类型:", clusters.type.value_counts().to_dict())
    print("\n每个位置被几个配置选中:")
    print(clusters.n_configs.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
