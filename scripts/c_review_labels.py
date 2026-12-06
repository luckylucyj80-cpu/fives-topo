"""
把 features.csv 的建议标签写入可审核的标注表

产出
----
results/failure/labels_C_review.csv
    供人审核的表：cluster_id / type / 建议标签 / 判定理由 / 关键特征 / 最终标签（待确认）

用法
----
1. 打开 labels_C_review.csv，看 suggested_label 和 suggest_reason
2. 同意就保持，不同意就改 final_label
3. 跑 --apply 把 final_label 汇总成 labels_C.csv（再回填到 126 个案例）
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import paths


def review_table(feats: pd.DataFrame) -> pd.DataFrame:
    """整理成便于人工审核的宽表"""
    out = feats[[
        "cluster_id", "image_id", "type", "y", "x", "n_cases",
        "radius_med_px", "local_contrast", "branch_dist_px", "q_sum",
        "suggested_label", "suggest_reason",
    ]].copy()
    out["final_label"] = out["suggested_label"]      # 默认与建议一致，供人改
    out["review_note"] = ""
    # 附上代表图路径，方便逐条打开
    base = paths.results_root() / "failure"
    clusters = pd.read_csv(base / "clusters.csv")
    cid2case = dict(zip(clusters["cluster_id"], clusters["case_ids"]))
    out["case_png"] = out["cluster_id"].map(
        lambda c: str(base / "cases" / f"{str(cid2case.get(c, '')).split(';')[0]}.png"))
    out["overview_png"] = out["image_id"].map(
        lambda i: str(base / "overview" / f"{i}.png"))
    return out


def apply_final(review: pd.DataFrame) -> pd.DataFrame:
    """
    把审核后的 final_label 展开回逐案例表（126 行），写 labels_C.csv
    空 final_label 视为未确认，会被跳过并报告
    """
    base = paths.results_root() / "failure"
    clusters = pd.read_csv(base / "clusters.csv")
    merged = clusters.merge(
        review[["cluster_id", "final_label", "review_note"]], on="cluster_id", how="left")

    rows, pending = [], []
    for _, r in merged.iterrows():
        lbl = r.get("final_label")
        if not isinstance(lbl, str) or not lbl.strip():
            pending.append(r["cluster_id"])
            continue
        for cid in str(r["case_ids"]).split(";"):
            rows.append({
                "case_id": cid,
                "cluster_id": r["cluster_id"],
                "image_id": r["image_id"],
                "type": r["type"],
                "label": lbl.strip(),
                "note": r.get("review_note") or "",
            })
    out = pd.DataFrame(rows)
    if pending:
        print(f"[警告] {len(pending)} 个位置未填 final_label，已跳过：{', '.join(pending[:8])}"
              + (" ..." if len(pending) > 8 else ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="生成/应用 C6 标注审核表")
    ap.add_argument("--apply", action="store_true",
                    help="把 labels_C_review.csv 的 final_label 汇总成 labels_C.csv")
    args = ap.parse_args()

    base = paths.results_root() / "failure"
    fp = base / "features.csv"
    if not fp.exists():
        raise SystemExit(f"{fp} 不存在；先运行 scripts/c_case_features.py")
    feats = pd.read_csv(fp)
    review_path = base / "labels_C_review.csv"

    if args.apply:
        if not review_path.exists():
            raise SystemExit(f"{review_path} 不存在；先生成并审核")
        review = pd.read_csv(review_path)
        out = apply_final(review)
        dst = base / "labels_C.csv"
        out.to_csv(dst, index=False, encoding="utf-8", lineterminator="\n")
        print(f"已写出 {dst}（{len(out)} 个案例）")
        print("\n=== 标签分布 ===")
        print(out.groupby(["type", "label"]).size().to_string())
        return

    review = review_table(feats)
    review.to_csv(review_path, index=False, encoding="utf-8", lineterminator="\n",
                  float_format="%.4g")
    print(f"已写出 {review_path}（{len(review)} 行）")
    print()
    print("=== 建议标签分布 ===")
    print(feats.groupby(["type", "suggested_label"]).size().to_string())
    print()
    print("审核方式：打开该 CSV，看 suggested_label 与 suggest_reason 是否合理；")
    print("不同意就改 final_label 列，然后运行：")
    print("    python scripts/c_case_features.py --apply")


if __name__ == "__main__":
    main()
