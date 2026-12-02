"""
从 results/all_metrics.csv 生成分辨率 × 损失对比表（任务 A12 / T15）

用法:
    python scripts/a_resolution_table.py
    python scripts/a_resolution_table.py --res-main r2048
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fivestopo.eval.collect import all_metrics_path
from fivestopo.eval.resolution import (
    build_resolution_table,
    downsample_topology_path,
    format_report,
    resolution_table_path,
    summarize_gt_downsample,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成分辨率 × 损失对比表（A12）")
    parser.add_argument("--input", type=Path, default=None, help="all_metrics.csv 路径（默认 results/all_metrics.csv）")
    parser.add_argument("--output", type=Path, default=None, help="输出 CSV 路径（默认 results/qc/resolution_comparison.csv）")
    parser.add_argument("--res-main", default="r2048", choices=("r2048", "r1024"), help="主实验分辨率（默认 r2048）")
    args = parser.parse_args()

    in_path = args.input or all_metrics_path()
    out_path = args.output or resolution_table_path()
    ds_path = downsample_topology_path()

    print(f"输入指标总表: {in_path}")
    print(f"主实验分辨率: {args.res_main}；输出路径: {out_path}")
    if not in_path.exists():
        raise FileNotFoundError(f"找不到 {in_path}，请先运行 python scripts/a_collect.py")

    df = pd.read_csv(in_path)
    table = build_resolution_table(df, res_main=args.res_main)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.6g")
    print(f"已写出对比表: {out_path}（{len(table)} 行）\n")

    gt_summary = summarize_gt_downsample(pd.read_csv(ds_path)) if ds_path.exists() else None
    print(format_report(table, gt_summary))


if __name__ == "__main__":
    main()
