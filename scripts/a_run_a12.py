"""
A12 分辨率对照实验一键流水线（服务器 / 本地通用）：
自检数据与 GPU → 依次训练 6 个 r512 整图模型 → 格式质检 → 评估 val 与 test → 汇总 all_metrics.csv → 打印对比表

用法:
    python scripts/a_run_a12.py --workers 12
    python scripts/a_run_a12.py --dry-run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

from fivestopo.common import paths
from fivestopo.data import gt_analysis as gta
from fivestopo.data import metadata, sample
from fivestopo.eval import topology as topo
from fivestopo.eval.collect import collect
from fivestopo.eval.evaluate_run import evaluate_run, validate_run_dir
from fivestopo.eval.resolution import (
    build_resolution_table,
    downsample_topology_path,
    format_report,
    resolution_table_path,
    summarize_gt_downsample,
)
from fivestopo.train.runall import parse_list, run_all
from fivestopo.train.trainer import load_config, make_run_id

DEFAULT_LIST = paths.PROJECT_ROOT / "configs" / "runs" / "resolution.txt"


def _ensure_torch_amp_compat() -> None:
    """兼容 PyTorch < 2.3（如深大智算平台 PyTorch 2.1.2 镜像）：旧版 GradScaler 位于 torch.cuda.amp 下且首参非 device"""
    need_patch = not hasattr(torch.amp, "GradScaler")
    if not need_patch:
        try:
            torch.amp.GradScaler("cuda", enabled=False)
        except (TypeError, ValueError):
            need_patch = True
    if need_patch:
        torch.amp.GradScaler = lambda _device="cuda", **kwargs: torch.cuda.amp.GradScaler(**kwargs)  # type: ignore[attr-defined]


def _preflight(allow_no_bm: bool, dry_run: bool) -> None:
    """运行前检查预处理数据、CUDA 与 betti_matching"""
    _ensure_torch_amp_compat()
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"数据目录: {paths.data_root()}")
    print(f"结果目录: {paths.results_root()}")
    required = [
        metadata.metadata_path(),
        gta.thresholds_path(),
        paths.processed_dir("r512") / "images",
        paths.processed_dir("r2048") / "labels",
        paths.processed_dir("r2048") / "fov",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        sys.exit("缺少预处理数据文件，请先解压 processed_full.tar 到 data/ 目录：\n  - " + "\n  - ".join(missing))
    for split, expected_n in (("train", 540), ("val", 60), ("test", 200)):
        ids = sample.list_ids(split)
        if len(ids) != expected_n:
            sys.exit(f"splits/{split}.csv 行数异常：预期 {expected_n}，实际 {len(ids)}")

    if not dry_run:
        if not torch.cuda.is_available():
            sys.exit("未检测到可用的 CUDA GPU（torch.cuda.is_available() 为 False），请确认已激活 GPU 环境。")
        print(f"GPU 就绪: {torch.cuda.get_device_name(0)}")

    bm_ok = topo.betti_matching_available()
    print(f"betti_matching 扩展: {'已安装（将计算 bm_err）' if bm_ok else '未安装'}")
    if not bm_ok and not allow_no_bm and not dry_run:
        sys.exit(
            "当前环境未安装 betti_matching，为避免 bm_err 为空，请先按 results/metrics/README.md 的 5 行命令编译安装；\n"
            "若确需跳过 bm_err 先跑通，请显式加 --no-bm。"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="A12 分辨率对照一键训练+质检+评估+汇总脚本")
    parser.add_argument("--list", type=Path, default=DEFAULT_LIST, help="实验配置列表（默认 configs/runs/resolution.txt）")
    parser.add_argument("--workers", type=int, default=8, help="评估并行进程数（默认 8）")
    parser.add_argument("--overwrite-eval", action="store_true", help="重算已存在的指标 CSV")
    parser.add_argument("--no-bm", action="store_true", help="跳过 Betti matching 误差计算")
    parser.add_argument("--dry-run", action="store_true", help="只检查计划，不实际训练或评估")
    args = parser.parse_args()

    _preflight(allow_no_bm=args.no_bm, dry_run=args.dry_run)

    cfgs = parse_list(args.list)
    run_ids = [make_run_id(load_config(c)) for c in cfgs]
    print(f"A12 共 {len(run_ids)} 个实验: {', '.join(run_ids)}")

    failed_train = run_all(args.list, dry_run=args.dry_run)
    if args.dry_run:
        return
    if failed_train:
        sys.exit(f"训练阶段有失败项，已停止后续评估: {failed_train}")

    print("\n--- 步骤 2/4：检查 6 个 run 目录格式（SPEC 4.3） ---")
    bad = []
    for rid in run_ids:
        problems = validate_run_dir(rid)
        if problems:
            bad.append(rid)
            print(f"[有问题] {rid}: {'; '.join(problems)}")
        else:
            print(f"[合格] {rid}")
    if bad:
        sys.exit(f"以下 run 未通过格式质检: {bad}")

    print("\n--- 步骤 3/4：评估 val 与 test 指标（2048 分辨率） ---")
    with_bm = not args.no_bm
    for rid in run_ids:
        for split in ("val", "test"):
            out = evaluate_run(rid, split=split, workers=args.workers, overwrite=args.overwrite_eval, with_bm=with_bm)
            print(f"[评估完成] {rid} ({split}) → {out}")

    print("\n--- 步骤 4/4：汇总 all_metrics.csv 并生成分辨率对比表 ---")
    all_path, report = collect(include_fake=False)
    print(f"已更新汇总表: {all_path}（共包含 {len(report['included'])} 个真 run）")
    df = pd.read_csv(all_path)
    table = build_resolution_table(df, res_main="r2048")
    out_table = resolution_table_path()
    out_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_table, index=False, encoding="utf-8", lineterminator="\n", float_format="%.6g")
    ds_path = downsample_topology_path()
    gt_summary = summarize_gt_downsample(pd.read_csv(ds_path)) if ds_path.exists() else None
    print()
    print(format_report(table, gt_summary))
    print(f"\n全部完成！对比表已保存至: {out_table}")


if __name__ == "__main__":
    main()
