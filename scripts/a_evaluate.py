"""
评估 run，写 results/metrics/<run_id>.csv（SPEC 5.2）

用法:
    python scripts/a_evaluate.py --run unet_dice_a0_k0_r1024_patch_s1            # 测试集
    python scripts/a_evaluate.py --run unet_dice_a0_k0_r1024_patch_s1 --split val
    python scripts/a_evaluate.py --all              # 所有 status=done 且还没有指标的 run
    python scripts/a_evaluate.py --all --no-bm      # 不算 Betti matching（快很多，bm_err 为空）

中断后重跑同一命令会从断点继续。
"""
import argparse
import sys

from fivestopo.common import paths
from fivestopo.eval import topology as topo
from fivestopo.eval.collect import list_runs
from fivestopo.eval.evaluate_run import evaluate_run, metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 run（A9）")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", nargs="+", help="要评估的 run_id")
    group.add_argument("--all", action="store_true", help="评估所有 status=done 且还没有指标的 run")
    parser.add_argument("--split", default="test", choices=("test", "val"), help="评估哪个集合（默认 test）")
    parser.add_argument("--overwrite", action="store_true", help="已有指标文件时重算")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    parser.add_argument("--no-bm", action="store_true", help="不计算 Betti matching 误差")
    args = parser.parse_args()

    with_bm = not args.no_bm
    if with_bm and not topo.betti_matching_available():
        print("提示：没有安装 betti_matching，bm_err 将为空（安装方法见 results/metrics/README.md）")
    if args.all:
        run_ids = [r["run_id"] for r in list_runs()
                   if r.get("status") == "done" and (args.overwrite or not metrics_path(r["run_id"], args.split).exists())]
    else:
        run_ids = args.run
    print(f"run 目录: {paths.results_root() / 'runs'}；集合: {args.split}；Betti matching: {'是' if with_bm else '否'}")
    print(f"待评估 {len(run_ids)} 个 run")

    failed = {}
    for rid in run_ids:
        try:
            out = evaluate_run(rid, split=args.split, workers=args.workers, overwrite=args.overwrite, with_bm=with_bm)
            print(f"[完成] {rid} → {out}")
        except (ValueError, RuntimeError, FileNotFoundError) as e:
            failed[rid] = str(e)
            print(f"[失败] {e}")
    if failed:
        print(f"\n{len(failed)} 个 run 失败：{', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
