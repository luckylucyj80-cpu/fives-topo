"""
检查 run 目录格式（SPEC 4.3）。B、C 交付任何 run 之前都要先跑一遍

用法:
    python scripts/a_check_run.py --run unet_dicecl_a0.5_k7_r1024_patch_s1
    python scripts/a_check_run.py --all          # 检查 results/runs/ 下的全部 run
"""
import argparse
import sys

from fivestopo.common import paths
from fivestopo.eval.evaluate_run import validate_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 run 目录是否符合 SPEC 4.3")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", nargs="+", help="要检查的 run_id")
    group.add_argument("--all", action="store_true", help="检查 results/runs/ 下的全部 run")
    args = parser.parse_args()

    runs_root = paths.results_root() / "runs"
    if args.run:
        run_ids = args.run
    else:
        run_ids = sorted(p.name for p in runs_root.iterdir() if p.is_dir()) if runs_root.exists() else []
    if not run_ids:
        sys.exit(f"{runs_root} 下没有 run")
    print(f"run 目录: {runs_root}")

    bad = 0
    for run_id in run_ids:
        problems = validate_run_dir(run_id)
        bad += bool(problems)
        print(f"[{'合格' if not problems else '有问题'}] {run_id}")
        for p in problems:
            print(f"    - {p}")
    print()
    print(f"共 {len(run_ids)} 个 run，合格 {len(run_ids) - bad} 个")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
