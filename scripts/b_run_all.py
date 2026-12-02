"""按序批量训练（B9 / A12）。

用法：
    python scripts/b_run_all.py --list configs/runs/main.txt --dry-run
    python scripts/b_run_all.py --list configs/runs/main.txt
"""
import argparse
import sys

from fivestopo.train import runall


def main() -> None:
    parser = argparse.ArgumentParser(description="按序批量训练（B9 / A12）")
    parser.add_argument("--list", required=True, help="配置文件列表，每行一个 yaml 路径")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不训练")
    args = parser.parse_args()
    failures = runall.run_all(args.list, dry_run=args.dry_run)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
