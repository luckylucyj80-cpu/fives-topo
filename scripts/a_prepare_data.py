"""
成员 A 的数据准备脚本（SPEC 第 3 节）

用法:
    python scripts/a_prepare_data.py --step metadata

步骤会随任务推进逐个加入：metadata（A1）、fov（A2）、splits（A3）、preprocess（A4）、gt（A6）。
"""
import argparse
import sys

from fivestopo.common import paths
from fivestopo.data import metadata

STEPS = ("metadata", "fov", "splits", "preprocess", "gt")


def step_metadata(args: argparse.Namespace) -> None:
    """A1：生成 data/processed/metadata.csv 和 results/qc/metadata_counts.csv"""
    raw_dir = paths.raw_fives_dir()
    print(f"原始数据目录: {raw_dir}")
    df = metadata.build_metadata(raw_dir)

    problems = metadata.check_metadata(df, check_sizes=not args.skip_size_check)
    if problems:
        print("元数据检查发现问题：")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    out_path = metadata.write_metadata(df)
    counts = metadata.count_table(df)
    counts_path = paths.results_root() / "qc" / "metadata_counts.csv"
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(counts_path, index=False, encoding="utf-8", lineterminator="\n")

    print(f"已写出 {out_path}（{len(df)} 行）")
    print(f"已写出 {counts_path}")
    print()
    print("各集合 疾病 × q_sum 计数：")
    print(counts.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="成员 A 的数据准备步骤")
    parser.add_argument("--step", required=True, choices=STEPS, help="要执行的步骤")
    parser.add_argument("--skip-size-check", action="store_true",
                        help="metadata 步骤跳过 2048×2048 尺寸检查（仅调试用）")
    args = parser.parse_args()

    handlers = {"metadata": step_metadata}
    if args.step not in handlers:
        sys.exit(f"步骤 {args.step!r} 尚未实现，见 docs/TASKS_A_data_eval.md")
    handlers[args.step](args)


if __name__ == "__main__":
    main()
