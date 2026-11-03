"""
汇总所有 run 的测试集指标 → results/all_metrics.csv（SPEC 5.3）

用法:
    python scripts/a_collect.py                    # 只含真 run
    python scripts/a_collect.py --include-fake     # 含假 run（联调用）
"""
import argparse

import pandas as pd

from fivestopo.eval.collect import collect


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 all_metrics.csv（A9）")
    parser.add_argument("--include-fake", action="store_true", help="包含 is_fake=true 的 run")
    args = parser.parse_args()

    path, report = collect(include_fake=args.include_fake)
    df = pd.read_csv(path)
    print(f"输出: {path}（{len(df)} 行，{len(report['included'])} 个 run）")
    if report["no_metrics"]:
        print(f"还没有指标、未汇总的 run（先运行 a_evaluate.py）：{', '.join(report['no_metrics'])}")
    for rid, why in report["skipped"].items():
        print(f"  跳过 {rid}：{why}")
    if len(df):
        cols = ["dice", "cldice", "b0_err", "b1_err", "bm_err", "ep_diff", "thin_sens"]
        print()
        print(df.groupby("run_id", sort=False)[cols].mean().round(4).to_string())


if __name__ == "__main__":
    main()
