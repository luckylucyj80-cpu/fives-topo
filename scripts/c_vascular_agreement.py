"""
C8：血管参数一致性（正式）

对 GT 与主实验 4 个配置（各 3 个种子平均）计算：
    results/stats/vascular_icc.csv            ICC(2,1)
    results/stats/vascular_ba.csv             Bland-Altman 明细（fig5 用）
    results/stats/vascular_error_contrast.csv |参数_dicecl − GT| vs |参数_dice − GT|

前置：`results/vascular/` 下要有 4 个配置 × 3 个种子的参数 CSV，以及 gt.csv。
若缺种子，按已有的算并在输出里标注 n_seeds。

用法：
    python scripts/c_vascular_agreement.py
    python scripts/c_vascular_agreement.py --compute-missing   # 先补算缺失的参数 CSV
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import pandas as pd

from fivestopo.clinical import agreement as ag
from fivestopo.common import paths


def _write(df: pd.DataFrame, name: str, out_dir) -> None:
    path = out_dir / name
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.6g")
    print(f"已写出 {path}（{len(df)} 行）")


def compute_missing_params() -> None:
    """对 results/runs/ 下已有 pred_test 的主实验 run，补跑 c_vascular.py"""
    import yaml

    root = paths.results_root() / "runs"
    if not root.exists():
        print("[跳过] results/runs/ 不存在")
        return
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (d / "pred_test").is_dir():
            continue
        meta_p = d / "run_meta.json"
        if not meta_p.exists():
            continue
        try:
            meta = yaml.safe_load(meta_p.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            meta = {}
        if meta.get("kind") != "model":
            continue
        out = paths.results_root() / "vascular" / f"{d.name}.csv"
        if out.exists():
            continue
        print(f"补算 {d.name} ...")
        subprocess.run([sys.executable, "scripts/c_vascular.py", "--run", d.name], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="C8 血管参数一致性分析")
    ap.add_argument("--compute-missing", action="store_true",
                    help="先对已有 pred_test 的主实验 run 补算血管参数 CSV")
    ap.add_argument("--allow-partial", action="store_true",
                    help="配置不全时仍然输出（结果仅供本地核对，不能进报告）")
    args = ap.parse_args()

    print(f"结果根目录: {paths.results_root()}")
    if args.compute_missing:
        compute_missing_params()

    gt = ag.load_vascular("gt")
    if gt is None:
        raise SystemExit("results/vascular/gt.csv 不存在，先运行：python scripts/c_vascular.py --gt")

    groups = ag.collect_groups()
    if not groups:
        raise SystemExit(
            "results/vascular/ 下没有主实验的参数 CSV。\n"
            "需要 B 的 12 个预测图（pred_test/），然后用 c_scaffold 补 meta 并运行：\n"
            "  python scripts/c_vascular.py --run <run_id>   （对 12 个 run 各跑一次）\n"
            "或加 --compute-missing 自动补算。")

    # 覆盖度检查：C8 的结论依赖 4 个配置两两对比（dicecl vs dice），
    # 只有一个配置时 error_contrast 会是空表、fig5 也只画半张，
    # 这种「数据不全但流程照常结束」最容易让人误以为结果有效。
    missing = [k for k in ag.DEFAULT_GROUPS if k not in groups]
    expected = set(ag.DEFAULT_GROUPS)
    print(f"GT: {len(gt)} 张")
    for name, df in groups.items():
        n_seeds = sum(1 for s in (1, 2, 3)
                      if ag.load_vascular(f"{ag.DEFAULT_GROUPS[name]}{s}") is not None)
        print(f"  {name}: {len(df)} 张（{n_seeds} 个种子）")
    if missing:
        # 不用 emoji：Windows 默认 GBK 控制台会 UnicodeEncodeError 直接崩掉
        print(f"\n[警告] 缺 {len(missing)} 个配置：{', '.join(missing)}")
        if not args.allow_partial:
            raise SystemExit(
                "配置不全，不输出结果（避免把不完整的结果当成正式结论）。\n"
                "补齐后重跑，或加 --allow-partial 只在本地看个大概。\n"
                "缺的一般是 B 的预测图还没同步过来。")
        print("（--allow-partial：仍按不完整数据输出，结果不得进报告）")
    else:
        # groups 是 dict，不能直接和 set 求交集，要取 keys
        print(f"\n4 个配置齐全（{len(set(groups) & expected)}/{len(expected)}）")

    out_dir = paths.results_root() / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    icc = ag.build_icc_table(groups, gt)
    _write(icc, "vascular_icc.csv", out_dir)
    if not icc.empty:
        for _, r in icc.iterrows():
            print(f"  [ICC] {r['run_group']:14s} {r['param']:9s} {r['icc']:+.4f} "
                  f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] n={r['n']}")

    ba = ag.build_ba_table(groups, gt)
    _write(ba, "vascular_ba.csv", out_dir)

    contrast = ag.build_error_contrast(groups, gt)
    _write(contrast, "vascular_error_contrast.csv", out_dir)
    if contrast.empty and not missing:
        print("[警告] error_contrast 为空，但配置齐全——请检查 DEFAULT_GROUPS 与实际 CSV 是否对应")
    if not contrast.empty:
        for _, r in contrast.iterrows():
            print(f"  [误差] {r['model']:7s} {r['param']:9s} "
                  f"|err| dicecl={r['mean_err_cldice']:.5f} dice={r['mean_err_dice']:.5f} "
                  f"-> 更接近 GT 的是 {r['better']} (p={r['wilcoxon_p']:.3g})")

    print("\n完成。fig5 由 scripts/c_figures.py --only fig5 生成。")


if __name__ == "__main__":
    main()
