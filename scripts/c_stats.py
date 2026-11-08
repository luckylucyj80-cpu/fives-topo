"""
C2：统计流水线主入口（SPEC 6.2）

读 results/all_metrics.csv，产出：
    results/stats/mixed_<metric>.csv      混合效应模型系数
    results/stats/contrast_main.csv       主对比（dicecl − dice）
    results/stats/contrast_struct.csv     结构对比（frunet − unet）
    results/stats/h1_test.csv             H1 效应比较
    results/stats/seed_variability.csv    种子间波动
    results/stats/resolution.csv          分辨率 × 损失交互
    results/stats/disease_quality.csv     疾病系数加质量项前后对比
    results/stats/success_check.md        成功标准逐条判定

用法：
    python scripts/c_stats.py
    python scripts/c_stats.py --res r1024 --alpha 0.5 --k 7
    python scripts/c_stats.py --input results/all_metrics.csv --n-boot 1000
"""
from __future__ import annotations

import argparse

import pandas as pd

from fivestopo.common import paths
from fivestopo.eval.collect import all_metrics_path
from fivestopo.stats import models as sm


def _write(df: pd.DataFrame, name: str, out_dir) -> None:
    path = out_dir / name
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.6g")
    print(f"已写出 {path}（{len(df)} 行）")


def main() -> None:
    ap = argparse.ArgumentParser(description="C2 统计流水线（SPEC 6.2）")
    ap.add_argument("--input", default=None, help="all_metrics.csv 路径，默认 results/all_metrics.csv")
    ap.add_argument("--res", default=None, help="RES_MAIN；未定时不按 res 筛选")
    ap.add_argument("--alpha", type=float, default=None, help="选定的 α；未定时不按 alpha 筛选")
    ap.add_argument("--k", type=int, default=None, help="选定的 k；未定时不按 k 筛选")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap 次数，默认 1000")
    ap.add_argument("--seed", type=int, default=2024, help="随机种子，默认 2024")
    ap.add_argument("--cldice-gain-min", type=float, default=sm.CLDICE_GAIN_MIN,
                    help=f"成功标准：clDice 平均提升下限，默认 {sm.CLDICE_GAIN_MIN}（与预注册一致）")
    ap.add_argument("--dice-drop-max", type=float, default=sm.DICE_DROP_MAX,
                    help=f"成功标准：Dice 平均下降上限，默认 {sm.DICE_DROP_MAX}（与预注册一致）")
    ap.add_argument("--holm-scope", choices=sm.HOLM_SCOPES, default="global",
                    help="Holm 校正范围：global=全部检验统一校正（任务书默认），"
                         "within_model=每模型内校正，none=不校正")
    args = ap.parse_args()

    in_path = args.input or str(all_metrics_path())
    cfg = sm.StatsConfig(res_main=args.res, alpha=args.alpha, k=args.k,
                         n_boot=args.n_boot, seed=args.seed,
                         cldice_gain_min=args.cldice_gain_min,
                         dice_drop_max=args.dice_drop_max,
                         holm_scope=args.holm_scope)
    out_dir = paths.results_root() / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"输入: {in_path}")
    print(f"筛选: {cfg.describe()}")
    df = sm.load_all_metrics(in_path)
    print(f"读入 {len(df)} 行，{df['run_id'].nunique()} 个 run")

    df_img = sm.select_main(df, cfg)
    if df_img.empty:
        # 全是假 run 时，用假数据开发流水线（kind=="fake"），并打印明确提示
        print("[提示] 没有 kind=model 的主实验数据，回退到假 run 用于联调（结果仅用于开发，不进报告）")
        fake = df[df["kind"] == "fake"].copy()
        df_img = sm.aggregate_metrics(fake)
    print(f"分析用 df_img: {len(df_img)} 行，{df_img['image_id'].nunique()} 张图")

    # 1) 混合效应模型（每个指标一份）
    for metric in sm.CONTRAST_METRICS:
        if metric in df_img.columns:
            _write(sm.fit_mixed(df_img, metric), f"mixed_{metric}.csv", out_dir)

    # 2) 主对比 + Holm
    contrasts = sm.build_contrasts(df_img, cfg)
    _write(contrasts, "contrast_main.csv", out_dir)
    for _, r in contrasts.iterrows():
        print(f"  [主对比] {r['model']:7s} {r['metric']:9s} 差值 {r['mean_diff']:+.5f} "
              f"CI [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] holm_p={r['holm_p']:.4g}")

    # 3) 结构对比
    _write(sm.build_structural_contrasts(df_img, cfg), "contrast_struct.csv", out_dir)

    # 4) H1
    h1 = sm.h1_test(df_img, cfg)
    h1_df = pd.DataFrame([{"metric": k, **v} for k, v in h1.items()])
    _write(h1_df, "h1_test.csv", out_dir)

    # 5) 成功标准判定（阈值来自 cfg，默认与预注册第 5 节一致）
    checks = sm.success_check(contrasts, cfg)
    lines = ["# 成功标准判定（对照 docs/PREREGISTRATION.md 第 5 节）", "",
             f"标准：clDice 平均提升 ≥ **{cfg.cldice_gain_min}** 且 95% CI 下限 > 0，"
             f"同时 Dice 平均下降 ≤ **{cfg.dice_drop_max}**。", "",
             f"Holm 校正范围：`{cfg.holm_scope}`；bootstrap {cfg.n_boot} 次，种子 {cfg.seed}。", ""]
    if any(pd.isna(c["cldice_gain"]) for c in checks):
        lines.append("⚠️ 当前数据无法判定（缺少 clDice/Dice 配对对比，可能主实验配置未齐）。")
    for c in checks:
        verdict = "通过" if c["success"] else "未通过"
        lines.append(f"- **{c['model']}**：{verdict}；clDice 提升 {c['cldice_gain']:+.5f} "
                     f"(CI 下限 {c['cldice_ci_low']:+.5f})，Dice 下降 {c['dice_drop']:+.5f}；"
                     f"提升达标={c['gain_ok']}，Dice 达标={c['dice_ok']}")
    lines += ["", "> 假 run 结果一律不进报告；此处仅用于验证流水线能算出判定。", ""]
    (out_dir / "success_check.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"已写出 {out_dir / 'success_check.md'}")

    # 6) 种子波动：只算真 run，绝不能把假 run 混进来
    real_df = df[df["kind"] == "model"]
    if real_df.empty:
        print("[跳过] seed_variability：没有真 run（假 run 的种子波动无意义，不进结果）")
        _write(pd.DataFrame(), "seed_variability.csv", out_dir)
    else:
        _write(sm.seed_variability(real_df), "seed_variability.csv", out_dir)

    # 7) 分辨率分析：需要 patch + whole 两种 mode，先聚合成 df_img 再筛
    res_df = sm.aggregate_metrics(df[df["kind"] == "model"]) if not real_df.empty else df_img
    _write(sm.resolution_analysis(res_df, cfg), "resolution.csv", out_dir)

    # 8) 疾病 / 质量拆分
    _write(sm.disease_quality(df_img), "disease_quality.csv", out_dir)

    print("统计流水线完成。")


if __name__ == "__main__":
    main()
