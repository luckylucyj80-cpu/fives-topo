"""
汇总报告要用到的全部关键数字，并标明来源文件

用途：写 C10 报告时直接从这份清单取数，保证「每个数字都能对应到 results/ 下的某个文件」。
产出：docs/REPORT_NUMBERS.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import paths

R = paths.results_root()
lines: list[str] = []
out = lines.append


def _pct(x, digits=2):
    return f"{x * 100:.{digits}f}"


def main() -> None:
    out("# 报告数字清单")
    out("")
    out("> 由 `scripts/c_report_numbers.py` 自动生成。每个数字后面标注来源文件。")
    out("")

    # ---------- 数据与 GT ----------
    meta = pd.read_csv(paths.processed_dir() / "metadata.csv")
    gt_topo = pd.read_csv(R / "metrics" / "gt_topology.csv")
    qc_dir = R / "qc"

    out("## 一、数据基础")
    out("")
    out(f"| 项 | 值 | 来源 |")
    out("|---|---|---|")
    out(f"| 图像总数 | {len(meta)} | `data/processed/metadata.csv` |")
    dis = meta["disease"].value_counts()
    out(f"| 疾病分布 | " + "、".join(f"{k} {v}" for k, v in dis.items()) + " | 同上 |")
    splits = R / ".." / "data" / "processed" / "splits"
    for s in ("train", "val", "test"):
        p = paths.processed_dir() / "splits" / f"{s}.csv"
        if p.exists():
            out(f"| {s} 集 | {len(pd.read_csv(p))} | `data/processed/splits/{s}.csv` |")
    if (qc_dir / "fov_stats.csv").exists():
        fov = pd.read_csv(qc_dir / "fov_stats.csv")
        # 列名是 area_frac（不是 area_ratio）
        if "area_frac" in fov.columns:
            out(f"| FOV 面积比例 | 均值 {fov['area_frac'].mean():.3f}"
                f"（{fov['area_frac'].min():.3f}–{fov['area_frac'].max():.3f}）"
                f" | `results/qc/fov_stats.csv` |")
        if "area_ok" in fov.columns:
            out(f"| FOV 检查通过 | {int(fov['area_ok'].sum())} / {len(fov)} "
                f"| `results/qc/fov_stats.csv` |")
        if "gt_outside_frac" in fov.columns:
            out(f"| GT 落在 FOV 外 | 中位 {fov['gt_outside_frac'].median():.4f}、"
                f"最大 {fov['gt_outside_frac'].max():.4f} "
                f"| `results/qc/fov_stats.csv` |")
    out("")

    # ---------- GT 拓扑 ----------
    out("## 二、GT 拓扑（本课题的核心证据）")
    out("")
    out("| 指标 | 值 | 来源 |")
    out("|---|---|---|")
    b0 = gt_topo["b0_gt"]
    out(f"| b0（连通域数）中位数 | {b0.median():.0f} | `results/metrics/gt_topology.csv` |")
    out(f"| b0 均值 | {b0.mean():.2f} | 同上 |")
    out(f"| 只有一整块的图 | {(b0 == 1).sum()} / {len(b0)} | 同上 |")
    out(f"| b0 最大值 | {b0.max():.0f} | 同上 |")
    if "b1_gt" in gt_topo:
        out(f"| b1（环数）中位数 | {gt_topo['b1_gt'].median():.0f} | 同上 |")
    if "ep_gt" in gt_topo:
        out(f"| ep（端点数）中位数 | {gt_topo['ep_gt'].median():.0f} | 同上 |")
    if "n_small_frag" in gt_topo:
        out(f"| 面积<50px 碎片总数 | {gt_topo['n_small_frag'].sum():.0f} | 同上 |")
    out("")

    ds = qc_dir / "downsample_topology.csv"
    if ds.exists():
        d = pd.read_csv(ds)
        out("**降采样对 GT 拓扑的影响**（`results/qc/downsample_topology.csv`）")
        out("")
        # 列名是 b0 / ep（不是 b0_gt / ep_gt）
        if "res" in d.columns and "b0" in d.columns:
            out("| 分辨率 | b0 均值 | b0 中位 | ep 中位 |")
            out("|---|---|---|---|")
            for res in ("r2048", "r1024", "r512"):
                sub = d[d["res"] == res]
                if sub.empty:
                    continue
                out(f"| {res} | {sub['b0'].mean():.2f} | {sub['b0'].median():.0f} "
                    f"| {sub['ep'].median():.0f} |")
            # 逐图比较：r512 比 r2048 连通域变多的张数
            w = d.pivot_table(index="image_id", columns="res", values="b0", aggfunc="first")
            if {"r2048", "r512"} <= set(w.columns):
                more = int((w["r512"] > w["r2048"]).sum())
                out("")
                out(f"r512 的连通域数比 r2048 **变多**的图：**{more} / {len(w)}**")
            if {"r2048", "r1024"} <= set(w.columns):
                more2 = int((w["r1024"] > w["r2048"]).sum())
                out(f"r1024 的连通域数比 r2048 变多的图：{more2} / {len(w)}")
        out("")

    th = paths.processed_dir() / "thresholds.json"
    if th.exists():
        cfg = json.loads(th.read_text(encoding="utf-8"))
        out(f"**阈值文件**（`data/processed/thresholds.json`）："
            f"thin_radius_px.r2048 = {cfg['thin_radius_px']['r2048']:.4f}，"
            f"skel_iter_k.r2048 = {cfg['skel_iter_k']['r2048']}")
        out("")

    # ---------- 主实验结果 ----------
    out("## 三、主实验结果（测试集 200 张）")
    out("")
    sv = pd.read_csv(R / "stats" / "seed_variability.csv")
    if "res" in sv.columns:
        sv = sv[(sv["res"] == "r2048")]
    out("| 配置 | Dice | clDice | thin_sens | 来源 |")
    out("|---|---|---|---|---|")
    for _, r in sv.iterrows():
        out(f"| {r['model']}+{r['loss']} | "
            f"{_pct(r['dice_mean'])}±{_pct(r['dice_std'])} | "
            f"{_pct(r['cldice_mean'])}±{_pct(r['cldice_std'])} | "
            f"{_pct(r['thin_sens_mean'])}±{_pct(r['thin_sens_std'])} | "
            f"`results/stats/seed_variability.csv` |")
    out("")

    # ---------- 主对比 ----------
    cm = pd.read_csv(R / "stats" / "contrast_main.csv")
    out("## 四、主对比（逐图配对，bootstrap 1000 次，Holm 校正）")
    out("")
    out("| 模型 | 指标 | 差值 | 95% CI | Holm p | 来源 |")
    out("|---|---|---|---|---|---|")
    for _, r in cm.iterrows():
        if r["metric"] not in ("cldice", "dice", "thin_sens", "ep_diff", "b0_err", "b1_err"):
            continue
        out(f"| {r['model']} | {r['metric']} | {r['mean_diff']:+.5f} | "
            f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] | {r['holm_p']:.3g} | "
            f"`results/stats/contrast_main.csv` |")
    out("")

    # ---------- 成功标准 ----------
    out("## 五、成功标准判定")
    out("")
    out("> 标准（预注册第 5 节）：clDice 平均提升 ≥ 0.02 **且** 95% CI 下限 > 0，"
        "同时 Dice 平均下降 ≤ 0.005")
    out("")
    out("| 模型 | clDice 提升 | CI 下限 | Dice 下降 | 判定 |")
    out("|---|---|---|---|---|")
    for model in ("unet", "frunet"):
        cl = cm[(cm["model"] == model) & (cm["metric"] == "cldice")]
        dc = cm[(cm["model"] == model) & (cm["metric"] == "dice")]
        if cl.empty or dc.empty:
            continue
        cl, dc = cl.iloc[0], dc.iloc[0]
        ok = (cl["mean_diff"] >= 0.02) and (cl["ci_low"] > 0) and (-dc["mean_diff"] <= 0.005)
        out(f"| {model} | {cl['mean_diff']:+.5f} | {cl['ci_low']:+.5f} | "
            f"{-dc['mean_diff']:+.5f} | {'通过' if ok else '**未通过**'} |")
    out("")
    out("来源：`results/stats/contrast_main.csv`、`results/stats/success_check.md`")
    out("")

    # ---------- 疾病与质量 ----------
    gd = R / "stats" / "gain_by_disease.csv"
    if gd.exists():
        d = pd.read_csv(gd)
        out("## 六、按疾病分组的 clDice 收益")
        out("")
        out("| 模型 | 疾病 | n | ΔclDice | 95% CI | p |")
        out("|---|---|---|---|---|---|")
        names = {"A": "AMD", "D": "DR", "G": "青光眼", "N": "正常"}
        for _, r in d.iterrows():
            out(f"| {r['model']} | {names.get(r['group'], r['group'])} | {r['n_images']} | "
                f"{r['mean_diff'] * 100:+.2f} pp | "
                f"[{r['ci_low'] * 100:+.2f}, {r['ci_high'] * 100:+.2f}] | "
                f"{r['wilcoxon_p']:.3g} |")
        out("")
        out("来源：`results/stats/gain_by_disease.csv`")
        out("")

    gq = R / "stats" / "gain_by_quality.csv"
    if gq.exists():
        d = pd.read_csv(gq)
        out("## 七、按图像质量分层的 clDice 收益")
        out("")
        out("| 模型 | 分层 | n | ΔclDice | 95% CI |")
        out("|---|---|---|---|---|")
        for _, r in d.iterrows():
            out(f"| {r['model']} | {r['group']} | {r['n_images']} | "
                f"{r['mean_diff'] * 100:+.2f} pp | "
                f"[{r['ci_low'] * 100:+.2f}, {r['ci_high'] * 100:+.2f}] |")
        out("")
        out("来源：`results/stats/gain_by_quality.csv`")
        out("")

    dq = R / "stats" / "disease_quality.csv"
    if dq.exists():
        d = pd.read_csv(dq)
        out("## 八、疾病效应：加质量协变量前后")
        out("")
        out("| 拟合 | 项 | 系数 | 95% CI | p |")
        out("|---|---|---|---|---|")
        for _, r in d.iterrows():
            term = str(r["term"]).split("[T.")[-1].rstrip("]")
            out(f"| {r['model']} | {names.get(term, term)} | {r['coef']:+.4f} | "
                f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p']:.3g} |")
        out("")
        out("来源：`results/stats/disease_quality.csv`")
        out("")

    frag = R / "stats" / "gain_vs_gt_fragmentation.csv"
    if frag.exists():
        d = pd.read_csv(frag)
        out("## 九、GT 碎片化程度与 clDice 收益的相关")
        out("")
        out("| 变量 | Spearman rho | p | n |")
        out("|---|---|---|---|")
        for _, r in d.iterrows():
            out(f"| {r['x_var']} | {r['rho']:+.3f} | {r['p']:.3f} | {r['n']:.0f} |")
        out("")
        out("来源：`results/stats/gain_vs_gt_fragmentation.csv`")
        out("")

    # ---------- H1 ----------
    h1 = R / "stats" / "h1_test.csv"
    if h1.exists():
        d = pd.read_csv(h1)
        out("## 十、H1 检验（损失效应 vs 结构效应）")
        out("")
        out("| 指标 | 损失效应 | 结构效应 | 差值 | 95% CI |")
        out("|---|---|---|---|---|")
        for _, r in d.iterrows():
            out(f"| {r['metric']} | {r['loss_effect']:.4f} | {r['struct_effect']:.4f} | "
                f"{r['diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |")
        out("")
        out("来源：`results/stats/h1_test.csv`")
        out("")

    # ---------- 分辨率 ----------
    rs = R / "stats" / "resolution.csv"
    if rs.exists():
        d = pd.read_csv(rs)
        if not d.empty:
            out("## 十一、分辨率 × 损失交互（H3）")
            out("")
            out("| 指标 | 项 | 系数 | 95% CI | p |")
            out("|---|---|---|---|---|")
            for _, r in d.iterrows():
                if "Group Var" in str(r["term"]) or "Intercept" in str(r["term"]):
                    continue
                out(f"| {r['metric']} | {r['term']} | {r['coef']:+.4f} | "
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p']:.3g} |")
            out("")
            out("来源：`results/stats/resolution.csv`")
            out("")

    # ---------- 血管参数 ----------
    icc = R / "stats" / "vascular_icc.csv"
    if icc.exists():
        d = pd.read_csv(icc)
        out("## 十二、血管参数一致性（ICC(2,1)）")
        out("")
        out("| 配置 | 参数 | ICC | 95% CI |")
        out("|---|---|---|---|")
        for _, r in d.iterrows():
            out(f"| {r['run_group']} | {r['param']} | {r['icc']:+.3f} | "
                f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] |")
        out("")
        out("来源：`results/stats/vascular_icc.csv`")
        out("")

    vec = R / "stats" / "vascular_error_contrast.csv"
    if vec.exists() and not pd.read_csv(vec).empty:
        d = pd.read_csv(vec)
        out("## 十三、血管参数误差配对比较")
        out("")
        out("| 模型 | 参数 | clDice 误差 | dice 误差 | 更接近 GT | p |")
        out("|---|---|---|---|---|---|")
        for _, r in d.iterrows():
            out(f"| {r['model']} | {r['param']} | {r['mean_err_cldice']:.5f} | "
                f"{r['mean_err_dice']:.5f} | {r['better']} | {r['wilcoxon_p']:.3g} |")
        out("")
        out("来源：`results/stats/vascular_error_contrast.csv`")
        out("")

    # ---------- 失败分析 ----------
    fs = R / "stats" / "failure_summary.csv"
    if fs.exists():
        d = pd.read_csv(fs)
        cases = pd.read_csv(R / "failure" / "cases.csv")
        lbl = R / "failure" / "labels_C.csv"
        out("## 十四、失败案例分类")
        out("")
        out(f"- 失败案例总数：{len(cases)}（来自 {cases.image_id.nunique()} 张图）")
        out(f"- 类型分布：漏断 {(cases.type == 'missing').sum()}、"
            f"桥接 {(cases.type == 'bridge').sum()}")
        if lbl.exists():
            l = pd.read_csv(lbl)
            out("")
            out("| 类型 | 标签 | 数量 | 比例 |")
            out("|---|---|---|---|")
            for (typ, lab), cnt in l.groupby(["type", "label"]).size().items():
                tot = (l["type"] == typ).sum()
                out(f"| {typ} | {lab} | {cnt} | {cnt / tot:.1%} |")
        out("")
        out("来源：`results/failure/cases.csv`、`results/failure/labels_C.csv`、"
            "`results/stats/failure_summary.csv`")
        out("")

    # ---------- 图表清单 ----------
    out("## 十五、图表清单")
    out("")
    out("| 文件 | 内容 |")
    out("|---|---|")
    figs = {
        "fig2_resolution.png": "分辨率 × 损失（H3）",
        "fig3_radius_recall.png": "按血管半径分档的召回率",
        "fig4_disease_quality.png": "疾病与质量对 clDice 收益的影响",
        "fig5_vascular_agreement.png": "血管参数 Bland-Altman",
        "fig6_failure_cases.png": "漏断与桥接典型案例",
        "figS1_radius_hist.png": "血管半径直方图（A6 产出）",
        "table1_main.csv": "主表",
    }
    for f, desc in figs.items():
        p = R / "figures" / f
        out(f"| `results/figures/{f}` | {desc}{'' if p.exists() else '（缺失）'} |")
    out("")

    dst = Path("docs/REPORT_NUMBERS.md")
    dst.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写出 {dst}（{len(lines)} 行）")


if __name__ == "__main__":
    main()
