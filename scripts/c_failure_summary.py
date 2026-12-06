"""
C6 第 6 步：统计每个配置下各类失败的比例 -> results/stats/failure_summary.csv

同时计算 C 与 A 标注的 Cohen's kappa。

标签来源优先级：
  1. labels_final.csv 的 label_final 列（两人分歧经仲裁后的定稿）
  2. labels_C.csv 的 label 列（仅 C 的原始标注）

用法：
    python scripts/c_failure_summary.py              # 汇总（优先用定稿）
    python scripts/c_failure_summary.py --kappa      # 额外算 kappa
    python scripts/c_failure_summary.py --labels labels_C   # 强制用 C 的原始标注
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import paths

LABEL_SETS = {
    "missing": ("thin_low_contrast", "lesion", "poor_quality", "crossing", "other"),
    "bridge": ("unlabeled_vessel", "false_bridge", "unsure"),
}


def _read(name: str) -> pd.DataFrame | None:
    p = paths.results_root() / "failure" / f"{name}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "label" not in df.columns or df["label"].isna().all():
        return None
    return df


def _read_final() -> pd.DataFrame | None:
    """读 labels_final.csv，把 label_final 重命名为 label 以统一接口"""
    p = paths.results_root() / "failure" / "labels_final.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "label_final" not in df.columns or df["label_final"].isna().all():
        return None
    return df.rename(columns={"label_final": "label"})


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """
    两个标注者的一致率校正版（Cohen's kappa）

    kappa = (Po - Pe) / (1 - Pe)，Po 为观测一致率，Pe 为随机一致率。
    用 sklearn 的实现；不可用时手算。
    """
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    mask = pd.notna(a) & pd.notna(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return float("nan")
    try:
        from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415

        return float(cohen_kappa_score(a, b))
    except ImportError:
        # 手算
        labels = sorted(set(a) | set(b))
        n = len(a)
        po = float(np.mean(a == b))
        pe = sum((np.sum(a == l) / n) * (np.sum(b == l) / n) for l in labels)
        return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description="C6 失败类型汇总与 kappa")
    ap.add_argument("--kappa", action="store_true", help="额外计算 C 与 A 的 kappa")
    ap.add_argument("--labels", choices=("final", "labels_C", "labels_A"), default="final",
                    help="用哪份标签汇总（默认 final：两人仲裁后的定稿）")
    args = ap.parse_args()

    base = paths.results_root() / "failure"
    cases_p = base / "cases.csv"
    if not cases_p.exists():
        raise SystemExit(f"{cases_p} 不存在；先运行 scripts/c_failure_cases.py")
    cases = pd.read_csv(cases_p)

    # 选标签来源
    if args.labels == "final":
        labels = _read_final()
        src = "labels_final.csv（两人仲裁定稿）"
        if labels is None:
            print("[提示] labels_final.csv 不存在，回退到 labels_C.csv")
            labels, src = _read("labels_C"), "labels_C.csv（仅 C）"
    else:
        labels = _read(args.labels)
        src = f"{args.labels}.csv"
    if labels is None:
        raise SystemExit(f"{src} 不可用（文件缺失或 label 列全空）")

    print(f"标签来源: {src}")
    df = cases.merge(labels[["case_id", "label"]], on="case_id", how="left")
    if df["label"].isna().any():
        n = int(df["label"].isna().sum())
        print(f"[警告] {n} 个案例缺标签，汇总时按 NaN 处理")

    # 每个配置 × 类型 × 标签的计数与比例
    rows = []
    for (rid, typ), g in df.groupby(["run_id", "type"]):
        total = len(g)
        for lbl, cnt in g["label"].value_counts().items():
            rows.append({"run_id": rid, "type": typ, "label": lbl,
                         "n": int(cnt), "total": total, "ratio": cnt / total})
    summary = pd.DataFrame(rows)
    out_dir = paths.results_root() / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = out_dir / "failure_summary.csv"
    summary.to_csv(sp, index=False, encoding="utf-8", lineterminator="\n",
                   float_format="%.4f")
    print(f"已写出 {sp}（{len(summary)} 行）")

    # 全局（不分配置）的分布
    print("\n=== 全局分布（按案例数）===")
    print(df.groupby(["type", "label"]).size().to_string())

    print("\n=== 按配置的漏断成因比例 ===")
    pv = summary[summary["type"] == "missing"].pivot_table(
        index="run_id", columns="label", values="ratio", fill_value=0).round(3)
    print(pv.to_string())

    if args.kappa:
        # kappa 必须用两人「各自独立」的原始标注，不能用仲裁后的定稿
        labels_a = _read("labels_A")
        labels_c = _read("labels_C")
        if labels_a is None or labels_c is None:
            print("\n[跳过] kappa：labels_A.csv 或 labels_C.csv 未标注")
            return
        m = labels_c.merge(labels_a, on="case_id", suffixes=("_C", "_A"), how="inner")
        print(f"\n=== Cohen's kappa（{len(m)} 个共同案例，两人独立标注）===")
        for typ in ("missing", "bridge"):
            sub = m[m["type_C"] == typ]
            if sub.empty:
                continue
            k = cohen_kappa(sub["label_C"].tolist(), sub["label_A"].tolist())
            agree = float(np.mean(sub["label_C"] == sub["label_A"]))
            print(f"{typ:8s} n={len(sub):3d}  kappa={k:+.3f}  观察一致率={agree:.3f}")
        k_all = cohen_kappa(m["label_C"].tolist(), m["label_A"].tolist())
        agree_all = float(np.mean(m["label_C"] == m["label_A"]))
        print(f"{'全部':8s} n={len(m):3d}  kappa={k_all:+.3f}  观察一致率={agree_all:.3f}")

        # 若存在定稿，报告一下仲裁采纳了谁（不作为一致性证据）
        final_p = base / "labels_final.csv"
        if final_p.exists():
            f = pd.read_csv(final_p)
            arb = f[f["label_A"] != f["label_C"]].copy()
            if len(arb):
                n_a = int((arb["label_final"] == arb["label_A"]).sum())
                n_c = int((arb["label_final"] == arb["label_C"]).sum())
                print(f"\n[仲裁] 分歧 {len(arb)} 处：采纳 A {n_a} 处、采纳 C {n_c} 处")
                print("       注意：仲裁后的 kappa 不能作为一致性证据（裁决参考了双方判断）")


if __name__ == "__main__":
    main()
