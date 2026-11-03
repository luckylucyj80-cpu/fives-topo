"""
汇总所有 run 的测试集指标（任务 A9，SPEC 5.3）→ results/all_metrics.csv，C 的统计输入
"""
from pathlib import Path

import pandas as pd

from fivestopo.common import io, paths
from fivestopo.data import metadata
from fivestopo.eval import metrics
from fivestopo.eval.evaluate_run import metrics_path

RUN_COLUMNS = ["run_id", "kind", "model", "loss", "alpha", "k", "res", "mode", "seed"]
META_COLUMNS = ["image_id", "disease", "q_illum", "q_blur", "q_contrast", "q_sum"]
ALL_METRICS_COLUMNS = RUN_COLUMNS + META_COLUMNS + metrics.METRIC_COLUMNS


def all_metrics_path() -> Path:
    """results/all_metrics.csv"""
    return paths.results_root() / "all_metrics.csv"


def list_runs() -> list[dict]:
    """results/runs/ 下所有有 run_meta.json 的 run 的元数据（按 run_id 排序）"""
    root = paths.results_root() / "runs"
    if not root.exists():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        meta_path = d / "run_meta.json"
        if meta_path.exists():
            meta = io.read_json(meta_path)
            meta.setdefault("run_id", d.name)
            out.append(meta)
    return out


def collect(include_fake: bool = False) -> tuple[Path, dict]:
    """
    合并所有 status=done 的 run 的测试集指标，拼上 run_meta 和 metadata 的字段

    Args:
        include_fake: 是否包含 is_fake=true 的 run（联调用）

    Returns:
        tuple[Path, dict]: (输出路径, {"included": [...], "no_metrics": [...], "skipped": {run_id: 原因}})
    """
    meta_df = pd.read_csv(metadata.metadata_path())[META_COLUMNS]
    frames, report = [], {"included": [], "no_metrics": [], "skipped": {}}
    for run in list_runs():
        rid = run["run_id"]
        if run.get("status") != "done":
            report["skipped"][rid] = f"status={run.get('status')!r}"
            continue
        if run.get("is_fake") and not include_fake:
            report["skipped"][rid] = "假 run（加 --include-fake 才包含）"
            continue
        mpath = metrics_path(rid, "test")
        if not mpath.exists():
            report["no_metrics"].append(rid)
            continue
        df = pd.read_csv(mpath)
        for col in RUN_COLUMNS:
            df[col] = run.get(col)
        frames.append(df)
        report["included"].append(rid)

    if frames:
        out = pd.concat(frames, ignore_index=True).merge(meta_df, on="image_id", how="left")
        missing = out["disease"].isna().sum()
        if missing:
            raise RuntimeError(f"{missing} 行的 image_id 在 metadata.csv 中找不到")
        out = out[ALL_METRICS_COLUMNS]
    else:
        out = pd.DataFrame(columns=ALL_METRICS_COLUMNS)
    path = all_metrics_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.6g")
    return path, report
