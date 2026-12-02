"""
汇总所有 run 的测试集指标（任务 A9，SPEC 5.3）→ results/all_metrics.csv，C 的统计输入
"""
from pathlib import Path
import re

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


def _registry_runs(exclude: set[str]) -> list[dict]:
    """从 results/qc/run_registry.csv 补齐本地没有 runs/<run_id>/、但已有测试集指标 CSV 的 run"""
    reg_path = paths.results_root() / "qc" / "run_registry.csv"
    if not reg_path.exists():
        return []
    reg_df = pd.read_csv(reg_path)
    out = []
    for _, row in reg_df.iterrows():
        rid = str(row["run_id"])
        if rid in exclude or not metrics_path(rid, "test").exists():
            continue
        kind = str(row["kind"]) if "kind" in row and pd.notna(row["kind"]) else (
            "fake" if rid.startswith("fake_") else "model"
        )
        out.append({
            "run_id": rid,
            "kind": kind,
            "model": row["model"] if pd.notna(row.get("model")) else None,
            "loss": row["loss"] if pd.notna(row.get("loss")) else None,
            "alpha": float(row["alpha"]) if pd.notna(row.get("alpha")) else None,
            "k": int(row["k"]) if pd.notna(row.get("k")) else None,
            "res": row["res"] if pd.notna(row.get("res")) else None,
            "mode": row["mode"] if pd.notna(row.get("mode")) else None,
            "seed": int(row["seed"]) if pd.notna(row.get("seed")) else None,
            "status": str(row["status"]) if pd.notna(row.get("status")) else None,
            "is_fake": kind == "fake",
        })
    return out


_MODEL_RUN_RE = re.compile(
    r"^(?P<model>unet|frunet|wnet)_(?P<loss>dice|dicecl|skelrec|cbdice)"
    r"_a(?P<alpha>\d+(?:\.\d+)?)_k(?P<k>\d+)_(?P<res>r2048|r1024|r512)"
    r"_(?P<mode>patch|whole)_s(?P<seed>\d+)$"
)
_FRANGI_RUN_RE = re.compile(r"^frangi_(?P<res>r2048|r1024|r512)$")
_POSTPROC_RUN_RE = re.compile(r"^close_r\d+_from_.+$")
_LOSS_FULL = {"dice": "dice", "dicecl": "dice_cldice", "skelrec": "skelrecall", "cbdice": "cbdice"}


def parse_run_id_meta(run_id: str) -> dict | None:
    """按 SPEC 4.2 的命名规则从 run_id 解析元数据；不匹配（如 gt_topology、*__val 等）时返回 None"""
    m = _MODEL_RUN_RE.match(run_id)
    if m:
        return {
            "run_id": run_id,
            "kind": "model",
            "model": m.group("model"),
            "loss": _LOSS_FULL[m.group("loss")],
            "alpha": float(m.group("alpha")),
            "k": int(m.group("k")),
            "res": m.group("res"),
            "mode": m.group("mode"),
            "seed": int(m.group("seed")),
            "status": "done",
            "is_fake": False,
        }
    m = _FRANGI_RUN_RE.match(run_id)
    if m:
        return {
            "run_id": run_id, "kind": "frangi", "model": None, "loss": None,
            "alpha": None, "k": None, "res": m.group("res"), "mode": None, "seed": None,
            "status": "done", "is_fake": False,
        }
    if _POSTPROC_RUN_RE.match(run_id):
        return {
            "run_id": run_id, "kind": "postproc", "model": None, "loss": None,
            "alpha": None, "k": None, "res": None, "mode": None, "seed": None,
            "status": "done", "is_fake": False,
        }
    return None


def _metrics_only_runs(exclude: set[str]) -> list[dict]:
    """扫描 results/metrics/*.csv，为既不在本地 runs/ 也不在 run_registry.csv 中的合规真 run 补齐元数据"""
    mdir = paths.results_root() / "metrics"
    if not mdir.exists():
        return []
    out = []
    for p in sorted(mdir.glob("*.csv")):
        if p.name.endswith(".partial.csv") or "__" in p.stem:
            continue
        rid = p.stem
        if rid in exclude:
            continue
        meta = parse_run_id_meta(rid)
        if meta is not None:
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
    local_runs = list_runs()
    seen = {r["run_id"] for r in local_runs}
    reg_runs = _registry_runs(seen)
    seen |= {r["run_id"] for r in reg_runs}
    extra_runs = _metrics_only_runs(seen)
    all_runs = sorted(local_runs + reg_runs + extra_runs, key=lambda r: r["run_id"])
    for run in all_runs:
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
