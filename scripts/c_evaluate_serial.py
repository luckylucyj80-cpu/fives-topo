"""
串行版评估驱动（本地沙箱专用）

为什么需要它
------------
A 的 `scripts/a_evaluate.py` 一律走 `ProcessPoolExecutor`，而本机的受限执行环境
不允许创建命名管道（`mp.Pipe` 报 WinError 5），多进程无法启动。
本脚本直接调用 A 的公开接口 —— `validate_run_dir`、`metrics.compute_all` 与
`evaluate_run.metrics_path` —— 用**单进程**跑完同样的计算，输出格式与 A 的脚本完全一致
（列名取自 `metrics.METRIC_COLUMNS`，行序取自 `splits/<split>.csv`）。

它不改 A 的任何代码，也不替代正式评估：在有正常多进程权限的机器上仍应使用
`scripts/a_evaluate.py`。本脚本只用于本地核对。

用法：
    python scripts/c_evaluate_serial.py --run <run_id> [--split test] [--overwrite] [--no-bm]
"""
from __future__ import annotations

import argparse

import pandas as pd
from tqdm import tqdm

from fivestopo.common import io, paths
from fivestopo.data import gt_analysis as gta
from fivestopo.data import sample
from fivestopo.eval import metrics
from fivestopo.eval.evaluate_run import EVAL_COLUMNS, metrics_path, validate_run_dir

PRED_DIRS = {"val": "pred_val", "test": "pred_test"}


def evaluate_serial(run_id: str, split: str = "test", overwrite: bool = False,
                    with_bm: bool = False, progress: bool = True):
    """单进程评估一个 run，返回指标 CSV 路径（格式与 a_evaluate.py 一致）"""
    out = metrics_path(run_id, split)
    if out.exists() and not overwrite:
        print(f"已存在，跳过：{out}")
        return out
    problems = validate_run_dir(run_id)
    if problems:
        raise SystemExit(f"{run_id} 不合格：\n  - " + "\n  - ".join(problems))

    run = paths.run_dir(run_id)
    threshold = float(io.read_json(run / "threshold.json")["threshold"])
    cfg = io.read_json(gta.thresholds_path())
    ids = sample.list_ids(split)

    rows = []
    for image_id in tqdm(ids, desc=f"{run_id} {split}", disable=not progress):
        gt, fov = sample.load_label_2048(image_id)
        prob = io.read_prob(run / PRED_DIRS[split] / f"{image_id}.png")
        cache = gta.load_gt_cache(image_id) if gta.gt_cache_path(image_id).exists() else None
        m = metrics.compute_all(prob, threshold, gt, fov, cfg, gt_cache=cache, with_bm=with_bm)
        rows.append({"image_id": image_id, "split": split, "threshold": threshold, **m})

    df = pd.DataFrame(rows)[EVAL_COLUMNS]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n", float_format="%.6g")
    print(f"已写出 {out}（{len(df)} 行）")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="单进程评估（本地沙箱用，接口与 a_evaluate 一致）")
    ap.add_argument("--run", nargs="+", required=True, help="run_id")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--with-bm", action="store_true", help="计算 Betti matching（未装库时为 nan）")
    args = ap.parse_args()
    for rid in args.run:
        evaluate_serial(rid, args.split, args.overwrite, args.with_bm)


if __name__ == "__main__":
    main()
