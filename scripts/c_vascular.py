"""
C3：计算血管参数（SPEC 6.1）

用法：
    python scripts/c_vascular.py --run <run_id>     # 一个 run 的 test 集
    python scripts/c_vascular.py --gt              # GT 自身
    python scripts/c_vascular.py --run X --gt      # 两者都算

输出：results/vascular/<run_id>.csv / results/vascular/gt.csv
每张图一行：image_id, fd, density, n_branch, n_end, tortuosity
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from tqdm import tqdm

from fivestopo.clinical.vascular import VASCULAR_COLUMNS, vascular_params
from fivestopo.common import io, paths
from fivestopo.data import sample
from fivestopo.eval import metrics

SPLIT = "test"


def _out_path(name: str) -> Path:
    d = paths.results_root() / "vascular"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.csv"


def _write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", *VASCULAR_COLUMNS])
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(r.get(k), float) and np.isnan(r[k]) else r.get(k))
                        for k in ["image_id", *VASCULAR_COLUMNS]})


def params_for_gt() -> list[dict]:
    """GT 自身的血管参数（2048、FOV 内）"""
    rows = []
    for image_id in tqdm(sample.list_ids(SPLIT), desc="GT 血管参数", leave=False):
        label, fov = sample.load_label_2048(image_id)
        rows.append({"image_id": image_id, **vascular_params(label, fov)})
    return rows


def params_for_run(run_id: str) -> list[dict]:
    """一个 run 的 test 集血管参数：读 pred_test/ 概率图 + threshold.json 二值化"""
    run = paths.run_dir(run_id)
    th_path = run / "threshold.json"
    if not th_path.exists():
        raise FileNotFoundError(f"{th_path} 不存在，无法二值化 {run_id}")
    threshold = float(io.read_json(th_path)["threshold"])

    pred_dir = run / "pred_test"
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"{pred_dir} 不存在")

    rows = []
    for image_id in tqdm(sample.list_ids(SPLIT), desc=f"{run_id} 血管参数", leave=False):
        prob = io.read_prob(pred_dir / f"{image_id}.png")
        label, fov = sample.load_label_2048(image_id)
        p = metrics.binarize(prob, threshold, fov)
        rows.append({"image_id": image_id, **vascular_params(p, fov)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="计算血管参数（SPEC 6.1，只算 test 集）")
    ap.add_argument("--run", help="run_id；输出 results/vascular/<run_id>.csv")
    ap.add_argument("--gt", action="store_true", help="同时/单独计算 GT，输出 results/vascular/gt.csv")
    args = ap.parse_args()
    if not args.run and not args.gt:
        ap.error("至少指定 --run <run_id> 或 --gt")

    print(f"数据根目录: {paths.data_root()}")
    print(f"结果根目录: {paths.results_root()}")
    print(f"集合: {SPLIT}（{len(sample.list_ids(SPLIT))} 张）")

    if args.gt:
        out = _out_path("gt")
        _write_rows(out, params_for_gt())
        print(f"已写出 {out}")

    if args.run:
        out = _out_path(args.run)
        _write_rows(out, params_for_run(args.run))
        print(f"已写出 {out}")


if __name__ == "__main__":
    main()
