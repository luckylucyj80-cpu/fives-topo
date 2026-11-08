"""
C4：生成 Frangi 基线 run 目录（SPEC 4.3）

输出 results/runs/frangi_r2048/：
    run_meta.json（kind="frangi"）、threshold.json、pred_val/、pred_test/
阈值只在验证集上按平均 Dice 最高选取（网格 0.05–0.95）。

用法：
    python scripts/c_frangi.py                 # 全量（val 60 + test 200）
    python scripts/c_frangi.py --limit 5     # 每集合只跑 5 张，用于流程自检
    python scripts/c_frangi.py --workers 4
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
from tqdm import tqdm

from fivestopo.baselines.frangi import THRESHOLD_GRID, dice_curve, frangi_response
from fivestopo.common import io, paths
from fivestopo.data import sample

RUN_ID = "frangi_r2048"
SPLITS = ("val", "test")


def _job(args: tuple) -> tuple[str, str, np.ndarray, list[float] | None]:
    """(split, image_id, threshold 网格是否要算 Dice) → (split, image_id, prob, dice_curve)"""
    split, image_id, with_curve = args
    s = sample.load_raw(image_id, "r2048")
    gt, fov = sample.load_label_2048(image_id)
    prob = frangi_response(s["image"], s["fov"])
    prob[~fov.astype(bool)] = 0.0
    curve = dice_curve(prob, gt, fov) if with_curve else None
    return split, image_id, prob, curve


def _meta() -> dict:
    return {
        "run_id": RUN_ID, "kind": "frangi",
        "model": None, "loss": None, "alpha": None, "k": None,
        "res": "r2048", "mode": None, "seed": None,
        "is_fake": False, "git_commit": None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "running", "n_params": None, "infer_sec_per_image": None,
        "notes": "Frangi 传统基线，sigmas=range(1,9), black_ridges=True，响应按 FOV 内 99.5 分位归一化",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="C4 Frangi 基线（SPEC 4.3）")
    ap.add_argument("--workers", type=int, default=1, help="并行进程数，默认 1（内存友好）")
    ap.add_argument("--limit", type=int, default=None, help="每个集合只处理前 N 张（自检用）")
    args = ap.parse_args()

    run = paths.run_dir(RUN_ID)
    run.mkdir(parents=True, exist_ok=True)
    # 只生成一次 meta 并复用：否则结束时再调 _meta() 会把 created_at 覆盖成结束时间
    meta = _meta()
    io.write_json(run / "run_meta.json", meta)
    print(f"run 目录: {run}")
    print(f"sigmas=range(1,9)，阈值网格 {THRESHOLD_GRID[0]}–{THRESHOLD_GRID[-1]}，workers={args.workers}")

    jobs = []
    for split in SPLITS:
        ids = sample.list_ids(split)
        if args.limit:
            ids = ids[:args.limit]
        for image_id in ids:
            jobs.append((split, image_id, split == "val"))
    print(f"共 {len(jobs)} 张（val {sum(1 for j in jobs if j[0]=='val')} / test {sum(1 for j in jobs if j[0]=='test')}）")

    t0 = time.perf_counter()
    curves = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split, image_id, prob, curve in tqdm(pool.map(_job, jobs), total=len(jobs), desc="Frangi"):
                io.write_prob(run / f"pred_{split}" / f"{image_id}.png", prob)
                if curve is not None:
                    curves.append(curve)
    else:
        for job in tqdm(jobs, desc="Frangi"):
            split, image_id, prob, curve = _job(job)
            io.write_prob(run / f"pred_{split}" / f"{image_id}.png", prob)
            if curve is not None:
                curves.append(curve)
    elapsed = time.perf_counter() - t0

    # 阈值：验证集平均 Dice 最高，并列取较小者（np.argmax 天然取第一个）
    if curves:
        mean_dice = np.asarray(curves, dtype=np.float64).mean(axis=0)
        threshold = float(THRESHOLD_GRID[int(np.argmax(mean_dice))])
        best = float(mean_dice.max())
    else:
        threshold, best = 0.5, None
    io.write_json(run / "threshold.json", {
        "threshold": threshold, "selected_on": "val", "criterion": "dice",
        "grid": list(THRESHOLD_GRID),
    })

    meta["status"] = "done"
    meta["infer_sec_per_image"] = round(elapsed / max(1, len(jobs)), 3)
    io.write_json(run / "run_meta.json", meta)
    print(f"阈值 {threshold}（验证集平均 Dice {best:.4f}）" if best is not None else f"阈值 {threshold}（无验证曲线）")
    print(f"耗时 {elapsed:.1f}s，单图 {elapsed/max(1,len(jobs)):.2f}s")
    print(f"请运行：python scripts/a_check_run.py --run {RUN_ID}")


if __name__ == "__main__":
    main()
