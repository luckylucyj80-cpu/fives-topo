"""
C5：后处理对照实验 —— 对 unet+dice 的预测做闭运算，另存为新的 run 目录

产出（SPEC 4.3）：
    results/runs/close_r{r}_from_<源run_id>/
        run_meta.json   kind="postproc"、notes 记下来源与半径
        threshold.json  threshold=0.5、criterion="fixed"
        pred_val/  pred_test/   二值图存成 0/255 的概率图

半径 r 只在验证集上选（判据：val clDice 最高，并列取较小者）。

用法：
    python scripts/c_postproc.py --run unet_dice_a0_k0_r2048_patch_s1
    python scripts/c_postproc.py --run <id1> <id2> --workers 4
    python scripts/c_postproc.py --run <id> --radius 2      # 跳过选半径，直接指定
    python scripts/c_postproc.py --run <id> --limit 5       # 每集合只跑 5 张，流程自检
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
from tqdm import tqdm

from fivestopo.baselines.postproc import (FIXED_THRESHOLD, RADIUS_CANDIDATES, close_prob,
                                          closing_radius, postproc_run_id, select_radius)
from fivestopo.common import io, paths
from fivestopo.data import sample
from fivestopo.eval import metrics
from fivestopo.eval.topology import skeleton

SPLITS = ("val", "test")


def _binary(prob_in: np.ndarray, threshold: float, fov: np.ndarray) -> np.ndarray:
    return metrics.binarize(prob_in, threshold, fov)


def compute_radius_scores(source_run_id: str, radius: int, limit: int | None = None) -> float:
    """
    一个半径在**验证集**上的平均 clDice（选半径用）

    Returns:
        float：60 张（或 limit 张）的平均 clDice
    """
    src = paths.run_dir(source_run_id)
    threshold = float(io.read_json(src / "threshold.json")["threshold"])
    ids = sample.list_ids("val")
    if limit:
        ids = ids[:limit]
    vals = []
    for image_id in tqdm(ids, desc=f"r={radius} val", leave=False):
        prob_in = io.read_prob(src / "pred_val" / f"{image_id}.png")
        gt, fov = sample.load_label_2048(image_id)
        p = _binary(prob_in, threshold, fov)
        closed = closing_radius(p, radius, fov)
        g = gt.astype(bool) & fov.astype(bool)
        vals.append(metrics.cldice(closed, g, skeleton(closed), skeleton(g)))
    return float(np.mean(vals)) if vals else float("nan")


def write_run(source_run_id: str, radius: int, limit: int | None = None) -> str:
    """把 unet+dice 的预测按半径 radius 做闭运算，写成新 run 目录"""
    src = paths.run_dir(source_run_id)
    if not (src / "pred_val").is_dir():
        raise FileNotFoundError(f"{src / 'pred_val'} 不存在，需要源 run 的预测图")
    src_meta = io.read_json(src / "run_meta.json")
    src_threshold = float(io.read_json(src / "threshold.json")["threshold"])

    rid = postproc_run_id(radius, source_run_id)
    dst = paths.run_dir(rid)
    meta = {
        "run_id": rid,
        "kind": "postproc",
        "model": src_meta.get("model"),
        "loss": src_meta.get("loss"),
        "alpha": src_meta.get("alpha"),
        "k": src_meta.get("k"),
        "res": src_meta.get("res"),
        "mode": src_meta.get("mode"),
        "seed": src_meta.get("seed"),
        "is_fake": False,
        "git_commit": None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
        "n_params": src_meta.get("n_params"),
        "infer_sec_per_image": src_meta.get("infer_sec_per_image"),
        "notes": (f"后处理：对 {source_run_id} 的概率图用其阈值 {src_threshold} 二值化后，"
                  f"做半径 {radius} 的圆盘闭运算。半径在验证集上按 clDice 最高选取"),
    }
    io.write_json(dst / "run_meta.json", meta)
    io.write_json(dst / "threshold.json", {
        "threshold": FIXED_THRESHOLD, "selected_on": "val", "criterion": "fixed",
        "grid": [FIXED_THRESHOLD],
        "source_run": source_run_id, "source_threshold": src_threshold, "closing_radius": radius,
    })

    n = 0
    for split in SPLITS:
        ids = sample.list_ids(split)
        if limit:
            ids = ids[:limit]
        for image_id in tqdm(ids, desc=f"{rid} {split}", leave=False):
            prob_in = io.read_prob(src / f"pred_{split}" / f"{image_id}.png")
            _, fov = sample.load_label_2048(image_id)
            io.write_prob(dst / f"pred_{split}" / f"{image_id}.png",
                          close_prob(prob_in, src_threshold, radius, fov))
            n += 1

    meta["status"] = "done"
    io.write_json(dst / "run_meta.json", meta)
    print(f"已写出 {dst}（{n} 张）")
    return rid


def main() -> None:
    ap = argparse.ArgumentParser(description="C5 后处理对照：闭运算半径扫描与 run 生成")
    ap.add_argument("--run", nargs="+", required=True, help="源 run_id（应为 unet + dice）")
    ap.add_argument("--radius", type=int, default=None,
                    help="直接指定半径，跳过验证集选取（调试用，正式结果必须由 val 选）")
    ap.add_argument("--limit", type=int, default=None, help="每个集合只处理前 N 张（自检用）")
    ap.add_argument("--only-score", action="store_true", help="只打印各半径的 val clDice，不写 run")
    args = ap.parse_args()

    print(f"结果根目录: {paths.results_root()}")
    for source_run_id in args.run:
        print(f"\n=== 源 run: {source_run_id} ===")
        if args.radius is not None:
            radii = (args.radius,)
            print(f"指定半径 r={args.radius}（未使用验证集选取）")
        else:
            scores = {}
            for r in RADIUS_CANDIDATES:
                scores[r] = compute_radius_scores(source_run_id, r, args.limit)
                print(f"  r={r}: val clDice {scores[r]:.5f}")
            radii = (select_radius(scores),)
            print(f"  → 选中 r={radii[0]}（val clDice 最高，并列取较小）")
        if args.only_score:
            continue
        for r in radii:
            write_run(source_run_id, r, args.limit)
            print(f"请运行：python scripts/a_check_run.py --run {postproc_run_id(r, source_run_id)}")


if __name__ == "__main__":
    main()
