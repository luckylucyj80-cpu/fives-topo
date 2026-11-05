"""
B7：对给定配置只跑 N 个 epoch，记录耗时与峰值显存，写入 results/qc/bench/<res>_<mode>_<model>_<loss>.json，
由 b_compute_budget.py 汇总。训练直接调用 trainer._fit，不改训练逻辑；run 目录放在临时目录，用完删除。
不读测试集：最终预测只在前几张 val 图上计时，test 只取 id 数量。
用法：python scripts/b_bench.py --res r2048 --model unet --loss dice
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from fivestopo.common import io, paths
from fivestopo.common.seed import set_seed
from fivestopo.data import sample
from fivestopo.infer import threshold_grid, write_predictions
from fivestopo.models import build_model
from fivestopo.train import trainer
from fivestopo.train.dataset import PatchDataset, WholeImageDataset


def _sync() -> None:
    torch.cuda.synchronize()


def bench(cfg: dict, n_epochs: int, n_pred: int, data_check: bool) -> dict:
    if n_epochs < 2:
        raise ValueError("至少跑 2 个 epoch（epoch 1 含预热，不计入）")
    orig_epochs, orig_val_every = int(cfg["epochs"]), int(cfg["val_every"])
    cfg = copy.deepcopy(cfg)
    cfg["epochs"] = n_epochs
    cfg["val_every"] = n_epochs + 1  # _fit 只在最后一个 epoch 验证
    device, inf = str(cfg["device"]), cfg["infer"]
    n_val, n_test = len(sample.list_ids("val")), len(sample.list_ids("test"))
    pred_ids = sample.list_ids("val")[:n_pred]

    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"FIVESTOPO_RESULTS": tmp}):
        run_id = "bench_" + trainer.make_run_id(cfg)
        run = paths.run_dir(run_id)
        run.mkdir(parents=True)
        set_seed(int(cfg["seed"]))
        model = build_model(cfg["model"]).to(device)

        torch.cuda.reset_peak_memory_stats()
        trainer._fit(model, cfg, run, device, resume=False)
        _sync()
        peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 20
        peak_reserved = torch.cuda.max_memory_reserved() / 2 ** 20
        with open(run / "train_log.csv", newline="", encoding="utf-8") as f:
            epoch_sec = [float(r["seconds"]) for r in csv.DictReader(f)]

        val_ds = WholeImageDataset("val", cfg["res"], augment=False)
        t0 = time.perf_counter()
        trainer.validate(model, val_ds, cfg, device)
        _sync()
        val_sec = time.perf_counter() - t0
        train_secs = epoch_sec[1:-1] + [epoch_sec[-1] - val_sec]

        with mock.patch.object(sample, "list_ids", lambda split: list(pred_ids)):
            t0 = time.perf_counter()
            write_predictions(run_id, model, cfg["res"], splits=("val",), patch=inf["patch"],
                              overlap=inf["overlap"], batch=inf["batch"], device=device,
                              grid=threshold_grid(**cfg["threshold_grid"]))
            _sync()
            pred_sec = (time.perf_counter() - t0) / len(pred_ids)
        del model, val_ds
        torch.cuda.empty_cache()

    data_sec = None
    if data_check:
        if cfg["mode"] == "patch":
            ds = PatchDataset("train", cfg["res"], patch=cfg["patch"],
                              samples_per_epoch=cfg["samples_per_epoch"], augment=True, seed=cfg["seed"])
        else:
            ds = WholeImageDataset("train", cfg["res"], augment=True, seed=cfg["seed"])
        t0 = time.perf_counter()
        for _ in trainer._train_loader(ds, cfg, 1, device):
            pass
        data_sec = time.perf_counter() - t0

    alpha, k = trainer.loss_params(cfg)
    return {
        "res": cfg["res"], "mode": cfg["mode"], "model": cfg["model"], "loss": cfg["loss"],
        "alpha": alpha, "k": k, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "batch_size": cfg["batch_size"], "patch": cfg["patch"], "samples_per_epoch": cfg["samples_per_epoch"],
        "num_workers": cfg["num_workers"], "amp": cfg["amp"], "infer": inf,
        "bench_epochs": n_epochs, "epoch_sec": epoch_sec,
        "train_sec_per_epoch": float(np.mean(train_secs)), "val_sec": val_sec,
        "pred_sec_per_image": pred_sec, "pred_images_timed": len(pred_ids),
        "n_val": n_val, "n_test": n_test,
        "data_only_sec_per_epoch": data_sec,
        "peak_mem_alloc_mb": round(peak_alloc, 1), "peak_mem_reserved_mb": round(peak_reserved, 1),
        "config_epochs": orig_epochs, "config_val_every": orig_val_every,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="B7 试跑：只跑 N 个 epoch，记录耗时与峰值显存")
    ap.add_argument("--res", required=True, choices=["r512", "r1024", "r2048"])
    ap.add_argument("--model", default="unet")
    ap.add_argument("--loss", default="dice")
    ap.add_argument("--mode", default="patch", choices=["patch", "whole"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=None, help="默认用 base.yaml 的值")
    ap.add_argument("--n-pred", type=int, default=5, help="最终预测计时用的 val 图数")
    ap.add_argument("--no-data-check", action="store_true", help="不测纯数据读取时间")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("B7 需要在训练用的 GPU 上运行")
    over = {"res": args.res, "model": args.model, "loss": args.loss, "mode": args.mode, "device": "cuda"}
    if args.loss != "dice":
        over["alpha"] = 0.5  # α=0 时损失可能跳过骨架计算，测出的时间会偏小
        # k 按分辨率取 thresholds.json 的值（与 SPEC 一致），不用 base.yaml 的默认值
        th = io.read_json(paths.processed_dir() / "thresholds.json")
        over["skel_iter_k"] = int(th["skel_iter_k"][args.res])
    if args.num_workers is not None:
        over["num_workers"] = args.num_workers
    cfg = trainer.merge_config(io.read_yaml(trainer.BASE_CONFIG), over)

    out_dir = args.out_dir or paths.results_root() / "qc" / "bench"
    result = bench(cfg, args.epochs, args.n_pred, not args.no_data_check)
    out = out_dir / f"{args.res}_{args.mode}_{args.model}_{args.loss}.json"
    io.write_json(out, result)

    print(f"[bench] 每 epoch 训练 {result['train_sec_per_epoch']:.1f}s，验证一次 {result['val_sec']:.1f}s，"
          f"最终预测 {result['pred_sec_per_image']:.2f}s/张")
    print(f"[bench] 峰值显存 allocated {result['peak_mem_alloc_mb']:.0f} MB，"
          f"reserved {result['peak_mem_reserved_mb']:.0f} MB")
    if result["data_only_sec_per_epoch"] is not None:
        ratio = result["data_only_sec_per_epoch"] / result["train_sec_per_epoch"]
        print(f"[bench] 纯数据读取 {result['data_only_sec_per_epoch']:.1f}s/epoch，为训练时间的 {ratio:.0%}"
              + ("；接近 100%，瓶颈在数据读取，可试调大 --num-workers" if ratio > 0.8 else ""))
    print(f"已写入 {out}")


if __name__ == "__main__":  # Windows 下 DataLoader 多进程需要这个保护
    main()