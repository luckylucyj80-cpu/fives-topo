"""
训练器（任务 B5，SPEC 4.1–4.3）

train(config_path) 完成 训练 → 加载 best.pt → write_predictions（val、test 预测和阈值）→ run_meta 写 done。
训练过程只读 train、val；test 只在最后的 write_predictions 中读取。
"""
from __future__ import annotations

import copy
import csv
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from fivestopo.common import io, paths
from fivestopo.common.seed import set_seed
from fivestopo.eval import metrics
from fivestopo.infer import predict_image, threshold_grid, write_predictions
from fivestopo.losses import build_loss
from fivestopo.models import build_model
from fivestopo.train.dataset import PatchDataset, WholeImageDataset

BASE_CONFIG = paths.PROJECT_ROOT / "configs" / "base.yaml"
LOSS_ABBR = {"dice": "dice", "dice_cldice": "dicecl", "skelrecall": "skelrec", "cbdice": "cbdice"}
LOG_COLUMNS = ["epoch", "train_loss", "val_dice", "val_cldice", "lr", "seconds"]
SELECT_METRICS = ("val_dice", "val_cldice")
EXTRA_KEYS = {"notes"}  # base.yaml 没有、但允许出现的顶层键


# ---------- 配置与 run_id ----------

def merge_config(base: dict, over: dict, prefix: str = "") -> dict:
    """按层合并；over 里出现 base 没有的键时报错（防止拼错字段名后被静默忽略）"""
    out = copy.deepcopy(base)
    for key, val in over.items():
        name = f"{prefix}{key}"
        if key not in base:
            if name in EXTRA_KEYS:
                out[key] = val
                continue
            raise KeyError(f"未知配置项 {name!r}：base.yaml 中没有这个字段")
        if isinstance(base[key], dict):
            if not isinstance(val, dict):
                raise TypeError(f"配置项 {name!r} 应为字典，实际为 {val!r}")
            out[key] = merge_config(base[key], val, f"{name}.")
        else:
            out[key] = val
    return out


def load_config(path: Path | str) -> dict:
    return merge_config(io.read_yaml(BASE_CONFIG), io.read_yaml(path) or {})


def loss_params(cfg: dict) -> tuple[float, int]:
    """实际生效的 (alpha, k)；Dice 损失为 (0, 0)（SPEC 4.2）"""
    if cfg["loss"] == "dice":
        return 0.0, 0
    return float(cfg["alpha"]), int(cfg["skel_iter_k"])


def make_run_id(cfg: dict) -> str:
    if cfg["loss"] not in LOSS_ABBR:
        raise ValueError(f"未知损失 {cfg['loss']!r}，可选 {tuple(LOSS_ABBR)}")
    alpha, k = loss_params(cfg)
    return (f"{cfg['model']}_{LOSS_ABBR[cfg['loss']]}_a{alpha:g}_k{k}"
            f"_{cfg['res']}_{cfg['mode']}_s{cfg['seed']}")


# ---------- run 目录文件 ----------

def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=paths.PROJECT_ROOT,
                           capture_output=True, text=True, check=True)
        return r.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _make_meta(run_id: str, cfg: dict, n_params: int, created_at: str) -> dict:
    alpha, k = loss_params(cfg)
    return {
        "run_id": run_id, "kind": "model",
        "model": cfg["model"], "loss": cfg["loss"], "alpha": alpha, "k": k,
        "res": cfg["res"], "mode": cfg["mode"], "seed": cfg["seed"],
        "is_fake": False, "git_commit": _git_commit(), "created_at": created_at,
        "status": "running", "n_params": n_params, "infer_sec_per_image": None,
        "notes": cfg.get("notes", ""),
    }


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_log(path: Path, rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNS)
        w.writerows(rows)


def _read_log(path: Path, upto_epoch: int) -> list[list]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    return [r for r in rows if r and int(r[0]) <= upto_epoch]


def _append_log(path: Path, row: list) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def _fmt(x: float | None, spec: str) -> str:
    return "" if x is None else format(x, spec)


# ---------- 训练 ----------

def _lr_lambda(total_steps: int, warmup_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
    return f


def _train_loader(ds, cfg: dict, epoch: int, device: str) -> DataLoader:
    ds.set_epoch(epoch)
    g = torch.Generator()
    g.manual_seed(int(cfg["seed"]) * 100_003 + epoch)
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=isinstance(ds, WholeImageDataset),
                      generator=g, num_workers=cfg["num_workers"],
                      pin_memory=device.startswith("cuda"), drop_last=True,
                      persistent_workers=False)  # B4 约定：否则 worker 里的 epoch 不更新


def validate(model, val_ds: WholeImageDataset, cfg: dict, device: str) -> tuple[float, float]:
    """训练分辨率下整图推理，阈值 0.5，返回 (平均 Dice, 平均 clDice)"""
    inf = cfg["infer"]
    dices, cls = [], []
    for i in range(len(val_ds)):
        s = val_ds[i]
        img = s["image"][0].numpy()
        fov = s["fov"][0].numpy() > 0.5
        g = s["label"][0].numpy() > 0.5
        prob = predict_image(model, img, fov, patch=inf["patch"], overlap=inf["overlap"],
                             out_size=img.shape[0], device=device, batch=inf["batch"])
        p = metrics.binarize(prob, 0.5, fov)
        dices.append(metrics.dice(p, g))
        cls.append(metrics.cldice(p, g))
    return float(np.mean(dices)), float(np.mean(cls))


def _fit(model, cfg: dict, run: Path, device: str, resume: bool) -> None:
    if cfg["optimizer"]["name"] != "adamw" or cfg["scheduler"]["name"] != "cosine":
        raise NotImplementedError("目前只支持 optimizer=adamw、scheduler=cosine")
    select = cfg["select_metric"]
    if select not in SELECT_METRICS:
        raise ValueError(f"select_metric 只能是 {SELECT_METRICS}，实际为 {select!r}")

    alpha, k = loss_params(cfg)
    loss_fn = build_loss(cfg["loss"], alpha=alpha, k=k)
    if cfg["mode"] == "patch":
        train_ds = PatchDataset("train", cfg["res"], patch=cfg["patch"],
                                samples_per_epoch=cfg["samples_per_epoch"], augment=True, seed=cfg["seed"])
    elif cfg["mode"] == "whole":
        train_ds = WholeImageDataset("train", cfg["res"], augment=True, seed=cfg["seed"])
    else:
        raise ValueError(f"mode 只能是 patch / whole，实际为 {cfg['mode']!r}")
    val_ds = WholeImageDataset("val", cfg["res"], augment=False)
    if len(train_ds) < cfg["batch_size"]:
        raise ValueError(f"训练样本数 {len(train_ds)} 小于 batch_size={cfg['batch_size']}")

    epochs = int(cfg["epochs"])
    steps = len(train_ds) // cfg["batch_size"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["lr"],
                            weight_decay=cfg["optimizer"]["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(steps * epochs, steps * int(cfg["scheduler"]["warmup_epochs"])))
    use_amp = bool(cfg["amp"]) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_path, best_path, log_path = run / "last.pt", run / "best.pt", run / "train_log.csv"
    start, best_value = 1, -math.inf
    if resume:
        ck = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start, best_value = ck["epoch"] + 1, ck["best_value"]
        _write_log(log_path, _read_log(log_path, ck["epoch"]))
        print(f"[train] 从 epoch {ck['epoch']} 续训")
    else:
        _write_log(log_path, [])

    for epoch in range(start, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total, n, lr = 0.0, 0, opt.param_groups[0]["lr"]
        for batch in _train_loader(train_ds, cfg, epoch, device):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            f = batch["fov"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
            if isinstance(out, (list, tuple)):
                out = out[-1]
            loss = loss_fn(out, y, f)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"epoch {epoch}：loss 为 {loss.item()}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            lr = opt.param_groups[0]["lr"]
            sched.step()
            total += loss.item()
            n += 1

        val_dice = val_cl = None
        if epoch % cfg["val_every"] == 0 or epoch == epochs:
            val_dice, val_cl = validate(model, val_ds, cfg, device)
            value = val_dice if select == "val_dice" else val_cl
            if value > best_value:
                best_value = value
                _save_atomic({"model": model.state_dict(), "epoch": epoch,
                              "select_metric": select, "value": value}, best_path)

        seconds = time.perf_counter() - t0
        _append_log(log_path, [epoch, f"{total / n:.6f}", _fmt(val_dice, ".6f"), _fmt(val_cl, ".6f"),
                               f"{lr:.6g}", f"{seconds:.1f}"])
        _save_atomic({"model": model.state_dict(), "optimizer": opt.state_dict(),
                      "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                      "epoch": epoch, "best_value": best_value}, last_path)
        val_txt = "" if val_dice is None else f"，val_dice {val_dice:.4f}，val_cldice {val_cl:.4f}"
        print(f"[train] epoch {epoch}/{epochs}：loss {total / n:.4f}{val_txt}，{seconds:.0f}s")


def train(config_path: Path | str, resume: bool = False) -> str:
    """训练 → 预测 → 选阈值，返回 run_id"""
    cfg = load_config(config_path)
    run_id = make_run_id(cfg)
    run = paths.run_dir(run_id)
    device = str(cfg["device"])
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("配置为 cuda，但 CUDA 不可用；CPU 运行请在配置中写 device: cpu")
    meta_path = run / "run_meta.json"

    if resume:
        if not (run / "last.pt").exists():
            raise FileNotFoundError(f"{run / 'last.pt'} 不存在，无法续训")
        if io.read_yaml(run / "config.yaml") != cfg:
            raise ValueError(f"当前配置与 {run / 'config.yaml'} 不同，不能续训")
        created_at = io.read_json(meta_path)["created_at"]
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f"{run} 已存在且不为空；续训请加 --resume，重新训练请先手动移走该目录")
        run.mkdir(parents=True, exist_ok=True)
        with open(run / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        created_at = datetime.now().isoformat(timespec="seconds")

    set_seed(int(cfg["seed"]))
    model = build_model(cfg["model"]).to(device)
    meta = _make_meta(run_id, cfg, sum(p.numel() for p in model.parameters()), created_at)
    io.write_json(meta_path, meta)
    print(f"[train] run_id = {run_id}")

    try:
        _fit(model, cfg, run, device, resume)
        best = torch.load(run / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best["model"])
        print(f"[train] 载入 best.pt（epoch {best['epoch']}，{best['select_metric']} {best['value']:.4f}）")
        inf = cfg["infer"]
        stats = write_predictions(run_id, model, cfg["res"], patch=inf["patch"], overlap=inf["overlap"],
                                  batch=inf["batch"], device=device,
                                  grid=threshold_grid(**cfg["threshold_grid"]))
    except BaseException:
        meta["status"] = "failed"
        io.write_json(meta_path, meta)
        raise

    meta["status"] = "done"
    meta["infer_sec_per_image"] = stats["infer_sec_per_image"]
    io.write_json(meta_path, meta)
    return run_id