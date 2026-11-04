"""
B7：按 SPEC 0.3 实验矩阵和 b_bench.py 的实测结果估算总时长，
写入 results/qc/compute_budget.csv（res, model, sec_per_epoch, epochs, runs, total_hours）
和 compute_budget_detail.json（每组的来源和明细）。
sec_per_epoch 已折算验证和最终预测，因此 total_hours = sec_per_epoch × epochs × runs / 3600。
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

from fivestopo.common import io, paths
from fivestopo.train import trainer

RES_CHOICES = ("r1024", "r2048")
FIELDS = ["res", "model", "sec_per_epoch", "epochs", "runs", "total_hours"]
# (组别, res, mode, model, loss, runs)；与 RES_MAIN 无关的组
COMMON = [("分辨率对照", "r512", "whole", "unet", "dice", 3),
          ("分辨率对照", "r512", "whole", "unet", "dice_cldice", 3)]


def plan_rows(res_main: str, optional: bool) -> list[tuple]:
    rows = [("主实验", res_main, "patch", "unet", "dice", 3),
            ("主实验", res_main, "patch", "unet", "dice_cldice", 3),
            ("主实验", res_main, "patch", "frunet", "dice", 3),
            ("主实验", res_main, "patch", "frunet", "dice_cldice", 3),
            ("α 扫描", res_main, "patch", "unet", "dice_cldice", 3),
            ("α 扫描", res_main, "patch", "frunet", "dice_cldice", 3),
            ("k 扫描", res_main, "patch", "unet", "dice_cldice", 3)]
    if optional:  # skelrecall / cbdice 尚未实现，按 dice_cldice 的耗时估
        rows.append(("可选", res_main, "patch", "unet", "dice_cldice", 3))
    assert sum(r[-1] for r in rows) == (24 if optional else 21)  # SPEC 0.3：12 + 6 + 3 (+ 3)
    return rows


def n_validations(epochs: int, val_every: int) -> int:
    """与 _fit 相同：每 val_every 个 epoch 一次，最后一个 epoch 强制一次"""
    return sum(1 for e in range(1, epochs + 1) if e % val_every == 0 or e == epochs)


def lookup(benches: dict, res: str, mode: str, model: str, loss: str) -> tuple[dict, str]:
    key = (res, mode, model, loss)
    if key in benches:
        return benches[key], "实测"
    base = benches.get((res, mode, model, "dice"))
    if loss == "dice_cldice" and base is not None and mode == "patch":
        for k, cl in benches.items():
            d = benches.get((*k[:3], "dice"))
            if k[1] == "patch" and k[3] == "dice_cldice" and d is not None:
                b = dict(base)
                b["train_sec_per_epoch"] += cl["train_sec_per_epoch"] - d["train_sec_per_epoch"]
                return b, f"推算：dice 实测 + {k[0]}/{k[2]} 上 clDice 的额外耗时"
    raise KeyError(f"缺少实测：python scripts/b_bench.py --res {res} --mode {mode} --model {model} --loss {loss}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--available-hours", type=float, default=None)
    ap.add_argument("--no-optional", action="store_true", help="不计入可选组")
    args = ap.parse_args()

    cfg = io.read_yaml(trainer.BASE_CONFIG)
    epochs, val_every = int(cfg["epochs"]), int(cfg["val_every"])
    qc = paths.results_root() / "qc"
    benches = {}
    for p in sorted((qc / "bench").glob("*.json")):
        b = io.read_json(p)
        benches[(b["res"], b["mode"], b["model"], b["loss"])] = b
    devices = {b["device"] for b in benches.values()}
    if len(devices) > 1:
        print(f"[警告] 实测来自不同 GPU：{devices}")

    def hours(row) -> tuple[float, dict]:
        _, res, mode, model, loss, runs = row
        b, source = lookup(benches, res, mode, model, loss)
        sec = (epochs * b["train_sec_per_epoch"] + n_validations(epochs, val_every) * b["val_sec"]
               + (b["n_val"] + b["n_test"]) * b["pred_sec_per_image"])
        return runs * sec / 3600, {"group": row[0], "res": res, "mode": mode, "model": model, "loss": loss,
                                   "runs": runs, "hours_per_run": round(sec / 3600, 3), "source": source,
                                   "peak_mem_reserved_mb": b["peak_mem_reserved_mb"], "device": b["device"]}

    plans = {r: plan_rows(r, not args.no_optional) for r in RES_CHOICES}
    agg, detail = defaultdict(lambda: [0, 0.0]), []
    for row in COMMON + [r for rows in plans.values() for r in rows]:
        h, d = hours(row)
        agg[(row[1], row[3])][0] += row[-1]
        agg[(row[1], row[3])][1] += h
        detail.append(d)

    with open(qc / "compute_budget.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for (res, model), (runs, h) in sorted(agg.items()):
            w.writerow({"res": res, "model": model, "sec_per_epoch": round(h * 3600 / (runs * epochs), 1),
                        "epochs": epochs, "runs": runs, "total_hours": round(h, 2)})

    common_h = sum(hours(r)[0] for r in COMMON)
    totals = {r: common_h + sum(hours(x)[0] for x in rows) for r, rows in plans.items()}
    io.write_json(qc / "compute_budget_detail.json",
                  {"epochs": epochs, "val_every": val_every, "plan_total_hours": totals, "rows": detail})
    for r, t in totals.items():
        fit = "" if args.available_hours is None else ("，在可用时间内" if t <= args.available_hours else "，超出可用时间")
        print(f"RES_MAIN={r}：共 {t:.1f} 小时（其中 r512 整图对照 {common_h:.1f} 小时）{fit}")
    print(f"已写入 {qc / 'compute_budget.csv'}")


if __name__ == "__main__":
    main()