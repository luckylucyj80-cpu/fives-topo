"""
B2：统计各模型的参数量，以及 512×512 patch 前向推理的峰值显存和耗时，
写入 results/qc/model_profile.csv。
提交的 CSV 应在训练服务器（4090）上生成；在 CPU 上运行时 peak_mem_mb 留空。
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from fivestopo.models import build_model

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["model", "n_params", "device", "batch", "size", "peak_mem_mb", "fwd_ms"]


def profile(name: str, device: torch.device, batch: int, size: int, repeat: int) -> dict:
    torch.manual_seed(0)
    model = build_model(name).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(batch, 1, size, size, device=device)
    cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(3):
            model(x)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(repeat):
            model(x)
        if cuda:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / repeat * 1000
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else ""
    dev = torch.cuda.get_device_name(device) if cuda else "cpu"
    del model, x
    if cuda:
        torch.cuda.empty_cache()
    return dict(model=name, n_params=n_params, device=dev, batch=batch, size=size,
                peak_mem_mb=peak, fwd_ms=round(ms, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["unet", "frunet"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "qc" / "model_profile.csv")
    args = ap.parse_args()

    device = torch.device(args.device)
    rows = [profile(m, device, args.batch, args.size, args.repeat) for m in args.models]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()