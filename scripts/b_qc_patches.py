"""
B4 验收：把 16 个增广后的训练 patch 拼成一张图，存到 results/qc/patches.png

用法:
    python scripts/b_qc_patches.py --res r2048 --patch 512 --seed 1

拼图共 4 行 × 4 格，每格左边是图像（z-score 截到 ±3 后映射到 0–255，FOV 外显示为黑），右边是标注。
"""
import argparse

import cv2
import numpy as np

from fivestopo.common import io, paths
from fivestopo.train.dataset import PatchDataset

TILE = 256   # 每个 patch 缩放到的显示尺寸
GAP = 4      # 图像和标注之间的间隔
CELL_GAP = 16


def _cell(s: dict) -> np.ndarray:
    img, lab, fov = (s[k][0].numpy() for k in ("image", "label", "fov"))
    img8 = np.clip((img + 3) / 6 * 255, 0, 255).astype(np.uint8)
    img8[fov == 0] = 0
    lab8 = (lab * 255).astype(np.uint8)
    a, b = (cv2.resize(x, (TILE, TILE), interpolation=cv2.INTER_AREA) for x in (img8, lab8))
    return np.hstack([a, np.full((TILE, GAP), 255, np.uint8), b])


def main() -> None:
    parser = argparse.ArgumentParser(description="保存增广后的 patch 拼图")
    parser.add_argument("--res", default="r2048")
    parser.add_argument("--patch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    ds = PatchDataset("train", args.res, patch=args.patch, samples_per_epoch=16, seed=args.seed)
    samples = [ds[i] for i in range(16)]
    cells = [_cell(s) for s in samples]

    ch, cw = cells[0].shape
    canvas = np.full((4 * ch + 3 * CELL_GAP, 4 * cw + 3 * CELL_GAP), 255, np.uint8)
    for i, cell in enumerate(cells):
        r, c = divmod(i, 4)
        y, x = r * (ch + CELL_GAP), c * (cw + CELL_GAP)
        canvas[y:y + ch, x:x + cw] = cell

    out = paths.results_root() / "qc" / "patches.png"
    io.write_gray(out, canvas)
    print(f"已写出 {out}")
    for r in range(4):
        print(f"  第 {r + 1} 行: " + "  ".join(s["image_id"] for s in samples[r * 4:(r + 1) * 4]))


if __name__ == "__main__":
    main()