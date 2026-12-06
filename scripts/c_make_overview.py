"""
为每张失败图生成一张「标注总览图」：把该图所有独立位置拼在一起

为什么需要
----------
原流程要开 71 次单张 PNG。改成每张图一张总览：
- 左侧是定位图（512×512，标出所有位置）
- 右侧按 Cxxx 编号排列各位置的裁剪块（含编号和类型）
一次就能看完一张图的所有案例，翻 13 张图即可。

产出
----
results/failure/overview/<image_id>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fivestopo.common import paths

TILE = 160            # 单个面板边长
PANEL_W = 480         # 案例图是三面板（原图|GT|叠加），总宽 3*160
PANEL_H = 168         # 160 + 8 色条
COLS = 2              # 右侧每行放几个三面板（每个很宽，2 个一行）
BG = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def overview_dir() -> Path:
    d = paths.results_root() / "failure" / "overview"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_bgr(p: Path) -> np.ndarray | None:
    if not p.exists():
        return None
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def build_overview(image_id: str, clusters: pd.DataFrame) -> Path | None:
    """左侧定位图 + 右侧编号的三面板案例图网格"""
    loc = _read_bgr(paths.results_root() / "failure" / "locator" / f"{image_id}.png")
    sub = clusters[clusters["image_id"] == image_id].sort_values("cluster_id")
    if loc is None and sub.empty:
        return None

    tiles = []
    for _, r in sub.iterrows():
        first_case = str(r["case_ids"]).split(";")[0]
        img = _read_bgr(paths.results_root() / "failure" / "cases" / f"{first_case}.png")
        if img is None:
            continue
        # 顶部留 18 px 写编号
        canvas = np.full((PANEL_H + 18, PANEL_W, 3), 255, dtype=np.uint8)
        h = min(img.shape[0], PANEL_H)
        w = min(img.shape[1], PANEL_W)
        canvas[18:18 + h, :w] = img[:h, :w]
        tag = f"{r['cluster_id']} {r['type']} n={r['n_cases']}"
        cv2.putText(canvas, tag, (3, 13), FONT, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(canvas)

    # 右侧网格（三面板很宽，每行 2 个）
    if tiles:
        rows_n = int(np.ceil(len(tiles) / COLS))
        grid_w = COLS * PANEL_W
        grid_h = rows_n * (PANEL_H + 18)
        grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)
        for k, t in enumerate(tiles):
            rr, cc = divmod(k, COLS)
            y0 = rr * (PANEL_H + 18)
            x0 = cc * PANEL_W
            grid[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
    else:
        grid = np.full((PANEL_H, PANEL_W, 3), 255, dtype=np.uint8)


    # 左侧定位图缩放到与网格同高
    if loc is not None:
        scale = grid.shape[0] / loc.shape[0]
        loc_r = cv2.resize(loc, (int(loc.shape[1] * scale), grid.shape[0]),
                           interpolation=cv2.INTER_AREA)
    else:
        loc_r = np.full((grid.shape[0], grid.shape[0], 3), 255, dtype=np.uint8)

    gap = np.full((grid.shape[0], 12, 3), 255, dtype=np.uint8)
    out = np.hstack([loc_r, gap, grid])

    header = np.full((34, out.shape[1], 3), 255, dtype=np.uint8)
    n_cases = int(sub["n_cases"].sum()) if not sub.empty else 0
    txt = f"{image_id}  |  {len(sub)} 个独立位置  /  {n_cases} 个案例"
    cv2.putText(header, txt, (6, 23), FONT, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    out = np.vstack([header, out])

    dst = overview_dir() / f"{image_id}.png"
    ok, buf = cv2.imencode(".png", out)
    if ok:
        buf.tofile(str(dst))
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="生成每张失败图的标注总览图")
    ap.add_argument("--image", nargs="*", help="只处理指定 image_id")
    args = ap.parse_args()

    base = paths.results_root() / "failure"
    cp = base / "clusters.csv"
    if not cp.exists():
        raise SystemExit(f"{cp} 不存在；先运行 scripts/c_cluster_cases.py")
    clusters = pd.read_csv(cp)
    ids = args.image or sorted(clusters["image_id"].unique())
    for image_id in ids:
        out = build_overview(image_id, clusters)
        if out:
            n = int((clusters["image_id"] == image_id).sum())
            print(f"{image_id}: {n} 个位置 -> {out.name}")
    print(f"\n总览图存于 {overview_dir()}")


if __name__ == "__main__":
    main()
