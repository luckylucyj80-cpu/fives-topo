"""
C6 标注辅助：把每个案例在原图上的位置画出来

为什么需要它
------------
`cases/<case_id>.png` 只给了 160×160 的裁剪块，看不到「这个断口在整张眼底图的哪个位置」。
判断 `lesion`（病灶遮挡）或 `crossing`（交叉处）时，需要知道全局位置——
比如断口是否在视盘附近、是否在病灶密集的周边区。

本脚本生成一张缩略图：原图缩到 512×512，用方框标出每个案例的裁剪窗口，
存到 `results/failure/locator/<image_id>.png`。标注时对照着看即可。

用法：
    python scripts/c_make_locator.py
    python scripts/c_make_locator.py --image test_023_A
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fivestopo.common import paths
from fivestopo.data import sample

PATCH = 160          # 与 overlays.PATCH_SIZE 一致
THUMB = 512          # 缩略图边长
COLOR_MISSING = (60, 60, 230)    # BGR 红：漏断
COLOR_BRIDGE = (230, 160, 40)    # BGR 蓝：桥接


def locator_path(image_id: str) -> Path:
    d = paths.results_root() / "failure" / "locator"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{image_id}.png"


def draw_locator(image_id: str, cases: pd.DataFrame) -> Path | None:
    """把该图的所有案例框画到缩略图上"""
    proc = paths.processed_dir("r2048") / "images" / f"{image_id}.png"
    if not proc.exists():
        print(f"[跳过] {proc} 不存在")
        return None
    img = cv2.imdecode(np.fromfile(str(proc), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[跳过] 无法读取 {proc}")
        return None
    h, w = img.shape[:2]
    # 缩放到 THUMB，再画框（坐标同比缩放）
    thumb = cv2.resize(img, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
    scale = THUMB / float(w)

    sub = cases[cases["image_id"] == image_id]
    for _, r in sub.iterrows():
        size = int(PATCH * scale)
        y0 = int(max(0, min(r["y"] - PATCH // 2, h - PATCH)))
        x0 = int(max(0, min(r["x"] - PATCH // 2, w - PATCH)))
        p0 = (int(x0 * scale), int(y0 * scale))
        p1 = (int((x0 + PATCH) * scale), int((y0 + PATCH) * scale))
        color = COLOR_MISSING if r["type"] == "missing" else COLOR_BRIDGE
        cv2.rectangle(thumb, p0, p1, color, 2)
        tag = "M" if r["type"] == "missing" else "B"
        idx = str(r["case_id"]).split("__")[-1]        # 如 missing2
        cv2.putText(thumb, f"{tag}{idx[-1]}", (p0[0] + 2, max(p0[1] - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    out = locator_path(image_id)
    ok, buf = cv2.imencode(".png", thumb)
    if ok:
        buf.tofile(str(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="生成失败案例在原图上的位置图")
    ap.add_argument("--image", nargs="*", help="只处理指定 image_id，默认全部")
    args = ap.parse_args()

    cases_p = paths.results_root() / "failure" / "cases.csv"
    if not cases_p.exists():
        raise SystemExit(f"{cases_p} 不存在；先运行 scripts/c_failure_cases.py")
    cases = pd.read_csv(cases_p)
    ids = args.image or sorted(cases["image_id"].unique())
    made = 0
    for image_id in ids:
        out = draw_locator(image_id, cases)
        if out is not None:
            n = int((cases["image_id"] == image_id).sum())
            print(f"{image_id}: {n} 个案例 -> {out.name}")
            made += 1
    print(f"\n共生成 {made} 张位置图，存于 {locator_path('x').parent}")


if __name__ == "__main__":
    main()
