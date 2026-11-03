"""
成员 A 的数据准备脚本（SPEC 第 3 节）

用法:
    python scripts/a_prepare_data.py --step metadata

步骤会随任务推进逐个加入：metadata（A1）、fov（A2）、splits（A3）、preprocess（A4）、gt（A6）。
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from fivestopo.common import io, paths
from fivestopo.data import fov as fov_mod
from fivestopo.data import metadata
from fivestopo.data import splits as splits_mod

STEPS = ("metadata", "fov", "splits", "preprocess", "gt")
GT_OUTSIDE_LIMIT = 0.005  # GT 血管落在 FOV 外的比例上限（0.5%）


def step_metadata(args: argparse.Namespace) -> None:
    """A1：生成 data/processed/metadata.csv 和 results/qc/metadata_counts.csv"""
    raw_dir = paths.raw_fives_dir()
    print(f"原始数据目录: {raw_dir}")
    df = metadata.build_metadata(raw_dir)

    problems = metadata.check_metadata(df, check_sizes=not args.skip_size_check)
    if problems:
        print("元数据检查发现问题：")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    out_path = metadata.write_metadata(df)
    counts = metadata.count_table(df)
    counts_path = paths.results_root() / "qc" / "metadata_counts.csv"
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(counts_path, index=False, encoding="utf-8", lineterminator="\n")

    print(f"已写出 {out_path}（{len(df)} 行）")
    print(f"已写出 {counts_path}")
    print()
    print("各集合 疾病 × q_sum 计数：")
    print(counts.to_string(index=False))


def _fov_job(job: tuple) -> dict:
    """单张图的 FOV 计算与质检（供多进程调用）"""
    image_id, raw_image, raw_label, out_path, overwrite = job
    root = paths.data_root()
    rgb = io.read_rgb(root / raw_image)
    fov, info = fov_mod.make_fov_with_info(rgb)
    if overwrite or not out_path.exists():
        io.write_mask(out_path, fov)
    label = io.read_mask(root / raw_label)
    return {
        "image_id": image_id,
        "area_frac": round(info["area_frac"], 4),
        "area_ok": info["area_ok"],
        "gt_outside_frac": round(fov_mod.gt_outside_fraction(label, fov), 6),
        "gt_border_px": fov_mod.gt_border_pixels(label),
        "gt_border_artifact_px": fov_mod.gt_border_pixels(label, fov),
        "red_mean": round(float(rgb[..., 0].mean()), 2),
    }


def step_fov(args: argparse.Namespace) -> None:
    """A2：生成 data/processed/r2048/fov/，并输出质检表和抽查叠加图"""
    meta = pd.read_csv(metadata.metadata_path())
    out_dir = paths.processed_dir("r2048") / "fov"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {out_dir}（{len(meta)} 张，{args.workers} 个进程）")

    jobs = [(r.image_id, r.raw_image, r.raw_label, out_dir / f"{r.image_id}.png", args.overwrite)
            for r in meta.itertuples()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(tqdm(pool.map(_fov_job, jobs, chunksize=4), total=len(jobs), desc="FOV"))

    stats = meta[["image_id", "official_split", "disease", "q_sum"]].merge(pd.DataFrame(rows), on="image_id")
    qc_dir = paths.results_root() / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(qc_dir / "fov_stats.csv", index=False, encoding="utf-8", lineterminator="\n")
    issues = stats[(stats["gt_outside_frac"] >= GT_OUTSIDE_LIMIT) | ~stats["area_ok"]]
    issues.to_csv(qc_dir / "fov_issues.csv", index=False, encoding="utf-8", lineterminator="\n")

    # 抽查叠加图：随机 20 张 + 最暗 20 张（按红通道均值）
    rng = np.random.default_rng(2024)
    random_ids = set(rng.choice(stats["image_id"], size=20, replace=False))
    dark_ids = set(stats.nsmallest(20, "red_mean")["image_id"])
    overlay_dir = qc_dir / "fov"
    sel = meta[meta["image_id"].isin(random_ids | dark_ids)]
    for r in sel.itertuples():
        rgb = io.read_rgb(paths.data_root() / r.raw_image)
        mask = io.read_mask(out_dir / f"{r.image_id}.png")
        tag = "dark" if r.image_id in dark_ids else "random"
        io.write_gray(overlay_dir / f"{tag}_{r.image_id}.png", fov_mod.overlay_gray(rgb, mask))

    print(f"已写出 {len(rows)} 张 FOV 掩码")
    print(f"质检表: {qc_dir / 'fov_stats.csv'}")
    print(f"问题清单: {qc_dir / 'fov_issues.csv'}（{len(issues)} 张）")
    print(f"抽查叠加图: {overlay_dir}（{len(sel)} 张）")
    print()
    print("面积比例 area_frac：", stats["area_frac"].describe().round(4).to_dict())
    print("GT 在 FOV 外的比例 gt_outside_frac：", stats["gt_outside_frac"].describe().round(6).to_dict())
    artifact = stats[stats["gt_border_artifact_px"] > 0]
    edge = stats[(stats["gt_border_px"] > 0) & (stats["gt_border_artifact_px"] == 0)]
    print(f"标注瑕疵（黑背景上沿图像边缘画线）：{len(artifact)} 张，"
          f"共 {int(artifact['gt_border_artifact_px'].sum())} 像素，与 FOV 求交后去掉")
    print(f"眼底贴到图像边缘、边框上是真血管：{len(edge)} 张，FOV 保留")


def step_splits(args: argparse.Namespace) -> None:
    """A3：生成 data/processed/splits/{train,val,test}.csv 和 results/qc/split_distribution.csv"""
    import hashlib

    meta = pd.read_csv(metadata.metadata_path())
    splits = splits_mod.make_splits(meta)
    problems = splits_mod.check_splits(meta, splits)
    if problems:
        print("划分检查发现问题：")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    written = splits_mod.write_splits(splits)
    table = splits_mod.distribution_table(meta, splits)
    qc_path = paths.results_root() / "qc" / "split_distribution.csv"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(qc_path, index=False, encoding="utf-8", lineterminator="\n")

    print(f"随机种子 {splits_mod.SEED}，验证集比例 {splits_mod.VAL_FRACTION}")
    for name, path in written.items():
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        print(f"  {name:5s} {len(splits[name]):4d} 张  {path}  md5={md5}")
    print(f"分布表: {qc_path}")
    print()
    print(table.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="成员 A 的数据准备步骤")
    parser.add_argument("--step", required=True, choices=STEPS, help="要执行的步骤")
    parser.add_argument("--skip-size-check", action="store_true",
                        help="metadata 步骤跳过 2048×2048 尺寸检查（仅调试用）")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    args = parser.parse_args()

    handlers = {"metadata": step_metadata, "fov": step_fov, "splits": step_splits}
    if args.step not in handlers:
        sys.exit(f"步骤 {args.step!r} 尚未实现，见 docs/TASKS_A_data_eval.md")
    handlers[args.step](args)


if __name__ == "__main__":
    main()
