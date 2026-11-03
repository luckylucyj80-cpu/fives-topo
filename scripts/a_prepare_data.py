"""
成员 A 的数据准备脚本（SPEC 第 3 节）

用法:
    python scripts/a_prepare_data.py --step metadata

步骤会随任务推进逐个加入：metadata（A1）、fov（A2）、splits（A3）、preprocess（A4）、gt（A6）。
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from fivestopo.common import io, paths
from fivestopo.data import fov as fov_mod
from fivestopo.data import gt_analysis as gta
from fivestopo.data import metadata
from fivestopo.data import preprocess as pp
from fivestopo.data import splits as splits_mod
from fivestopo.eval import topology as topo

STEPS = ("metadata", "fov", "splits", "preprocess", "gt", "check")
# 2026-11-03 孙炳杰本地生成的结果；组员重新生成后应完全一致（检查点 J1）
EXPECTED_MD5 = {
    "metadata.csv": "c272385c419d771d8346ea94a2bab3aa",
    "splits/train.csv": "e67c3a30170383337681c604c7f60af8",
    "splits/val.csv": "30177478798ad2dde44d4e4c034cc28a",
    "splits/test.csv": "3e3be3e46e991de781541cc3c2a27cfc",
    "thresholds.json": "5bf459d73c1a6de2ec103f5fa3da4367",
}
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


def _preprocess_job(job: tuple) -> list[dict]:
    """单张图：生成三种分辨率的 images / labels / fov，并统计各分辨率下 GT 的拓扑（供多进程调用）"""
    image_id, raw_image, raw_label, overwrite = job
    root = paths.data_root()
    name = f"{image_id}.png"
    dirs = {res: paths.processed_dir(res) for res in pp.SIZES}
    fov = io.read_mask(dirs["r2048"] / "fov" / name)
    targets = [dirs[res] / sub / name for res in pp.SIZES for sub in ("images", "labels", "fov")]

    raw_label_mask = io.read_mask(root / raw_label)
    removed = int((raw_label_mask & ~fov).sum())
    if overwrite or not all(t.exists() for t in targets):
        img = pp.preprocess_image(io.read_rgb(root / raw_image), fov)
        label = pp.clean_label(raw_label_mask, fov)
        labels = {}
        for res, size in pp.SIZES.items():
            labels[res] = pp.resize_mask(label, size)
            io.write_gray(dirs[res] / "images" / name, pp.resize_image(img, size))
            io.write_mask(dirs[res] / "labels" / name, labels[res])
            if res != "r2048":
                io.write_mask(dirs[res] / "fov" / name, pp.resize_mask(fov, size))
    else:
        labels = {res: io.read_mask(dirs[res] / "labels" / name) for res in pp.SIZES}

    rows = []
    for res, lab in labels.items():
        rows.append({
            "image_id": image_id, "res": res,
            "b0": topo.betti0(lab), "ep": topo.endpoints(topo.skeleton(lab)),
            "vessel_px": int(lab.sum()),
            "removed_outside_fov_px": removed if res == "r2048" else 0,
        })
    return rows


def step_preprocess(args: argparse.Namespace) -> None:
    """A4：生成 data/processed/{r2048,r1024,r512}/{images,labels,fov}/ 和 results/qc/downsample_topology.csv"""
    meta = pd.read_csv(metadata.metadata_path())
    fov_dir = paths.processed_dir("r2048") / "fov"
    missing = [i for i in meta["image_id"] if not (fov_dir / f"{i}.png").exists()]
    if missing:
        sys.exit(f"缺少 {len(missing)} 张 FOV 掩码，请先运行 --step fov")

    jobs = [(r.image_id, r.raw_image, r.raw_label, args.overwrite) for r in meta.itertuples()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(tqdm(pool.map(_preprocess_job, jobs, chunksize=2), total=len(jobs), desc="预处理"))
    topo_df = pd.DataFrame([row for rows in results for row in rows])
    topo_df = meta[["image_id", "official_split", "disease", "q_sum"]].merge(topo_df, on="image_id")

    qc_path = paths.results_root() / "qc" / "downsample_topology.csv"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    topo_df.to_csv(qc_path, index=False, encoding="utf-8", lineterminator="\n")

    # 每类疾病取训练集第一张，拼成 2×2 预览图供人工检查（含 train_416_G 这张很暗的青光眼图）
    preview_ids = [meta.loc[(meta["official_split"] == "train") & (meta["disease"] == d), "image_id"].iloc[0]
                   for d in ("A", "D", "N")] + ["train_416_G"]
    tiles = [pp.resize_image(io.read_gray(paths.processed_dir("r2048") / "images" / f"{i}.png"), 512)
             for i in preview_ids]
    io.write_gray(paths.results_root() / "qc" / "preprocess" / "preview_r2048.png",
                  np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    print(f"预览图（{', '.join(preview_ids)}）: {paths.results_root() / 'qc' / 'preprocess' / 'preview_r2048.png'}")

    for res in pp.SIZES:
        n = sum(1 for _ in (paths.processed_dir(res) / "images").glob("*.png"))
        print(f"{res}: images {n} 张")
    print(f"标注与 FOV 求交共去掉 {int(topo_df['removed_outside_fov_px'].sum())} 像素")
    print(f"拓扑统计: {qc_path}")
    print()
    summary = topo_df.groupby("res")[["b0", "ep", "vessel_px"]].median().reindex(list(pp.SIZES))
    print("各分辨率下 GT 的中位数（b0=连通域数，ep=骨架端点数，vessel_px=血管像素数）：")
    print(summary.to_string())
    print()
    print("按疾病的 b0 中位数：")
    print(topo_df.pivot_table(index="disease", columns="res", values="b0", aggfunc="median")[list(pp.SIZES)].to_string())


def _gt_job(job: tuple) -> dict:
    """单张图：GT 拓扑统计、骨架半径的取值–个数表，并写 gt_cache（供多进程调用）"""
    image_id, overwrite = job
    base = paths.processed_dir("r2048")
    name = f"{image_id}.png"
    res = gta.analyze_gt(io.read_mask(base / "labels" / name), io.read_mask(base / "fov" / name))
    if overwrite or not gta.gt_cache_path(image_id).exists():
        gta.save_gt_cache(image_id, res["skel"], res["radius"])
    return {"image_id": image_id, **res["stats"],
            "radius_values": res["radius_values"], "radius_counts": res["radius_counts"]}


def _plot_radius_hist(results: list[dict], meta: pd.DataFrame, th: dict, out_path) -> None:
    """图 S1：官方训练集 GT 骨架半径分布，按疾病分色，标出细血管阈值和 k"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 固定顺序的分类色（dataviz 参考色板第 1–4 槽，已验证色盲可分）
    colors = {"N": "#2a78d6", "D": "#eb6834", "G": "#1baf7a", "A": "#eda100"}
    names = {"N": "Normal", "D": "DR", "G": "Glaucoma", "A": "AMD"}
    disease = dict(zip(meta["image_id"], meta["disease"]))
    train = set(meta.loc[meta["official_split"] == "train", "image_id"])
    # 距离变换的取值是整数的平方根（1、1.41、2、2.24…），按 1 像素宽分档，避免锯齿
    edges = np.arange(0.5, 20.6, 1.0)
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150)
    for d in ("N", "D", "G", "A"):
        v, c = gta.merge_counts((r["radius_values"], r["radius_counts"]) for r in results
                                if r["image_id"] in train and disease[r["image_id"]] == d)
        hist, _ = np.histogram(v, bins=edges, weights=c)
        ax.plot(centers, hist / c.sum() * 100, color=colors[d], linewidth=2, label=names[d])
    p33, p95 = th["radius_percentiles_r2048"]["p33"], th["radius_percentiles_r2048"]["p95"]
    top = ax.get_ylim()[1]
    for x, text in ((p33, f"thin vessel: r ≤ {p33:.2f} px (p33)"),
                    (p95, f"k = {th['skel_iter_k']['r2048']} (p95 = {p95:.2f} px)")):
        ax.axvline(x, color="#6b6a64", linewidth=1, linestyle="--")
        ax.text(x + 0.2, top * 0.97, text, color="#3d3d3a", fontsize=8, va="top")
    ax.set_xlim(0, 20.5)
    ax.set_xlabel("Vessel radius on GT skeleton (px, 2048×2048)")
    ax.set_ylabel("Share of skeleton pixels (%)")
    ax.set_title("GT vessel radius, official training set (n = 600)", fontsize=11, loc="left")
    ax.grid(axis="y", color="#e5e4df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def step_gt(args: argparse.Namespace) -> None:
    """A6：data/processed/thresholds.json、results/metrics/gt_topology.csv、图 S1、gt_cache"""
    meta = pd.read_csv(metadata.metadata_path())
    label_dir = paths.processed_dir("r2048") / "labels"
    missing = [i for i in meta["image_id"] if not (label_dir / f"{i}.png").exists()]
    if missing:
        sys.exit(f"缺少 {len(missing)} 张 r2048 标注，请先运行 --step preprocess")

    jobs = [(i, args.overwrite) for i in meta["image_id"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(tqdm(pool.map(_gt_job, jobs, chunksize=2), total=len(jobs), desc="GT 分析"))

    # 阈值只用官方训练集（AGENTS 规则 2：测试集不参与任何选择）
    train = set(meta.loc[meta["official_split"] == "train", "image_id"])
    values, counts = gta.merge_counts((r["radius_values"], r["radius_counts"])
                                      for r in results if r["image_id"] in train)
    th = gta.make_thresholds(values, counts, computed_on="train")
    io.write_json(gta.thresholds_path(), th)

    stats = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("radius_")} for r in results])
    df = meta[["image_id", "official_split", "disease", "q_sum"]].rename(columns={"official_split": "split"})
    df = df.merge(stats, on="image_id")[gta.GT_TOPOLOGY_COLUMNS]
    out_csv = gta.gt_topology_path()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n", float_format="%.4f")

    fig_path = paths.results_root() / "figures" / "figS1_radius_hist.png"
    _plot_radius_hist(results, meta, th, fig_path)

    print(f"阈值文件: {gta.thresholds_path()}")
    print(f"GT 拓扑: {out_csv}（{len(df)} 行）")
    print(f"图 S1: {fig_path}")
    print(f"骨架缓存: {gta.gt_cache_path('x').parent}")
    print()
    print(json.dumps(th, indent=2, ensure_ascii=False))
    print()
    bin_idx = gta.radius_bin_index(values, th["radius_bins_px_r2048"])
    per_bin = np.bincount(bin_idx, weights=counts, minlength=5)
    print("训练集骨架像素在 5 档中的占比：" + "，".join(f"bin{i + 1} {p:.1%}" for i, p in enumerate(per_bin / counts.sum())))
    print()
    print("按疾病的中位数（全部 800 张；b0=连通域数，b1=环数，ep=端点数，n_small_frag=小于 50 像素的碎片数）：")
    cols = ["b0_gt", "b1_gt", "ep_gt", "n_small_frag", "vessel_px", "r_p50", "r_p95"]
    print(df.groupby("disease")[cols].median().to_string())
    empty = df.loc[df["vessel_px"] == 0, "image_id"].tolist()
    if empty:
        print()
        print(f"注意：{len(empty)} 张图的 GT 完全为空（原始标注文件就是全黑）：{', '.join(empty)}")


def step_check(args: argparse.Namespace) -> None:
    """J1 验收：核对 metadata 和划分文件的 md5、三种分辨率的文件是否齐全且尺寸正确、load_sample 能否读取"""
    import hashlib
    import time

    from fivestopo.data import sample

    processed = paths.processed_dir()
    ok = True
    print("1) 文件 md5（与孙炳杰生成的结果比对）")
    for rel, expected in EXPECTED_MD5.items():
        path = processed / rel
        if not path.exists():
            print(f"   [缺失] {rel}")
            ok = False
            continue
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        same = md5 == expected
        ok &= same
        print(f"   [{'一致' if same else '不一致'}] {rel}  {md5}")

    print("2) 处理后的图像文件")
    ids = pd.read_csv(processed / "metadata.csv")["image_id"].tolist()
    for res, size in pp.SIZES.items():
        for sub in ("images", "labels", "fov"):
            d = processed / res / sub
            missing = [i for i in ids if not (d / f"{i}.png").exists()]
            wrong = [i for i in ids if (d / f"{i}.png").exists()
                     and metadata.png_size(d / f"{i}.png") != (size, size)]
            good = not missing and not wrong
            ok &= good
            note = "" if good else f"  缺 {len(missing)} 个，尺寸不对 {len(wrong)} 个"
            print(f"   [{'通过' if good else '失败'}] {res}/{sub}: {len(ids) - len(missing)} 个{note}")

    print("3) load_sample 读取测试（train 第一张）")
    first = sample.list_ids("train")[0]
    for res in sample.RESOLUTIONS:
        t0 = time.perf_counter()
        s = sample.load_sample(first, res)
        dt = time.perf_counter() - t0
        img = s["image"][s["fov"]]
        print(f"   {first} {res}: image {s['image'].shape} {s['image'].dtype}，FOV 内均值 {img.mean():+.3f}、"
              f"标准差 {img.std():.3f}；血管像素 {int(s['label'].sum())}；用时 {dt:.2f} 秒")

    print()
    print("全部通过" if ok else "有问题，请对照上面的 [不一致] / [缺失] / [失败] 检查")
    if not ok:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="成员 A 的数据准备步骤")
    parser.add_argument("--step", required=True, choices=STEPS, help="要执行的步骤")
    parser.add_argument("--skip-size-check", action="store_true",
                        help="metadata 步骤跳过 2048×2048 尺寸检查（仅调试用）")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    args = parser.parse_args()

    handlers = {"metadata": step_metadata, "fov": step_fov, "splits": step_splits,
                "preprocess": step_preprocess, "gt": step_gt, "check": step_check}
    if args.step not in handlers:
        sys.exit(f"步骤 {args.step!r} 尚未实现，见 docs/TASKS_A_data_eval.md")
    handlers[args.step](args)


if __name__ == "__main__":
    main()
