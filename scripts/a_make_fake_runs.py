"""
生成假预测 run（任务 A7，检查点 J2）

用法:
    python scripts/a_make_fake_runs.py                 # 12 个假 run + fake_perfect
    python scripts/a_make_fake_runs.py --only fake_perfect fake_unet_dice_s1

需要先运行 a_prepare_data.py 的 preprocess 和 gt 两步（用到 r2048 标注、FOV 和 gt_cache）。
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm

from fivestopo.common import io, paths
from fivestopo.data import gt_analysis as gta
from fivestopo.data import sample
from fivestopo.eval import evaluate_run
from fivestopo.eval import fake_runs as fr


def _image_job(job: tuple) -> int:
    """一张图：为所有假 run 写概率图（GT 只读一次）；返回写入的文件数"""
    image_id, split, specs, overwrite = job
    gt, fov = sample.load_label_2048(image_id)
    skel, radius = gta.load_gt_cache(image_id)
    sub = evaluate_run.PRED_DIRS[split]
    written = 0
    for spec in specs:
        out = paths.run_dir(spec["run_id"]) / sub / f"{image_id}.png"
        if out.exists() and not overwrite:
            continue
        prob = fr.make_fake_prediction(gt, fov, skel, radius, spec["run_id"], image_id, spec["n_breaks"])
        io.write_prob(out, prob)
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="生成假预测 run（A7）")
    parser.add_argument("--only", nargs="+", help="只生成这些 run_id（默认全部 13 个）")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的概率图")
    args = parser.parse_args()

    specs = fr.fake_specs()
    if args.only:
        unknown = set(args.only) - {s["run_id"] for s in specs}
        if unknown:
            sys.exit(f"未知的 run_id：{', '.join(sorted(unknown))}；可选：{', '.join(s['run_id'] for s in specs)}")
        specs = [s for s in specs if s["run_id"] in args.only]

    ids = {split: sample.list_ids(split) for split in evaluate_run.PRED_DIRS}
    missing = [i for v in ids.values() for i in v if not gta.gt_cache_path(i).exists()]
    if missing:
        sys.exit(f"缺少 {len(missing)} 个 gt_cache，请先运行 python scripts/a_prepare_data.py --step gt")

    commit = fr.git_commit()
    print(f"输出目录: {paths.results_root() / 'runs'}")
    print(f"run 数: {len(specs)}，图像数: val {len(ids['val'])} + test {len(ids['test'])}，git {commit}")
    for s in specs:
        fr.write_run_files(s, commit)
        print(f"  {s['run_id']}: 每张图断点 {s['n_breaks'] if s['n_breaks'] is not None else '0（概率 = GT）'}")

    jobs = [(i, split, specs, args.overwrite) for split, v in ids.items() for i in v]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        written = sum(tqdm(pool.map(_image_job, jobs, chunksize=2), total=len(jobs), desc="假预测"))
    print(f"写入概率图 {written} 张")

    bad = 0
    for s in specs:
        problems = evaluate_run.validate_run_dir(s["run_id"])
        bad += bool(problems)
        print(f"  [{'合格' if not problems else '有问题'}] {s['run_id']}")
        for p in problems:
            print(f"      - {p}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
