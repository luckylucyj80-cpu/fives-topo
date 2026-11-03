"""
run 目录检查与评估（任务 A9，SPEC 4.3、5.2）
validate_run_dir：逐条检查 run 目录；evaluate_run：逐图算指标，写 results/metrics/<run_id>.csv
"""
import json
import struct
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from fivestopo.common import io, paths
from fivestopo.data import gt_analysis as gta
from fivestopo.data import sample
from fivestopo.eval import metrics

PRED_SIZE = 2048
META_KEYS = ("run_id", "kind", "model", "loss", "alpha", "k", "res", "mode", "seed", "is_fake",
             "git_commit", "created_at", "status", "n_params", "infer_sec_per_image", "notes")
KINDS = ("model", "frangi", "postproc", "fake")
STATUSES = ("running", "done", "failed")
MODELS = ("unet", "frunet", "wnet")
LOSSES = ("dice", "dice_cldice", "skelrecall", "cbdice")
RESOLUTIONS = ("r2048", "r1024", "r512")
MODES = ("patch", "whole")
PRED_DIRS = {"val": "pred_val", "test": "pred_test"}
TRAIN_LOG_COLUMNS = ("epoch", "train_loss", "val_dice", "val_cldice", "lr", "seconds")
N_CONTENT_CHECK = 3   # 抽查内容（FOV 外是否为 0、是否全 0）的图像张数


def png_header(path) -> tuple[int, int, int, int]:
    """
    只读 PNG 文件头

    Returns:
        tuple[int, int, int, int]: (宽, 高, 位深, 颜色类型)；颜色类型 0 表示灰度
    """
    with open(path, "rb") as f:
        head = f.read(26)
    if len(head) < 26 or head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("不是 PNG 文件")
    width, height = struct.unpack(">II", head[16:24])
    return width, height, head[24], head[25]


def validate_run_dir(run_id: str) -> list[str]:
    """
    检查一个 run 目录是否符合 SPEC 4.3

    Args:
        run_id: 如 "unet_dicecl_a0.5_k7_r1024_patch_s1"

    Returns:
        list[str]: 每个问题一句中文说明；空列表表示合格
    """
    d = paths.run_dir(run_id)
    if not d.is_dir():
        return [f"run 目录不存在：{d}"]
    problems: list[str] = []

    meta = _check_meta(d, run_id, problems)
    _check_threshold(d, problems)
    if meta is not None and meta.get("kind") == "model":
        _check_model_files(d, problems)
    for split, sub in PRED_DIRS.items():
        _check_predictions(d, split, sub, problems)
    return problems


def _load_json(path, problems: list[str]):
    if not path.exists():
        problems.append(f"缺少 {path.name}")
        return None
    try:
        obj = io.read_json(path)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        problems.append(f"{path.name} 不是合法的 JSON：{e}")
        return None
    if not isinstance(obj, dict):
        problems.append(f"{path.name} 顶层应是对象（{{...}}），实际是 {type(obj).__name__}")
        return None
    return obj


def _check_meta(d, run_id: str, problems: list[str]) -> dict | None:
    meta = _load_json(d / "run_meta.json", problems)
    if meta is None:
        return None
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        problems.append(f"run_meta.json 缺少字段：{', '.join(missing)}（不适用的字段请填 null）")
    if meta.get("run_id") != run_id:
        problems.append(f"run_meta.json 的 run_id 是 {meta.get('run_id')!r}，与目录名 {run_id!r} 不一致")
    kind = meta.get("kind")
    if kind not in KINDS:
        problems.append(f"kind 应为 {KINDS} 之一，实际为 {kind!r}")
    if meta.get("status") not in STATUSES:
        problems.append(f"status 应为 {STATUSES} 之一，实际为 {meta.get('status')!r}")
    elif meta["status"] != "done":
        problems.append(f"status 是 {meta['status']!r}，只有 done 的 run 才会被评估")
    if not isinstance(meta.get("is_fake"), bool):
        problems.append(f"is_fake 必须是 true 或 false，实际为 {meta.get('is_fake')!r}")
    elif (kind == "fake") != meta["is_fake"]:
        problems.append("kind 为 fake 时 is_fake 必须为 true，其他 kind 必须为 false")
    if (kind == "fake") != run_id.startswith("fake_"):
        problems.append("run_id 以 fake_ 开头的必须是假 run（kind 为 fake），反之亦然")
    if kind == "model":
        for key, allowed in (("model", MODELS), ("loss", LOSSES), ("res", RESOLUTIONS), ("mode", MODES)):
            if meta.get(key) not in allowed:
                problems.append(f"{key} 应为 {allowed} 之一，实际为 {meta.get(key)!r}")
        if not isinstance(meta.get("seed"), int) or isinstance(meta.get("seed"), bool):
            problems.append(f"seed 应为整数，实际为 {meta.get('seed')!r}")
    for key in ("n_params", "infer_sec_per_image"):
        v = meta.get(key)
        if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0):
            problems.append(f"{key} 应为非负数或 null，实际为 {v!r}")
    return meta


def _check_threshold(d, problems: list[str]) -> None:
    th = _load_json(d / "threshold.json", problems)
    if th is None:
        return
    t = th.get("threshold")
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not 0 < t < 1:
        problems.append(f"threshold.json 的 threshold 应为 0 到 1 之间的数，实际为 {t!r}")
    if th.get("criterion") != "fixed" and th.get("selected_on") != "val":
        problems.append(f"阈值只能在验证集上选：selected_on 应为 \"val\"，实际为 {th.get('selected_on')!r}")


def _check_model_files(d, problems: list[str]) -> None:
    if not (d / "config.yaml").exists():
        problems.append("缺少 config.yaml（合并后的完整配置）")
    else:
        try:
            yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            problems.append(f"config.yaml 不是合法的 YAML：{e}")
    log = d / "train_log.csv"
    if not log.exists():
        problems.append("缺少 train_log.csv")
    else:
        header = log.read_text(encoding="utf-8").splitlines()[:1]
        cols = header[0].split(",") if header else []
        missing = [c for c in TRAIN_LOG_COLUMNS if c not in cols]
        if missing:
            problems.append(f"train_log.csv 缺少列：{', '.join(missing)}")
    if not (d / "best.pt").exists():
        problems.append("缺少 best.pt")


def _check_predictions(d, split: str, sub: str, problems: list[str]) -> None:
    pred_dir = d / sub
    if not pred_dir.is_dir():
        problems.append(f"缺少 {sub}/ 目录")
        return
    expected = sample.list_ids(split)
    have = {p.stem for p in pred_dir.glob("*.png")}
    missing = [i for i in expected if i not in have]
    extra = sorted(have - set(expected))
    if missing:
        problems.append(f"{sub}/ 缺少 {len(missing)} 张图，例如 {', '.join(missing[:3])}")
    if extra:
        problems.append(f"{sub}/ 有 {len(extra)} 张不属于 {split} 集合的图，例如 {', '.join(extra[:3])}")

    bad_header = []
    for i in expected:
        p = pred_dir / f"{i}.png"
        if not p.exists():
            continue
        try:
            w, h, depth, color = png_header(p)
        except (OSError, ValueError):
            bad_header.append(f"{i}（无法读取）")
            continue
        if (w, h) != (PRED_SIZE, PRED_SIZE) or depth != 8 or color != 0:
            bad_header.append(f"{i}（{w}×{h}，位深 {depth}，颜色类型 {color}）")
    if bad_header:
        problems.append(f"{sub}/ 有 {len(bad_header)} 张不是 2048×2048 的 8 位灰度 PNG，"
                        f"例如 {', '.join(bad_header[:3])}")
        return

    # 抽查内容：FOV 外必须为 0，且不能整张为 0
    for i in [x for x in expected if x not in missing][:N_CONTENT_CHECK]:
        prob = io.read_prob(pred_dir / f"{i}.png")
        _, fov = sample.load_label_2048(i)
        if np.any(prob[~fov] > 0):
            problems.append(f"{sub}/{i}.png 在 FOV 外有非 0 概率（FOV 外应置 0）")
        if not np.any(prob > 0):
            problems.append(f"{sub}/{i}.png 整张为 0，请确认推理是否正常")


EVAL_COLUMNS = ["image_id", "split", "threshold"] + metrics.METRIC_COLUMNS


def metrics_path(run_id: str, split: str = "test") -> Path:
    """results/metrics/<run_id>.csv（test）或 <run_id>__val.csv（val），SPEC 5.2"""
    if split not in PRED_DIRS:
        raise ValueError(f"split 必须是 {tuple(PRED_DIRS)} 之一，实际为 {split!r}")
    suffix = "" if split == "test" else "__val"
    return paths.results_root() / "metrics" / f"{run_id}{suffix}.csv"


def _eval_image(job: tuple) -> dict:
    """单张图的全部指标（供多进程调用）"""
    run_id, split, image_id, threshold, cfg, with_bm = job
    gt, fov = sample.load_label_2048(image_id)
    prob = io.read_prob(paths.run_dir(run_id) / PRED_DIRS[split] / f"{image_id}.png")
    cache = gta.load_gt_cache(image_id) if gta.gt_cache_path(image_id).exists() else None
    m = metrics.compute_all(prob, threshold, gt, fov, cfg, gt_cache=cache, with_bm=with_bm)
    return {"image_id": image_id, "split": split, "threshold": threshold, **m}


def evaluate_run(run_id: str, split: str = "test", workers: int = 4, overwrite: bool = False,
                 with_bm: bool = True, progress: bool = True) -> Path:
    """
    评估一个 run：读 threshold.json，逐图 compute_all，写 SPEC 5.2 的指标 CSV

    支持断点续跑：每算完一张就追加到 <输出>.partial.csv，中断后重跑会跳过已算的图；
    全部算完后按 splits/<split>.csv 的顺序写出正式文件并删除 partial。

    Args:
        run_id: run 标识
        split: "test"（最终评估）或 "val"（调参用）
        workers: 进程数
        overwrite: 已有正式文件时是否重算
        with_bm: 是否计算 Betti matching 误差（每张约 3–5 秒）
        progress: 是否显示进度条

    Returns:
        Path: 指标 CSV 路径

    Raises:
        ValueError: run 目录不合格（问题列表写在异常信息里）
    """
    out = metrics_path(run_id, split)
    if out.exists() and not overwrite:
        return out
    problems = validate_run_dir(run_id)
    if problems:
        raise ValueError(f"{run_id} 不合格，先修好再评估：\n  - " + "\n  - ".join(problems))

    threshold = float(io.read_json(paths.run_dir(run_id) / "threshold.json")["threshold"])
    cfg = io.read_json(gta.thresholds_path())
    partial = out.with_name(out.stem + ".partial.csv")
    if overwrite and partial.exists():
        partial.unlink()
    done = set(pd.read_csv(partial)["image_id"]) if partial.exists() else set()
    todo = [i for i in sample.list_ids(split) if i not in done]

    out.parent.mkdir(parents=True, exist_ok=True)
    if todo:
        jobs = [(run_id, split, i, threshold, cfg, with_bm) for i in todo]
        with ProcessPoolExecutor(max_workers=workers) as pool, \
                open(partial, "a", encoding="utf-8", newline="") as f:
            write_header = f.tell() == 0
            futures = [pool.submit(_eval_image, j) for j in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"{run_id} {split}",
                            disable=not progress):
                pd.DataFrame([fut.result()])[EVAL_COLUMNS].to_csv(
                    f, header=write_header, index=False, lineterminator="\n")
                write_header = False
                f.flush()

    df = pd.read_csv(partial).drop_duplicates("image_id")
    expected = sample.list_ids(split)
    if set(df["image_id"]) != set(expected):
        raise RuntimeError(f"{partial} 中的图像与 {split} 集合不一致，请删除该文件后重跑")
    df = df.set_index("image_id").loc[expected].reset_index()[EVAL_COLUMNS]
    df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n", float_format="%.6g")
    partial.unlink()
    return out
