"""
run 目录检查与评估（任务 A9，SPEC 4.3、5.2）
目前实现 validate_run_dir；evaluate_run 在 A9 加入
"""
import json
import struct

import numpy as np
import yaml

from fivestopo.common import io, paths
from fivestopo.data import sample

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
