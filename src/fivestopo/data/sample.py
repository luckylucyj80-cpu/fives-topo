"""
统一读取接口（任务 A5，SPEC 3.6）
B 的训练和推理、C 的基线都通过这里读取处理后的数据，不直接读文件
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from fivestopo.common import io, paths

RESOLUTIONS = ("r2048", "r1024", "r512")
SPLITS = ("train", "val", "test")


def list_ids(split: str) -> list[str]:
    """
    读取一个集合的 image_id 列表

    Args:
        split: "train" / "val" / "test"

    Returns:
        list[str]: 按 splits/<split>.csv 中的顺序
    """
    if split not in SPLITS:
        raise ValueError(f"split 必须是 {SPLITS} 之一，实际为 {split!r}")
    return list(_split_ids(str(paths.processed_dir()), split))


def load_sample(image_id: str, res: str) -> dict:
    """
    读取一张处理后的图像

    Args:
        image_id: 如 "train_001_A"
        res: "r2048" / "r1024" / "r512"

    Returns:
        dict: {"image": float32 [H,W]，FOV 内 z-score、FOV 外为 0,
               "label": bool [H,W]（已与 FOV 求交）,
               "fov":   bool [H,W],
               "meta":  dict（metadata.csv 中该行）}
    """
    raw = load_raw(image_id, res)
    raw["image"] = normalize(raw["image"], raw["fov"])
    return raw


def load_raw(image_id: str, res: str) -> dict:
    """
    读取一张处理后的图像，图像保持 uint8 不归一化（供训练时先做亮度、对比度、gamma 增广，
    再调用 normalize；2026-11-03 应 B 的要求新增）

    Args:
        image_id: 如 "train_001_A"
        res: "r2048" / "r1024" / "r512"

    Returns:
        dict: {"image": uint8 [H,W]（绿通道 + CLAHE，FOV 外为 0）,
               "label": bool [H,W]（已与 FOV 求交）,
               "fov":   bool [H,W],
               "meta":  dict（metadata.csv 中该行）}
    """
    _check_res(res)
    base = paths.processed_dir(res)
    name = f"{image_id}.png"
    return {
        "image": io.read_gray(base / "images" / name),
        "label": io.read_mask(base / "labels" / name),
        "fov": io.read_mask(base / "fov" / name),
        "meta": get_meta(image_id),
    }


def load_label_2048(image_id: str) -> tuple[np.ndarray, np.ndarray]:
    """
    读取 2048 分辨率的标注和 FOV（评估专用）

    Returns:
        tuple[np.ndarray, np.ndarray]: (label bool [2048,2048], fov bool [2048,2048])
    """
    base = paths.processed_dir("r2048")
    name = f"{image_id}.png"
    return io.read_mask(base / "labels" / name), io.read_mask(base / "fov" / name)


def normalize(img_uint8: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """
    FOV 内做 z-score，FOV 外置 0（SPEC 3.5）

    Args:
        img_uint8: uint8 [H, W]
        fov: bool [H, W]

    Returns:
        np.ndarray: float32 [H, W]；FOV 为空时全 0
    """
    x = img_uint8.astype(np.float32)
    fov = fov.astype(bool)
    out = np.zeros_like(x)
    if not fov.any():
        return out
    vals = x[fov]
    out[fov] = (vals - vals.mean()) / (vals.std() + 1e-6)
    return out


def get_meta(image_id: str) -> dict:
    """metadata.csv 中某一行，转成普通 Python 类型的字典"""
    table = _metadata_index(str(paths.processed_dir()))
    if image_id not in table:
        raise KeyError(f"metadata.csv 中没有 {image_id!r}")
    return dict(table[image_id])


def clear_cache() -> None:
    """数据重新生成后调用，清空 metadata 和划分的缓存"""
    _metadata_index.cache_clear()
    _split_ids.cache_clear()


def _check_res(res: str) -> None:
    if res not in RESOLUTIONS:
        raise ValueError(f"res 必须是 {RESOLUTIONS} 之一，实际为 {res!r}")


# 缓存以数据目录为键：环境变量 FIVESTOPO_DATA 改变后会自动读新目录
@lru_cache(maxsize=4)
def _metadata_index(processed: str) -> dict:
    df = pd.read_csv(Path(processed) / "metadata.csv")
    return {row["image_id"]: _plain(row) for row in df.to_dict(orient="records")}


@lru_cache(maxsize=12)
def _split_ids(processed: str, split: str) -> tuple[str, ...]:
    df = pd.read_csv(Path(processed) / "splits" / f"{split}.csv")
    return tuple(df["image_id"].astype(str))


def _plain(row: dict) -> dict:
    """把 numpy 标量转成 Python 原生类型，方便 json 序列化"""
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
