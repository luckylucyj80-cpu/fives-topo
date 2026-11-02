"""
路径管理模块
支持通过环境变量 FIVESTOPO_DATA 和 FIVESTOPO_RESULTS 覆盖默认路径
"""
import os
from pathlib import Path

# 项目根目录：当前文件的上三级
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def data_root() -> Path:
    """
    返回数据根目录
    优先使用环境变量 FIVESTOPO_DATA，否则使用 PROJECT_ROOT/data
    """
    env_path = os.getenv("FIVESTOPO_DATA")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / "data"


def results_root() -> Path:
    """
    返回结果根目录
    优先使用环境变量 FIVESTOPO_RESULTS，否则使用 PROJECT_ROOT/results
    """
    env_path = os.getenv("FIVESTOPO_RESULTS")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / "results"


def raw_fives_dir() -> Path:
    """返回 FIVES 原始数据目录"""
    return data_root() / "raw" / "FIVES"


def processed_dir(res: str | None = None) -> Path:
    """
    返回预处理后数据目录

    Args:
        res: 分辨率标识，如 "r1024"、"r2048"；None 则返回 processed 根目录

    Returns:
        Path: 对应目录路径
    """
    base = data_root() / "processed"
    if res is None:
        return base
    return base / res


def run_dir(run_id: str) -> Path:
    """
    返回指定 run 的目录

    Args:
        run_id: run 标识符，如 "unet_dice_a0_k0_r1024_patch_s1"

    Returns:
        Path: results/runs/<run_id>/
    """
    return results_root() / "runs" / run_id