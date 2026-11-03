"""
FIVES 元数据整理（任务 A1）
扫描原始数据目录，合并质量评分表，生成 data/processed/metadata.csv（SPEC 3.3）
"""
import re
import struct
from pathlib import Path

import pandas as pd

from fivestopo.common import paths

SPLITS = ("train", "test")
DISEASE_NAMES = {"A": "AMD", "D": "DR", "G": "Glaucoma", "N": "Normal"}
# 质量表的 sheet 名和列名（2026-11-03 核实）：IC=光照与色彩，Blur=模糊，LC=低对比度
QUALITY_SHEETS = {"train": "Train", "test": "Test"}
QUALITY_COLUMNS = {"IC": "q_illum", "Blur": "q_blur", "LC": "q_contrast"}
QUALITY_FILE = "Quality Assessment.xlsx"
EXPECTED_COUNTS = {"train": 600, "test": 200}
EXPECTED_SIZE = (2048, 2048)

METADATA_COLUMNS = [
    "image_id", "official_split", "n", "disease", "disease_name",
    "q_illum", "q_blur", "q_contrast", "q_sum", "raw_image", "raw_label",
]

_FILENAME_RE = re.compile(r"^(\d+)_([ADGN])\.png$", re.IGNORECASE)


def make_image_id(split: str, n: int, disease: str) -> str:
    """
    生成 image_id（SPEC 3.2）

    Args:
        split: "train" 或 "test"
        n: 原文件名中的序号
        disease: 疾病字母 A/D/G/N

    Returns:
        str: 如 "train_012_D"
    """
    return f"{split}_{int(n):03d}_{disease.upper()}"


def find_subdir(parent: Path, name: str) -> Path:
    """
    按名称查找子目录，忽略大小写（"Ground truth" / "Ground Truth" 都能找到）

    Args:
        parent: 父目录
        name: 期望的子目录名

    Returns:
        Path: 实际存在的子目录
    """
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    raise FileNotFoundError(f"在 {parent} 下找不到子目录 {name!r}")


def png_size(path: Path) -> tuple[int, int]:
    """
    只读 PNG 文件头取得 (宽, 高)，不解码整张图

    Args:
        path: PNG 文件路径

    Returns:
        tuple[int, int]: (width, height)
    """
    with open(path, "rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"不是 PNG 文件: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def scan_split(raw_dir: Path, split: str) -> pd.DataFrame:
    """
    扫描一个集合的原图和标注，只匹配 n_X.png（会忽略 Thumbs.db 等杂项文件）

    Args:
        raw_dir: FIVES 原始数据根目录
        split: "train" 或 "test"

    Returns:
        pd.DataFrame: 列 official_split, n, disease, image_path, label_path
    """
    split_dir = find_subdir(raw_dir, split)
    image_dir = find_subdir(split_dir, "Original")
    label_dir = find_subdir(split_dir, "Ground truth")

    labels = {p.name.lower(): p for p in label_dir.iterdir() if _FILENAME_RE.match(p.name)}
    rows, missing = [], []
    for image_path in sorted(image_dir.iterdir()):
        m = _FILENAME_RE.match(image_path.name)
        if not m:
            continue
        label_path = labels.get(image_path.name.lower())
        if label_path is None:
            missing.append(image_path.name)
            continue
        rows.append({
            "official_split": split,
            "n": int(m.group(1)),
            "disease": m.group(2).upper(),
            "image_path": image_path,
            "label_path": label_path,
        })
    if missing:
        raise FileNotFoundError(f"{split} 集合中 {len(missing)} 张原图没有对应标注: {missing[:10]}")

    df = pd.DataFrame(rows)
    dup = df[df.duplicated("n", keep=False)]
    if not dup.empty:
        raise ValueError(f"{split} 集合中序号重复: {sorted(dup['n'].unique())[:10]}")
    return df


def read_quality(xlsx_path: Path, split: str) -> pd.DataFrame:
    """
    读取质量评分表中一个集合的 sheet

    Args:
        xlsx_path: Quality Assessment.xlsx 路径
        split: "train" 或 "test"

    Returns:
        pd.DataFrame: 列 n, disease_sheet, q_illum, q_blur, q_contrast
    """
    sheet = QUALITY_SHEETS[split]
    df = pd.read_excel(xlsx_path, sheet_name=sheet, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    expected = ["Disease", "Number", *QUALITY_COLUMNS]
    absent = [c for c in expected if c not in df.columns]
    if absent:
        raise ValueError(f"质量表 sheet {sheet!r} 缺少列 {absent}，实际列为 {list(df.columns)}")

    df = df.dropna(subset=["Number"])
    out = pd.DataFrame({
        "n": df["Number"].astype(int),
        "disease_sheet": df["Disease"].astype(str).str.strip().str.upper(),
    })
    for src, dst in QUALITY_COLUMNS.items():
        values = df[src].astype(int)
        bad = sorted(set(values) - {0, 1})
        if bad:
            raise ValueError(f"质量表 sheet {sheet!r} 的 {src} 列出现 0/1 以外的值: {bad}")
        out[dst] = values.to_numpy()

    dup = out[out.duplicated("n", keep=False)]
    if not dup.empty:
        raise ValueError(f"质量表 sheet {sheet!r} 中序号重复: {sorted(dup['n'].unique())[:10]}")
    return out


def build_metadata(raw_dir: Path | None = None) -> pd.DataFrame:
    """
    生成元数据表（SPEC 3.3）

    Args:
        raw_dir: FIVES 原始数据根目录，默认 paths.raw_fives_dir()

    Returns:
        pd.DataFrame: 列顺序见 METADATA_COLUMNS，按 official_split、n 排序
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else paths.raw_fives_dir()
    data_root = paths.data_root()
    xlsx_path = raw_dir / QUALITY_FILE
    if not xlsx_path.exists():
        raise FileNotFoundError(f"找不到质量评分表: {xlsx_path}")

    parts = []
    for split in SPLITS:
        files = scan_split(raw_dir, split)
        quality = read_quality(xlsx_path, split)
        merged = files.merge(quality, on="n", how="outer", indicator=True)

        only_files = merged.loc[merged["_merge"] == "left_only", "n"].tolist()
        only_sheet = merged.loc[merged["_merge"] == "right_only", "n"].tolist()
        if only_files or only_sheet:
            raise ValueError(
                f"{split} 集合的文件与质量表对不上：只有文件的序号 {only_files[:10]}，"
                f"只在表里的序号 {only_sheet[:10]}"
            )
        conflict = merged[merged["disease"] != merged["disease_sheet"]]
        if not conflict.empty:
            pairs = list(zip(conflict["n"], conflict["disease"], conflict["disease_sheet"]))
            raise ValueError(f"{split} 集合中文件名与质量表的疾病不一致 (序号, 文件名, 表): {pairs[:10]}")
        parts.append(merged)

    df = pd.concat(parts, ignore_index=True)
    df["n"] = df["n"].astype(int)
    df["image_id"] = [make_image_id(s, n, d) for s, n, d in zip(df["official_split"], df["n"], df["disease"])]
    df["disease_name"] = df["disease"].map(DISEASE_NAMES)
    for col in QUALITY_COLUMNS.values():
        df[col] = df[col].astype(int)
    df["q_sum"] = df["q_illum"] + df["q_blur"] + df["q_contrast"]
    df["raw_image"] = [_relative_posix(p, data_root) for p in df["image_path"]]
    df["raw_label"] = [_relative_posix(p, data_root) for p in df["label_path"]]

    df["_split_order"] = df["official_split"].map({s: i for i, s in enumerate(SPLITS)})
    df = df.sort_values(["_split_order", "n"]).reset_index(drop=True)
    return df[METADATA_COLUMNS]


def check_metadata(df: pd.DataFrame, check_sizes: bool = True) -> list[str]:
    """
    检查元数据是否符合预期，返回问题列表（空列表表示合格）

    Args:
        df: build_metadata 的结果
        check_sizes: 是否读取 PNG 文件头检查尺寸是否为 2048×2048

    Returns:
        list[str]: 每个问题一句中文说明
    """
    problems = []
    if list(df.columns) != METADATA_COLUMNS:
        problems.append(f"列名或顺序与 SPEC 3.3 不一致: {list(df.columns)}")
    if df["image_id"].duplicated().any():
        problems.append(f"image_id 有重复: {df.loc[df['image_id'].duplicated(), 'image_id'].tolist()[:10]}")
    for split, expected in EXPECTED_COUNTS.items():
        actual = int((df["official_split"] == split).sum())
        if actual != expected:
            problems.append(f"{split} 集合应有 {expected} 张，实际 {actual} 张")
    if check_sizes:
        data_root = paths.data_root()
        for col in ("raw_image", "raw_label"):
            for image_id, rel in zip(df["image_id"], df[col]):
                size = png_size(data_root / rel)
                if size != EXPECTED_SIZE:
                    problems.append(f"{image_id} 的 {col} 尺寸为 {size}，不是 2048×2048")
    return problems


def count_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    每个集合的"疾病 × q_sum"计数表，用于 results/qc/metadata_counts.csv

    Args:
        df: 元数据表

    Returns:
        pd.DataFrame: 列 official_split, disease, q_sum_0..q_sum_3, total
    """
    table = (
        df.pivot_table(index=["official_split", "disease"], columns="q_sum",
                       values="image_id", aggfunc="count", fill_value=0)
        .reindex(columns=range(4), fill_value=0)
    )
    table.columns = [f"q_sum_{c}" for c in table.columns]
    table["total"] = table.sum(axis=1)
    table = table.reset_index()
    table["_split_order"] = table["official_split"].map({s: i for i, s in enumerate(SPLITS)})
    table = table.sort_values(["_split_order", "disease"]).drop(columns="_split_order")
    return table.reset_index(drop=True)


def metadata_path() -> Path:
    """返回 data/processed/metadata.csv 的路径"""
    return paths.processed_dir() / "metadata.csv"


def write_metadata(df: pd.DataFrame, path: Path | None = None) -> Path:
    """
    写出 metadata.csv（UTF-8，不带行号）

    Args:
        df: 元数据表
        path: 输出路径，默认 data/processed/metadata.csv

    Returns:
        Path: 实际写出的路径
    """
    path = Path(path) if path is not None else metadata_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def _relative_posix(path: Path, root: Path) -> str:
    """把路径写成相对 data_root 的正斜杠形式，保证不同电脑上 metadata.csv 完全一致"""
    try:
        return Path(path).relative_to(root).as_posix()
    except ValueError:
        return Path(path).as_posix()
