"""测试 FIVES 元数据整理（任务 A1）"""
import numpy as np
import pandas as pd
import pytest

from fivestopo.common import io
from fivestopo.data import metadata


def _make_raw(root, files, sheets, label_dir_names=None):
    """
    在 root/raw/FIVES 下造一份迷你 FIVES

    files: {"train": ["1_A", ...], "test": [...]}
    sheets: {"Train": [(disease, n, ic, blur, lc), ...], "Test": [...]}
    """
    raw = root / "raw" / "FIVES"
    label_dir_names = label_dir_names or {}
    img = np.zeros((8, 8), dtype=np.uint8)
    for split, stems in files.items():
        for stem in stems:
            io.write_gray(raw / split / "Original" / f"{stem}.png", img)
            io.write_gray(raw / split / label_dir_names.get(split, "Ground truth") / f"{stem}.png", img)
    with pd.ExcelWriter(raw / "Quality Assessment.xlsx", engine="openpyxl") as writer:
        for name, rows in sheets.items():
            pd.DataFrame(rows, columns=["Disease", "Number", "IC", "Blur", "LC"]).to_excel(
                writer, sheet_name=name, index=False)
    return raw


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("FIVESTOPO_DATA", str(tmp_path))
    return tmp_path


def test_make_image_id():
    assert metadata.make_image_id("train", 12, "d") == "train_012_D"
    assert metadata.make_image_id("test", 7, "N") == "test_007_N"


def test_build_metadata_basic(data_root):
    """正常情况：生成正确的 image_id、质量分、相对路径；忽略 Thumbs.db；兼容标注目录大小写"""
    raw = _make_raw(
        data_root,
        files={"train": ["1_A", "2_N"], "test": ["1_D"]},
        sheets={"Train": [("A", 1, 1, 0, 1), ("N", 2, 1, 1, 1)], "Test": [("D", 1, 0, 0, 1)]},
        label_dir_names={"test": "Ground Truth"},
    )
    (raw / "train" / "Original" / "Thumbs.db").write_bytes(b"junk")

    df = metadata.build_metadata(raw)

    assert list(df.columns) == metadata.METADATA_COLUMNS
    assert df["image_id"].tolist() == ["train_001_A", "train_002_N", "test_001_D"]
    row = df.set_index("image_id").loc["train_001_A"]
    assert (row["q_illum"], row["q_blur"], row["q_contrast"], row["q_sum"]) == (1, 0, 1, 2)
    assert row["disease_name"] == "AMD"
    assert row["raw_image"] == "raw/FIVES/train/Original/1_A.png"
    assert df.set_index("image_id").loc["test_001_D", "raw_label"] == "raw/FIVES/test/Ground Truth/1_D.png"


def test_disease_conflict_raises(data_root):
    """质量表里的疾病与文件名后缀不一致时报错"""
    raw = _make_raw(
        data_root,
        files={"train": ["1_A"], "test": ["1_D"]},
        sheets={"Train": [("G", 1, 1, 1, 1)], "Test": [("D", 1, 1, 1, 1)]},
    )
    with pytest.raises(ValueError, match="疾病不一致"):
        metadata.build_metadata(raw)


def test_missing_label_raises(data_root):
    """原图缺少对应标注时报错"""
    raw = _make_raw(
        data_root,
        files={"train": ["1_A"], "test": ["1_D"]},
        sheets={"Train": [("A", 1, 1, 1, 1)], "Test": [("D", 1, 1, 1, 1)]},
    )
    (raw / "train" / "Ground truth" / "1_A.png").unlink()
    with pytest.raises(FileNotFoundError, match="没有对应标注"):
        metadata.build_metadata(raw)


def test_sheet_and_files_mismatch_raises(data_root):
    """文件和质量表的序号对不上时报错"""
    raw = _make_raw(
        data_root,
        files={"train": ["1_A", "2_A"], "test": ["1_D"]},
        sheets={"Train": [("A", 1, 1, 1, 1)], "Test": [("D", 1, 1, 1, 1)]},
    )
    with pytest.raises(ValueError, match="对不上"):
        metadata.build_metadata(raw)


def test_check_metadata_reports_counts_and_sizes(data_root):
    """迷你数据集数量不是 600/200、尺寸不是 2048，检查函数应列出问题"""
    raw = _make_raw(
        data_root,
        files={"train": ["1_A"], "test": ["1_D"]},
        sheets={"Train": [("A", 1, 1, 1, 1)], "Test": [("D", 1, 1, 1, 1)]},
    )
    df = metadata.build_metadata(raw)
    problems = metadata.check_metadata(df)
    assert any("应有 600 张" in p for p in problems)
    assert any("不是 2048×2048" in p for p in problems)
    assert metadata.check_metadata(df, check_sizes=False) == [p for p in problems if "2048×2048" not in p]


def test_count_table(data_root):
    raw = _make_raw(
        data_root,
        files={"train": ["1_A", "2_A"], "test": ["1_D"]},
        sheets={"Train": [("A", 1, 1, 1, 1), ("A", 2, 0, 1, 1)], "Test": [("D", 1, 1, 1, 1)]},
    )
    table = metadata.count_table(metadata.build_metadata(raw))
    train_a = table[(table["official_split"] == "train") & (table["disease"] == "A")].iloc[0]
    assert (train_a["q_sum_2"], train_a["q_sum_3"], train_a["total"]) == (1, 1, 2)
    assert table["official_split"].tolist() == ["train", "test"]


def test_png_size(tmp_path):
    p = tmp_path / "x.png"
    io.write_gray(p, np.zeros((5, 7), dtype=np.uint8))
    assert metadata.png_size(p) == (7, 5)


def test_write_metadata_roundtrip(data_root):
    raw = _make_raw(
        data_root,
        files={"train": ["1_A"], "test": ["1_D"]},
        sheets={"Train": [("A", 1, 1, 1, 1)], "Test": [("D", 1, 1, 1, 1)]},
    )
    df = metadata.build_metadata(raw)
    path = metadata.write_metadata(df)
    assert path == data_root / "processed" / "metadata.csv"
    back = pd.read_csv(path)
    assert back["image_id"].tolist() == df["image_id"].tolist()
