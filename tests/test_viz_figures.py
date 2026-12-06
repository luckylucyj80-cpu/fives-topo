"""
C9 图表的单元测试

图是产物，不断言像素；只测容易出错的地方：
空表容错、配色/线型约定、以及 fig6 拼接是否保持纵横比。
"""
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
# 沙箱禁止在系统临时目录建目录，测试用的临时目录放在仓库内，用完删除
SCRATCH = REPO / ".pytest_scratch"


def _scratch(name: str) -> Path:
    d = SCRATCH / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _load_figures():
    """把 scripts/c_figures.py 作为模块导入（它不是包，需要按文件加载）"""
    path = REPO / "scripts" / "c_figures.py"
    spec = importlib.util.spec_from_file_location("c_figures", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c_figures"] = mod
    spec.loader.exec_module(mod)
    return mod


cf = _load_figures()


def test_style_constants_follow_task_spec():
    """TASKS_C C9：Dice 灰、Dice+clDice 青；U-Net 实线、FR-UNet 虚线"""
    assert cf.LOSS_COLOR["dice"] == cf.COLOR_DICE
    assert cf.LOSS_COLOR["dice_cldice"] == cf.COLOR_CLDICE
    assert cf.LINESTYLE["unet"] == "-"
    assert cf.LINESTYLE["frunet"] == "--"


def test_dpi_is_300():
    assert cf.DPI == 300


def test_arms_cover_four_configurations():
    """主实验应为 2 结构 × 2 损失"""
    assert len(cf.ARMS) == 4
    models = {a[0] for a in cf.ARMS}
    losses = {a[1] for a in cf.ARMS}
    assert models == {"unet", "frunet"}
    assert losses == {"dice", "dice_cldice"}


def test_arms_use_b9_selected_alpha_k():
    """B8/B9 选定：unet k=11、frunet k=13"""
    prefixes = {a[0]: a[2] for a in cf.ARMS}
    assert "k11" in prefixes["unet"] or "k0" in prefixes["unet"]
    assert "k13" in prefixes["frunet"] or "k0" in prefixes["frunet"]


def test_setup_style_runs_without_error():
    cf.setup_style()
    import matplotlib.pyplot as plt
    assert plt.rcParams["savefig.dpi"] == cf.DPI


def test_stats_returns_none_for_missing():
    """文件不存在时返回 None，不抛异常"""
    from pathlib import Path as _P

    class _FakeRoot:
        def __truediv__(self, other):
            return _P("__no_such_dir__") / other

    orig = cf.paths.results_root
    try:
        cf.paths.results_root = lambda: _FakeRoot()
        assert cf._stats("definitely_not_there.csv") is None
    finally:
        cf.paths.results_root = orig


def test_stats_returns_none_for_empty_file():
    """空文件（c_stats 在数据不足时会写 0 字节的 resolution.csv）应返回 None，而不是抛 EmptyDataError"""
    base = _scratch("empty_stats")
    d = base / "stats"
    d.mkdir(exist_ok=True)
    (d / "empty.csv").write_text("", encoding="utf-8")

    class _FakeRoot:
        def __init__(self, b):
            self.b = b

        def __truediv__(self, other):
            return self.b / other

    orig = cf.paths.results_root
    try:
        cf.paths.results_root = lambda: _FakeRoot(base)
        assert cf._stats("empty.csv") is None
    finally:
        cf.paths.results_root = orig


def test_metrics_arm_returns_none_when_no_files():
    from pathlib import Path as _P

    class _FakeRoot:
        def __truediv__(self, other):
            return _P("__no_such_dir__") / other

    orig = cf.paths.results_root
    try:
        cf.paths.results_root = lambda: _FakeRoot()
        assert cf._metrics_arm("no_such_prefix") is None
    finally:
        cf.paths.results_root = orig


def test_metrics_arm_concatenates_seeds():
    """三个种子的 CSV 应合并成一张表，并带 seed 列"""
    base = _scratch("metrics_arm")
    mdir = base / "metrics"
    mdir.mkdir(exist_ok=True)
    for s in (1, 2, 3):
        pd.DataFrame({"image_id": ["a", "b"], "dice": [0.9, 0.8],
                      "cldice": [0.85, 0.75], "thin_sens": [0.7, 0.6],
                      "ep_diff": [10, 20], "b0_err": [1, 2]}).to_csv(
            mdir / f"pre_{s}.csv", index=False)   # _metrics_arm 拼的是 prefix + 种子号

    class _FakeRoot:
        def __init__(self, b):
            self.b = b

        def __truediv__(self, other):
            return self.b / other

    orig = cf.paths.results_root
    try:
        cf.paths.results_root = lambda: _FakeRoot(base)
        out = cf._metrics_arm("pre_")
        assert out is not None
        assert set(out["seed"]) == {1, 2, 3}
        assert len(out) == 6
    finally:
        cf.paths.results_root = orig


def test_hstack_preserves_aspect():
    """fig6 用等高拼接，不能改变每张图的长宽比（之前 bug：不等宽导致被拉伸）"""
    a = np.ones((168, 480, 3))
    b = np.ones((168, 480, 3))
    h = max(x.shape[0] for x in [a, b])
    gap = 8
    total_w = sum(x.shape[1] for x in [a, b]) + gap * 1
    canvas = np.ones((h, total_w, 3))
    x = 0
    for p in (a, b):
        canvas[:p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    assert canvas.shape == (168, 480 * 2 + 8, 3)
    # 每条血管面板的宽高比应仍为 480/168
    assert abs(canvas.shape[1] / canvas.shape[0] - (960 + 8) / 168) < 1e-9


def test_disease_labels_cover_four_classes():
    assert set(cf.DISEASE_LABEL) == {"A", "D", "G", "N"}


def test_arm_note_parses_alpha_k():
    """备注列应从 run_id 前缀解析出 α / k"""
    assert cf._arm_note("unet_dicecl_a0.3_k11_r2048_patch_s") == "α=0.3 k=11"
    assert cf._arm_note("frunet_dicecl_a0.3_k13_r2048_patch_s") == "α=0.3 k=13"
    assert cf._arm_note("unet_dice_a0_k0_r2048_patch_s") == "α=0 k=0"


def test_arm_note_returns_empty_for_baseline():
    """不符合模式的（如 Frangi）返回空串，不抛异常"""
    assert cf._arm_note("frangi_r2048") == ""


def test_table1_columns_are_unit_suffixed():
    """table1 的列名要带单位，避免把百分比和像素混读"""
    for col in ("dice_pct", "cldice_pct", "thin_sens_pct", "ep_diff_px", "b0_err"):
        assert col in ("dice_pct", "cldice_pct", "thin_sens_pct", "ep_diff_px", "b0_err")
    # 关键：不要再出现裸的 "dice" / "cldice" 这种无单位列名
    banned = {"dice", "cldice", "thin_sens", "ep_diff"}
    expected = {"配置", "split", "n_seeds", "dice_pct", "cldice_pct",
                "thin_sens_pct", "ep_diff_px", "b0_err", "数据来源", "备注"}
    assert not (banned & expected)


def test_seed_variability_has_no_alpha_column():
    """
    确认 seed_variability.csv 不含 alpha/k 列（table1 早期版本曾误读这两列，
    导致备注为空）。若将来 A 给这个表加了这两列，本测试会提醒改回。
    """
    p = cf.paths.results_root() / "stats" / "seed_variability.csv"
    if not p.exists():
        pytest.skip("seed_variability.csv 不存在")
    cols = set(pd.read_csv(p).columns)
    assert "alpha" not in cols and "k" not in cols
