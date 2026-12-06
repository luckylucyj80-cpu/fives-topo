"""
viz.overlays 的单元测试（任务 C6）

用合成掩码验证裁剪、配色和拼图，不依赖真实数据。
"""
import numpy as np

from fivestopo.viz.overlays import (COLOR_GT, COLOR_OVERLAP, COLOR_PRED, PATCH_SIZE,
                                    clamp_center, compose_case, crop_patch, overlay_rgb,
                                    to_rgb_gray)


def test_clamp_center_normal():
    """不贴边时窗口居中"""
    y0, x0 = clamp_center(100, 100, 40, (200, 200))
    assert (y0, x0) == (80, 80)


def test_clamp_center_top_left_edge():
    """贴左上角时窗口平移到 0，不缩小"""
    y0, x0 = clamp_center(2, 3, 40, (200, 200))
    assert (y0, x0) == (0, 0)


def test_clamp_center_bottom_right_edge():
    """贴右下角时窗口整体回移，保证仍在图内"""
    y0, x0 = clamp_center(199, 199, 40, (200, 200))
    assert y0 + 40 <= 200 and x0 + 40 <= 200


def test_crop_patch_shape():
    arr = np.zeros((300, 300), dtype=np.uint8)
    assert crop_patch(arr, 150, 150, 160).shape == (160, 160)


def test_crop_patch_edge_keeps_size():
    """贴边裁剪仍返回完整窗口（整体平移，不缩窗口）"""
    arr = np.zeros((300, 300), dtype=np.uint8)
    assert crop_patch(arr, 0, 0, 160).shape == (160, 160)


def test_crop_patch_small_image_pads():
    """图像小于窗口时补零到窗口大小"""
    arr = np.ones((50, 50), dtype=np.uint8)
    out = crop_patch(arr, 25, 25, 160)
    assert out.shape == (160, 160)
    assert out[0, 0] == 1 and out[-1, -1] == 0


def test_overlay_rgb_colors():
    """GT 绿、预测红、重叠黄"""
    gt = np.zeros((4, 4), dtype=bool)
    pred = np.zeros((4, 4), dtype=bool)
    gt[0, 0] = True                  # 只有 GT
    pred[1, 1] = True                # 只有预测
    gt[2, 2] = pred[2, 2] = True     # 重叠
    out = overlay_rgb(gt, pred)
    assert tuple(out[0, 0]) == tuple(COLOR_GT)
    assert tuple(out[1, 1]) == tuple(COLOR_PRED)
    assert tuple(out[2, 2]) == tuple(COLOR_OVERLAP)
    assert tuple(out[3, 3]) == (0, 0, 0)


def test_to_rgb_gray():
    img = np.full((5, 5), 128, dtype=np.uint8)
    out = to_rgb_gray(img)
    assert out.shape == (5, 5, 3)
    assert (out[:, :, 0] == 128).all()


def test_compose_case_shape():
    """三面板横拼，每块上方 8 像素色条"""
    img = np.zeros((400, 400), dtype=np.uint8)
    gt = np.zeros((400, 400), dtype=bool)
    pred = np.zeros((400, 400), dtype=bool)
    gt[200, 190:210] = True
    out = compose_case(img, gt, pred, 200, 200, size=PATCH_SIZE)
    assert out.shape == (PATCH_SIZE + 8, PATCH_SIZE * 3, 3)
    assert out.dtype == np.uint8


def test_compose_case_contains_gt_color():
    """GT 面板里应能找到 GT 绿色"""
    img = np.zeros((400, 400), dtype=np.uint8)
    gt = np.zeros((400, 400), dtype=bool)
    pred = np.zeros((400, 400), dtype=bool)
    gt[200, 190:210] = True
    out = compose_case(img, gt, pred, 200, 200, size=PATCH_SIZE)
    assert (out == COLOR_GT).all(axis=2).any()
