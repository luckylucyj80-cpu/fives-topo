"""
视野（FOV）掩码（任务 A2，SPEC 3.5）
红通道 > 5 → 最大连通域 → 填洞 → 向内腐蚀

为什么不用 Otsu（2026-11-03 在全部 800 张图上核实）：很多图中心亮、边缘暗，
Otsu 会把亮的中心和暗的边缘分开，FOV 只剩正常面积的一半左右，GT 血管最多 45% 落在 FOV 外。
FIVES 背景是纯黑（红通道 ≤ 4），固定阈值 5 在全部图像上 FOV 面积都在 0.73–0.80 之间。
"""
import cv2
import numpy as np
from scipy import ndimage

RED_THRESHOLD = 5
# FOV 面积占全图比例的合理范围，超出时在质检表中标出
AREA_FRAC_RANGE = (0.6, 0.9)
# 图像边框宽度：FIVES 有 23 张标注在纯黑背景上沿图像边缘画了线（标注瑕疵）；
# 另有 97 张眼底贴到图像边缘，那里的 GT 是真血管。两者都落在最外 3 行/列内
BORDER_PX = 3


def make_fov(rgb: np.ndarray, erode_px: int = 5) -> np.ndarray:
    """
    由彩色眼底图生成 FOV 掩码

    Args:
        rgb: uint8 [H, W, 3]，RGB 顺序
        erode_px: 向内腐蚀的圆盘半径（像素）

    Returns:
        np.ndarray: bool [H, W]
    """
    fov, _ = make_fov_with_info(rgb, erode_px)
    return fov


def make_fov_with_info(rgb: np.ndarray, erode_px: int = 5) -> tuple[np.ndarray, dict]:
    """
    生成 FOV 掩码，并返回面积比例和是否在合理范围内，供质检记录

    Args:
        rgb: uint8 [H, W, 3]，RGB 顺序
        erode_px: 向内腐蚀的圆盘半径（像素）

    Returns:
        tuple[np.ndarray, dict]: (bool [H, W], {"area_frac": float, "area_ok": bool})
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"需要 RGB 图像 [H,W,3]，实际形状 {rgb.shape}")
    fov = _clean(rgb[..., 0] > RED_THRESHOLD, erode_px)
    area = float(fov.mean())
    lo, hi = AREA_FRAC_RANGE
    return fov, {"area_frac": area, "area_ok": lo <= area <= hi}


def _clean(mask: np.ndarray, erode_px: int) -> np.ndarray:
    """保留最大连通域、填洞、腐蚀"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, dtype=bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = ndimage.binary_fill_holes(labels == largest)
    if erode_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        mask = cv2.erode(mask.astype(np.uint8), kernel) > 0
    return mask


def border_band(shape: tuple[int, int], width: int = BORDER_PX) -> np.ndarray:
    """图像最外 width 行/列为 True 的掩码"""
    band = np.zeros(shape, dtype=bool)
    band[:width, :] = band[-width:, :] = True
    band[:, :width] = band[:, -width:] = True
    return band


def gt_outside_fraction(label: np.ndarray, fov: np.ndarray, ignore_border: int = BORDER_PX) -> float:
    """
    GT 血管像素落在 FOV 外的比例（质检用，应 < 0.5%）。图像边框上的标注瑕疵不计入。

    Args:
        label: bool [H, W] 血管标注
        fov: bool [H, W]
        ignore_border: 忽略图像最外多少行/列；0 表示不忽略

    Returns:
        float: 0–1；没有血管像素时返回 0
    """
    if ignore_border > 0:
        label = label & ~border_band(label.shape, ignore_border)
    total = int(label.sum())
    if total == 0:
        return 0.0
    return float((label & ~fov).sum()) / total


def gt_border_pixels(label: np.ndarray, fov: np.ndarray | None = None, width: int = BORDER_PX) -> int:
    """
    GT 在图像边框上的像素数

    FIVES 中有两种情况：一是眼底贴到图像边缘，边框上是真血管（在 FOV 内）；
    二是在纯黑背景上沿图像边缘画了线，是标注瑕疵（在 FOV 外）。

    Args:
        label: bool [H, W] 血管标注
        fov: 给出时只计 FOV 外的部分，即标注瑕疵；None 时计边框上的全部 GT 像素
        width: 边框宽度

    Returns:
        int: 像素数
    """
    on_border = label & border_band(label.shape, width)
    if fov is not None:
        on_border &= ~fov
    return int(on_border.sum())


def overlay_gray(rgb: np.ndarray, fov: np.ndarray, size: int = 512) -> np.ndarray:
    """
    质检叠加图：红通道灰度图上用白线画出 FOV 边界，缩小到 size×size

    Args:
        rgb: uint8 [H, W, 3]
        fov: bool [H, W]
        size: 输出边长

    Returns:
        np.ndarray: uint8 [size, size]
    """
    gray = cv2.resize(rgb[..., 0], (size, size), interpolation=cv2.INTER_AREA)
    small = cv2.resize(fov.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = gray.copy()
    cv2.drawContours(out, contours, -1, 255, 2)
    return out
