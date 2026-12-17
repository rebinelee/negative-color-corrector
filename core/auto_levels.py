"""
智能色阶模块 — Auto Levels

每通道独立做直方图拉伸，恢复对比度。
避免色罩去除后画面发灰。
"""

import numpy as np


def auto_levels(
    image: np.ndarray,
    percentile: float = 0.2,
    max_val: float = 255.0,
) -> np.ndarray:
    """每通道独立拉伸直方图

    对各通道：
        lo = percentile(channel, p)
        hi = percentile(channel, 100 - p)
        new = clamp((channel - lo) * max_val / (hi - lo), 0, max_val)

    Args:
        image: RGB 图像 (H, W, 3), float32
        percentile: 两侧裁剪百分位，默认 0.2%
        max_val: 像素最大值（255.0 或 65535.0）

    Returns:
        色阶拉伸后的图像 (H, W, 3), float32
    """
    return apply_levels(image, level_bounds(image, percentile), max_val)


def level_bounds(image: np.ndarray, percentile: float, *,
                 scales=None, max_val: float = 255.0) -> tuple:
    """计算每通道的黑白场。指定 scales 时，输入为补偿前的图像。"""
    h, w = image.shape[:2]
    total_pixels = h * w
    bounds = []

    for c in range(3):
        channel = image[:, :, c].astype(np.float32, copy=False)

        # 计算百分位值
        sorted_vals = np.sort(channel.flatten())
        lo_idx = max(0, int(total_pixels * percentile / 100.0))
        hi_idx = min(total_pixels - 1,
                     int(total_pixels * (100 - percentile) / 100.0))

        lo = sorted_vals[lo_idx]
        hi = sorted_vals[hi_idx]
        if scales is not None:
            # 正比例缩放和裁剪保持像素顺序，只需变换百分位上的两个值。
            lo, hi = np.clip(np.array([lo, hi]) * scales[c], 0, max_val)

        # 防止除零
        if hi - lo < 1:
            hi = lo + 1
        bounds.append((lo, hi))
    return tuple(bounds)


def apply_levels(image: np.ndarray, bounds: tuple, max_val: float) -> np.ndarray:
    result = image.astype(np.float32)
    for c, (lo, hi) in enumerate(bounds):
        channel = result[:, :, c]
        stretched = (channel - lo) * max_val / (hi - lo)
        result[:, :, c] = np.clip(stretched, 0, max_val)

    return result


def auto_levels_combined(
    image: np.ndarray,
    percentile: float = 0.2,
    max_val: float = 255.0,
) -> np.ndarray:
    """三通道统一拉伸（保留相对色彩关系）"""
    result = image.copy().astype(np.float32)
    h, w = result.shape[:2]
    total_pixels = h * w

    # 计算亮度通道
    luminance = 0.299 * result[:, :, 0] + 0.587 * result[:, :, 1] + 0.114 * result[:, :, 2]
    sorted_lum = np.sort(luminance.flatten())

    lo_idx = max(0, int(total_pixels * percentile / 100.0))
    hi_idx = min(total_pixels - 1,
                 int(total_pixels * (100 - percentile) / 100.0))

    lo = sorted_lum[lo_idx]
    hi = sorted_lum[hi_idx]

    if hi - lo < 1:
        hi = lo + 1

    for c in range(3):
        stretched = (result[:, :, c] - lo) * max_val / (hi - lo)
        result[:, :, c] = np.clip(stretched, 0, max_val)

    return result
