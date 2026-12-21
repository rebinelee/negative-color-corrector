"""
暖调控制模块 — Warmth Controller

色罩补偿后的画面通常会偏冷微蓝，需要加暖。

关键原则：
  ✅ 黄方向 = R↑ + G↑（红绿一起加 → 黄色调，自然）
  ❌ 品红方向 = R↑ + B↑（红蓝一起加 → 容易偏紫）
"""

from numbers import Real
from typing import Literal

import numpy as np

WarmthStyle = Literal["none", "natural", "kodak_gold", "fuji_superia", "cool"]


# 暖调预设 (R偏移, G偏移, B偏移) 百分比
_WARMTH_PRESETS = {
    "none":         (0.00,  0.00,  0.00),  # 无色偏，最自然的颜色
    "natural":     (0.04,  0.02, -0.06),   # 自然暖调
    "kodak_gold":  (0.06,  0.03, -0.08),   # Kodak Gold 风格
    "fuji_superia": (0.03, 0.01, -0.05),   # Fuji Superia 风格
    "cool":        (0.00,  0.00,  0.02),   # 冷调
}


def validate_warmth(style: str, strength: float, enabled: bool = True) -> None:
    """配置文件、引擎和直接调用共用同一套暖调参数检查。"""
    if not isinstance(enabled, bool):
        raise ValueError("correction.warmth_enabled 必须是 true 或 false")
    if not isinstance(style, str) or style not in _WARMTH_PRESETS:
        raise ValueError(f"correction.warmth_style 必须是 {'、'.join(_WARMTH_PRESETS)} 之一")
    if isinstance(strength, bool) or not isinstance(strength, Real) or not 0 <= strength <= 2:
        raise ValueError("correction.warmth_strength 必须是 0 到 2 之间的有限数值")


def apply_warmth(
    image: np.ndarray,
    style: WarmthStyle = "natural",
    strength: float = 1.0,
    max_val: float = 255.0,
) -> np.ndarray:
    """对校色后图像应用暖调调整

    Args:
        image: RGB 图像 (H, W, 3), float32
        style: 暖调风格
        strength: 强度系数 0.0（无效果）~ 2.0，默认 1.0
        max_val: 像素最大值（255.0 或 65535.0）

    Returns:
        暖调调整后图像
    """
    validate_warmth(style, strength)
    if style == "none" or strength == 0:
        return image.astype(np.float32)

    gains = [1.0 + offset * float(strength) for offset in _WARMTH_PRESETS[style]]
    result = np.multiply(image, gains, dtype=np.float32)
    return np.clip(result, 0, max_val, out=result)


def get_warmth_presets() -> list[dict]:
    """返回暖调预设列表（供 UI 使用）"""
    return [
        {"id": "none",          "label": "无色偏",         "emoji": "⚪"},
        {"id": "natural",      "label": "自然暖调",       "emoji": "🌅"},
        {"id": "kodak_gold",   "label": "Kodak Gold",     "emoji": "🟡"},
        {"id": "fuji_superia", "label": "Fuji Superia",   "emoji": "🟢"},
        {"id": "cool",         "label": "冷调",           "emoji": "❄️"},
    ]
