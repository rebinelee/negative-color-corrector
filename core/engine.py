"""
校色引擎主入口 — Engine

整合所有模块：
  反相 → 色罩分析 → 通道补偿 → 智能色阶 → 暖调控制 → AI检测(闭环)
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from PIL import Image

from .invert import invert
from .mask_analyzer import analyze_mask, MaskResult
from .channel_comp import apply_channel_compensation, manual_compensation
from .auto_levels import level_bounds, apply_levels
from .warmth import apply_warmth, WarmthStyle
from .cast_detector import DetectorFactory, CastDetector, CastResult
from .cache import (
    build_photo_cache_key,
    cache_enabled,
    load_preprocessed_jpeg,
)


MAX_FEEDBACK_ITERATIONS = 10
# VLM 约定返回 1–3 个点。仅限制预览查找表的分配，综合校色仍使用全部有效点。
MAX_POINT_PREVIEWS = 3


@dataclass
class CorrectionConfig:
    """校色参数配置"""
    film_type: str = "negative"        # "negative" | "positive"
    warmth_style: WarmthStyle = "natural"
    warmth_strength: float = 1.0       # 0.0 (不暖) ~ 2.0 (超暖)
    warmth_enabled: bool = False       # 默认关闭暖调叠加
    levels_percentile: float = 0.2     # 色阶裁剪百分位
    max_iterations: int = MAX_FEEDBACK_ITERATIONS
    cast_threshold: float = 0.15       # 偏色容忍度 (低于此值视为OK)
    detector_mode: str = "auto"        # "heuristic" | "onnx" | "vlm_api" | "auto"
    # VLM 色罩分析和偏色检测共用的 API 配置
    vlm_api_key: str = field(default="", repr=False)
    vlm_api_base: str = ""
    vlm_model: str = "openai/gpt-4o-mini"
    vlm_reasoning_effort: str = "auto"
    vlm_allow_keyless: bool = False
    vlm_timeout: int = 30

    def __post_init__(self):
        self.max_iterations = max(0, min(self.max_iterations, MAX_FEEDBACK_ITERATIONS))


@dataclass
class CorrectionResult:
    """校色结果"""
    image: np.ndarray           # 校色后的 RGB 图像
    mask_info: MaskResult       # 色罩分析信息
    iterations: int             # AI反馈迭代次数
    final_cast: CastResult      # 最终偏色检测结果
    warm_style: str             # 使用的暖调风格
    detector_warning: str = ""  # 检测器回退警告（非空表示降级）
    bit_depth: int = 8          # 输出位深（8 或 16）
    point_luts: tuple[np.ndarray, ...] = field(default=(), repr=False)


class Engine:
    """校色引擎"""

    def __init__(self, config: CorrectionConfig = None):
        self.config = config or CorrectionConfig()
        self.detector: Optional[CastDetector] = None
        self._detector_warning: str = ""

    def _get_detector(self) -> CastDetector:
        """延迟初始化偏色检测器"""
        if self.detector is None:
            self.detector, self._detector_warning = DetectorFactory.create({
                "detector_mode": self.config.detector_mode,
                "vlm_api_key": self.config.vlm_api_key,
                "vlm_api_base": self.config.vlm_api_base,
                "vlm_model": self.config.vlm_model,
                "vlm_timeout": self.config.vlm_timeout,
                "vlm_reasoning_effort": self.config.vlm_reasoning_effort,
            })
        return self.detector

    def correct(self, image: np.ndarray, *, point_previews: bool = False) -> CorrectionResult:
        """
        执行完整校色流程。

        参数:
            image: RGB 图像 (H, W, 3), uint8 0-255 或 uint16 0-65535
            point_previews: 为 Web 单点预览生成从原始像素到 8 位的查找表

        返回:
            CorrectionResult
        """
        # 检测输入位深，保持在原始范围处理
        if image.dtype == np.uint16 or (image.dtype == np.float32 and image.max() > 255):
            max_val = 65535.0
            bit_depth = 16
        else:
            max_val = 255.0
            bit_depth = 8

        # 预处理缓存按照片内容命中，必须在反相前查询。
        photo_key = None
        cached_preprocessed_jpeg = None
        use_vlm_mask = bool(self.config.vlm_api_key) or (
            self.config.vlm_allow_keyless and bool(self.config.vlm_api_base)
        )
        if use_vlm_mask and cache_enabled():
            photo_key = build_photo_cache_key(
                image, film_type=self.config.film_type,
                levels_percentile=self.config.levels_percentile,
            )
            cached_preprocessed_jpeg = load_preprocessed_jpeg(photo_key)
            if cached_preprocessed_jpeg is not None:
                print("[Engine] 命中预处理缓存"
                      "（仅复用 VLM 预览；稍后仍反相用于最终全分辨率校色）")

        img = image.astype(np.float32)
        h, w = img.shape[:2]

        # ── Step 1: 反相（仅负片） ──
        if self.config.film_type == "negative":
            img = invert(img, max_val=max_val)
            print("[Engine] 反相完成")
        else:
            print("[Engine] 正片模式，跳过反相")

        # ── Step 2: 色罩分析 ──
        vlm_cfg = None
        if use_vlm_mask:
            vlm_cfg = {
                "api_base": self.config.vlm_api_base,
                "api_key": self.config.vlm_api_key,
                "allow_keyless": self.config.vlm_allow_keyless,
                "model": self.config.vlm_model,
                "timeout": self.config.vlm_timeout,
                "reasoning_effort": self.config.vlm_reasoning_effort,
                "levels_percentile": self.config.levels_percentile,
                "photo_key": photo_key,
                "cached_preprocessed_jpeg": cached_preprocessed_jpeg,
            }
        mask_info = analyze_mask(img, vlm_config=vlm_cfg)
        print(f"[Engine] 色罩分析: {mask_info}")

        # ── Step 3: 通道补偿 ──
        img = apply_channel_compensation(img, mask_info, max_val=max_val)
        print(f"[Engine] 通道补偿完成: "
              f"R×{mask_info.scale_r:.3f} "
              f"G×{mask_info.scale_g:.3f} "
              f"B×{mask_info.scale_b:.3f}")

        # ── Step 4: 智能色阶 ──
        bounds = level_bounds(img, self.config.levels_percentile)
        img = apply_levels(img, bounds, max_val)
        print("[Engine] 智能色阶完成")

        # ── Step 5: 暖调控制 ──
        if self.config.warmth_enabled:
            img = apply_warmth(img, style=self.config.warmth_style,
                               strength=self.config.warmth_strength,
                               max_val=max_val)
            applied_warmth_style = self.config.warmth_style
            print(f"[Engine] 暖调完成: {applied_warmth_style}")
        else:
            applied_warmth_style = "none"
            print("[Engine] 暖调已禁用（warmth_enabled=false）")

        # ── Step 6: AI 偏色检测 + 修正（仅 -w none 以外时） ──
        img_out = img.copy()
        adjustments = []

        if self.config.warmth_style == "none":
            # none 模式跳过偏色修正：暖调不叠，校色引擎已足够中性
            print("[Engine] warm_style=none，跳过偏色检测")
            final_cast = CastResult("ok", 0, 0, 1.0)
            iters = 0
        else:
            detector = self._get_detector()
            is_heuristic = detector.name() == "heuristic"

            try:
                if is_heuristic:
                    img_out, final_cast, iters = self._heuristic_feedback(
                        detector, img_out, max_val, adjustments)
                else:
                    img_out, final_cast = self._vlm_single_shot(
                        detector, img_out, max_val, adjustments)
                    iters = 1
            except RuntimeError as e:
                raise RuntimeError(
                    f"偏色检测失败: {e}\n"
                    f"请检查 API Key、网络连接或模型名称是否正确"
                ) from e

        # 输出到原始位深
        if bit_depth == 16:
            output = np.clip(img_out, 0, 65535).astype(np.uint16)
        else:
            output = np.clip(img_out, 0, 255).astype(np.uint8)

        point_luts = ()
        if point_previews and 1 < len(mask_info.point_scales) <= MAX_POINT_PREVIEWS:
            point_luts = self._point_luts(mask_info.point_scales, bounds, adjustments, bit_depth)

        return CorrectionResult(
            image=output,
            mask_info=mask_info,
            iterations=iters,
            final_cast=final_cast,
            warm_style=applied_warmth_style,
            detector_warning=self._detector_warning,
            bit_depth=bit_depth,
            point_luts=point_luts,
        )

    def _point_luts(self, scales, bounds, adjustments, bit_depth):
        """固定综合结果的色阶、暖调及反馈，仅替换采样点的通道补偿。

        后续操作均逐通道进行，处理一条灰阶即可覆盖所有输入值。
        """
        max_val = float(2**bit_depth - 1)
        ramp = np.arange(2**bit_depth, dtype=np.float32)
        if self.config.film_type == "negative":
            ramp = invert(ramp, max_val)
        ramp = np.repeat(ramp[:, None], 3, axis=1)[None, :, :]
        curves = np.concatenate([manual_compensation(ramp, *rgb, max_val=max_val) for rgb in scales])
        curves = apply_levels(curves, bounds, max_val)
        if self.config.warmth_enabled:
            curves = apply_warmth(curves, self.config.warmth_style,
                                  self.config.warmth_strength, max_val)
        for rgb in adjustments:
            curves = manual_compensation(curves, *rgb, max_val=max_val)
        if bit_depth == 16:
            curves /= 256
        return tuple(curves.astype(np.uint8))

    def _heuristic_feedback(self, detector: CastDetector,
                            img_out: np.ndarray, max_val: float, adjustments: list):
        """启发式检测器的迭代反馈"""
        final_cast = CastResult("ok", 0, 0, 1.0)
        accum_r, accum_g, accum_b = 1.0, 1.0, 1.0
        prev_cast = ""
        iters = 0

        for i in range(self.config.max_iterations):
            # 检测器需要 0-255 输入
            detect_input = np.clip(img_out / max_val * 255, 0, 255).astype(np.uint8)
            cast = detector.detect(detect_input)
            iters = i + 1

            final_cast = cast
            if cast.cast_type == "ok" or cast.severity < self.config.cast_threshold:
                print(f"[Engine] 偏色检测 OK (迭代 {i+1})")
                break

            direction_pairs = {
                "warm": ["cool", "blue"],
                "cool": ["warm", "yellow"],
                "yellow": ["blue", "cool"],
                "blue": ["yellow", "warm"],
                "magenta": ["green"],
                "green": ["magenta"],
            }
            if prev_cast in direction_pairs.get(cast.cast_type, []):
                print(f"[Engine] 方向翻转 ({prev_cast}→{cast.cast_type})，已收敛")
                break
            prev_cast = cast.cast_type

            damping = max(0.97 ** i, 0.3)
            img_out, adj_r, adj_g, adj_b = self._adjust_img(
                img_out, cast, damping, max_val=max_val)
            adjustments.append((adj_r, adj_g, adj_b))
            accum_r *= adj_r
            accum_g *= adj_g
            accum_b *= adj_b
            print(f"[Engine] 迭代 {i+1}: 检测到 {cast.cast_type} "
                  f"(severity={cast.severity:.3f}) "
                  f"累计调整 R={accum_r:.4f} G={accum_g:.4f} B={accum_b:.4f}")

        return img_out, final_cast, iters

    def _vlm_single_shot(self, detector: CastDetector,
                         img_out: np.ndarray, max_val: float, adjustments: list):
        """VLM 单次修正"""
        # 检测器需要 0-255 输入
        detect_input = np.clip(img_out / max_val * 255, 0, 255).astype(np.uint8)
        cast = detector.detect(detect_input)

        if cast.cast_type == "ok" or cast.severity < self.config.cast_threshold:
            print(f"[Engine] VLM 偏色检测 OK (severity={cast.severity:.3f})")
            if cast.detail:
                print(f"[Engine] VLM detail: {cast.detail}")
            return img_out, cast

        print(f"[Engine] VLM 检测到 {cast.cast_type} (severity={cast.severity:.3f})，"
              f"一次性修正 {cast.severity*0.15:.1%}")
        if cast.detail:
            print(f"[Engine] VLM detail: {cast.detail}")

        img_out, *rgb = self._adjust_img(img_out, cast, damping=1.0,
                                         scale=0.15, max_val=max_val)
        adjustments.append(rgb)

        return img_out, CastResult(
            cast_type=cast.cast_type,
            severity=0,
            confidence=1,
            neutral_score=0.85,
            detail=f"VLM 单次修正: {cast.cast_type}({cast.severity:.2f})"
        )

    def _adjust_img(self, img: np.ndarray,
                    cast: CastResult,
                    damping: float = 1.0,
                    scale: float = 0.04,
                    max_val: float = 255.0) -> tuple:
        """根据偏色检测结果微调通道比例"""
        result = img.copy().astype(np.float32)
        magnitude = 1.0 + cast.severity * scale * damping

        adjustments = {
            "blue":     (1.004, 1.004, 1/magnitude),
            "cyan":     (1.004, 1.000, 1/magnitude),
            "green":    (1.004, 1/magnitude, 1.004),
            "yellow":   (0.998, 1.000, magnitude),
            "magenta":  (1.000, magnitude, 1.000),
            "warm":     (0.998, 1.000, magnitude),
            "cool":     (1.004, 1.000, 1/magnitude),
        }

        adj_r, adj_g, adj_b = adjustments.get(cast.cast_type, (1, 1, 1))
        result[:,:,0] *= adj_r
        result[:,:,1] *= adj_g
        result[:,:,2] *= adj_b

        return np.clip(result, 0, max_val), adj_r, adj_g, adj_b
