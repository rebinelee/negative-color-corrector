"""
校色引擎主入口 — Engine

整合所有模块：
  反相 → 色罩分析 → 通道补偿 → 智能色阶 → 偏色检测与修正 → 暖调控制
"""

from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Iterator, Literal, Optional
import numpy as np
from .debug_log import diagnostic, event, record_result

from .config_manager import DebugConfig, validate_review_points
from .invert import invert
from .mask_analyzer import analyze_mask, MaskResult
from .channel_comp import apply_channel_compensation, manual_compensation
from .auto_levels import level_bounds, apply_levels
from .warmth import apply_warmth, validate_warmth, WarmthStyle
from .cast_detector import CAST_AXES, DetectorFactory, CastDetector, CastResult
from .cache import (
    build_photo_cache_key,
    cache_enabled,
    load_preprocessed_jpeg,
)


MAX_FEEDBACK_ITERATIONS = 10
MAX_FEEDBACK_ADJUSTMENT = 0.03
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
    debug: DebugConfig = field(default_factory=DebugConfig)
    review_points: bool = False

    def __post_init__(self):
        validate_warmth(self.warmth_style, self.warmth_strength, self.warmth_enabled)
        validate_review_points(self.review_points)
        self.max_iterations = max(0, min(self.max_iterations, MAX_FEEDBACK_ITERATIONS))
        # 导出命名、日志和引擎共用本次生效的设置，保留调用方的原始 Debug 配置。
        if self.review_points and self.debug.refine_points:
            self.debug = replace(self.debug, refine_points=False)

    @property
    def effective_warmth_style(self) -> WarmthStyle:
        """实际叠加的风格。只有显式风格 none 会同时关闭偏色检测。"""
        if not self.warmth_enabled or self.warmth_strength == 0:
            return "none"
        return self.warmth_style


@dataclass
class CorrectionResult:
    """校色结果"""
    image: np.ndarray           # 校色后的 RGB 图像
    mask_info: MaskResult       # 色罩分析信息
    iterations: int             # AI反馈迭代次数
    final_cast: Optional[CastResult]  # 叠加风格前的末次检测值，未独立检测时为 None
    warm_style: str             # 使用的暖调风格
    detector_warning: str = ""  # 检测器回退警告（非空表示降级）
    bit_depth: int = 8          # 输出位深（8 或 16）
    point_luts: tuple[np.ndarray, ...] = field(default=(), repr=False)
    cast_source: Literal["self", "shared_equal", "skipped"] = "self"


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
            CorrectionResult。both 时返回等权主结果，导出两版用 correct_outputs。
        """
        return next(self.correct_outputs(image, point_previews=point_previews))[1]

    def correct_outputs(
        self, image: np.ndarray, *, point_previews: bool = False,
        preview_before_warmth: Optional[Callable[[np.ndarray, int], None]] = None,
    ) -> Iterator[tuple[str, CorrectionResult]]:
        """逐个返回导出模式与结果。指定回调时，综合缩图和单点 LUT 都留给前端叠加风格。

        回调只读访问纠偏后的 float32 像素及其位深。两版相同时复用同一份缩图。
        """
        mode = self.config.debug.effective_weighting
        vlm_preview = self.config.debug.effective_vlm_preview
        refine_points = self.config.debug.enabled and self.config.debug.refine_points
        # 检测输入位深，保持在原始范围处理
        float_max = image.max() if np.issubdtype(image.dtype, np.floating) else None
        if image.dtype == np.uint16 or (image.dtype == np.float32 and float_max > 255):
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
                vlm_preview=vlm_preview,
            )
            cached_preprocessed_jpeg = load_preprocessed_jpeg(photo_key)
            if cached_preprocessed_jpeg is not None:
                diagnostic(f"[Engine] 命中 VLM 预览缓存（{vlm_preview}）")

        # 反相后无法可靠推断输入范围。即使命中预览缓存，原图色差复核也需要此范围。
        normalized_preview = bool(
            use_vlm_mask and (refine_points or self.config.review_points
                              or (cached_preprocessed_jpeg is None and vlm_preview != "heuristic"))
            and float_max is not None and float_max <= 1 and image.min() >= 0
        )
        event("preprocess", bit_depth=bit_depth, inverted=self.config.film_type == "negative",
              vlm_enabled=use_vlm_mask, vlm_preview=vlm_preview, cache_enabled=cache_enabled(),
              cache_key=photo_key, cache_hit=cached_preprocessed_jpeg is not None)
        img = image.astype(np.float32)
        del image

        # ── Step 1: 反相（仅负片） ──
        if self.config.film_type == "negative":
            img = invert(img, max_val=max_val)
            diagnostic("[Engine] 反相完成")
        else:
            diagnostic("[Engine] 正片模式，跳过反相")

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
                "film_type": self.config.film_type,
                "max_val": max_val,
                "normalized_preview": normalized_preview,
                "vlm_preview": vlm_preview,
                "photo_key": photo_key,
                "cached_preprocessed_jpeg": cached_preprocessed_jpeg,
                "reference_weighting": mode,
                "refine_points": refine_points,
                "review_points": self.config.review_points,
            }
        mask_info = analyze_mask(img, vlm_config=vlm_cfg)
        diagnostic(f"[Engine] 色罩分析: {mask_info}")
        comparison_input = img if mask_info.weighted_variant is not None else None

        # ── Step 3: 通道补偿 ──
        # 固定等权参考的黑白场，否则逐通道拉伸会抵消加权产生的增益变化。
        bounds = None
        if mask_info.level_scales is not None:
            bounds = level_bounds(img, self.config.levels_percentile,
                                  scales=mask_info.level_scales, max_val=max_val)
        img = apply_channel_compensation(img, mask_info, max_val=max_val)
        diagnostic(f"[Engine] 通道补偿完成: "
              f"R×{mask_info.scale_r:.3f} "
              f"G×{mask_info.scale_g:.3f} "
              f"B×{mask_info.scale_b:.3f}")

        # ── Step 4: 智能色阶 ──
        if bounds is None:
            bounds = level_bounds(img, self.config.levels_percentile)
        event("levels", bounds_rgb=bounds, percentile=self.config.levels_percentile,
              scales=mask_info.level_scales or (mask_info.scale_r, mask_info.scale_g, mask_info.scale_b))
        img = apply_levels(img, bounds, max_val)
        diagnostic("[Engine] 智能色阶完成")

        # ── Step 5: 在未叠加风格的图像上纠偏，避免检测器抵消用户选定的色调 ──
        adjustments = []
        if self.config.warmth_style == "none" or self.config.max_iterations == 0:
            reason = "warmth_style=none" if self.config.warmth_style == "none" else "max_iterations=0"
            diagnostic(f"[Engine] {reason}，跳过偏色检测")
            final_cast = None
            iters = 0
        else:
            detector = self._get_detector()
            event("detector", backend=detector.name(), warning=self._detector_warning)
            is_heuristic = detector.name() == "heuristic"

            try:
                if is_heuristic:
                    img, final_cast, iters = self._heuristic_feedback(
                        detector, img, max_val, adjustments)
                else:
                    img, final_cast = self._vlm_single_shot(
                        detector, img, max_val, adjustments)
                    iters = 1
            except RuntimeError as e:
                raise RuntimeError(
                    f"偏色检测失败: {e}\n"
                    f"请检查 API Key、网络连接或模型名称是否正确"
                ) from e

        applied_warmth_style = self.config.effective_warmth_style
        event("feedback", iterations=iters, adjustments_rgb=adjustments, warmth=applied_warmth_style,
              shared=mode == "both" and iters > 0)

        # ── Step 6: 最后叠加风格，再量化到原始位深 ──
        if preview_before_warmth is not None:
            preview_before_warmth(img, bit_depth)
        img = self._apply_style(img, max_val)
        event("warmth", style=applied_warmth_style, strength=self.config.warmth_strength)
        diagnostic(f"[Engine] 实际叠加风格: {applied_warmth_style}")
        output = img.astype(np.uint16 if bit_depth == 16 else np.uint8)
        del img

        point_luts = ()
        if point_previews and 1 < len(mask_info.point_scales) <= MAX_POINT_PREVIEWS:
            point_luts = self._point_luts(mask_info.point_scales, bounds, adjustments, bit_depth,
                                          apply_style=preview_before_warmth is None)

        result = CorrectionResult(
            image=output,
            mask_info=mask_info,
            iterations=iters,
            final_cast=final_cast,
            warm_style=applied_warmth_style,
            detector_warning=self._detector_warning,
            bit_depth=bit_depth,
            point_luts=point_luts,
            cast_source="self" if iters else "skipped",
        )
        if mode != "both":
            record_result(mode, result)
            yield mode, result
            return

        variant = mask_info.weighted_variant
        if variant is None:
            diagnostic("[Engine] 无需差异加权，两版使用相同的校色结果")
        record_result("equal", result)
        yield "equal", result
        if variant is not None:
            diagnostic(f"[Engine] 加权色罩分析: {variant}")
            compensated = apply_channel_compensation(comparison_input, variant, max_val=max_val)
            del comparison_input
            weighted = self._replay_feedback(compensated, bounds, adjustments, max_val)
            del compensated
            if preview_before_warmth is not None:
                preview_before_warmth(weighted, bit_depth)
            weighted = self._apply_style(weighted, max_val)
            output = weighted.astype(output.dtype)
            del weighted
        # 即使两版像素相同，也不能把等权检测结论当作加权版独立测得的结果。
        alternate = replace(result, mask_info=variant or mask_info, image=output,
                            iterations=0, final_cast=None,
                            cast_source="shared_equal" if iters else "skipped")
        del output, result
        record_result("weighted", alternate)
        yield "weighted", alternate

    def _point_luts(self, scales, bounds, adjustments, bit_depth, *, apply_style=True):
        """固定综合结果的色阶、偏色反馈和暖调，仅替换采样点的通道补偿。

        后续操作均逐通道进行，处理一条灰阶即可覆盖所有输入值。
        """
        max_val = float(2**bit_depth - 1)
        ramp = np.arange(2**bit_depth, dtype=np.float32)
        if self.config.film_type == "negative":
            ramp = invert(ramp, max_val)
        ramp = np.repeat(ramp[:, None], 3, axis=1)[None, :, :]
        curves = np.concatenate([manual_compensation(ramp, *rgb, max_val=max_val) for rgb in scales])
        curves = self._replay_feedback(curves, bounds, adjustments, max_val)
        if apply_style:
            curves = self._apply_style(curves, max_val)
        if bit_depth == 16:
            curves /= 256
        return tuple(curves.astype(np.uint8))

    def _replay_feedback(self, pixels, bounds, adjustments, max_val):
        """单点预览和加权对照版按原顺序重放色阶和各轮反馈。"""
        curves = apply_levels(pixels, bounds, max_val)
        for rgb in adjustments:
            curves = manual_compensation(curves, *rgb, max_val=max_val)
        return curves

    def _apply_style(self, pixels, max_val):
        style = self.config.effective_warmth_style
        if style == "none":
            return pixels
        return apply_warmth(pixels, style, self.config.warmth_strength, max_val)

    def _heuristic_feedback(self, detector: CastDetector,
                            img_out: np.ndarray, max_val: float, adjustments: list):
        """启发式检测器的迭代反馈"""
        final_cast = None
        accum_r, accum_g, accum_b = 1.0, 1.0, 1.0
        prev_cast = ""
        iters = 0

        for i in range(self.config.max_iterations):
            # 检测器需要 0-255 输入
            detect_input = np.clip(img_out / max_val * 255, 0, 255).astype(np.uint8)
            cast = detector.detect(detect_input)
            iters = i + 1
            event("cast", iteration=iters, detection=asdict(cast))

            final_cast = cast
            if not cast.needs_correction(self.config.cast_threshold):
                diagnostic(f"[Engine] 偏色检测 OK (迭代 {i+1})")
                break

            direction_pairs = {
                "warm": ["cool", "blue", "cyan"],
                "cyan": ["warm"],
                "cool": ["warm", "yellow"],
                "yellow": ["blue", "cool"],
                "blue": ["yellow", "warm"],
                "magenta": ["green"],
                "green": ["magenta"],
            }
            if prev_cast in direction_pairs.get(cast.cast_type, []):
                diagnostic(f"[Engine] 方向翻转 ({prev_cast}→{cast.cast_type})，已收敛")
                break
            prev_cast = cast.cast_type

            damping = max(0.97 ** i, 0.3)
            img_out, adj_r, adj_g, adj_b = self._adjust_img(
                img_out, cast, damping, max_val=max_val)
            adjustments.append((adj_r, adj_g, adj_b))
            accum_r *= adj_r
            accum_g *= adj_g
            accum_b *= adj_b
            diagnostic(f"[Engine] 迭代 {i+1}: 检测到 {cast.cast_type} "
                  f"(severity={cast.severity:.3f}) "
                  f"累计调整 R={accum_r:.4f} G={accum_g:.4f} B={accum_b:.4f}")

        return img_out, final_cast, iters

    def _vlm_single_shot(self, detector: CastDetector,
                         img_out: np.ndarray, max_val: float, adjustments: list):
        """VLM 单次修正"""
        # 检测器需要 0-255 输入
        detect_input = np.clip(img_out / max_val * 255, 0, 255).astype(np.uint8)
        cast = detector.detect(detect_input)
        event("cast", iteration=1, detection=asdict(cast))

        if not cast.needs_correction(self.config.cast_threshold):
            diagnostic(f"[Engine] VLM 偏色检测 OK (severity={cast.severity:.3f})")
            if cast.detail:
                diagnostic(f"[Engine] VLM detail: {cast.detail}")
            return img_out, cast

        img_out, *rgb = self._adjust_img(img_out, cast, max_val=max_val)
        adjustments.append(rgb)
        diagnostic(f"[Engine] VLM 检测到 {cast.cast_type} (severity={cast.severity:.3f})，"
                   f"单次修正 R={rgb[0]:.4f} G={rgb[1]:.4f} B={rgb[2]:.4f}")
        if cast.detail:
            diagnostic(f"[Engine] VLM detail: {cast.detail}")

        # 单次修正没有复测，保留实测值，不给输出图虚构中性分数。
        detail = "VLM 单次修正，未复测"
        if cast.detail:
            detail += f" · {cast.detail}"
        return img_out, replace(cast, detail=detail)

    def _adjust_img(self, img: np.ndarray,
                    cast: CastResult,
                    damping: float = 1.0,
                    max_val: float = 255.0) -> tuple:
        """沿偏色的反方向微调，各通道单次增益变化不超过 3%。"""
        step = MAX_FEEDBACK_ADJUSTMENT * min(1.0, max(0.0, cast.severity * damping))
        rgb = tuple(1.0 - step * offset for offset in CAST_AXES[cast.cast_type])
        return manual_compensation(img, *rgb, max_val=max_val), *rgb
