"""
色罩分析模块 — Mask Analyzer

从负片扫描图中检测 C-41 橙红色罩，计算各通道的补偿比例。

采样策略：
  A  → VLM 直接定位中性灰（VLM 已配置时的首选）
  B  → 边缘片基采样（VLM 失败/无有效结果时）
  C  → 全局灰世界假设（最终 fallback）
"""

from dataclasses import dataclass, field
import base64
import io
import json
import numpy as np
from PIL import Image
from .config_manager import validate_review_points
from .debug_log import diagnostic, event
from .point_review import ReviewError, review_points
from typing import Optional

from .cache import (
    build_photo_cache_key,
    cache_enabled,
    load_preprocessed_jpeg,
    store_preprocessed_jpeg,
)


# 预览图只用于 VLM 定位中性灰区域；返回的坐标会归一化，最终 RGB 仍在
# 原始全分辨率反相图上采样。因此无需保留原图细节：2048 边长足够判断
# 材质与位置，却能把缓存体积降到 4096/quality92 的数分之一。
PREVIEW_MAX_EDGE = 2048
PREVIEW_JPEG_QUALITY = 90
MAX_REFINEMENT_DELTA = 24  # 以 8 位计，预览和原图都限制每个通道的均值变化。
# 相对误差达到 3% 时，窗口的权重减半。平坦区域的质量系数最高为 1。
SAMPLE_ERROR_HALF_WEIGHT = 0.03


@dataclass
class MaskResult:
    """色罩分析结果"""
    method: str
    ref_r: float
    ref_g: float
    ref_b: float
    scale_r: float
    scale_g: float
    scale_b: float
    confidence: float
    detail: str = ""
    neutral_points: tuple[tuple[float, float], ...] = ()
    point_scales: tuple[tuple[float, float, float], ...] = ()
    point_confidences: tuple[Optional[float], ...] = ()
    point_weights: tuple[float, ...] = ()
    level_scales: Optional[tuple[float, float, float]] = None
    weighted_variant: Optional["MaskResult"] = field(default=None, repr=False)
    review_status: str = ""


def analyze_mask(image: np.ndarray, vlm_config: Optional[dict] = None) -> MaskResult:
    """分析图像色罩，返回补偿比例。

    image 是反相后的 RGB 图像（支持 8-bit 和 16-bit 数值范围）。
    """
    if vlm_config is not None:
        validate_review_points(vlm_config.get("review_points", False))

    # ── 策略 A: 预览图 → VLM 定位中性灰 ──
    if vlm_config and (vlm_config.get("api_key") or
                       (vlm_config.get("allow_keyless") and vlm_config.get("api_base"))):
        vlm_result = _vlm_find_neutral_gray(image, vlm_config)
        if vlm_result is not None:
            return vlm_result
        diagnostic("[MaskAnalyzer] VLM 无有效中性灰，回退到边缘片基")

    # ── 策略 B: 片基边缘采样（四条边择最均匀者） ──
    edge_result = _find_edge_reference(image)
    if edge_result is not None:
        edge_side, edge_mean = edge_result
        return _compute_from_ref(
            image, edge_mean, method="edge", confidence=0.95,
            detail=(f"片基{edge_side}侧均值 RGB="
                    f"({edge_mean[0]:.0f},{edge_mean[1]:.0f},{edge_mean[2]:.0f})"),
        )

    # ── 策略 C: 全局灰世界假设 ──
    global_mean = np.mean(image, axis=(0, 1))
    return _compute_from_ref(
        image, global_mean, method="global", confidence=0.5,
        detail=f"全局均值 RGB=({global_mean[0]:.0f},{global_mean[1]:.0f},{global_mean[2]:.0f})",
    )


def _reference_scales(ref_rgb):
    r, g, b = ref_rgb
    target = (r + g + b) / 3.0
    return tuple(target / value if value > 0 else 1.0 for value in ref_rgb)


def _compute_from_ref(
    image: np.ndarray,
    ref_rgb: np.ndarray,
    method: str,
    confidence: float,
    detail: str = "",
) -> MaskResult:
    """根据参考点 RGB 计算补偿比例。

    在反相空间中把参考点三个通道归一化到同一亮度。
    """
    ref_r, ref_g, ref_b = ref_rgb
    scale_r, scale_g, scale_b = _reference_scales(ref_rgb)

    return MaskResult(
        method=method,
        ref_r=ref_r,
        ref_g=ref_g,
        ref_b=ref_b,
        scale_r=scale_r,
        scale_g=scale_g,
        scale_b=scale_b,
        confidence=confidence,
        detail=detail,
    )


def _find_edge_reference(image: np.ndarray) -> Optional[tuple[str, np.ndarray]]:
    """在上、下、左、右四条边中寻找最均匀的片基候选。"""
    h, w = image.shape[:2]
    edge_width = max(int(w * 0.05), 20)
    edge_height = max(int(h * 0.05), 20)
    candidates = [
        ("左", image[:, :edge_width, :]),
        ("右", image[:, max(0, w - edge_width):, :]),
        ("上", image[:edge_height, :, :]),
        ("下", image[max(0, h - edge_height):, :, :]),
    ]

    max_val = 65535.0 if float(np.max(image)) > 255.0 else 255.0
    scored = []
    for side, region in candidates:
        normalized = region.astype(np.float32) / max_val * 255.0
        std = float(np.std(normalized, axis=(0, 1)).mean())
        scored.append((std, side, np.mean(region, axis=(0, 1))))

    std, side, mean = min(scored, key=lambda item: item[0])
    if std >= 30:
        return None
    return side, mean


def _region_confidence(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return score if 0.0 <= score <= 1.0 else None


def _reference_weights(confidences, errors):
    """缺失值用有效置信度均值补齐。全零时仅比较窗口质量。"""
    known = [c for c in confidences if c is not None]
    confidence = sum(known) / len(known) if known else 0.8
    quality = 1.0 / (1.0 + np.asarray(errors) / SAMPLE_ERROR_HALF_WEIGHT)
    scores = [confidence if c is None else c for c in confidences]
    weights = quality * scores if confidence > 0 else quality
    return confidence, weights / weights.sum()


def _neutral_gray_prompt(preview_mode: str, negative: bool) -> str:
    """描述模型实际看到的预览，选点标准和返回格式保持一致。"""
    if not negative:
        scan = "positive film scan"
        description = ("This positive scan has been preliminarily white-balanced and normalized."
                       if preview_mode == "heuristic" else "This positive scan has had no color correction.")
    elif preview_mode == "original":
        scan = "uninverted color-negative scan"
        description = ("This is the original negative with its orange mask. Brightness and colors are "
                       "reversed. Infer the original scene's materials, not neutral pixels in the negative.")
    elif preview_mode == "invert":
        scan = "already-inverted color-negative scan"
        description = ("Only inversion has been applied. Expect a strong color cast without "
                       "white balance or levels correction.")
    else:
        scan = "already-inverted color-negative scan"
        description = ("The supplied image has already been inverted from a color negative and has\n"
                       "been preliminarily white-balanced and normalized by an algorithm for viewing.")
    goal = "removing the film orange\nmask" if negative else "color correction"
    sample_source = "inverted image" if negative else "positive image"
    return f"""Analyze this {scan}.

Your task is to identify 1-3 regions in the depicted original scene that
are most likely neutral in color and suitable for {goal}. You are the PRIMARY reference selector; do not defer to an algorithm.

Prefer actual neutral materials or objects:
- gray concrete, gray walls, asphalt, gray pavement
- unpainted metal, neutral white or gray paper/card, neutral white signs
- other broad, evenly lit neutral-colored background surfaces

Do not use:
- blue sky, green vegetation, skin, colorful clothing
- red/orange brick or painted colored objects
- strong shadows, specular highlights, overexposed white areas
- narrow edges or areas contaminated by adjacent colors

{description}
Use this preview only to identify materials and locations. The program will
sample the final RGB reference from the original-resolution {sample_source}.
Return a normalized center
coordinate [x, y] for each region (0.0-1.0, left-to-right/top-to-bottom).
The program will sample at least a 3x3 neighborhood around each center from
the original-resolution image, so do not use a boundary, highlight, or tiny
detail as the center.

For each region, describe its material and approximate location. Give a
confidence from 0 to 1 that the material is neutral in the original scene
(1 = most certain), independent of how bright it is. Respond in JSON only:
{{"regions": [{{"description": "...", "location": "...",
"center": [x, y], "confidence": 0.0}}]}}

Return 1-3 credible regions. Return {{"regions": []}} only when no credible
    neutral reference exists."""


def _preview_jpeg(image: np.ndarray, config: dict) -> bytes:
    from .cast_detector import _encode_image_bytes

    return _encode_image_bytes(
        _prepare_vlm_preview(image, config),
        max_edge=PREVIEW_MAX_EDGE, quality=PREVIEW_JPEG_QUALITY,
    )


def _local_candidate(preview: np.ndarray, center: list) -> Optional[list]:
    """在预览的 16 px 圆内找平坦、近中性且与原点颜色相近的 13×13 窗口。"""
    scale = np.array(preview.shape[1::-1]) - 1
    origin = np.asarray(center, dtype=float)
    x, y = np.rint(origin * scale).astype(int)
    if min(x, y, scale[0] - x, scale[1] - y) < 6:
        return None

    def stats(cx, cy):
        tile = preview[cy-6:cy+7, cx-6:cx+7].astype(np.float32)
        mean = tile.mean(axis=(0, 1))
        return mean, tile.std(axis=(0, 1)).mean() + 0.15 * np.ptp(mean)

    base, score = stats(x, y)
    # 抑制微小收益引起的漂移。每通道均值变化最多 24 级，评分至少改善 10%。
    best_score = score * 0.90
    candidate = None
    for dy in range(-16, 17, 2):
        for dx in range(-16, 17, 2):
            distance = np.hypot(dx, dy)
            if not 0 < distance <= 16:
                continue
            cx, cy = x + dx, y + dy
            if min(cx, cy, scale[0] - cx, scale[1] - cy) < 6:
                continue
            mean, local_score = stats(cx, cy)
            local_score += 0.14 * distance
            if local_score < best_score and np.max(np.abs(mean - base)) <= MAX_REFINEMENT_DELTA:
                best_score = local_score
                candidate = (origin + [dx, dy] / scale).tolist()
    return candidate


@dataclass
class _ReferencePoint:
    region_index: int
    region: dict
    rgb: np.ndarray
    radius: int
    error: float

    @property
    def center(self):
        return list(map(float, self.region["center"]))

    @property
    def confidence(self):
        return _region_confidence(self.region.get("confidence"))


def _review_samples(image, config, jpeg, samples, sample_at, sample_range):
    """在预览坐标系内试采，始终基于复核前的原点计算位移和原图误差。"""
    with Image.open(io.BytesIO(jpeg)) as preview:
        size = preview.size
    scale = np.array(size) - 1
    if min(scale) <= 0:
        raise ReviewError("预览尺寸不足")

    def stats(point, sample):
        return dict(point=point, center=sample.center,
                    preview_xy=np.rint(sample.center * scale).astype(int).tolist(),
                    rgb=sample.rgb.tolist(), side=2 * sample.radius + 1, error=sample.error,
                    confidence=sample.confidence)

    points = [stats(i, sample) for i, sample in enumerate(samples, 1)]
    # 复核以初选的有效参考点为基准，防止试采移到另一参考点上。
    reserved = {_sample_pixel(image, sample.center) for sample in samples}
    measurements = {}
    assessments = {}
    candidates = {}

    def assess(point, pixel, center, trial):
        original = samples[point - 1]
        candidate = _ReferencePoint(original.region_index, dict(original.region, center=center), *trial)
        delta = float(np.max(np.abs(candidate.rgb - original.rgb))) * 255 / sample_range
        result = dict(stats(point, candidate), max_channel_delta_8bit=delta)
        if delta > MAX_REFINEMENT_DELTA:
            return dict(result, reason="color shift too large")
        if candidate.error >= original.error:
            return dict(result, reason="no error improvement")
        candidate_id = len(candidates) + 1
        candidates[candidate_id] = point, pixel, candidate
        return dict(result, candidate_id=candidate_id)

    def inspect(point, dx, dy):
        # 偏移以标注的整数像素为起点，避免半像素中心在连续偏移时被重复舍入。
        x, y = points[point - 1]["preview_xy"]
        center = (np.array([x + dx, y + dy]) / scale).tolist()
        pixel = _sample_pixel(image, center)
        if pixel is None:
            return {"reason": "outside sample bounds"}, False
        if pixel in reserved:
            return {"reason": "pixel already in use"}, False

        # 同一原图像素只测一次。不同参考点各自比较色差和误差，保留独立的确认编号。
        new_pixel = pixel not in measurements
        if new_pixel:
            measurements[pixel] = sample_at(center)
        trial = measurements[pixel]
        if trial is None:
            return {"reason": "outside sample bounds"}, False
        key = point, pixel
        if key not in assessments:
            assessments[key] = assess(point, pixel, center, trial)
        return assessments[key], new_pixel

    def conflicts(ids):
        selected = [candidates[i] for i in ids]
        return (len({point for point, _, _ in selected}) != len(ids)
                or len({pixel for _, pixel, _ in selected}) != len(ids))

    ids, turns = review_points(config, jpeg, size, points, inspect, conflicts)
    updated = samples.copy()
    for candidate_id in ids:
        point, _, candidate = candidates[candidate_id]
        updated[point - 1] = candidate
    return updated, len(ids), turns


def _vlm_find_neutral_gray(image: np.ndarray, vlm_config: dict) -> Optional[MaskResult]:
    """用 VLM 识别图中可能的中性灰区域，采样其 RGB 作为参考点。

    VLM 失败或没有返回有效区域时返回 None。
    """
    preview_mode = vlm_config.get("vlm_preview", "heuristic")
    negative = vlm_config.get("film_type", "negative") == "negative"
    try:
        use_cache = cache_enabled()
        photo_key = vlm_config.get("photo_key")
        if use_cache and not photo_key:
            # 直接调用时传入的是正像。还原负片的缓存须与直接使用正片的缓存区分。
            photo_key = build_photo_cache_key(
                image, film_type="inverted" if negative and preview_mode == "original" else "positive",
                levels_percentile=vlm_config.get("levels_percentile", 0.2),
                vlm_preview=preview_mode,
            )

        if "cached_preprocessed_jpeg" in vlm_config:
            cached_jpeg = vlm_config.get("cached_preprocessed_jpeg")
        else:
            cached_jpeg = (
                load_preprocessed_jpeg(photo_key) if use_cache else None
            )
            if cached_jpeg is not None:
                diagnostic("[MaskAnalyzer] 命中预处理缓存")

        jpeg_bytes = cached_jpeg
        if jpeg_bytes is None:
            jpeg_bytes = _preview_jpeg(image, vlm_config)
            if use_cache:
                stored = store_preprocessed_jpeg(photo_key, jpeg_bytes)
                if stored:
                    diagnostic("[MaskAnalyzer] 已写入预处理缓存")

        data = _request_vlm_json(
            api_base=vlm_config.get("api_base", ""),
            api_key=vlm_config.get("api_key", ""),
            model=vlm_config.get("model", "openai/gpt-4o-mini"),
            prompt=_neutral_gray_prompt(preview_mode, negative),
            image_b64=base64.b64encode(jpeg_bytes).decode("utf-8"),
            timeout=vlm_config.get("timeout", 30),
            reasoning_effort=vlm_config.get("reasoning_effort", "auto"),
        )
        regions = data.get("regions", [])
        event("regions", regions=regions, error_half_weight=SAMPLE_ERROR_HALF_WEIGHT)
        if not regions:
            diagnostic("[MaskAnalyzer] VLM 中性灰检测未返回有效区域")
            return None

        # 直接调用 analyze_mask 时也应用互斥规则，复核失败时仍保留初选坐标。
        review_enabled = vlm_config.get("review_points", False)
        search_preview = None
        if vlm_config.get("refine_points") and not review_enabled:
            # 各种模型输入共用相同的搜索基准，不改变发给模型的图像或缓存键。
            try:
                search_jpeg = (jpeg_bytes if preview_mode == "heuristic" else
                               _preview_jpeg(image, dict(vlm_config, vlm_preview="heuristic")))
                with Image.open(io.BytesIO(search_jpeg)) as preview:
                    search_preview = np.asarray(preview.convert("RGB"))
            except (OSError, ValueError) as exc:
                event("refinement_skipped", reason=str(exc))

        def sample_at(point):
            return _sample_neighborhood_adaptive(
                image, point,
                side_min=vlm_config.get("sample_side_min", 3),
                side_max=vlm_config.get("sample_side_max", 11),
            )

        measurements = []
        review_pixels = set()
        if search_preview is not None:
            # 预留所有原点，避免先处理的点占用后续点在复核失败时要保留的位置。
            reserved = {
                _sample_pixel(image, r["center"]) for r in regions
                if isinstance(r, dict) and isinstance(r.get("center"), list)
            }
        if search_preview is not None or review_enabled:
            sample_range = 1.0 if vlm_config.get("normalized_preview") else _image_max(image, vlm_config)

        for index, region in enumerate(regions, 1):
            if not isinstance(region, dict):
                event("rejected", region=index, reason="无效区域")
                continue
            center = region.get("center")
            if not isinstance(center, list) or len(center) != 2:
                event("rejected", region=index, reason="缺少有效中心坐标")
                continue
            # 同一原图像素只给第一个有效参考点编号，未完成复核时也不重复计权。
            review_pixel = _sample_pixel(image, center) if review_enabled else None
            if review_pixel in review_pixels:
                event("rejected", region=index, reason="重复的参考点像素", center_px=review_pixel)
                continue
            sample_res = sample_at(center)
            if sample_res is not None and search_preview is not None:
                candidate = _local_candidate(search_preview, center)
                trial = sample_at(candidate) if candidate is not None else None
                # 预览的色阶裁剪和 JPEG 压缩可能掩盖原图上的跨色块移动。
                pixel = _sample_pixel(image, candidate) if trial is not None else None
                conflict = pixel is not None and pixel in reserved
                delta = None
                if trial is not None:
                    delta = float(np.max(np.abs(trial[0] - sample_res[0]))) * 255 / sample_range
                accepted = (trial is not None and not conflict and delta <= MAX_REFINEMENT_DELTA
                            and trial[2] < sample_res[2])
                event("point_refinement", region=index, original=center, candidate=candidate,
                      original_error=sample_res[2], candidate_error=trial[2] if trial else None,
                      max_channel_delta_8bit=delta, pixel_conflict=conflict, accepted=accepted)
                if accepted:
                    reserved.add(pixel)
                    center = candidate
                    region = dict(region, center=center)
                    sample_res = trial
            if sample_res is not None:
                if review_pixel is not None:
                    review_pixels.add(review_pixel)
                measurements.append(_ReferencePoint(index, region, *sample_res))
            else:
                event("rejected", region=index, reason="坐标无效或采样窗口越界")

        if not measurements:
            diagnostic("[MaskAnalyzer] VLM 中性灰检测返回的区域缺少有效中心坐标")
            return None

        review_status = ""
        if review_enabled:
            try:
                measurements, moved, turns = _review_samples(
                    image, vlm_config, jpeg_bytes, measurements, sample_at, sample_range,
                )
                review_status = f"模型已确认 {len(measurements)} 个参考点，微调 {moved} 个，共复核 {turns} 轮"
                event("point_review", confirmed=True, moved=moved, turns=turns)
            except Exception as exc:
                reason = str(exc) if isinstance(exc, ReviewError) else "无法处理复核结果"
                review_status = f"模型复核未完成（{reason}），保留复核前的参考点"
                event("point_review", confirmed=False, reason=reason, error_type=type(exc).__name__)
            diagnostic(f"[MaskAnalyzer] {review_status}")

        for point, sample in enumerate(measurements, 1):
            side = 2 * sample.radius + 1
            event("sample", region=sample.region_index, point=point, center=sample.center,
                  side=side, rgb=sample.rgb.tolist(), error=sample.error, confidence=sample.confidence)
            diagnostic(f"[MaskAnalyzer] VLM中性灰窗口 radius={sample.radius} (side={side})")

        samples = [s.rgb for s in measurements]
        errors = [s.error for s in measurements]
        confidences = tuple(s.confidence for s in measurements)
        confidence, weights = _reference_weights(confidences, errors)
        equal_rgb = np.mean(samples, axis=0)
        mode = vlm_config.get("reference_weighting", "equal")
        descs = [s.region["description"] for s in measurements if isinstance(s.region.get("description"), str)]
        points = tuple(tuple(s.center) for s in measurements)
        scales = tuple(_reference_scales(sample) for sample in samples)

        def make_mask(rgb, point_weights):
            detail = f"VLM中性灰: {', '.join(descs)} RGB=({rgb[0]:.0f},{rgb[1]:.0f},{rgb[2]:.0f})"
            mask = _compute_from_ref(image, rgb, method="vlm_gray", confidence=confidence, detail=detail)
            mask.neutral_points = points
            mask.review_status = review_status
            mask.point_scales = scales
            mask.point_confidences = confidences
            mask.point_weights = tuple(map(float, point_weights))
            return mask

        result = make_mask(equal_rgb, [1 / len(samples)] * len(samples))
        if mode in ("weighted", "both") and not np.all(weights == weights[0]):
            rgb = np.average(samples, axis=0, weights=weights.astype(np.float32))
            weighted = make_mask(rgb, weights)
            weighted.level_scales = _reference_scales(equal_rgb)
            if mode == "weighted":
                return weighted
            result.weighted_variant = weighted
        return result

    except Exception as e:
        event("mask_error", error_type=type(e).__name__, error=str(e))
        diagnostic(f"[MaskAnalyzer] VLM 中性灰检测失败: {e}")
        return None


def _find_gray_pixels(img: np.ndarray) -> np.ndarray:
    """提取亮度适中、饱和度低的像素（可能是中性灰）。"""
    # 阈值定义在 0-255 空间；16-bit 输入必须先归一化，否则会被误判为过亮。
    max_val = 65535.0 if float(np.max(img)) > 255.0 else 255.0
    normalized = img.astype(np.float32) / max_val * 255.0
    gray = np.mean(normalized, axis=2)
    sat = (
        np.abs(normalized[:, :, 0] - gray)
        + np.abs(normalized[:, :, 1] - gray)
        + np.abs(normalized[:, :, 2] - gray)
    )
    brightness_mask = (gray > 30) & (gray < 220)
    sat_mask = (sat / 3) < 30
    return brightness_mask & sat_mask


def _request_vlm_json(**kwargs) -> dict:
    """调用 VLM 并解析 JSON；对瞬时失败重试一次。"""
    from .cast_detector import _call_vlm_api

    last_error = None
    for attempt in range(2):
        try:
            response = _call_vlm_api(**kwargs)
            data = json.loads(response)
            if not isinstance(data, dict):
                raise ValueError("VLM JSON 顶层不是对象")
            return data
        except Exception as exc:
            last_error = exc
            event("vlm_error", attempt=attempt + 1, retry=attempt == 0,
                  error_type=type(exc).__name__, error=str(exc))
            if attempt == 0:
                diagnostic(f"[MaskAnalyzer] VLM 响应无效，重试一次: {exc}")

    raise last_error


def _restore_vlm_rgb(rgb: np.ndarray, image_max: float) -> np.ndarray:
    """将 VLM 返回的 RGB 统一到输入图像的数值范围。"""
    values = np.asarray(rgb, dtype=float)
    if image_max > 255 and np.max(values) <= 255:
        return values / 255.0 * image_max
    return np.clip(values, 0, image_max)


def _image_max(image: np.ndarray, vlm_config: dict) -> float:
    max_val = vlm_config.get("max_val")
    if max_val is None:
        max_val = 65535.0 if image.dtype == np.uint16 or float(np.max(image)) > 255.0 else 255.0
    return max_val


def _prepare_vlm_preview(image: np.ndarray, vlm_config: dict) -> np.ndarray:
    """从全分辨率正像生成选点预览，始终保留正像用于实际取样。"""
    mode = vlm_config.get("vlm_preview", "heuristic")
    max_val = _image_max(image, vlm_config)
    if mode in ("invert", "original"):
        negative = vlm_config.get("film_type", "negative") == "negative"
        normalized = vlm_config.get("normalized_preview", False)
        event("preview", method=mode, max_edge=PREVIEW_MAX_EDGE, jpeg_quality=PREVIEW_JPEG_QUALITY,
              normalized_float=normalized)
        preview = image.astype(np.float32)
        if negative and mode == "original":
            # 只在预览副本上恢复负片扫描值。
            np.subtract(max_val, preview, out=preview)
        elif negative and normalized:
            # 引擎按 255 - x 反相，归一化负片预览需要 1 - x。
            preview -= max_val - 1.0
        if normalized:
            preview *= 255.0
            np.rint(preview, out=preview)
        elif max_val == 65535.0:
            preview /= 257.0
        np.clip(preview, 0, 255, out=preview)
        return preview.astype(np.uint8)

    algorithm_mask = _find_edge_reference(image)
    if algorithm_mask is None:
        global_mean = np.mean(image, axis=(0, 1))
        algorithm_result = _compute_from_ref(
            image, global_mean, method="global", confidence=0.5,
        )
    else:
        _side, edge_mean = algorithm_mask
        algorithm_result = _compute_from_ref(
            image, edge_mean, method="edge", confidence=0.95,
        )

    from .channel_comp import apply_channel_compensation
    from .auto_levels import auto_levels

    event("preview", method=algorithm_result.method, max_edge=PREVIEW_MAX_EDGE,
          jpeg_quality=PREVIEW_JPEG_QUALITY,
          scales=(algorithm_result.scale_r, algorithm_result.scale_g, algorithm_result.scale_b))
    preview = apply_channel_compensation(image, algorithm_result, max_val=max_val)
    preview = auto_levels(
        preview,
        percentile=vlm_config.get("levels_percentile", 0.2),
        max_val=max_val,
    )
    return np.clip(preview / max_val * 255.0, 0, 255).astype(np.uint8)


def _sample_pixel(image: np.ndarray, center: list) -> Optional[tuple[int, int]]:
    """取样和冲突检测共用同一套原图像素坐标。"""
    if len(center) != 2:
        return None
    try:
        x_norm, y_norm = float(center[0]), float(center[1])
    except (TypeError, ValueError):
        return None
    if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
        return None

    h, w = image.shape[:2]
    return round(x_norm * (w - 1)), round(y_norm * (h - 1))


def _sample_neighborhood(
    image: np.ndarray,
    center: list,
    radius: int = 1,
) -> Optional[np.ndarray]:
    """从原始图像按中心坐标采样至少 3x3 邻域均值。"""
    pixel = _sample_pixel(image, center)
    if pixel is None:
        return None
    x, y = pixel
    h, w = image.shape[:2]
    if x < radius or x >= w - radius or y < radius or y >= h - radius:
        return None
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    return np.mean(image[y0:y1, x0:x1, :], axis=(0, 1))


def _sample_neighborhood_adaptive(
    image: np.ndarray,
    center: list,
    side_min: int = 3,
    side_max: int = 11,
    block: int = 2,
) -> Optional[tuple[np.ndarray, int, float]]:
    """自适应采样：窗口边长限制在 [side_min, side_max]（只取奇数边长），
    在该范围内取"总误差(噪声+偏置)最小"的窗口均值。

    噪声项  rel_se  = sqrt(2) * σ / mean_ref / side   （σ 为各通道空间标准差的平均值）
    偏置项  bias    = 跨块每通道均值相对离散度的三通道平均 （代表窗口内低频非均匀，防单通道近 0 爆炸）
    总误差  tot     = sqrt(rel_se² + bias²)

    返回 (ref_rgb, 选中的半径 r, 总相对误差)；全部候选越界时返回 None。
    """
    pixel = _sample_pixel(image, center)
    if pixel is None:
        return None
    cx, cy = pixel
    h, w = image.shape[:2]

    best_tot: Optional[float] = None
    best_r: Optional[int] = None
    best_mean: Optional[np.ndarray] = None

    for side in range(side_min, side_max + 1, 2):  # 奇数边长
        r = (side - 1) // 2
        x0, x1 = cx - r, cx + r + 1
        y0, y1 = cy - r, cy + r + 1
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            continue  # 靠近边界，该边长不可用
        window = image[y0:y1, x0:x1, :]
        mean_rgb = window.mean(axis=(0, 1))

        # 子块覆盖整窗时，仍按通道统计空间波动，避免把色差计入噪声。
        if side <= block:
            sigma = float(window.std(axis=(0, 1)).mean())
            bias = 0.0
        else:
            # 步长为 1，覆盖末行和末列，3×3 窗口也能比较四个 2×2 子块。
            # 最后两维为块内空间坐标，通道间差异不参与噪声估计。
            blocks = np.lib.stride_tricks.sliding_window_view(window, (block, block), axis=(0, 1))
            sigma = float(blocks.std(axis=(-2, -1)).mean())
            block_means = blocks.mean(axis=(-2, -1))
            ch_ref = block_means.mean(axis=(0, 1))
            bias = float((block_means.std(axis=(0, 1)) / (np.abs(ch_ref) + 1e-9)).mean())

        mean_ref = float(np.mean(mean_rgb))
        rel_se = np.sqrt(2.0) * sigma / (mean_ref + 1e-9) / side
        tot = float(np.sqrt(rel_se ** 2 + bias ** 2))
        event("window", center_px=(cx, cy), side=side, relative_noise=rel_se, bias=bias, error=tot)

        if best_tot is None or tot < best_tot:
            best_tot, best_r, best_mean = tot, r, mean_rgb

    if best_mean is None:
        return None
    return best_mean, best_r, best_tot
