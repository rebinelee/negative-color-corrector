"""Web 端批处理。原始像素只经共用读写模块与 Engine，缩略图仅用于显示。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, sleep
from typing import NamedTuple
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import ConfigManager, Engine
from core.debug_log import debug_session, redact_text
from core.engine import MAX_POINT_PREVIEWS
from core.image_io import (
    BATCH_LIMIT, IMAGE_EXTENSIONS, load_image_with_dtype, normalize_output_filename, reserve_output_paths,
    read_rgb, save_image,
)
from core.pipeline import PipelineOptions, build_correction_config


POINT_PREVIEW_DTYPES = (np.uint8, np.uint16)


@dataclass(frozen=True)
class Upload:
    path: str
    size: int | None
    # 同次提交的失败回显不再额外等待，下一次提交会重新计时。
    deadline: float = field(default_factory=lambda: monotonic() + 30)

    def __fspath__(self):
        return self.path


def _ready_path(path):
    # Windows 上重复上传时，Gradio 可能先返回缓存路径，再在后台覆盖同名文件。
    if not isinstance(path, Upload):
        return path
    source = Path(path)
    while path.size is not None:
        try:
            if source.stat().st_size == path.size:
                break
        except FileNotFoundError:
            pass
        if monotonic() >= path.deadline:
            raise TimeoutError(f"{source.name} 上传缓存未写入完整，请稍后重试。")
        sleep(0.05)
    return path.path


class PreviewPair(NamedTuple):
    source: str
    target: str
    points: tuple[tuple[float, float], ...]
    point_luts: tuple[np.ndarray, ...]
    combined_preview: str


@dataclass
class BatchDownloads:
    """本批次的下载信息，即使没有成功导出的图片也要保留日志和命名配置。"""
    logs: list[str] = field(default_factory=list)
    debug_suffix: str = ""


def _thumbnail(pixels: np.ndarray) -> Image.Image:
    if pixels.dtype == np.uint16:
        pixels = np.right_shift(pixels, 8, out=np.empty(pixels.shape, dtype=np.uint8))
    image = Image.fromarray(pixels.astype(np.uint8, copy=False))
    image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    return image


def preview(path: str | Upload) -> Image.Image:
    return _thumbnail(read_rgb(_ready_path(path)))


def _point_thumbnail(pixels, lut):
    # 先查表再缩图，保留 16 位索引和高光裁剪。三个通道互不依赖。
    def channel(c):
        return _thumbnail(lut[pixels[:, :, c], c])

    with ThreadPoolExecutor(max_workers=3) as pool:
        return Image.merge("RGB", list(pool.map(channel, range(3))))


def compare_previews(pair: PreviewPair, point: int = 0):
    """0 显示综合校色预览，1 起按原图标号切换参考点。"""
    before, after = PointPreviews(pair).images(point)
    return before, after if after is not None else preview(pair.combined_preview)


def _save_preview(image, path):
    # 写入中断时不让下一次点击命中半张图。
    temp = path.with_suffix(".tmp")
    try:
        image.save(temp, format="PNG", compress_level=1)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class PointPreviews:
    """仅为当前选中的图片保留一张未标记缩图，已展示过的 PNG 由 Gradio 管理。"""

    def __init__(self, pair: PreviewPair):
        self.pair = pair
        self.original = None
        self.last_selection = 0

    def point_at(self, position):
        """按 Gradio 返回的原图预览像素坐标，查找命中的标注。"""
        if not self.pair.point_luts:
            return None
        if self.original is None:
            # 切回缓存图片时没有内存缩图，只读取同尺寸综合预览的 PNG 文件头。
            with Image.open(self.pair.combined_preview) as image:
                size = image.size
        else:
            size = self.original.size
        return _marker_at(size, self.pair.points, position)

    def images(self, point):
        """生成标记图和单点结果。综合结果已存在，交由调用方直接复用。"""
        pixels = read_rgb(self.pair.source)
        if self.original is None:
            self.original = _thumbnail(pixels)
        corrected = None
        if pixels.dtype in POINT_PREVIEW_DTYPES and point and 1 <= point <= len(self.pair.point_luts):
            corrected = _point_thumbnail(pixels, self.pair.point_luts[point - 1])
        else:
            point = 0
        if not self.pair.points:
            return self.original, corrected
        marked = self.original.copy()
        _mark_neutral_points(marked, self.pair.points, point)
        return marked, corrected

    def render(self, point=0):
        # 多点综合预览按图片序号和导出模式分别缓存。
        combined = Path(self.pair.combined_preview)
        before = combined.with_suffix(f".source-{point}.png")
        after = combined.with_suffix(f".point-{point}.png") if point else combined
        if before.is_file() and after.is_file():
            return str(before), str(after)

        marked, corrected = self.images(point)
        if corrected is None:
            after = combined
            _save_preview(marked, before)
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                left = pool.submit(_save_preview, marked, before)
                _save_preview(corrected, after)
                left.result()
        return str(before), str(after)


def _marker_layout(size, points):
    """绘制和点击检测共用位置，尤其是避开边界或其他采样点的编号。"""
    w, h = size
    centers = [(round(x * (w - 1)), round(y * (h - 1))) for x, y in points]
    radius = max(6, round(max(w, h) / 48))
    labels = []
    if len(centers) > 1:
        for x, y in centers:
            candidates = [
                (min(w - radius - 1, max(radius, x + dx * radius)),
                 min(h - radius - 1, max(radius, y + dy * radius)))
                for dx, dy in ((2, -2), (-2, -2), (2, 2), (-2, 2))
            ]
            def clearance(pos):
                return min((pos[0] - a)**2 + (pos[1] - b)**2 for a, b in centers + labels)

            labels.append(max(candidates, key=clearance))
    return centers, labels, radius, max(1, radius // 8)


def _marker_at(size, points, position):
    if not isinstance(position, (list, tuple)) or len(position) != 2:
        return None
    if not all(isinstance(v, int) and 0 <= v < limit for v, limit in zip(position, size)):
        return None
    px, py = position
    layout = _marker_layout(size, points)
    # 将落点平移到单像素画布，按显示顺序绘制点号。重叠时以最后可见的笔画为准。
    pixel = Image.new("I", (1, 1))
    _draw_markers(pixel, layout, hit_at=position)
    visible = pixel.getpixel((0, 0))
    if visible:
        return visible

    # 没有点到笔画时，才按最近的圆心或连线扩大响应范围。
    centers, labels, radius, _ = layout
    padding = []
    lines = []
    for i, ((x, y), (a, b)) in enumerate(zip(centers, labels), 1):
        padding.append(((px - x)**2 + (py - y)**2, i))
        dx, dy = a - x, b - y
        length2 = dx*dx + dy*dy
        dot = (px-x)*dx + (py-y)*dy
        if 0 < dot < length2:
            lines.append((((px-x)*dy - (py-y)*dx)**2 / length2, i))
    for distances, tolerance in ((padding, radius), (lines, radius / 3)):
        if distances:
            distance2, number = min(distances)
            if distance2 <= tolerance**2:
                return number
    return None


def _mark_neutral_points(image, points, selected=0):
    """按 VLM 返回顺序标注，编号放在采样中心旁边。"""
    _draw_markers(image, _marker_layout(image.size, points), selected)


def _draw_markers(image, layout, selected=0, hit_at=None):
    """预览用颜色绘制，点击检测用所属点号绘制相同的图形。"""
    draw = ImageDraw.Draw(image)
    centers, labels, radius, stroke = layout
    if hit_at is not None:
        px, py = hit_at
        centers = [(x - px, y - py) for x, y in centers]
        labels = [(x - px, y - py) for x, y in labels]
        colors = range(1, len(centers) + 1)
    else:
        colors = ["#ffcf40" if i == selected else "#38f5ff" for i in range(1, len(centers) + 1)]
    if labels:
        if hit_at is None:
            font = ImageFont.load_default(size=round(radius * 1.4))
        for number, ((x, y), (a, b)) in enumerate(zip(centers, labels), 1):
            color = colors[number - 1]
            draw.line((x, y, a, b), fill=color, width=stroke)
            draw.ellipse((a-radius, b-radius, a+radius, b+radius),
                         fill=color if hit_at is not None or number == selected else "black",
                         outline=color, width=stroke)
            if hit_at is None:
                draw.text((a, b), str(number), font=font, anchor="mm",
                          fill="black" if number == selected else "white")
    for (x, y), marker in zip(centers, colors):
        border = marker if hit_at is not None else "black"
        for r, color in ((radius // 2 + stroke, border), (radius // 2, marker)):
            draw.ellipse((x-r, y-r, x+r, y+r), outline=color, width=stroke)


def package_outputs(outputs: list[str], debug_suffix: str = "") -> str:
    """打包本批的图片和日志，保留各文件供单独下载。"""
    archive = Path(outputs[0]).with_name(f"校色结果{debug_suffix}.zip")
    try:
        with ZipFile(archive, "w") as bundle:
            for path in outputs:
                bundle.write(path, arcname=Path(path).name)
    except OSError:
        archive.unlink(missing_ok=True)
        raise
    return str(archive)


def _report(result, config) -> str:
    mask = result.mask_info
    cast = result.final_cast
    warmth = (f"{result.warm_style} × {config.warmth_strength:g}"
              if result.warm_style != "none" else "未叠加")
    lines = [
        f"{result.bit_depth} 位 · 色罩 {mask.method} · 暖调 {warmth}",
        f"通道补偿  R × {mask.scale_r:.3f}   G × {mask.scale_g:.3f}   B × {mask.scale_b:.3f}",
    ]
    if mask.neutral_points:
        lines.append(f"原图标出 {len(mask.neutral_points)} 个 VLM 中性灰采样点。")
        if 1 <= len(mask.point_weights) <= MAX_POINT_PREVIEWS:
            for i, (score, weight) in enumerate(zip(mask.point_confidences, mask.point_weights), 1):
                label = f"{score:.2f}" if score is not None else "未提供"
                lines.append(f"参考点 {i} · 置信度 {label} · 综合权重 {weight:.1%}")
        if len(mask.neutral_points) > MAX_POINT_PREVIEWS:
            lines.append(f"有效点超过 {MAX_POINT_PREVIEWS} 个，仅提供综合预览。全部有效点均已参与校色。")
    if (config.vlm_api_key or config.vlm_allow_keyless) and mask.method != "vlm_gray":
        lines.append("模型未能定位中性灰，色罩分析已回退到本地算法。")
    if result.cast_source == "shared_equal":
        lines.append("加权版沿用等权版的偏色反馈，未独立检测。")
    elif config.warmth_style == "none":
        lines.append("风格为「无色偏」，已跳过偏色检测。")
    elif result.iterations == 0 or cast is None:
        lines.append("迭代次数为 0，已跳过偏色检测。")
    else:
        note = "末次检测值，先纠偏再叠加暖调" if result.warm_style != "none" else "末次检测值"
        lines.append(f"偏色检测 {result.iterations} 次 · {cast.cast_type} · 程度 {cast.severity:.3f}（{note}）")
        if cast.detail:
            lines.append(str(cast.detail))
    if result.detector_warning:
        lines.append(result.detector_warning)
    return "\n".join(lines)


def correct_files(paths, options: PipelineOptions, cache_dir, filename="", progress=None, *,
                  downloads: BatchDownloads | None = None, live_warmth=False):
    """返回每张图的原路径、导出路径、中性灰坐标及批次报告。"""
    if not paths:
        return [], "请先上传图片。"
    if len(paths) > BATCH_LIMIT:
        return [], f"一次最多处理 {BATCH_LIMIT} 张图片，已选择 {len(paths)} 张。"
    if filename and len(paths) > 1:
        return [], "导出文件名仅适用于单张图片，批量处理请留空。"

    try:
        if filename:
            filename = normalize_output_filename(filename, paths[0])
            if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("导出文件名请使用支持的图片扩展名")
        config, warning = build_correction_config(ConfigManager(), options)
    except (OSError, ValueError, TypeError) as exc:
        return [], f"无法开始校色。{exc}"

    pairs = []
    film = "负片" if config.film_type == "negative" else "正片"
    reports = [f"{film} · 色阶裁剪 {config.levels_percentile:g}% · 检测模式 {config.detector_mode}"]
    debug = config.debug
    if downloads is not None:
        downloads.debug_suffix = debug.file_suffix
    if debug.enabled:
        reports.append(f"Debug 开启 · 参考点 {debug.reference_weighting} · VLM 预览 {debug.vlm_preview}")
        if debug.refine_points:
            reports.append("参考点局部优化开启（16 px + 原图复核）")
        if debug.reference_weighting == "both":
            reports.append("两版共用中性灰参考点和色阶。")
    completed = 0
    if warning:
        reports.append(warning)
    if config.vlm_api_key or config.vlm_allow_keyless:
        service = urlsplit(config.vlm_api_base).netloc
        reports.append(f"模型 {config.vlm_model} · {service} · 思考强度 {config.vlm_reasoning_effort}")
    output_dir = Path(mkdtemp(prefix="ncc-", dir=cache_dir))
    for index, path in enumerate(paths, 1):
        source = Path(path)
        # gr.Progress 的真假判断会调用 __len__，未跟踪迭代器时可能报错或返回 0。
        if progress is not None:
            progress((index - 1, len(paths)), desc=f"正在校色 {index}/{len(paths)} · {source.name}")
        try:
            with (
                reserve_output_paths(output_dir / (filename or source.name), debug, unique=True) as targets,
                debug_session(source, targets, config, warning, entry="web"),
            ):
                if "log" in targets:
                    reports.append(f"调试日志 · {targets['log'].name}")
                    if downloads is not None:
                        downloads.logs.append(str(targets["log"]))
                if source.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ValueError("不支持的图片格式")
                image, source_dtype = load_image_with_dtype(_ready_path(path))
                # 只保留当前文件的缩图，避免一整批全分辨率浮点图进入会话状态。
                base = None

                def capture_base(pixels, bit_depth):
                    nonlocal base
                    if bit_depth == 16:
                        pixels = np.divide(pixels, 256, out=np.empty(pixels.shape, np.uint8),
                                           casting="unsafe")
                    base = _thumbnail(pixels)

                outputs = Engine(config).correct_outputs(
                    image, point_previews=source_dtype in POINT_PREVIEW_DTYPES,
                    preview_before_warmth=capture_base if live_warmth else None,
                )
                del image
                for mode, result in outputs:
                    target = targets[mode]
                    combined_preview = target
                    if base is not None or result.point_luts:
                        # 预览从编码前像素缩图，等权与加权各自保留一份。
                        combined_preview = output_dir / "previews" / f"{index}-{mode}.png"
                        combined_preview.parent.mkdir(exist_ok=True)
                        _save_preview(base if base is not None else _thumbnail(result.image), combined_preview)
                    save_image(target, result.image)
                    reports.append(f"\n{index}. {target.name}\n{_report(result, config)}")
                    if mode == "equal" and debug.effective_weighting == "both" and result.mask_info.weighted_variant is None:
                        reports.append("没有权重差异，两版使用相同的校色结果。")
                    pairs.append(PreviewPair(str(source), str(target), result.mask_info.neutral_points,
                                             result.point_luts, str(combined_preview)))
                    del result
            completed += 1
        except Exception as exc:
            reports.append(f"\n{index}. {source.name} · 校色失败\n{exc}")
    report = f"完成 {completed}/{len(paths)} 张 · 导出 {len(pairs)} 份 · " + "\n".join(reports)
    return pairs, redact_text(report, config.vlm_api_key)
