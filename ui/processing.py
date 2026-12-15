"""Web 端批处理。原始像素只经共用读写模块与 Engine，缩略图仅用于显示。"""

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
from core.engine import MAX_POINT_PREVIEWS
from core.image_io import (
    BATCH_LIMIT, IMAGE_EXTENSIONS, load_image_with_dtype, normalize_output_filename, read_rgb, save_image,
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


def _thumbnail(pixels: np.ndarray) -> Image.Image:
    if pixels.dtype == np.uint16:
        pixels = np.right_shift(pixels, 8, out=np.empty(pixels.shape, dtype=np.uint8))
    image = Image.fromarray(pixels.astype(np.uint8, copy=False))
    image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    return image


def preview(path: str | Upload) -> Image.Image:
    return _thumbnail(read_rgb(_ready_path(path)))


def compare_previews(pair: PreviewPair, point: int = 0):
    """0 显示综合校色预览，1 起按原图标号切换参考点。"""
    pixels = read_rgb(pair.source)
    before = _thumbnail(pixels)
    if pixels.dtype in POINT_PREVIEW_DTYPES and point and 1 <= point <= len(pair.point_luts):
        lut = pair.point_luts[point - 1]
        mapped = np.empty(pixels.shape, dtype=np.uint8)
        for c in range(3):
            mapped[:, :, c] = lut[pixels[:, :, c], c]
        after = _thumbnail(mapped)
    else:
        point = 0
        del pixels
        after = preview(pair.combined_preview)
    if pair.points:
        _mark_neutral_points(before, pair.points, point)
    return before, after


def _mark_neutral_points(image, points, selected=0):
    """按 VLM 返回顺序标注，编号放在采样中心旁边。"""
    draw = ImageDraw.Draw(image)
    w, h = image.size
    centers = [(round(x * (w - 1)), round(y * (h - 1))) for x, y in points]
    radius = max(6, round(max(w, h) / 48))
    stroke = max(1, radius // 8)
    colors = ["#ffcf40" if i == selected else "#38f5ff" for i in range(1, len(centers) + 1)]
    if len(centers) > 1:
        font = ImageFont.load_default(size=round(radius * 1.4))
        labels = []
        for number, (x, y) in enumerate(centers, 1):
            candidates = [
                (min(w - radius - 1, max(radius, x + dx * radius)),
                 min(h - radius - 1, max(radius, y + dy * radius)))
                for dx, dy in ((2, -2), (-2, -2), (2, 2), (-2, 2))
            ]
            def clearance(pos):
                return min((pos[0] - a)**2 + (pos[1] - b)**2 for a, b in centers + labels)

            a, b = max(candidates, key=clearance)
            labels.append((a, b))
            color = colors[number - 1]
            draw.line((x, y, a, b), fill=color, width=stroke)
            draw.ellipse((a-radius, b-radius, a+radius, b+radius),
                         fill=color if number == selected else "black", outline=color, width=stroke)
            draw.text((a, b), str(number), font=font, anchor="mm",
                      fill="black" if number == selected else "white")
    for (x, y), marker in zip(centers, colors):
        for r, color in ((radius // 2 + stroke, "black"), (radius // 2, marker)):
            draw.ellipse((x-r, y-r, x+r, y+r), outline=color, width=stroke)


def package_outputs(outputs: list[str]) -> str:
    """只打包本批成功导出的文件，保留原文件供单独下载和对比。"""
    archive = Path(outputs[0]).with_name("校色结果.zip")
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
        if len(mask.neutral_points) > MAX_POINT_PREVIEWS:
            lines.append(f"有效点超过 {MAX_POINT_PREVIEWS} 个，仅提供综合预览。全部有效点均已参与校色。")
    if (config.vlm_api_key or config.vlm_allow_keyless) and mask.method != "vlm_gray":
        lines.append("模型未能定位中性灰，色罩分析已回退到本地算法。")
    if config.warmth_style == "none":
        lines.append("风格为 none，已跳过最终偏色检测。")
    elif result.iterations == 0:
        lines.append("迭代次数为 0，已跳过最终偏色检测。")
    else:
        lines.append(f"偏色检测 {result.iterations} 次 · {cast.cast_type} · 程度 {cast.severity:.3f}")
        if cast.detail:
            lines.append(str(cast.detail))
    if result.detector_warning:
        lines.append(result.detector_warning)
    return "\n".join(lines)


def correct_files(paths, options: PipelineOptions, cache_dir, filename="", progress=None):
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
            if source.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("不支持的图片格式")
            target = output_dir / (filename or source.name)
            suffix = 2
            while target.exists():
                target = output_dir / f"{source.stem}_{suffix}{source.suffix}"
                suffix += 1
            image, source_dtype = load_image_with_dtype(_ready_path(path))
            result = Engine(config).correct(image, point_previews=source_dtype in POINT_PREVIEW_DTYPES)
            del image
            combined_preview = target
            if result.point_luts:
                # 单点和综合预览均从编码前像素缩图，避免 JPEG 等有损压缩干扰对比。
                combined_preview = output_dir / "previews" / f"{index}.png"
                combined_preview.parent.mkdir(exist_ok=True)
                _thumbnail(result.image).save(combined_preview)
            save_image(target, result.image)
            reports.append(f"\n{index}. {target.name}\n{_report(result, config)}")
            pairs.append(PreviewPair(str(source), str(target), result.mask_info.neutral_points,
                                     result.point_luts, str(combined_preview)))
            del result  # 下一张大幅扫描校色前释放本张全分辨率结果
        except Exception as exc:
            reports.append(f"\n{index}. {source.name} · 校色失败\n{exc}")
    report = f"完成 {len(pairs)}/{len(paths)} 张 · " + "\n".join(reports)
    # 服务端错误或模型文本可能回显请求中的密钥。
    if config.vlm_api_key:
        report = report.replace(config.vlm_api_key, "***")
    return pairs, report
