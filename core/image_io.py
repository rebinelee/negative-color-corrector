"""CLI 和 Web UI 共用的原图读写。只在显示预览时降到 8 位。"""

import os
from contextlib import contextmanager
from itertools import count
from pathlib import Path, PureWindowsPath
from typing import Iterator

import numpy as np
from PIL import Image

from .config_manager import DebugConfig
from .debug_log import event, record_input

BATCH_LIMIT = 40
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}


def _orient(pixels: np.ndarray, orientation: int) -> np.ndarray:
    """按 EXIF 方向变换空间轴，保留原始位深和通道。"""
    if orientation in (5, 6, 7, 8):
        pixels = pixels.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        pixels = pixels[:, ::-1]
    if orientation in (3, 4, 7, 8):
        pixels = pixels[::-1]
    return pixels


def _read_tiff_with_pillow(path: Path) -> np.ndarray:
    # 用文件流避开 Pillow 对旋转 TIFF 的内存映射尺寸错误。解码器已应用方向。
    with path.open("rb") as stream, Image.open(stream) as image:
        if max(image.tag_v2.get(258, (8,))) > 8:
            raise RuntimeError("无损读取 16-bit TIFF 需要安装 tifffile 和 imagecodecs")
        return np.array(image.convert("RGB"))


def _cmyk_to_rgb(pixels: np.ndarray) -> np.ndarray:
    if pixels.dtype not in (np.uint8, np.uint16) or pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("仅支持四通道 8 位或 16 位 CMYK TIFF")
    # 每个颜色分量乘以黑版的透过率，先扩位以免乘法溢出。
    maximum = np.iinfo(pixels.dtype).max
    black = (maximum - pixels[:, :, 3:]).astype(np.uint32)
    rgb = (maximum - pixels[:, :, :3]) * black
    return ((rgb + maximum // 2) // maximum).astype(pixels.dtype)


def _read_tiff(path: Path) -> np.ndarray:
    try:
        import tifffile
    except ImportError:
        return _read_tiff_with_pillow(path)

    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        photo = tifffile.PHOTOMETRIC
        # asarray() 返回原始样本，不能将 CMYK 当成 RGBA 或将调色板索引当成灰度。
        native = (photo.RGB, photo.MINISBLACK, photo.MINISWHITE, photo.PALETTE, photo.SEPARATED)
        if page.bitspersample < 8 or (page.bitspersample == 8 and page.photometric not in native):
            return _read_tiff_with_pillow(path)
        try:
            pixels = page.asarray()
        except Exception as exc:
            if page.bitspersample == 16:
                if any(offset + count > tiff.filehandle.size
                       for offset, count in zip(page.dataoffsets, page.databytecounts)):
                    raise RuntimeError("16-bit TIFF 像素数据不完整，请检查原文件或重新上传。") from exc
                raise RuntimeError(
                    "无法无损读取 16-bit TIFF，请检查文件并安装 imagecodecs"
                ) from exc
            return _read_tiff_with_pillow(path)
        if page.planarconfig == 2 and pixels.ndim == 3:
            pixels = np.moveaxis(pixels, 0, -1)
        if page.photometric == photo.PALETTE:
            # TIFF 调色板条目始终是 16 位，按索引图的位深输出。
            table = page.colormap
            if page.bitspersample == 8:
                table = (table >> 8).astype(np.uint8)
            pixels = table.T[pixels]
        elif page.photometric == photo.MINISWHITE:
            pixels = np.iinfo(pixels.dtype).max - pixels
        elif page.photometric == photo.SEPARATED and page.tags.valueof(332, 1) == 1:  # InkSet = CMYK
            pixels = _cmyk_to_rgb(pixels)
        elif page.photometric not in (photo.RGB, photo.MINISBLACK):
            raise ValueError(f"不支持的 TIFF 颜色空间: {page.photometric}")
        return _orient(pixels, page.tags.valueof(274, 1))


def read_rgb(path: str) -> np.ndarray:
    """按原始位深读取 RGB 像素。"""
    source = Path(path)
    ext = source.suffix.lower()
    if ext in (".tiff", ".tif"):
        pixels = _read_tiff(source)
    else:
        # Pillow 打开 16 位 RGB PNG 时会静默降位深，从 IHDR 读取原始位深。
        is_png16 = False
        if ext == ".png":
            with source.open("rb") as stream:
                is_png16 = stream.read(25)[24:] == b"\x10"
        with Image.open(source) as image:
            orientation = image.getexif().get(274, 1)
            if not is_png16:
                pixels = np.array(image.convert("RGB"))
        if is_png16:
            try:
                import imagecodecs
            except ImportError as exc:
                raise RuntimeError("无损读取 16-bit PNG 需要安装 imagecodecs") from exc
            pixels = imagecodecs.png_decode(source.read_bytes())
        pixels = _orient(pixels, orientation)

    if pixels.ndim == 3 and pixels.shape[2] in (1, 2):
        pixels = pixels[:, :, 0]  # 灰度或灰度加 Alpha
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    elif pixels.ndim == 3 and pixels.shape[2] == 4:
        pixels = pixels[:, :, :3]
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("仅支持 RGB、RGBA 或灰度图片")
    return pixels


def load_image_with_dtype(path: str) -> tuple[np.ndarray, np.dtype]:
    """同时返回引擎输入和原始 RGB 类型，区分 8 位转浮点与原生浮点。"""
    pixels = read_rgb(path)
    record_input(pixels)
    image = pixels.astype(np.float32) if pixels.dtype == np.uint8 else pixels
    return image, pixels.dtype


def load_image(path: str) -> np.ndarray:
    """8 位沿用 CLI 的 float32 输入，16 位保留 uint16 供引擎判断位深。"""
    return load_image_with_dtype(path)[0]


def save_image(path: str, pixels: np.ndarray) -> None:
    """按扩展名保存引擎输出，防止 16 位数据被截断或写入错误格式。"""
    target = Path(path)
    event("saving", filename=target.name, dtype=str(pixels.dtype), shape=pixels.shape)
    if pixels.dtype == np.uint16:
        if target.suffix.lower() in (".tif", ".tiff"):
            import tifffile
            tifffile.imwrite(target, pixels, photometric="rgb")
        elif target.suffix.lower() == ".png":
            import imagecodecs
            target.write_bytes(imagecodecs.png_encode(pixels))
        else:
            raise ValueError("保留 16 位色深需要使用 .tif、.tiff 或 .png 扩展名")
    else:
        Image.fromarray(pixels).save(target)
    event("saved", filename=target.name)


@contextmanager
def reserve_output_paths(path: Path, debug: DebugConfig, *, unique: bool = False) -> Iterator[dict[str, Path]]:
    """调试时按文件名前缀跨进程预留整组编号，直到图片与日志全部关闭。"""
    weighting = debug.effective_weighting
    modes = ("equal", "weighted") if weighting == "both" else (weighting,)
    for index in count(1):
        stem = path.stem if index == 1 else f"{path.stem}_{index}"
        if not debug.enabled:
            target = path.with_name(stem + path.suffix)
            if unique and target.exists():
                continue
            yield {"equal": target}
            return

        targets = {
            mode: path.with_name(f"{stem}_debug_{mode}{path.suffix}")
            for mode in modes
        }
        targets["log"] = path.with_name(f"{stem}{debug.file_suffix}.log")
        # both 与单版的日志名不同，但可能共用图片路径，必须用同一个锁。
        lock = path.with_name(f".{stem}_debug.lock")
        try:
            lock.touch(exist_ok=False)
        except FileExistsError:
            continue
        try:
            if any(p.exists() for p in targets.values()):
                continue
            yield targets
            return
        finally:
            lock.unlink(missing_ok=True)


def normalize_output_filename(output_filename: str, input_path: str) -> str:
    """校验导出文件名；未写扩展名时沿用输入图片的扩展名。"""
    filename = output_filename.strip()
    if not filename:
        raise ValueError("导出文件名不能为空")
    if (os.path.basename(filename) != filename or PureWindowsPath(filename).name != filename
            or filename in (".", "..") or ":" in filename):
        raise ValueError("导出文件名不能包含目录或盘符")
    if not os.path.splitext(filename)[1]:
        filename += os.path.splitext(input_path)[1]
    return filename
