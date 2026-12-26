#!/usr/bin/env python3
"""
底片自动校色 App — 启动入口

用法：
    python main.py <image> [options]
    python main.py <img1> <img2> ... [options]   ← 批量处理
    python main.py <folder> -r [options]         ← 文件夹批量（含子文件夹）

    python main.py scan.tiff
    python main.py scan.tiff --film-type positive --warmth kodak_gold
    python main.py scan.tiff --output result.jpg
    python main.py scan.tiff --detector heuristic
    python main.py img1.tiff img2.tiff img3.tiff -w none   ← 批量
    python main.py ./scans/ -r -w none                       ← 文件夹递归
"""

import os
import sys
import argparse
from pathlib import Path

from core.cast_detector import REASONING_EFFORT_CHOICES
from core.debug_log import debug_session, redact_text
from core.config_manager import REFERENCE_WEIGHTINGS, VLM_PREVIEW_MODES
from core.image_io import (
    BATCH_LIMIT, IMAGE_EXTENSIONS, load_image, reserve_output_paths, save_image,
    normalize_output_filename as _normalize_output_filename,
)
from core.pipeline import PipelineOptions, build_correction_config
from core.model_provider import PROVIDERS, canonical_provider


def main():
    parser = argparse.ArgumentParser(
        description="底片自动校色 App — 从负片/正片扫描图自动校色",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", nargs="*", default=[],
                        help="输入图片路径（支持多个，批量处理最多40张）")
    parser.add_argument("-o", "--output", default="",
                        help="完整输出路径（默认保存到原目录的 _corrected/ 子目录）")
    parser.add_argument("--filename", "--output-name",
                        dest="output_filename", default="",
                        help="指定导出文件名（不含目录），仍保存到 _corrected/；"
                             "单张图片模式可用")
    parser.add_argument("-f", "--film-type", default=None,
                        choices=["negative", "positive"],
                        help="胶片类型: negative(负片) / positive(正片)")
    parser.add_argument("-w", "--warmth", default=None,
                        choices=["none", "natural", "kodak_gold", "fuji_superia", "cool"],
                        help="选择风格会在本次纠偏后叠加，none 跳过风格和最终偏色检测")
    warmth_switch = parser.add_mutually_exclusive_group()
    warmth_switch.add_argument("--enable-warmth", dest="warmth_enabled", action="store_true",
                               help="开启风格叠加，配置为 none 时默认用 natural")
    warmth_switch.add_argument("--disable-warmth", dest="warmth_enabled", action="store_false",
                               help="仅关闭风格叠加，优先于所选风格")
    parser.set_defaults(warmth_enabled=None)
    parser.add_argument("-s", "--strength", type=float, default=None,
                        help="暖调强度 0.0~2.0")
    parser.add_argument("-d", "--detector", default=None,
                        choices=["auto", "heuristic", "vlm_api"],
                        help="偏色检测后端")
    parser.add_argument("--provider", default=None,
                        type=canonical_provider, choices=["auto", *PROVIDERS],
                        help="auto 按地址或模型自动选择，local 使用本地 OpenAI 兼容服务，可免密")
    parser.add_argument("--api-key", default=None,
                        help="VL 模型 API Key")
    parser.add_argument("--api-base", default=None,
                        help="VL 模型 API 基础地址，例如 http://127.0.0.1:1234/v1")
    parser.add_argument("--model", default=None,
                        help="VL 模型名")
    parser.add_argument("--reasoning-effort", "--thinking-effort",
                        dest="reasoning_effort", default=None,
                        choices=REASONING_EFFORT_CHOICES,
                        help="模型思考强度: auto/off/minimal/low/medium/high "
                             "(默认读取配置；auto=不发送，off=显式关闭)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="模型 API 请求超时秒数（默认读取配置）")
    parser.add_argument("--percentile", type=float, default=None,
                        help="色阶裁剪百分位")
    parser.add_argument("--max-iter", type=int, default=None,
                        help="偏色检测最多 10 次，0 跳过检测并保留所选风格")
    parser.add_argument("--threshold", type=float, default=None,
                        help="偏色容忍度")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=None,
                        help="Debug 总开关。开启后每张图记录完整日志，文件名标记调试配置")
    parser.add_argument("--reference-weighting", choices=REFERENCE_WEIGHTINGS,
                        help="仅 Debug 开启时生效。中性灰参考点按 equal 等权、weighted 加权或 both 同时导出两版")
    parser.add_argument("--review-points", action=argparse.BooleanOptionalAction, default=None,
                        help="让模型用十字局部图复核并微调参考点，开启后跳过 --refine-points")
    parser.add_argument("--refine-points", action=argparse.BooleanOptionalAction, default=None,
                        help="仅在 Debug 开启且模型复核关闭时生效。在 16 px 内优化参考点并用原图复核")
    parser.add_argument("--vlm-preview", choices=VLM_PREVIEW_MODES,
                        help="仅 Debug 开启时生效。VLM 选点预览用 heuristic 启发式初步校色、"
                             "invert 仅反色（负片）或 original 不反色")
    parser.add_argument("--no-cli", action="store_true",
                        help="启动 GUI 界面（而非 CLI 模式）")
    parser.add_argument("--gui", action="store_true",
                        help="启动 GUI 界面")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="递归处理输入文件夹中的子文件夹")

    args = parser.parse_args()
    if args.strength is not None and not 0 <= args.strength <= 2:
        parser.error("-s/--strength 暖调强度必须是 0 到 2 之间的有限数值")

    # ── GUI 模式 ──
    if args.gui or args.no_cli:
        _launch_gui()
        return

    # ── CLI 模式 ──
    if not args.input:
        parser.print_usage()
        print("[NCC] 错误: CLI 模式需要输入图片路径，使用 --gui 启动图形界面")
        sys.exit(1)

    # 展开文件夹输入为图片文件列表
    args.input, skipped = _expand_inputs(args.input, args.recursive)

    if not args.input:
        print("[NCC] 错误: 输入路径中未找到图片文件")
        sys.exit(1)

    if len(args.input) > BATCH_LIMIT:
        print(f"[NCC] 错误: 一次最多处理 {BATCH_LIMIT} 张图片，当前 {len(args.input)} 张")
        sys.exit(1)

    if args.output_filename:
        if args.output:
            parser.error("--filename/--output-name 不能与 --output 同时使用")
        if len(args.input) != 1:
            parser.error("--filename/--output-name 仅支持单张图片；"
                         "批量模式请使用默认命名或 --output")
        try:
            args.output_filename = _normalize_output_filename(
                args.output_filename, args.input[0])
        except ValueError as e:
            parser.error(str(e))

    failed = _run_cli(args)
    if failed or skipped:
        sys.exit(1)


def _expand_inputs(inputs: list[str], recursive: bool) -> tuple[list[str], int]:
    """返回展开后的图片列表和未找到的输入路径数。"""
    result = []
    skipped = 0
    for path in inputs:
        if os.path.isfile(path):
            result.append(path)
        elif os.path.isdir(path):
            if recursive:
                for root, _dirs, files in os.walk(path):
                    for f in sorted(files):
                        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS:
                            result.append(os.path.join(root, f))
            else:
                for f in sorted(os.listdir(path)):
                    full = os.path.join(path, f)
                    if os.path.isfile(full) and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS:
                        result.append(full)
        else:
            skipped += 1
            print(f"[NCC] 路径不存在，已跳过: {path}", file=sys.stderr)
    return result, skipped


def _run_cli(args) -> int:
    """处理全部图片，返回失败张数。"""
    from core import ConfigManager, Engine

    options = PipelineOptions(
        film_type=args.film_type,
        warmth_style=args.warmth,
        warmth_enabled=args.warmth_enabled,
        warmth_strength=args.strength,
        levels_percentile=args.percentile,
        detector_mode=args.detector,
        max_iterations=args.max_iter,
        cast_threshold=args.threshold,
        provider=args.provider,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        timeout=args.timeout,
        debug_enabled=args.debug,
        reference_weighting=args.reference_weighting,
        vlm_preview=args.vlm_preview,
        refine_points=args.refine_points,
        review_points=args.review_points,
    )
    try:
        config, warning = build_correction_config(ConfigManager(), options)
    except (OSError, TypeError, ValueError) as exc:
        sys.exit(f"[NCC] {exc}")
    if warning:
        print(f"[NCC] {warning}", file=sys.stderr)

    inputs = args.input  # 可能有多张图
    is_batch = len(inputs) > 1
    total = len(inputs)
    failed = 0

    if is_batch:
        print(f"\n{'='*50}")
        print(f"  批量处理 {total} 张图片")
        print(f"{'='*50}")

    for idx, input_path in enumerate(inputs, 1):
        try:
            if is_batch:
                print(f"\n--- [{idx}/{total}] {os.path.basename(input_path)} ---")

            base = Path(args.output or _default_output(input_path, args.output_filename))
            with (
                reserve_output_paths(base, config.debug) as targets,
                debug_session(input_path, targets, config, warning, entry="cli"),
            ):
                if "log" in targets:
                    print(f"[NCC] 调试日志: {targets['log']}")
                print(f"[NCC] 加载: {input_path}")
                img = load_image(input_path)
                print(f"[NCC] 输入 dtype={img.dtype}, range=[{img.min()}, {img.max()}]")

                # 执行校色
                engine = Engine(config)
                outputs = engine.correct_outputs(img)
                del img
                for mode, result in outputs:
                    if result.detector_warning:
                        print(f"[NCC] 警告: {result.detector_warning}")
                    save_image(targets[mode], result.image)
                    if not is_batch:
                        mask = result.mask_info
                        print(f"     色罩分析: {mask.method} "
                              f"(scale R={mask.scale_r:.3f}, G={mask.scale_g:.3f}, B={mask.scale_b:.3f})")
                    if result.cast_source == "shared_equal":
                        print("[NCC] 加权版沿用等权版的偏色反馈，未独立检测。")
                    elif not is_batch and result.iterations and result.final_cast is not None:
                        print(f"     偏色检测迭代: {result.iterations} 次")
                        print(f"     最终偏色检测（叠加风格前）: {result.final_cast.cast_type} "
                              f"(severity={result.final_cast.severity:.3f})")
                    elif not is_batch:
                        print("     已跳过偏色检测。")
                    if not is_batch:
                        warmth = result.warm_style
                        if warmth != "none":
                            warmth += f" × {config.warmth_strength:g}"
                        print(f"     暖调: {warmth}")
                    print(f"[NCC] 已保存: {targets[mode]}")
                    del result

        except Exception as e:
            failed += 1
            error = redact_text(str(e), config.vlm_api_key)
            print(f"[NCC] 处理失败 [{idx}/{total}] {input_path}: {error}", file=sys.stderr)

    if is_batch:
        print(f"\n{'='*50}")
        print(f"  批量处理完成 (成功 {total - failed} 张，失败 {failed} 张)")
        print(f"{'='*50}\n")
    return failed


def _default_output(input_path: str, output_filename: str = "") -> str:
    """生成默认输出路径：原文件夹下的 _corrected/ 子目录"""
    directory = os.path.dirname(input_path) or "."
    filename = output_filename or os.path.basename(input_path)
    output_dir = os.path.join(directory, "_corrected")
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, filename)


def _launch_gui():
    """启动 GUI 界面"""
    try:
        from ui.app import launch
        launch()
    except ImportError as e:
        print(f"[NCC] GUI 启动失败: {e}")
        print('[NCC] 请安装 Web UI 依赖: python -m pip install "gradio>=4.22.0"')
        sys.exit(1)


if __name__ == "__main__":
    main()
