"""本地 Gradio 界面。网页只传显式覆盖项，校色配置和文件读写与 CLI 共用。"""

import json
from html import escape
from inspect import signature
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from core import ConfigManager, PROVIDERS, get_warmth_presets
from core.cast_detector import REASONING_EFFORT_CHOICES
from core.engine import MAX_FEEDBACK_ITERATIONS
from core.image_io import BATCH_LIMIT, IMAGE_EXTENSIONS
from core.pipeline import PipelineOptions, build_correction_config
from core.warmth import WARMTH_PRESETS
from ui.processing import BatchDownloads, PointPreviews, compare_previews, correct_files, package_outputs, preview


INHERIT = "__config__"
# 用空文本表示沿用配置。Gradio 的 Number 在展开折叠栏时会把 None 显示为 0。
NUMBERS = {
    "levels_percentile": ("双侧裁剪 (%)", float, 0, 49.99),
    "warmth_strength": ("暖调强度", float, 0, 2),
    "max_iterations": ("最大迭代次数", int, 0, MAX_FEEDBACK_ITERATIONS),
    "cast_threshold": ("偏色容忍度", float, 0, 1),
    "timeout": ("请求超时 (秒)", int, 1, None),
}

_CSS = """
.gradio-container { max-width: 1440px !important; }
.masthead { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 20px; }
.masthead { padding: 12px 0 2px; }
.masthead h1 { margin: 0; font-size: 26px; letter-spacing: .04em; font-weight: 700; }
.masthead span { color: var(--body-text-color-subdued); font-size: 14px; }
.config-bar { padding: 12px 16px; border-radius: 10px; background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary); font-size: 14px; overflow-wrap: anywhere; }
.config-bar summary { cursor: pointer; }
.config-bar b { margin: 0 16px 0 4px; color: var(--color-accent); }
.config-bar p { margin: 8px 0 0; line-height: 1.7; color: var(--body-text-color-subdued); }
#workspace { gap: 20px; align-items: flex-start; }
#reference-request { display: none !important; }
#compare { gap: 12px; }
#warmth-panel { padding: 12px; border: 1px solid var(--border-color-primary); border-radius: 10px; }
#warmth-status { font-weight: 600; color: var(--color-accent); }
#report textarea { line-height: 1.7; }
footer { display: none !important; }
"""

# 重选当前项只触发 click，Gradio 4 的 Radio.select 又会回送程序更新。
# 只转发原生单选按钮的点击，与标注共用序号。点击文字也会由 label 转发给按钮。
_TRACK_REFERENCE = """
() => {
    const root = document.getElementById("workspace");
    if (root.dataset.selectionSeq !== undefined) return [];
    root.dataset.selectionSeq = 0;
    root.addEventListener("click", event => {
        if (!event.target.matches('#reference input[type="radio"]')) return;
        root.dataset.radioChoice = event.target.value + ":" + ++root.dataset.selectionSeq;
        document.getElementById("reference-request").click();
    }, true);
    return [];
}
"""

_RADIO_CLICK = """
(state) => {
    const root = document.getElementById("workspace");
    const choice = root.dataset.radioChoice;
    delete root.dataset.radioChoice;
    return [state, choice || ""];
}
"""

_MARKER_CLICK = """
(state, key) => {
    const root = document.getElementById("workspace");
    return [state, key + ":" + ++root.dataset.selectionSeq];
}
"""


def _warmth_defaults():
    """只传送风格参数，不把配置文件或模型设置传给客户端。"""
    try:
        cfg = ConfigManager().load().correction
        enabled, style, strength = cfg.warmth_enabled, cfg.warmth_style, cfg.warmth_strength
    except (OSError, ValueError, TypeError):
        # 配置摘要显示错误，仍允许页面加载并重试。
        enabled, style, strength = False, "natural", 1.0
    return json.dumps(dict(enabled=enabled, style=style, strength=strength, offsets=WARMTH_PRESETS,
                           labels={p["id"]: p["label"] for p in get_warmth_presets()})), strength


# 对同一张未叠加风格的缩图应用 sRGB 通道增益。切图和切参考点自动沿用当前滤镜。
_LIVE_WARMTH = """
(toggle, preset, strength, settings) => {
    if (!settings) return [];
    const config = JSON.parse(settings);
    const inherit = "__config__";
    let style = preset === inherit ? config.style : preset;
    if (preset === inherit && toggle === "on" && style === "none") style = "natural";
    const enabled = toggle === "on" || (toggle === inherit &&
                    (preset !== inherit || config.enabled));
    if (!enabled) style = "none";

    const output = document.getElementById("warmth-output");
    const status = document.getElementById("warmth-status");
    if (!output || !status) return [];
    let filter = document.getElementById("ncc-warmth-rgb");
    if (!filter) {
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("width", "0");
        svg.setAttribute("height", "0");
        svg.style.position = "absolute";
        svg.innerHTML = '<style>#warmth-output img { filter: var(--ncc-warmth, none); }</style>' +
            '<defs><filter id="ncc-warmth-rgb" color-interpolation-filters="sRGB">' +
            '<feComponentTransfer><feFuncR type="linear"/><feFuncG type="linear"/>' +
            '<feFuncB type="linear"/></feComponentTransfer></filter></defs>';
        document.body.appendChild(svg);
        filter = svg.querySelector("filter");
    }
    const slider = document.getElementById("warmth-slider");
    const channels = filter.firstElementChild.children;
    const render = (name, amount) => {
        if (!amount) name = "none";
        const key = name === "none" ? name : name + ":" + amount;
        if (output.dataset.warmth === key) return;
        output.dataset.warmth = key;
        const offsets = config.offsets[name];
        for (let i = 0; i < 3; i++) {
            channels[i].setAttribute("slope", 1 + offsets[i] * amount);
        }
        output.style.setProperty("--ncc-warmth", name === "none" ? "none" : "url(#ncc-warmth-rgb)");
        status.textContent = name === "none" ? "未叠加" : config.labels[name] + " × " + amount.toFixed(2);
    };
    // 拖动时直接更新 SVG，不等 Gradio 回写。切风格和恢复配置时替换同一监听器。
    slider.oninput = event => {
        const value = event.target.valueAsNumber;
        // 数字框重输原值也会触发 input，此时 Gradio 不会触发 change 开启叠加。
        const auto = toggle === inherit && preset === inherit && value !== Number(strength);
        const selected = auto ? (config.style === "none" ? "natural" : config.style) : style;
        if (value >= 0 && value <= 2) render(selected, value);
    };
    render(style, Number(strength));
    return [];
}
"""


def _appearance(gr):
    theme = gr.themes.Soft(
        primary_hue="teal", secondary_hue="slate", neutral_hue="slate",
        font=["system-ui", "Microsoft YaHei", "sans-serif"],
    ).set(
        background_fill_primary="*neutral_50", block_border_width="1px",
        block_label_text_color="*primary_800", block_title_text_color="*primary_800",
        body_text_color_subdued="*neutral_600", color_accent="*primary_700",
        button_primary_background_fill="*primary_700",
        button_primary_background_fill_hover="*primary_800",
        checkbox_label_background_fill_selected="*primary_700",
    )
    return {"theme": theme, "css": _CSS}


def _options(values: dict) -> PipelineOptions:
    """下拉菜单的「跟随配置」与文本、数字留空表示不覆盖。"""
    overrides = {}
    for name, value in values.items():
        if value is None or value == "":
            continue
        if name in NUMBERS:
            label, convert, low, high = NUMBERS[name]
            try:
                value = convert(value)
            except ValueError as exc:
                kind = "整数" if convert is int else "数字"
                raise ValueError(f"{label}请填写{kind}，或留空跟随配置。") from exc
            if not (low <= value and (high is None or value <= high)):
                bounds = f"{low} 到 {high}" if high is not None else f"至少 {low}"
                raise ValueError(f"{label}的有效范围为{bounds}。")
        elif value == INHERIT and name not in ("model", "api_base", "api_key"):
            continue
        overrides[name] = value
    if overrides.pop("default_base", False):
        overrides.setdefault("api_base", "")
    for name in ("warmth_enabled", "debug_enabled", "refine_points"):
        if name in overrides:
            overrides[name] = overrides[name] == "on"
    return PipelineOptions(**overrides)


def _config_summary() -> str:
    """只向页面展示非敏感的配置摘要。实际运行时会重新读取文件。"""
    try:
        cfg, warning = build_correction_config(ConfigManager(), PipelineOptions())
        film = "负片" if cfg.film_type == "negative" else "正片"
        style = cfg.effective_warmth_style
        warmth = f"{style} × {cfg.warmth_strength:g}" if style != "none" else "未叠加"
        destination = "本地算法"
        if cfg.vlm_api_key or cfg.vlm_allow_keyless:
            destination = f"{urlsplit(cfg.vlm_api_base).netloc} · {cfg.vlm_model}"
        summary = (f"{film}　/　色阶 {cfg.levels_percentile:g}%　/　暖调 {warmth}　/　"
                   f"检测后端 {cfg.detector_mode}　/　{destination}")
        detail = (f"预设 {cfg.warmth_style} × {cfg.warmth_strength:g}　·　最多迭代 {cfg.max_iterations} 次　·　"
                  f"偏色容忍度 {cfg.cast_threshold:g}　·　思考强度 {cfg.vlm_reasoning_effort}　·　"
                  f"模型请求超时 {cfg.vlm_timeout} 秒")
        if cfg.debug.enabled:
            summary += f"　/　Debug 开启 · 参考点 {cfg.debug.reference_weighting} · VLM 预览 {cfg.debug.vlm_preview}"
            if cfg.debug.refine_points:
                summary += " · 参考点局部优化（16 px + 原图复核）"
        if warning:
            summary += f"　{warning}"
    except (OSError, ValueError, TypeError) as exc:
        return f'<div class="config-bar"><b>请检查配置文件</b>{escape(str(exc))}</div>'
    return (f'<details class="config-bar"><summary><b>配置文件</b>{escape(summary)}</summary>'
            f'<p>{escape(detail)}</p></details>')


def _images(paths):
    return [path for path in paths or [] if Path(path).suffix.lower() in IMAGE_EXTENSIONS]


def _compare(pairs, index, point=0):
    if index is None or not 0 <= index < len(pairs):
        return None, None
    return compare_previews(pairs[index], point)


def _controls(gr):
    """组件名称与 PipelineOptions 对应，避免位置参数错配。"""
    controls = {}

    def choice(name, label, choices, **kwargs):
        controls[name] = gr.Dropdown(
            label=label, choices=[("跟随配置", INHERIT), *choices],
            value=INHERIT, filterable=False, min_width=130, **kwargs,
        )

    def number(name, **kwargs):
        label, _, low, high = NUMBERS[name]
        bounds = f"{low}–{high}" if high is not None else f"≥ {low}"
        controls[name] = gr.Textbox(label=label, placeholder=f"跟随配置 · {bounds}",
                                    min_width=130, max_lines=1, **kwargs)

    with gr.Accordion("胶片与色阶", open=False):
        with gr.Row():
            choice("film_type", "胶片类型", [("负片", "negative"), ("正片", "positive")])
            number("levels_percentile")

    with gr.Accordion("偏色检测", open=False):
        choice("detector_mode", "检测后端", [
            ("自动选择", "auto"), ("启发式算法", "heuristic"), ("视觉模型 API", "vlm_api"),
        ], info="先纠偏，再叠加暖调。迭代次数设为 0 可跳过纠偏。已配置密钥时，色罩分析仍会使用模型。")
        with gr.Row():
            number("max_iterations")
            number("cast_threshold")

    with gr.Accordion("模型与服务", open=False):
        choice("provider", "服务商", [("自动选择", "auto")] +
               [(p.label, p.id) for p in PROVIDERS.values()])
        controls["model"] = gr.Textbox(label="模型名称", placeholder="跟随配置或所选服务的默认模型")
        controls["api_base"] = gr.Textbox(
            label="API 地址", placeholder="跟随配置",
            info="填写基础地址，例如 http://127.0.0.1:1234/v1。本地服务默认使用 http://localhost:11434/v1。",
        )
        controls["default_base"] = gr.Checkbox(label="地址留空时改用所选服务的默认地址")
        controls["api_key"] = gr.Textbox(
            label="临时 API Key", type="password", placeholder="留空读取该服务的密钥",
            info="仅本批次使用。修改服务、地址或模型会清空此项。本地服务选择「视觉模型 API」可免密。",
        )
        with gr.Row():
            choice("reasoning_effort", "思考强度", REASONING_EFFORT_CHOICES)
            number("timeout")
    with gr.Accordion("Debug", open=False):
        choice("debug_enabled", "Debug 总开关", [("开启", "on"), ("关闭", "off")],
               info="开启后文件名标记配置，每张原图附带完整日志，包含模型回答。关闭后忽略所有调试选项。")
        choice("vlm_preview", "VLM 选点预览", [
            ("启发式初步校色", "heuristic"), ("仅反色", "invert"), ("原图（不反色）", "original"),
        ], info="仅 Debug 开启时生效。只改变中性灰选点用的预览图。正片始终跳过反色。")
        choice("refine_points", "参考点局部优化", [("开启", "on"), ("关闭", "off")],
               info="仅 Debug 开启时生效。在初步校色预览上搜索 16 px，原图采样误差降低才移动。无需额外模型请求。")
        choice("reference_weighting", "参考点合并方式", [
            ("等权", "equal"), ("加权", "weighted"), ("同时导出两版", "both"),
        ], info="仅 Debug 开启时生效，默认等权。导出两版时共用选点、色阶和偏色反馈。")
    return controls


def build_demo():
    import gradio as gr
    from ui.upload import ScanFiles

    # Gradio 6 将外观参数从 Blocks 移到了 launch。
    style = {} if "css" in signature(gr.Blocks.launch).parameters else _appearance(gr)
    with gr.Blocks(title="底片校色", analytics_enabled=False, delete_cache=(3600, 86400),
                   **style) as demo:
        gr.HTML(
            '<header class="masthead"><h1>底片校色</h1>'
            '<span>负片与正片扫描　/　8 位与 16 位输出</span></header>'
        )
        summary = gr.HTML()
        pairs = gr.State([])
        point_targets = gr.State({})

        with gr.Row(elem_id="workspace"):
            with gr.Column(scale=3, min_width=320):
                source_type = gr.Radio(
                    [("选择图片", "multiple"), ("整个文件夹（含子目录）", "directory")],
                    value="multiple", show_label=False, container=False,
                )

                def uploader(kind):
                    return ScanFiles(
                        label=f"上传原图 · 最多 {BATCH_LIMIT} 张", file_count=kind, type="filepath",
                        file_types=sorted(IMAGE_EXTENSIONS) if kind == "multiple" else None,
                        interactive=True, height=155, value=None,
                    )

                files = uploader("multiple")
                run = gr.Button("开始校色", variant="primary", size="lg")
                gr.Markdown("**临时设置**　未填项跟随配置，修改不会写回文件。")
                controls = _controls(gr)
                with gr.Accordion("导出设置", open=False):
                    filename = gr.Textbox(label="单张导出文件名", placeholder="留空沿用原名与格式")
                    bundle = gr.Checkbox(label="批量处理时同时生成 ZIP")
                reset = gr.Button("恢复配置文件设置", size="sm")
            with gr.Column(scale=7, min_width=310):
                selected = gr.Dropdown(label="切换对比图片", choices=[], visible=False,
                                       interactive=True, filterable=False)

                def point_selector(previews=None):
                    count = len(previews.pair.point_luts) if previews else 0
                    # 切图、重新校色都会复用图片索引和点号。每次刷新只接受本组选项的点击。
                    labels = ["综合校色"] + [f"参考点 {i}" for i in range(1, count + 1)]
                    choices = [(label, uuid4().hex) for label in labels]
                    targets = {key: (previews, i) for i, (_, key) in enumerate(choices)} if count > 1 else {}
                    return gr.Radio(
                        label="中性灰参考点", elem_id="reference",
                        choices=choices, value=choices[0][1], interactive=True, visible=count > 1,
                        info="点击原图上的圆环或编号切换预览，当前点显示为黄色。下载和报告始终使用综合结果。",
                    ), targets, choices[0][1]

                reference, _, _ = point_selector()
                # 保留 DOM 按钮，原生点击通过它进入 Gradio 队列。
                radio_request = gr.Button("切换参考点", elem_id="reference-request",
                                          visible=True if style else "hidden")
                preview_key = gr.Textbox(visible=False)
                with gr.Row(elem_id="compare"):
                    image_kwargs = ({"buttons": ["fullscreen"]} if "buttons" in signature(gr.Image).parameters
                                    else {"show_download_button": False, "show_share_button": False})
                    before = gr.Image(label="原图预览", interactive=False, format="png",
                                      height=360, min_width=270, **image_kwargs)
                    after = gr.Image(label="校色预览", elem_id="warmth-output", interactive=False, format="png",
                                     height=360, min_width=270, **image_kwargs)
                with gr.Column(elem_id="warmth-panel"):
                    gr.HTML('<b>暖调实时预览</b>　<span id="warmth-status">未叠加</span>')
                    with gr.Row():
                        toggle = gr.Dropdown(
                            label="叠加暖调", choices=[("跟随配置", INHERIT), ("开启", "on"), ("关闭", "off")],
                            value=INHERIT, filterable=False, interactive=True, min_width=120)
                        preset = gr.Dropdown(
                            label="暖调风格", choices=[("跟随配置", INHERIT)] +
                            [(p["label"], p["id"]) for p in get_warmth_presets()],
                            value=INHERIT, filterable=False, interactive=True, min_width=145)
                        strength = gr.Slider(label="暖调强度", elem_id="warmth-slider", minimum=0, maximum=2, step=0.01,
                                             value=1, interactive=True, scale=2, min_width=220)
                    gr.Markdown("预览沿用上次纠偏。再次点击「开始校色」更新下载和报告。"
                                "选「无色偏」会在校色时跳过纠偏。")
                # 滑块总有数值，只有手动调整才覆盖下一批的配置（包括显式的 0）。
                strength_override = gr.Textbox(value="", visible=False)
                controls.update(warmth_enabled=toggle, warmth_style=preset, warmth_strength=strength_override)
                defaults = gr.Textbox(visible=False)
                downloads = gr.File(label="下载上次校色结果与调试日志", file_count="multiple", height=160,
                                    interactive=False, visible=False)
                report = gr.Textbox(
                    label="校色报告", lines=5, max_lines=14, interactive=False, elem_id="report",
                    placeholder="网页预览为 8 位。校色后可在此下载原分辨率文件。",
                )
        gr.Markdown(
            "使用模型时，预览图会发送到所选服务。仅在本机运行本界面。　"
            "[项目说明](https://github.com/rebinelee/negative-color-corrector)"
        )

        def show_files(paths):
            paths = _images(paths)
            image, status = None, ""
            if paths:
                status = f"已选择 {len(paths)} 张图片，当前预览 {Path(paths[0]).name}。"
                try:
                    image = preview(paths[0])
                except Exception as exc:
                    status = f"首张图片预览失败。{exc}"
            return ([], image, None, gr.Dropdown(choices=[], value=None, visible=False),
                    *point_selector(), gr.File(value=None, visible=False), status)

        def select_image(results, index):
            if index is not None and 0 <= index < len(results) and results[index].point_luts:
                previews = PointPreviews(results[index])
                return (*previews.render(), *point_selector(previews))
            return (*_compare(results, index), *point_selector())

        def select_point(targets, request, evt: gr.SelectData = None):
            key, _, sequence = (request or "").partition(":")
            if key not in targets:
                return (gr.skip(),) * 3
            previews, point = targets[key]
            try:
                sequence = int(sequence)
            except ValueError:
                return (gr.skip(),) * 3
            if sequence <= previews.last_selection:
                return (gr.skip(),) * 3
            if evt is not None:
                point = previews.point_at(evt.index)
                if point is None:
                    return (gr.skip(),) * 3
                key = next(value for value, (_, i) in targets.items() if i == point)
            images = previews.render(point)
            previews.last_selection = sequence
            return (*images, key)

        def select_radio(targets, request):
            return select_point(targets, request)

        def submit(data, progress=gr.Progress()):
            batch = BatchDownloads()
            try:
                options = _options({name: data[field] for name, field in controls.items()})
                results, status = correct_files(
                    _images(data[files]), options, downloads.GRADIO_CACHE, data[filename], progress,
                    downloads=batch, live_warmth=True,
                )
            except (OSError, ValueError) as exc:
                results, status = [], f"无法开始校色。{exc}"
            outputs = [pair.target for pair in results]
            choices = [(Path(path).name, i) for i, path in enumerate(outputs)]
            original, corrected, selector, targets, key = select_image(results, 0)
            if not results:
                original = show_files(data[files])[1]
            outputs.extend(batch.logs)
            if data[bundle] and len(outputs) > 1:
                try:
                    outputs.insert(0, package_outputs(outputs, batch.debug_suffix))
                except OSError:
                    status += "\nZIP 打包失败，请检查磁盘空间。仍可单独下载各文件。"
            return (
                results, original, corrected,
                gr.Dropdown(choices=choices, value=0 if choices else None, visible=len(choices) > 1),
                selector, targets, key,
                gr.File(value=outputs or None, visible=bool(outputs), interactive=False),
                status, "", _config_summary(), _warmth_defaults()[0],
            )

        results = [pairs, before, after, selected, reference, point_targets, preview_key, downloads, report]
        demo.load(_config_summary, outputs=summary)
        demo.load(_warmth_defaults, outputs=[defaults, strength], show_progress="hidden")
        # 批次完成时只刷新配置。以浏览器当前的覆盖值为准，保留等待期间的编辑。
        defaults.change(None, inputs=[defaults, strength_override, strength], outputs=strength,
                        js="""(settings, override, current) =>
                            [override || !settings ? current : JSON.parse(settings).strength]""",
                        queue=False, show_progress="hidden")
        # Gradio 4.22 的 Slider 在接收后端值后可能不触发 input。change 同时覆盖拖动和数字输入。
        strength.change(None, inputs=[strength, toggle, preset, defaults, strength_override],
                        outputs=[strength_override, toggle], queue=False, trigger_mode="always_last",
                        js="""(value, toggle, preset, settings, previous) => {
                            if (!settings || value == null || (!previous && Number(value) === JSON.parse(settings).strength))
                                return ["", toggle];
                            const auto = toggle === "__config__" && preset === "__config__";
                            return [String(value), auto ? "on" : toggle];
                        }""")
        live_inputs = [toggle, preset, strength, defaults]
        gr.on(triggers=[field.change for field in live_inputs], inputs=live_inputs, fn=None,
              js=_LIVE_WARMTH, queue=False, show_progress="hidden")
        demo.load(None, js=_TRACK_REFERENCE, queue=False)
        source_type.input(uploader, inputs=source_type, outputs=files, queue=False)
        # 所有更新预览的操作按序执行，避免选点渲染期间被换成另一批结果。
        files.change(show_files, inputs=files, outputs=results, concurrency_id="compare")
        selected.input(select_image, inputs=[pairs, selected],
                       outputs=[before, after, reference, point_targets, preview_key],
                       concurrency_id="compare", trigger_mode="always_last")
        point_outputs = [before, after, reference]
        radio_request.click(select_radio, inputs=[point_targets, preview_key], outputs=point_outputs,
                            js=_RADIO_CLICK, concurrency_id="compare",
                            trigger_mode="multiple", show_progress="hidden")
        before.select(select_point, inputs=[point_targets, preview_key], outputs=point_outputs, js=_MARKER_CLICK,
                      concurrency_id="compare", trigger_mode="multiple", show_progress="hidden")
        run.click(submit, inputs={files, filename, bundle, *controls.values()},
                  outputs=[*results, controls["api_key"], summary, defaults], concurrency_id="compare")
        for name in ("provider", "api_base", "default_base", "model"):
            controls[name].change(None, inputs=[], outputs=[controls["api_key"]],
                                  js="() => ['']", queue=False)
        reset.click(
            lambda: [*(field.value for field in controls.values()), "", False, _config_summary(),
                     *_warmth_defaults()],
            outputs=[*controls.values(), filename, bundle, summary, defaults, strength], queue=False,
        )
    return demo


def launch(server_name: str = "127.0.0.1", server_port: int = 7860):
    """仅监听本地地址，关闭公开分享及浏览器运行记录。"""
    import gradio as gr

    demo = build_demo()
    kwargs = _appearance(gr) if "css" in signature(demo.launch).parameters else {}
    if "run_history" in signature(demo.launch).parameters:
        kwargs["run_history"] = False
    demo.launch(server_name=server_name, server_port=server_port, share=False, **kwargs)


if __name__ == "__main__":
    launch()
