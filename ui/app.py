"""本地 Gradio 界面。网页只传显式覆盖项，校色配置和文件读写与 CLI 共用。"""

import json
from html import escape
from inspect import signature
from pathlib import Path
from urllib.parse import quote, urlsplit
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

_HEADER = """
<header class="masthead">
  <svg viewBox="0 0 36 36" width="34" height="34" aria-hidden="true">
    <rect width="36" height="36" rx="4" fill="currentColor"/>
    <path fill="var(--ncc-page)" d="M4 4H32V32H4Z"/>
    <circle cx="18" cy="18" r="11" fill="currentColor"/>
    <path fill="var(--ncc-page)" d="M18 7a11 11 0 0 1 0 22z"/>
    <path fill="currentColor" d="M18 4H32V32H18V29a11 11 0 0 0 0-22z"/>
  </svg>
  <h1>底片校色</h1><span class="wordmark">NEGATIVE COLOR CORRECTOR</span>
  <span class="formats">负片 / 正片 &nbsp; 8 / 16 BIT</span>
  <svg class="wedge" viewBox="0 0 98 14" width="98" height="14" aria-hidden="true">
    <path fill="#333" d="M0 0h12v14H0z"/><path fill="#505050" d="M14 0h12v14H14z"/>
    <path fill="#707070" d="M28 0h12v14H28z"/><path fill="#909090" d="M42 0h12v14H42z"/>
    <path fill="#aaa" d="M56 0h12v14H56z"/><path fill="#ccc" d="M70 0h12v14H70z"/>
    <path fill="#eee" d="M84 0h12v14H84z"/>
  </svg>
  <div id="appearance" role="radiogroup" aria-label="界面明暗">
    <label title="跟随系统">
      <input type="radio" name="ncc-theme" aria-label="跟随系统" value="system" checked>
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <rect x="2" y="4" width="20" height="14" rx="2"/><path d="M8 21h8m-4-3v3"/>
      </svg><span>跟随系统</span>
    </label>
    <label title="浅色">
      <input type="radio" name="ncc-theme" aria-label="浅色" value="light">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="5"/><path d="M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2"/>
      </svg><span>浅色</span>
    </label>
    <label title="深色">
      <input type="radio" name="ncc-theme" aria-label="深色" value="dark">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M21 14A9.2 9.2 0 0 1 10 3 9.2 9.2 0 1 0 21 14Z"/>
      </svg><span>深色</span>
    </label>
  </div>
</header>
"""

# 在 Gradio 挂载前恢复浏览器偏好，避免首屏闪烁。跟随系统时由 CSS 响应系统变化。
_THEME_HEAD = """
<script>
(() => {
    try {
        const mode = localStorage.getItem("ncc.theme");
        if (mode === "light" || mode === "dark") document.documentElement.dataset.nccTheme = mode;
    } catch { /* 禁用本地存储时仍可在当前页面切换。 */ }
})();
</script>
"""

_BIND_THEME = """
() => {
    const picker = document.getElementById("appearance");
    const root = document.documentElement;
    for (const radio of picker.querySelectorAll("input")) {
        radio.checked = radio.value === (root.dataset.nccTheme || "system");
    }
    picker.onchange = event => {
        const mode = event.target.value;
        if (mode === "system") delete root.dataset.nccTheme;
        else root.dataset.nccTheme = mode;
        try { localStorage.setItem("ncc.theme", mode); } catch { /* 仅在当前页面生效。 */ }
    };
    return [];
}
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
        cfg = ConfigManager().load_correction()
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
    theme = gr.themes.Base(
        primary_hue="neutral", secondary_hue="neutral", neutral_hue="neutral",
        font=["Segoe UI", "Microsoft YaHei UI", "PingFang SC", "sans-serif"],
        font_mono=["Consolas", "monospace"],
    ).set(
        body_background_fill="var(--ncc-page)", body_background_fill_dark="var(--ncc-page)",
        body_text_color="var(--ncc-text)", body_text_color_dark="var(--ncc-text)",
        block_border_width="1px", block_radius="5px", layout_gap="14px",
    )
    assets = Path(__file__).parent
    css = (assets / "darkroom.css").read_text(encoding="utf-8")
    landscape = (assets / "landscape.svg").read_text(encoding="utf-8")
    # 页面背景与浏览器控件也要随主题变化，调色板放在 Gradio 组件范围之外。
    palette = (assets / "palette.css").read_text(encoding="utf-8")
    return {"theme": theme, "css": css.replace("__LANDSCAPE__", quote(landscape)),
            "head": f"<style>{palette}</style>{_THEME_HEAD}"}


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
    for name in ("warmth_enabled", "debug_enabled", "refine_points", "review_points"):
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
                  f"模型请求超时 {cfg.vlm_timeout} 秒　·　参考点复核{'开启' if cfg.review_points else '关闭'}")
        if warning:
            summary += f"　{warning}"
    except (OSError, ValueError, TypeError) as exc:
        return f'<div class="config-bar"><b>请检查配置文件</b>{escape(str(exc))}</div>'
    return (f'<details class="config-bar"><summary><b>配置文件</b><span>{escape(summary)}</span></summary>'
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

    with gr.Accordion("胶片与色阶", open=False, elem_id="levels"):
        with gr.Row():
            choice("film_type", "胶片类型", [("负片", "negative"), ("正片", "positive")])
            number("levels_percentile")

    with gr.Accordion("偏色检测", open=False, elem_id="detection"):
        choice("detector_mode", "检测后端", [
            ("自动选择", "auto"), ("启发式算法", "heuristic"), ("视觉模型 API", "vlm_api"),
        ], info="先纠偏，再叠加暖调。迭代次数设为 0 可跳过纠偏。已配置密钥时，色罩分析仍会使用模型。")
        with gr.Row():
            number("max_iterations")
            number("cast_threshold")

    with gr.Accordion("模型与服务", open=False, elem_id="service"):
        choice("provider", "服务商", [("自动选择", "auto")] +
               [(p.label, p.id) for p in PROVIDERS.values()])
        controls["model"] = gr.Textbox(label="模型名称", placeholder="跟随配置或所选服务的默认模型")
        choice("review_points", "模型复核参考点", [("开启", "on"), ("关闭", "off")],
               info="向同一模型发送标注预览和采样结果。模型可多轮试采，直到明确确认。请求次数和费用随图片而变化。")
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
    return controls


def build_demo():
    import gradio as gr
    from ui.upload import ScanFiles

    # Gradio 6 将外观参数从 Blocks 移到了 launch。
    style = {} if "css" in signature(gr.Blocks.launch).parameters else _appearance(gr)
    with gr.Blocks(title="底片校色", analytics_enabled=False, delete_cache=(3600, 86400),
                   **style) as demo:
        gr.HTML(_HEADER, elem_id="branding")
        summary = gr.HTML(elem_id="config")
        pairs = gr.State([])
        point_targets = gr.State({})

        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="sidebar", min_width=0):
                with gr.Column(elem_id="import-panel", min_width=0):
                    gr.HTML(f'<div class="section-title">导入原图<small>每批最多 {BATCH_LIMIT} 张</small></div>')
                    source_type = gr.Radio(
                        [("选择图片", "multiple"), ("文件夹（含子目录）", "directory")],
                        value="multiple", show_label=False, container=False, elem_id="source-type",
                    )

                    def uploader(kind):
                        return ScanFiles(
                            label=f"上传原图 · 最多 {BATCH_LIMIT} 张", file_count=kind, type="filepath",
                            file_types=sorted(IMAGE_EXTENSIONS) if kind == "multiple" else None,
                            interactive=True, height=138, value=None, show_label=False, elem_id="scans",
                        )

                    files = uploader("multiple")
                    run = gr.Button("开始校色", variant="primary", size="lg", elem_id="run")
                with gr.Column(elem_id="settings", min_width=0):
                    gr.HTML('<div class="section-title">临时设置</div>'
                            '<div class="hint">未填项跟随配置，修改不会写回文件。</div>')
                    controls = _controls(gr)
                    with gr.Accordion("导出设置", open=False, elem_id="export"):
                        filename = gr.Textbox(label="单张导出文件名", placeholder="留空沿用原名与格式")
                        bundle = gr.Checkbox(label="批量处理时同时生成 ZIP")
                    reset = gr.Button("恢复配置文件设置", size="sm", elem_id="reset")
            with gr.Column(elem_id="studio", min_width=0):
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
                    before = gr.Image(label="原图预览", elem_id="original", interactive=False, format="png",
                                      height="var(--frame-height, 360px)", min_width=0, **image_kwargs)
                    after = gr.Image(label="校色预览", elem_id="warmth-output", interactive=False, format="png",
                                     height="var(--frame-height, 360px)", min_width=0, **image_kwargs)
                with gr.Column(elem_id="warmth-panel", min_width=0):
                    gr.HTML('<div class="section-title">暖调实时预览<span id="warmth-status">未叠加</span></div>')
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
                    gr.HTML('<div class="hint">预览沿用上次纠偏。再次点击「开始校色」更新下载和报告。'
                            '选「无色偏」会在校色时跳过纠偏。</div>')
                # 滑块总有数值，只有手动调整才覆盖下一批的配置（包括显式的 0）。
                strength_override = gr.Textbox(value="", visible=False)
                controls.update(warmth_enabled=toggle, warmth_style=preset, warmth_strength=strength_override)
                defaults = gr.Textbox(visible=False)
                downloads = gr.File(label="下载校色结果", file_count="multiple", height=160,
                                    interactive=False, visible=False)
                report = gr.Textbox(
                    label="校色报告", lines=2, max_lines=14, interactive=False, elem_id="report",
                    placeholder="网页预览为 8 位。校色后可在此下载原分辨率文件。",
                )
        gr.HTML(
            '<div class="footnote">本机运行　·　使用模型时，预览图会发送到所选服务。'
            '<a target="_blank" rel="noopener noreferrer" href="https://github.com/rebinelee/negative-color-corrector">'
            '项目说明 ↗</a></div>', elem_id="notice",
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
        demo.load(None, js=_BIND_THEME, queue=False)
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


def launch_options(demo):
    """各版本启动参数，浏览器测试与本机界面共用。"""
    import gradio as gr

    kwargs = _appearance(gr) if "css" in signature(demo.launch).parameters else {}
    if "run_history" in signature(demo.launch).parameters:
        kwargs["run_history"] = False
    return kwargs


def launch(server_name: str = "127.0.0.1", server_port: int = 7860):
    """仅监听本地地址，关闭公开分享及浏览器运行记录。"""
    demo = build_demo()
    demo.launch(server_name=server_name, server_port=server_port, share=False, **launch_options(demo))


if __name__ == "__main__":
    launch()
