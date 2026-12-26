"""CLI 和 Web UI 共用的校色配置。每批读取一次，覆盖值不写回配置文件。"""

from dataclasses import dataclass, field
from typing import Optional

from .config_manager import AppConfig, ConfigManager, DebugConfig
from .engine import CorrectionConfig
from .model_provider import PROVIDERS, api_origin, canonical_provider, provider_for_base


@dataclass
class PipelineOptions:
    """None 代表沿用配置。auto、False、0 和显式指定的默认值都是有效覆盖。"""
    film_type: Optional[str] = None
    warmth_style: Optional[str] = None
    warmth_enabled: Optional[bool] = None
    warmth_strength: Optional[float] = None
    levels_percentile: Optional[float] = None
    detector_mode: Optional[str] = None
    max_iterations: Optional[int] = None
    cast_threshold: Optional[float] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    reasoning_effort: Optional[str] = None
    timeout: Optional[int] = None
    debug_enabled: Optional[bool] = None
    reference_weighting: Optional[str] = None
    vlm_preview: Optional[str] = None
    refine_points: Optional[bool] = None
    review_points: Optional[bool] = None


def _infer_provider(target: Optional[str], model: str) -> str:
    if target:
        return target
    if "/" in model:
        return "openrouter"
    if "deepseek" in model.lower():
        return "deepseek"
    if "gemini" in model.lower():
        return "gemini"
    return "openai"


def _saved_route(cfg: AppConfig, configured: str) -> tuple[str, str]:
    """仅用持久化配置判断模型归属和密钥来源，临时覆盖不能建立信任。"""
    base = cfg.detector.api_base.strip()
    try:
        target = provider_for_base(base) if base else None
    except ValueError:
        # 生效地址已单独校验。被覆盖的无效地址不能用于复用密钥。
        return configured, ""
    if configured == "auto":
        configured = _infer_provider(target, cfg.detector.model)
    return configured, base


def resolve_vlm(options: PipelineOptions, cfg: AppConfig, cfg_mgr: ConfigManager,
                *, require_vlm: bool = False) -> tuple[str, str, str]:
    """先确定目标服务，再读取该服务的密钥。"""

    configured = canonical_provider(cfg.detector.provider or "auto")
    provider_id = canonical_provider(options.provider or configured)
    model = options.model or cfg.detector.model
    base = cfg.detector.api_base if options.api_base is None else options.api_base
    if base and not base.strip():
        raise ValueError("API 地址不能仅包含空白字符")
    base = base.strip()
    target = provider_for_base(base) if base else None
    if provider_id == "auto":
        provider_id = _infer_provider(target, model)
    elif provider_id not in PROVIDERS:
        raise ValueError(f"未知 Provider: {provider_id}")

    provider = PROVIDERS[provider_id]
    if not base and provider_id == "custom":
        base = (cfg.providers.custom_api_base or "").strip()
        if not base:
            raise ValueError("Custom Provider 需要 API 地址（--api-base 或 providers.custom_api_base）")
        target = provider_for_base(base)
    # local 可显式使用局域网地址，custom 也可对本机接口使用已绑定的自定义密钥。
    if target and target != provider_id and {target, provider_id} != {"local", "custom"}:
        raise ValueError(
            f"API 地址与 Provider {provider_id} 不匹配，请检查 API 地址（--api-base 或 detector.api_base）。"
            "使用第三方代理时请配置 custom Provider 和对应密钥。"
        )
    saved_provider, saved_base = _saved_route(cfg, configured)
    if options.model is None and provider.default_model and (
        model == PROVIDERS["openrouter"].default_model
        or (options.provider not in (None, "auto") and provider_id != saved_provider)
    ):
        model = provider.default_model
    key = (options.api_key or "").strip()
    if not key and provider_id == "local" and cfg.providers.local_api_key:
        # 本地服务可免密。切换协议、主机或端口时不转发已保存的密钥。
        local_base = saved_base if saved_provider == "local" else ""
        if not cfg.detector.api_base and configured in ("auto", "local"):
            local_base = provider.base_url
        if local_base and api_origin(local_base) == api_origin(base or provider.base_url):
            key = cfg_mgr.get_api_key("local").strip()
    if not key and provider.requires_key:
        if provider_id == "custom":
            custom_base = cfg.providers.custom_api_base.strip()
            if not custom_base and saved_provider == "custom":
                custom_base = saved_base
            if not custom_base or api_origin(custom_base) != api_origin(base):
                raise ValueError("自定义地址与已保存的密钥来源不匹配，请指定对应的 API Key（--api-key）")
        key = (cfg_mgr.get_api_key(provider_id) or "").strip()
        if require_vlm and not key:
            raise ValueError(f"{provider.label} 缺少 API Key，请配置该服务的密钥或使用 --api-key")
    return model, base or provider.base_url, key


def build_correction_config(
    cfg_mgr: ConfigManager, options: PipelineOptions,
) -> tuple[CorrectionConfig, str]:
    """加载配置，绑定服务与密钥。可选 VLM 不可用时保留本地校色并返回提示。"""
    cfg_mgr.init_default_config()
    warmth = {name: value for name, value in vars(options).items()
              if name.startswith("warmth_") and value is not None}
    # 显式选择风格时同时决定开关，手动关闭优先。
    if options.warmth_style is not None:
        warmth["warmth_enabled"] = options.warmth_style != "none" and warmth.get("warmth_enabled", True)
    cfg = cfg_mgr.load(correction_overrides=warmth, review_points_override=options.review_points)
    correction, detector = cfg.correction, cfg.detector

    def use(value, configured):
        return configured if value is None else value

    warmth_style = correction.warmth_style
    if options.warmth_style is None and options.warmth_enabled is True and warmth_style == "none":
        # 配置中的 none 没有可开启的风格，显式开启时使用默认自然暖调。
        warmth_style = CorrectionConfig.warmth_style

    mode = use(options.detector_mode, detector.mode)
    timeout = use(options.timeout, detector.timeout)
    required = mode == "vlm_api" or detector.review_points
    warning = ""
    try:
        if timeout <= 0:
            raise ValueError("模型请求超时必须大于 0 秒")
        model, base, key = resolve_vlm(options, cfg, cfg_mgr, require_vlm=required)
    except ValueError as exc:
        if required:
            raise ValueError(f"Provider 配置错误: {exc}") from exc
        warning = f"已禁用可选 VLM，继续离线校色: {exc}"
        model, base, key = "", "", ""

    debug = DebugConfig(
        enabled=use(options.debug_enabled, cfg.debug.enabled),
        reference_weighting=use(options.reference_weighting, cfg.debug.reference_weighting),
        refine_points=use(options.refine_points, cfg.debug.refine_points),
        vlm_preview=use(options.vlm_preview, cfg.debug.vlm_preview),
    )
    if not debug.enabled and (
        options.reference_weighting in ("weighted", "both")
        or options.refine_points
        or options.vlm_preview in ("invert", "original")
    ):
        warning = (warning + "\nDebug 已关闭，本次忽略调试选项，使用默认预览、等权校色并沿用原文件名。").strip()
    elif debug.enabled and debug.refine_points and detector.review_points:
        warning = "已开启模型复核，本次跳过 Debug 参考点局部优化（refine_points）。"

    return CorrectionConfig(
        debug=debug,
        film_type=use(options.film_type, correction.film_type),
        warmth_style=warmth_style,
        warmth_enabled=correction.warmth_enabled,
        warmth_strength=correction.warmth_strength,
        levels_percentile=use(options.levels_percentile, correction.levels_percentile),
        detector_mode=mode,
        max_iterations=use(options.max_iterations, detector.max_iterations),
        cast_threshold=use(options.cast_threshold, detector.cast_threshold),
        vlm_api_key=key,
        vlm_api_base=base,
        # 显式启用 VLM 时，只有免密服务商能通过 resolve_vlm 的空密钥校验。
        vlm_allow_keyless=required and not key,
        vlm_model=model,
        vlm_timeout=timeout,
        review_points=detector.review_points,
        vlm_reasoning_effort=use(options.reasoning_effort, detector.reasoning_effort),
    ), warning
