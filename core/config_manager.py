"""
配置文件管理 — Config Manager

模仿 OpenClaw 的设计：
- JSON5 格式（支持注释和尾逗号）
- `${ENV_VAR}` 引用环境变量
- 自动加载 + 热重载
- 最小化配置，空文件也能正常工作
"""

import os
import re
import json
from typing import Optional, Any
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .model_provider import canonical_provider
from .warmth import validate_warmth


# ─── 默认配置文件路径 ─────────────────────────────────────

DEFAULT_CONFIG_DIR = os.path.expanduser("~/.negative-corrector")
DEFAULT_CONFIG_PATH = os.path.join(DEFAULT_CONFIG_DIR, "config.json5")


# ─── 配置数据结构 ─────────────────────────────────────────

def validate_review_points(value: object) -> None:
    """文件配置和直接调用都必须显式使用布尔值开启额外的模型请求。"""
    if not isinstance(value, bool):
        raise ValueError("detector.review_points 必须是 true 或 false")


@dataclass
class DetectorConfig:
    """偏色检测器配置"""
    mode: str = "auto"           # auto | heuristic | onnx | vlm_api
    provider: str = "auto"       # auto | openrouter | openai | gemini | deepseek | custom | local
    model: str = "openai/gpt-4o-mini"
    reasoning_effort: str = "auto"  # auto | off | minimal | low | medium | high
    api_base: str = ""           # 自定义 API 地址
    timeout: int = 30
    max_iterations: int = 10
    cast_threshold: float = 0.15
    review_points: bool = False

    def __post_init__(self):
        validate_review_points(self.review_points)


@dataclass
class CorrectionConfig:
    """校色参数配置"""
    film_type: str = "negative"   # negative | positive
    warmth_style: str = "natural" # none | natural | kodak_gold | fuji_superia | cool
    warmth_strength: float = 1.0  # 0.0 ~ 2.0
    warmth_enabled: bool = False  # 默认关闭暖调叠加
    levels_percentile: float = 0.2

    def __post_init__(self):
        validate_warmth(self.warmth_style, self.warmth_strength, self.warmth_enabled)

    @classmethod
    def from_section(cls, section: dict, overrides: Optional[dict] = None):
        if not isinstance(section, dict):
            raise ValueError("config.json5 中的 correction 必须是对象")
        data = {**section, **(overrides or {})}
        return cls(
            film_type=str(data.get("film_type", cls.film_type)),
            warmth_style=data.get("warmth_style", cls.warmth_style),
            warmth_strength=data.get("warmth_strength", cls.warmth_strength),
            warmth_enabled=data.get("warmth_enabled", cls.warmth_enabled),
            levels_percentile=float(data.get("levels_percentile", cls.levels_percentile)),
        )


@dataclass
class ProvidersConfig:
    """Provider API 配置（敏感信息用环境变量引用）"""
    openrouter_api_key: str = "${OPENROUTER_API_KEY}"
    openai_api_key: str = "${OPENAI_API_KEY}"
    gemini_api_key: str = "${GEMINI_API_KEY}"
    deepseek_api_key: str = "${DEEPSEEK_API_KEY}"
    custom_api_key: str = "${NCC_API_KEY}"
    custom_api_base: str = ""
    local_api_key: str = ""


REFERENCE_WEIGHTINGS = ("equal", "weighted", "both")
VLM_PREVIEW_MODES = ("heuristic", "invert", "original")


@dataclass
class DebugConfig:
    enabled: bool = False
    reference_weighting: str = "equal"
    vlm_preview: str = "heuristic"
    refine_points: bool = False

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("debug.enabled 必须是 true 或 false")
        if not isinstance(self.refine_points, bool):
            raise ValueError("debug.refine_points 必须是 true 或 false")
        if self.reference_weighting not in REFERENCE_WEIGHTINGS:
            raise ValueError("debug.reference_weighting 必须是 equal、weighted 或 both")
        if self.vlm_preview not in VLM_PREVIEW_MODES:
            raise ValueError("debug.vlm_preview 必须是 heuristic、invert 或 original")

    @property
    def effective_weighting(self) -> str:
        return self.reference_weighting if self.enabled else "equal"

    @property
    def effective_vlm_preview(self) -> str:
        return self.vlm_preview if self.enabled else "heuristic"

    def suffix_for(self, weighting: str) -> str:
        if not self.enabled:
            return ""
        preview = "" if self.vlm_preview == "heuristic" else f"_{self.vlm_preview}"
        refinement = "_refined" if self.refine_points else ""
        return f"_debug_{weighting}{preview}{refinement}"

    @property
    def file_suffix(self) -> str:
        return self.suffix_for(self.reference_weighting)


@dataclass
class AppConfig:
    """完整应用配置"""
    providers: ProvidersConfig = field(default_factory=ProvidersConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)


# ─── 环境变量解析 ─────────────────────────────────────────

_ENV_VAR_PATTERN = re.compile(r'\$\{([^}]+)\}')


def resolve_env_vars(value: str) -> str:
    """解析字符串中的 ${ENV_VAR} 引用

    例如:
        "${OPENAI_API_KEY}"         → 读取环境变量
        "sk-${SUFFIX}"              → 部分替换
        "直接写死的key"             → 原样返回

    模仿 OpenClaw 的行为。
    """
    if not isinstance(value, str):
        return value

    def _replace(match):
        var_name = match.group(1)
        return os.environ.get(var_name, "")

    return _ENV_VAR_PATTERN.sub(_replace, value)


# ─── JSON5 解析（简易版，不引入额外依赖）───────────────────

# 先匹配完整字符串，避免把地址里的 //、主机名后的 : 或模型标签当作 JSON5 语法。
_QUOTED_STRING = r'"(?:\\.|[^"\\])*"' + "|" + r"'(?:\\.|[^'\\])*'"


def _to_json(text: str) -> tuple[str, list[int]]:
    """转为标准 JSON，并记录每个输出字符（含文件末尾）在原文中的位置。"""
    def strip_comment(match):
        token = match.group()
        return re.sub(r"[^\n]", " ", token) if token.startswith("/") else token

    text = re.sub(_QUOTED_STRING + r"|//[^\n]*|/\*.*?\*/", strip_comment,
                  text, flags=re.DOTALL)
    parts = []
    positions = []
    cursor = 0
    pattern = _QUOTED_STRING + r"|[a-zA-Z_]\w*(?=\s*:)|,(?=\s*[}\]])"
    for match in re.finditer(pattern, text):
        token = match.group()
        if token.startswith('"'):
            continue
        start, end = match.span()
        parts.append(text[cursor:start])
        positions.extend(range(cursor, start))
        if token == ",":
            parts.append(" ")
            positions.append(start)
        elif token.startswith("'"):
            parts.append('"')
            positions.append(start)
            for char in re.finditer(r"\\.|.", token[1:-1], flags=re.DOTALL):
                value = char.group()
                pos = start + 1 + char.start()
                if value == r"\'":
                    value, pos = "'", pos + 1
                elif value == '"':
                    parts.append("\\")
                    positions.append(pos)
                parts.append(value)
                positions.extend(range(pos, pos + len(value)))
            parts.append('"')
            positions.append(end - 1)
        else:  # 为无引号的字段名补引号
            parts.append('"' + token + '"')
            positions.extend([start, *range(start, end), end - 1])
        cursor = end
    parts.append(text[cursor:])
    positions.extend(range(cursor, len(text) + 1))
    return "".join(parts), positions


def _convert_keys_to_lowercase(obj):
    """将 JSON 对象的 key 转为蛇形命名（保持兼容性）"""
    if isinstance(obj, dict):
        return {_camel_to_snake(k): _convert_keys_to_lowercase(v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_keys_to_lowercase(v) for v in obj]
    return obj


def _camel_to_snake(name: str) -> str:
    """驼峰转蛇形: openrouterApiKey → openrouter_api_key"""
    s1 = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', name)
    s2 = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', s1)
    return s2.lower()


def parse_json5(file_path: str) -> dict:
    """解析 JSON5 配置，语法错误的位置以原文件为准。"""
    source = Path(file_path).read_text(encoding="utf-8")
    text, positions = _to_json(source)
    try:
        data = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError as exc:
        # 错误中只提示位置，避免将密钥输出到日志或回退到其他服务。
        pos = positions[exc.pos]
        line = source.count("\n", 0, pos) + 1
        column = pos - source.rfind("\n", 0, pos)
        raise ValueError(
            f"config.json5 解析失败，请检查第 {line} 行第 {column} 列"
        ) from None
    if not isinstance(data, dict):
        raise ValueError("config.json5 顶层必须是对象")
    return _convert_keys_to_lowercase(data)


# ─── 默认配置文件生成 ─────────────────────────────────────

DEFAULT_CONFIG_CONTENT = """// ~/.negative-corrector/config.json5
//
// 底片自动校色 App 配置文件
// 支持 JSON5 语法：注释、尾逗号、单引号
// API Key 建议用 ${ENV_VAR} 引用环境变量，如：
//   openrouter_api_key: "${OPENROUTER_API_KEY}"
// 也可以直接写明文（不推荐）：
//   openrouter_api_key: "sk-or-v1-..."

{
  // ─── Provider API 配置 ───
  providers: {
    // OpenRouter API Key
    openrouter_api_key: "${OPENROUTER_API_KEY}",

    // OpenAI API Key
    openai_api_key: "${OPENAI_API_KEY}",

    // Google Gemini API Key
    gemini_api_key: "${GEMINI_API_KEY}",

    // DeepSeek API Key
    deepseek_api_key: "${DEEPSEEK_API_KEY}",

    // 自定义 API Key（OpenAI 兼容接口）
    custom_api_key: "${NCC_API_KEY}",
    custom_api_base: "",

    // 本地 OpenAI 兼容服务可免密，需鉴权时可填 "${LOCAL_API_KEY}"
    local_api_key: "",
  },

  // ─── 偏色检测器 ───
  detector: {
    // 可选: "auto" | "heuristic" | "onnx" | "vlm_api"
    mode: "auto",

    // API Provider: "auto"(先按地址，再按模型名) | "openrouter" | "openai" | "gemini" | "deepseek" | "custom" | "local"
    // 显式指定后，由该 Provider 决定 API Key、地址和默认模型
    provider: "auto",

    // VL 模型名（detector.mode = "vlm_api" 时使用）
    model: "openai/gpt-4o-mini",

    // 模型思考强度: "auto" | "off" | "minimal" | "low" | "medium" | "high"
    // auto 表示不发送该参数（使用模型默认值）；off 表示显式关闭思考
    reasoning_effort: "auto",

    // 让模型用十字局部图复核、微调参考点。开启后跳过 debug.refine_points
    review_points: false,

    // API 基础地址，例如 http://127.0.0.1:1234/v1，local 留空时使用 http://localhost:11434/v1
    api_base: "",

    // API 超时（秒）
    timeout: 30,

    // 偏色检测最多 10 次。0 跳过纠偏，仍可叠加风格
    max_iterations: 10,

    // 偏色容忍度（低于此值视为 OK）
    cast_threshold: 0.15,
  },

  // ─── 校色参数 ───
  correction: {
    // 底片类型: "negative" | "positive"
    film_type: "negative",

    // 暖调风格: "none" | "natural" | "kodak_gold" | "fuji_superia" | "cool"
    // none 会同时跳过最终偏色检测
    warmth_style: "natural",

    // 是否在纠偏后叠加风格。默认关闭，CLI 或网页显式选择风格可临时开启
    warmth_enabled: false,

    // 暖调强度: 0.0 ~ 2.0
    warmth_strength: 1.0,

    // 色阶裁剪百分位: 0.1 ~ 0.5
    levels_percentile: 0.2,
  },

  // ─── 调试设置 ───
  debug: {
    enabled: false, // Debug 总开关。开启后记录完整日志并标记文件名，关闭后忽略所有调试选项
    reference_weighting: "equal", // 参考点合并方式，仅调试时生效。equal 等权、weighted 加权、both 同时导出
    refine_points: false, // 仅在 detector.review_points 关闭时执行 16 px 局部优化
    vlm_preview: "heuristic", // VLM 选点预览。heuristic 启发式初步校色、invert 仅反色（负片）、original 不反色
  },
}
"""


# ─── 配置管理器 ───────────────────────────────────────────

class ConfigManager:
    """配置管理器

    模仿 OpenClaw 的设计：
        - JSON5 格式配置文件
        - ${ENV_VAR} 引用环境变量
        - 自动加载 + 热重载
        - 极简上手（空文件也能用）

    用法:
        config = ConfigManager()
        api_key = config.get_api_key("openrouter")
        detector_mode = config.get("detector.mode")
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or os.environ.get(
            "NCC_CONFIG_PATH", DEFAULT_CONFIG_PATH
        )
        self._raw_data: dict = {}
        self._app_config: Optional[AppConfig] = None
        self._mtime: float = 0

    # ── 加载 ──

    def load(self, *, correction_overrides: Optional[dict] = None,
             review_points_override: Optional[bool] = None) -> AppConfig:
        """加载配置，在校验前合并本次校色覆盖项，保留文件原始内容。"""
        path = Path(self.config_path)

        if path.exists():
            self._raw_data = parse_json5(self.config_path)
            self._mtime = path.stat().st_mtime
        else:
            print(f"[Config] 配置文件不存在: {self.config_path}")
            print(f"[Config] 使用默认配置")
            print(f"[Config] 可创建配置文件: {self.config_path}")
            self._raw_data = {}

        self._app_config = self._build_config(self._raw_data, correction_overrides, review_points_override)
        return self._app_config

    def load_correction(self) -> CorrectionConfig:
        """只读取校色默认值，避免其他区段的校验错误影响网页实时预览。"""
        data = parse_json5(self.config_path) if Path(self.config_path).exists() else {}
        return CorrectionConfig.from_section(data.get("correction", {}))

    def init_default_config(self) -> str:
        """创建默认配置文件（如果还不存在）"""
        path = Path(self.config_path)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(DEFAULT_CONFIG_CONTENT, encoding="utf-8")
            print(f"[Config] 已创建默认配置文件: {self.config_path}")
        return self.config_path

    # ── 热重载 ──

    def check_reload(self) -> bool:
        """检查配置文件是否已变更，是则重载

        模仿 OpenClaw 的 hot reload 机制。
        """
        path = Path(self.config_path)
        if not path.exists():
            return False
        try:
            new_mtime = path.stat().st_mtime
            if new_mtime > self._mtime:
                self.load()
                print(f"[Config] 配置文件已热重载")
                return True
        except Exception:
            pass
        return False

    # ── 配置读取 ──

    def get(self, key_path: str, default: Any = None) -> Any:
        """按路径读取配置（点号分隔）

        例如:
            config.get("detector.mode")         → "auto"
            config.get("providers.openrouter_api_key") → "..."
            config.get("correction.film_type")  → "negative"
        """
        if self._app_config is None:
            self.load()

        parts = key_path.split(".")
        current = asdict(self._app_config) if self._app_config else {}

        for part in parts:
            if isinstance(current, dict):
                current = current.get(part, {})
            else:
                return default

        return current if current != {} else default

    def get_api_key(self, provider: str) -> str:
        """获取指定 Provider 的 API Key

        读取顺序:
        1. config.json5 中的 providers.xxx_api_key
        2. 自动解析 ${ENV_VAR} 引用
        3. 如果解析后为空，尝试直接读环境变量
        """
        key_map = {
            "openrouter": "openrouter_api_key",
            "openai": "openai_api_key",
            "gemini": "gemini_api_key",
            "deepseek": "deepseek_api_key",
            "custom": "custom_api_key",
            "local": "local_api_key",
        }

        env_map = {
            "openrouter": "OPENROUTER_API_KEY",
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "custom": "NCC_API_KEY",
        }

        if self._app_config is None:
            self.load()

        # 1. 从配置文件读取
        key_name = key_map.get(provider)
        if key_name:
            raw = getattr(self._app_config.providers, key_name, "")
            resolved = resolve_env_vars(raw)
            if resolved:
                return resolved

        # 2. fallback：直接读环境变量
        env_name = env_map.get(provider)
        if env_name:
            env_val = os.environ.get(env_name, "")
            if env_val:
                return env_val

        return ""

    def set(self, key_path: str, value: Any) -> bool:
        """设置配置值并保存到文件"""
        # 这里简化处理，直接修改文件会比较复杂
        # 实际 UI 上修改配置时，应该用专门的配置编辑器
        print(f"[Config] 设置 {key_path} = {value} （需要实现）")
        return False

    # ── 内部构建 ──

    def _build_config(self, data: dict, correction_overrides: Optional[dict] = None,
                      review_points_override: Optional[bool] = None) -> AppConfig:
        """从 dict 构建 AppConfig"""

        for section in ("providers", "detector", "debug"):
            if section in data and not isinstance(data[section], dict):
                raise ValueError(f"config.json5 中的 {section} 必须是对象")
        providers_data = data.get("providers", {})
        detector_data = data.get("detector", {})
        if review_points_override is not None:
            detector_data = {**detector_data, "review_points": review_points_override}
        debug_data = data.get("debug", {})
        local_api_key = providers_data.get("local_api_key")
        if local_api_key is None:
            local_api_key = ""
        elif not isinstance(local_api_key, str):
            raise ValueError("providers.local_api_key 必须是字符串或 null")

        return AppConfig(
            debug=DebugConfig(
                enabled=debug_data.get("enabled", False),
                reference_weighting=debug_data.get("reference_weighting", DebugConfig.reference_weighting),
                refine_points=debug_data.get("refine_points", DebugConfig.refine_points),
                vlm_preview=debug_data.get("vlm_preview", DebugConfig.vlm_preview),
            ),
            providers=ProvidersConfig(
                openrouter_api_key=str(
                    providers_data.get("openrouter_api_key",
                                       "${OPENROUTER_API_KEY}")
                ),
                openai_api_key=str(
                    providers_data.get("openai_api_key",
                                       "${OPENAI_API_KEY}")
                ),
                gemini_api_key=str(
                    providers_data.get("gemini_api_key",
                                       "${GEMINI_API_KEY}")
                ),
                deepseek_api_key=str(
                    providers_data.get("deepseek_api_key",
                                       "${DEEPSEEK_API_KEY}")
                ),
                custom_api_key=str(
                    providers_data.get("custom_api_key", "${NCC_API_KEY}")
                ),
                custom_api_base=str(
                    providers_data.get("custom_api_base", "")
                ),
                local_api_key=local_api_key,
            ),
            detector=DetectorConfig(
                mode=str(detector_data.get("mode", "auto")),
                provider=canonical_provider(str(detector_data.get("provider", "auto"))),
                model=str(detector_data.get("model", "openai/gpt-4o-mini")),
                reasoning_effort=str(
                    detector_data.get("reasoning_effort", "auto")
                ),
                api_base=str(detector_data.get("api_base", "")),
                timeout=int(detector_data.get("timeout", 30)),
                max_iterations=int(detector_data.get("max_iterations", 10)),
                cast_threshold=float(detector_data.get("cast_threshold", 0.15)),
                review_points=detector_data.get("review_points", False),
            ),
            correction=CorrectionConfig.from_section(data.get("correction", {}), correction_overrides),
        )
