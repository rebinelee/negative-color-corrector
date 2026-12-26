"""
AI 偏色检测器 — Color Cast Detector

负责：检测校色结果是否偏色，并返回偏色方向 + 程度
设计：抽象接口层 + 多后端支持（本地 / API / 启发式）
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import hypot
from typing import Literal, Optional
import io
import json
import base64
import os
import requests
import numpy as np
from .debug_log import diagnostic, event, strip_reasoning
from PIL import Image
from .model_provider import PROVIDERS, api_endpoint, provider_for_base

# ─── 数据类型 ──────────────────────────────────────────────

CastType = Literal["blue", "green", "magenta", "yellow", "cyan",
                   "warm", "cool", "ok"]

# 检测和纠偏共用的 RGB 偏色方向。三分量之和为 0，最大绝对值为 1。
CAST_AXES: dict[CastType, tuple[float, float, float]] = {
    "blue":    (-0.5, -0.5, 1),
    "yellow":  (0.5, 0.5, -1),
    "green":   (-0.5, 1, -0.5),
    "magenta": (0.5, -1, 0.5),
    "cyan":    (-1, 0.5, 0.5),
    "warm":    (1, 0, -1),
    "cool":    (-1, 0, 1),
}

REASONING_EFFORT_CHOICES = (
    "auto", "off", "minimal", "low", "medium", "high",
)

VLM_MAX_IMAGE_EDGE = 4096
VLM_TEMPERATURE = 0.1


@dataclass
class CastResult:
    """偏色检测结果"""
    cast_type: CastType        # 偏色方向
    severity: float            # 偏色程度 0.0 ~ 1.0（0=无，1=严重）
    confidence: float          # 置信度 0.0 ~ 1.0
    neutral_score: float       # 中性灰自然度 0.0 ~ 1.0
    detail: str = ""           # 额外说明

    @property
    def is_ok(self) -> bool:
        return not self.needs_correction(0.15)

    def needs_correction(self, threshold: float) -> bool:
        return self.cast_type in CAST_AXES and self.severity > 0 and self.severity >= threshold


# ─── 抽象基类 ──────────────────────────────────────────────

class CastDetector(ABC):
    """偏色检测器基类 — 所有后端继承此接口"""

    @abstractmethod
    def detect(self, image: np.ndarray) -> CastResult:
        """输入 RGB 图像 (H,W,3)，返回偏色检测结果"""
        ...

    @abstractmethod
    def name(self) -> str:
        """返回检测器名称，用于 UI 显示"""
        ...

    @property
    def display_name(self) -> str:
        """用户友好的显示名称"""
        return self.name()


# ══════════════════════════════════════════════════════════
#  后端 1：启发式规则（零依赖，保底方案）
# ══════════════════════════════════════════════════════════

class HeuristicCastDetector(CastDetector):
    """
    基于 RGB 通道均值和中性灰区域分析的启发式检测。
    不需要任何 AI 模型，纯算法判断。
    """

    def name(self) -> str:
        return "heuristic"

    @property
    def display_name(self) -> str:
        return "启发式算法"

    def detect(self, image: np.ndarray) -> CastResult:
        h, w = image.shape[:2]

        # 1. 全图通道均值
        mean_r = np.mean(image[:,:,0])
        mean_g = np.mean(image[:,:,1])
        mean_b = np.mean(image[:,:,2])

        # 2. 采样画面下半部分的"可能中性灰"区域
        bottom = image[int(h*0.5):, :, :]
        gray_mask = self._find_gray_pixels(bottom)
        if np.sum(gray_mask) > 100:
            gray_r = np.mean(bottom[:,:,0][gray_mask])
            gray_g = np.mean(bottom[:,:,1][gray_mask])
            gray_b = np.mean(bottom[:,:,2][gray_mask])
        else:
            gray_r, gray_g, gray_b = mean_r, mean_g, mean_b

        # 3. 计算偏色方向
        neutral = (gray_r + gray_g + gray_b) / 3
        delta_r = (gray_r - neutral) / 255.0
        delta_g = (gray_g - neutral) / 255.0
        delta_b = (gray_b - neutral) / 255.0

        severity = max(abs(delta_r), abs(delta_g), abs(delta_b))
        cast_type = self._classify_cast(delta_r, delta_g, delta_b)
        neutral_score = max(0, 1.0 - severity * 3)

        return CastResult(
            cast_type=cast_type,
            severity=min(severity, 1.0),
            confidence=0.6,
            neutral_score=neutral_score,
            detail=f"中性灰参考 RGB: ({gray_r:.0f}, {gray_g:.0f}, {gray_b:.0f})"
        )

    def _find_gray_pixels(self, img: np.ndarray) -> np.ndarray:
        """提取亮度适中、饱和度低的像素（可能是中性灰）"""
        gray = np.mean(img, axis=2)
        sat = np.abs(img[:,:,0].astype(float) - gray) \
            + np.abs(img[:,:,1].astype(float) - gray) \
            + np.abs(img[:,:,2].astype(float) - gray)
        saturation = sat / 3
        brightness_mask = (gray > 30) & (gray < 220)
        sat_mask = saturation < 30
        return brightness_mask & sat_mask

    def _classify_cast(self, dr: float, dg: float, db: float) -> CastType:
        """在去除亮度的 RGB 平面上，选择投影最大的偏色方向。"""
        if abs(dr) + abs(dg) + abs(db) < 0.02:
            return "ok"

        def projection(name: CastType) -> float:
            r, g, b = CAST_AXES[name]
            return (dr * r + dg * g + db * b) / hypot(r, g, b)

        return max(CAST_AXES, key=projection)


# ══════════════════════════════════════════════════════════
#  后端 2：VL 模型 API（通过兼容 API 调用）
# ══════════════════════════════════════════════════════════

class VLModelCastDetector(CastDetector):
    """
    使用视觉语言模型的 API 进行偏色检测。
    兼容 OpenRouter、OpenAI 和本地 OpenAI 兼容服务。
    """

    def __init__(self, api_base: str = "", api_key: str = "",
                 model: str = "openrouter/openai/gpt-4o-mini",
                 timeout: int = 30, reasoning_effort: str = "auto"):
        self.api_base = api_base
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort

    def name(self) -> str:
        return f"vlm_api:{self.model}"

    @property
    def display_name(self) -> str:
        return f"VL模型 ({self.model})"

    def detect(self, image: np.ndarray) -> CastResult:
        """调用 VL 模型 API 分析偏色

        Raises:
            RuntimeError: API 调用失败时抛出，包含原始错误信息
        """
        img_b64 = _encode_image(image)
        response_text = _call_vlm_api(
            api_base=self.api_base,
            api_key=self.api_key,
            model=self.model,
            prompt=self._build_prompt(),
            image_b64=img_b64,
            timeout=self.timeout,
            reasoning_effort=self.reasoning_effort,
        )
        return self._parse_response(response_text)

    def _build_prompt(self) -> str:
        return """Analyze this color-negative-corrected photo for color cast.
Respond in this exact JSON format:
{"cast": "blue|green|magenta|yellow|cyan|warm|cool|ok",
"severity": 0.0-1.0,
"neutral_score": 0.0-1.0,
"detail": "short observation"}

Check: Are whites/greys neutral? Sky natural? Brick/warm tones red-brown?"""

    def _parse_response(self, response: str) -> CastResult:
        try:
            data = json.loads(response)
            if not isinstance(data, dict):
                raise ValueError("偏色检测结果必须是对象")
            cast_type = data.get("cast", "ok")
            if cast_type != "ok" and cast_type not in CAST_AXES:
                raise ValueError("未知偏色方向")
            raw_severity = data.get("severity", 0)
            severity = float(raw_severity)
            if isinstance(raw_severity, bool) or not 0 <= severity <= 1:
                raise ValueError("偏色程度必须是 0 到 1 之间的有限数")
            neutral_score = float(data.get("neutral_score", 0.7))
            detail = data.get("detail", "")
            diagnostic(f"[VLM] cast={cast_type}, severity={severity:.3f}, "
                  f"neutral_score={neutral_score:.2f}, detail={detail}")
            return CastResult(
                cast_type=cast_type,
                severity=severity,
                confidence=0.85,
                neutral_score=neutral_score,
                detail=detail,
            )
        except (ValueError, TypeError, OverflowError):
            diagnostic(f"[VLM] 响应解析失败: {response[:200]}")
            return CastResult("ok", 0, 0, 0.5,
                              detail="模型响应解析失败")


# ══════════════════════════════════════════════════════════
#  后端 3：本地 ONNX 模型（轻量，设备端运行）
# ══════════════════════════════════════════════════════════

class ONNXCastDetector(CastDetector):
    """
    使用本地 ONNX 模型推理。
    优点：离线可用、低延迟、无 API 费用。
    """

    def __init__(self, model_path: str = "models/cast_detector.onnx"):
        self.model_path = model_path
        self.session = None

    def name(self) -> str:
        return "onnx_local"

    @property
    def display_name(self) -> str:
        return "本地ONNX模型"

    def _load_model(self):
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(self.model_path)
        except ImportError:
            raise RuntimeError("需要安装 onnxruntime: pip install onnxruntime")
        except FileNotFoundError:
            raise RuntimeError(f"模型文件不存在: {self.model_path}")

    def detect(self, image: np.ndarray) -> CastResult:
        if self.session is None:
            self._load_model()

        # 预处理
        img_pil = Image.fromarray(image)
        img_resized = img_pil.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32) / 255.0
        img_array = np.transpose(img_array, (2, 0, 1))
        img_array = np.expand_dims(img_array, axis=0)

        # 推理
        input_name = self.session.get_inputs()[0].name
        output = self.session.run(None, {input_name: img_array})[0]

        # TODO: 解析模型输出
        raise NotImplementedError("需要先训练偏色检测模型")


# ══════════════════════════════════════════════════════════
#  可用后端列表（供 UI 使用）
# ══════════════════════════════════════════════════════════

DETECTOR_BACKENDS = {
    "auto":       "自动选择 (推荐)",
    "heuristic":  "启发式算法 (离线, 无需API)",
    "onnx":       "本地模型 (ONNX, 需预先训练)",
    "vlm_api":    "VL模型 (需API Key, 最准确)",
}


def get_available_backends() -> list[dict]:
    """返回当前环境可用的后端列表（供UI显示）

    每个元素: {"mode": str, "label": str, "available": bool, "doc": str}
    """
    results = []
    for mode, label in DETECTOR_BACKENDS.items():
        available = True
        if mode == "onnx":
            try:
                import onnxruntime  # noqa
                import os
                available = os.path.exists("models/cast_detector.onnx")
            except ImportError:
                available = False
        elif mode == "vlm_api":
            available = True  # 始终显示，让用户配 Key
        results.append({
            "mode": mode,
            "label": label,
            "available": available,
            "doc": get_backend_doc(mode),
        })
    return results


def get_backend_label(mode: str) -> str:
    return DETECTOR_BACKENDS.get(mode, mode)


def get_backend_doc(mode: str) -> str:
    docs = {
        "auto": "自动尝试 ONNX → VL模型 → 启发式，选第一个可用的",
        "heuristic": "纯算法计算，零依赖，速度最快",
        "onnx": "加载本地 ONNX 模型，离线可用、低延迟",
        "vlm_api": "调用视觉语言模型 API 分析，准确度最高",
    }
    return docs.get(mode, "")


# ══════════════════════════════════════════════════════════
#  检测器工厂
# ══════════════════════════════════════════════════════════

class DetectorFactory:
    """根据配置创建偏色检测器

    UI 只需传 detector_mode 名称，工厂负责实例化。
    支持用户手动选择后端，也支持自动 fallback。
    """

    @staticmethod
    def create(config: dict) -> tuple[CastDetector, str]:
        """创建偏色检测器

        Args:
            config: 包含以下可选字段
                - detector_mode: 后端模式名, 默认 "auto"
                - onnx_model_path: ONNX 模型路径
                - vlm_api_base/vlm_api_key/vlm_model/vlm_timeout

        Returns:
            (CastDetector 实例, 警告信息) — 警告非空表示发生了降级回退

        Raises:
            RuntimeError: 用户指定的后端不可用
        """
        mode = config.get("detector_mode", "auto")
        warning = ""

        creators = {
            "heuristic": lambda: HeuristicCastDetector(),
            "onnx": lambda: ONNXCastDetector(
                model_path=config.get("onnx_model_path",
                                      "models/cast_detector.onnx")
            ),
            "vlm_api": lambda: VLModelCastDetector(
                api_base=config.get("vlm_api_base", ""),
                api_key=config.get("vlm_api_key", ""),
                model=config.get("vlm_model",
                                 "openrouter/openai/gpt-4o-mini"),
                timeout=config.get("vlm_timeout", 30),
                reasoning_effort=config.get(
                    "vlm_reasoning_effort", "auto"),
            ),
        }

        # ── 用户明确指定的单一后端 ──
        if mode != "auto" and mode in creators:
            try:
                return creators[mode](), ""
            except (RuntimeError, ImportError, FileNotFoundError) as e:
                raise RuntimeError(
                    f"后端 '{mode}' 当前不可用: {e}\n"
                    f"请切换其他后端或使用自动选择模式"
                )

        # ── Auto 模式：逐个尝试 ──
        vlm_error = ""
        if mode == "auto":
            # 1st: ONNX (只有模型文件存在时才尝试)
            onnx_path = config.get("onnx_model_path", "models/cast_detector.onnx")
            if os.path.exists(onnx_path):
                try:
                    return creators["onnx"](), ""
                except Exception:
                    pass
            # 2nd: VL API (有 API Key 时才尝试)
            if config.get("vlm_api_key"):
                try:
                    return creators["vlm_api"](), ""
                except Exception as e:
                    vlm_error = str(e)
            # 3rd: heuristic（一定有）
            if vlm_error:
                warning = f"VLM 不可用，已回退到启发式算法（原因: {vlm_error}）"
            elif not config.get("vlm_api_key"):
                warning = "VLM 不可用（未配置 API Key），已回退到启发式算法"
            else:
                warning = "VLM 不可用，已回退到启发式算法"
            diagnostic(f"[DetectorFactory] {warning}")
            return HeuristicCastDetector(), warning

        raise ValueError(
            f"未知后端模式: '{mode}'，"
            f"可用: {', '.join(creators.keys())}"
        )


# ══════════════════════════════════════════════════════════
#  Helper: 图片编码 & API 调用
# ══════════════════════════════════════════════════════════


def _encode_image(
    image: np.ndarray,
    max_edge: int = VLM_MAX_IMAGE_EDGE,
    quality: int = 92,
) -> str:
    """将 numpy 图像编码为 base64 JPEG"""
    return base64.b64encode(
        _encode_image_bytes(image, max_edge=max_edge, quality=quality)
    ).decode("utf-8")


def _encode_image_bytes(
    image: np.ndarray,
    max_edge: int = VLM_MAX_IMAGE_EDGE,
    quality: int = 92,
) -> bytes:
    """将 numpy 图像编码为 JPEG 字节。"""
    img_pil = Image.fromarray(
        image.astype(np.uint8) if image.dtype != np.uint8
        else image
    )
    if max(img_pil.size) > max_edge:
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        img_pil.thumbnail((max_edge, max_edge), resampling)
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _is_parameter_error(error: object, parameter: str) -> bool:
    """只检查错误定位和消息，忽略校验失败时 input 中回显的请求体。"""
    if isinstance(error, str):
        return parameter in error.lower()
    if isinstance(error, list):
        return any(_is_parameter_error(item, parameter) for item in error)
    if not isinstance(error, dict):
        return False
    if error.get("param"):
        return str(error["param"]).split(".")[0] == parameter
    loc = error.get("loc")
    if isinstance(loc, list) and loc and loc != ["body"]:
        return loc[0] == parameter or loc[:2] == ["body", parameter]
    return any(_is_parameter_error(error.get(key), parameter) for key in ("message", "msg", "detail"))


def _parameter_rejected(resp: requests.Response, parameter: str) -> bool:
    """仅在参数校验错误指向指定字段时才允许省略该字段重试。"""
    if resp.status_code not in (400, 422):
        return False
    try:
        data = resp.json()
    except ValueError:
        return _is_parameter_error(resp.text, parameter)
    error = data.get("error", data) if isinstance(data, dict) else data
    rejected = _is_parameter_error(error, parameter)
    if rejected or not isinstance(error, dict) or error.get("param"):
        return rejected

    # OpenRouter 可能只在 metadata.raw 中提供上游服务的具体错误。
    metadata = error.get("metadata")
    raw = metadata.get("raw") if isinstance(metadata, dict) else None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return _is_parameter_error(raw, parameter)
    return _is_parameter_error(raw.get("error", raw) if isinstance(raw, dict) else raw, parameter)


def _call_vlm_api(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    image_b64: str,
    timeout: int = 30,
    reasoning_effort: str = "auto",
) -> str:
    """调用 OpenAI 兼容的 VL 模型 API。"""
    msg = _chat_completion(
        api_base, api_key, model, _image_messages(prompt, image_b64),
        timeout, reasoning_effort, prompt=prompt,
    )
    content = msg.get("content")
    if content is not None and not isinstance(content, str):
        raise RuntimeError("VLM API 响应的 message.content 应为文本")
    content = strip_reasoning(content or "").strip()
    if content.startswith("```"):
        content = "\n".join(line for line in content.splitlines()
                            if not line.startswith("```")).strip()
    if not content:
        if msg.get("reasoning"):
            raise RuntimeError("API 仅返回推理内容，未返回最终答案，请检查服务端输出限制")
        raise RuntimeError("VLM API 未返回有效的回答文本")
    return content


def _image_messages(prompt: str, image_b64: str, *, mime_type: str = "image/jpeg") -> list:
    return [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
    ]}]


def _chat_completion(api_base, api_key, model, messages, timeout, reasoning_effort,
                     *, prompt, tools=None, session_omissions: Optional[set[str]] = None) -> dict:
    """共用路由、重试和脱敏逻辑。工具轮次允许空正文，并保留续轮所需字段。"""
    headers = {
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if api_base and not api_base.strip():
        raise RuntimeError("VLM API 地址不能仅包含空白字符")
    base = (api_base or PROVIDERS["openrouter"].base_url).strip()
    provider = provider_for_base(base)
    is_openrouter = provider == "openrouter"
    if is_openrouter:
        headers["HTTP-Referer"] = "https://github.com/rebinelee/negative-color-corrector"
        headers["X-Title"] = "Negative Color Corrector"

    effort = _normalize_reasoning_effort(reasoning_effort)

    # 低温采样减少选点和偏色判断的波动，输出长度仍由 API 决定。
    payload = {
        "model": model,
        "temperature": VLM_TEMPERATURE,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools
    else:
        payload["response_format"] = {"type": "json_object"}
    if effort:
        if effort == "off":
            if is_openrouter:
                payload["reasoning"] = {"enabled": False}
            elif _is_gemini_api(base, model):
                if "gemini-3.5" in model.lower():
                    # Gemini 3.5 Flash Lite 不接受 "none"；minimal 是最低档。
                    payload["reasoning_effort"] = "minimal"
                else:
                    payload["reasoning_effort"] = "none"
            else:
                payload["reasoning_effort"] = "none"
        elif is_openrouter:
            payload["reasoning"] = {"effort": effort}
        else:
            payload["reasoning_effort"] = effort

    # 确定 API URL
    url = api_endpoint(base, "chat/completions")

    def send():
        # 只记录文本和请求参数，不能序列化 headers 或含图片的 messages。
        event("vlm_request", model=model, prompt=prompt, timeout=timeout,
              temperature=payload.get("temperature"),
              reasoning=payload.get("reasoning", payload.get("reasoning_effort")))
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        event("vlm_http", status=getattr(response, "status_code", None))
        return response

    # 部分本地或自建接口不实现 JSON 模式，提示词仍要求输出 JSON。
    optional = ["temperature"]
    if provider in ("local", "custom") and "response_format" in payload:
        optional.append("response_format")
    if session_omissions:
        for param in session_omissions.intersection(optional):
            del payload[param]
    while True:
        resp = send()
        if resp.ok:
            break
        rejected = [p for p in optional if p in payload and _parameter_rejected(resp, p)]
        if not rejected:
            break
        diagnostic(f"[VLM] 接口拒绝 {', '.join(rejected)}，省略后重试")
        payload = {k: v for k, v in payload.items() if k not in rejected}
    if not resp.ok:
        # 尝试提取 API 返回的错误信息
        try:
            err_body = resp.json()
            err_msg = err_body.get("error", {}).get("message", resp.text[:200])
        except Exception:
            err_msg = resp.text[:200]
        if api_key:
            err_msg = str(err_msg).replace(api_key, "***")
        raise RuntimeError(
            f"VLM API 错误 {resp.status_code}: {err_msg}"
        )
    try:
        data = resp.json()
    except ValueError as exc:
        raise RuntimeError(
            f"VLM API 响应不是有效 JSON（HTTP {resp.status_code}），请检查 API 地址或代理"
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError("VLM API 响应格式错误，预期为 JSON 对象")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("VLM API 未返回有效的 choices 列表")
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise RuntimeError("VLM API 响应缺少有效的 choices[0].message")
    msg = choice["message"]
    # 只在省略参数后取得有效响应时记住降级，状态由本次复核持有。
    if session_omissions is not None:
        session_omissions.update(p for p in optional if p not in payload)
    content = msg.get("content")
    event("vlm_response", model=data.get("model"),
          content=strip_reasoning(content) if not tools and isinstance(content, str) else None,
          finish_reason=choice.get("finish_reason"), usage=data.get("usage"))
    return msg


def _normalize_reasoning_effort(value: str) -> str:
    """将思考强度规范为 API 参数；auto/空值表示不发送该参数。"""
    effort = str(value or "").strip().lower()
    if effort in ("", "auto", "default"):
        return ""
    if effort not in REASONING_EFFORT_CHOICES:
        diagnostic(f"[VLM] 忽略未知思考强度: {value}")
        return ""
    return effort


def _is_gemini_api(api_base: str, model: str) -> bool:
    """判断请求是否走 Gemini 原生/OpenAI 兼容端点。"""
    return (
        "generativelanguage.googleapis.com" in (api_base or "").lower()
        or (model or "").lower().startswith("gemini")
    )
