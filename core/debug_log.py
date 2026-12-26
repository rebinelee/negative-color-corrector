"""每张输入独立的 UTF-8 JSON Lines 日志。并发请求不共享文件或重定向 stdout。"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from time import monotonic
import traceback
from urllib.parse import urlsplit

import numpy as np


_current = ContextVar("correction_log", default=None)
_reasoning_tag = re.compile(r"<(/?)(?:think|thinking|reasoning)\b[^>]*>", re.I)
_private_field = re.compile(r"(?:api[_-]?key|authorization|token|password|image_b64|image_url)$", re.I)
_image = re.compile(r"data:image/[^;,\s]+;base64,[a-zA-Z0-9+/=_-]+", re.I)
# urllib3 连接异常会把主机和请求路径分开打印，例如 "with url: /v1?key=..."。
_url_query = re.compile(r'((?:https?://|(?<![\w/])/)[^\s?"]*)\?[^\s"]+', re.I)
_credentials = re.compile(
    r"""(?i)(bearer\s+|(?:api[_-]?key|token|password|authorization)["']?\s*[:=]\s*["']?)(?:bearer\s+)?[^&\s"',}]+"""
)


def strip_reasoning(value: str) -> str:
    """移除兼容接口混在正文中的推理块。截断时也不保留未闭合的推理文本。"""
    if "<" not in value:
        return value
    parts = []
    start = depth = 0
    for tag in _reasoning_tag.finditer(value):
        if tag[1]:
            # 有些接口省略开头的 <think>，只输出结束标签。
            depth = max(0, depth - 1)
        else:
            if depth == 0:
                parts.append(value[start:tag.start()])
            depth += 1
        start = tag.end()
    if depth == 0:
        parts.append(value[start:])
    return "".join(parts)


def redact_text(value: str, secret: str = "") -> str:
    """日志与用户可见的诊断信息共用脱敏规则。"""
    value = strip_reasoning(value)
    if secret:
        value = value.replace(secret, "***")
    value = _image.sub("[image omitted]", value)
    value = re.sub(r"(https?://)[^/\s@]+@", r"\1", value, flags=re.I)
    value = _url_query.sub(r"\1", value)
    return _credentials.sub(r"\1***", value)


def _clean(value, secret):
    if isinstance(value, str):
        return redact_text(value, secret)
    if isinstance(value, dict):
        return {
            key: ("***" if _private_field.search(key) else _clean(v, secret))
            for key, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_clean(v, secret) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    # 避免意外序列化像素数组、请求对象或二进制数据。
    return f"[{type(value).__name__} omitted]"


def event(name, **fields):
    active = _current.get()
    if active is not None:
        write, _ = active
        write(name, fields)


def diagnostic(message):
    """保留原有控制台输出，同时记录重试、降级、缓存等诊断消息。"""
    active = _current.get()
    print(redact_text(message, active[1] if active else ""))
    event("message", text=message)


def record_input(pixels):
    if _current.get() is not None:
        event("decoded", width=pixels.shape[1], height=pixels.shape[0], dtype=str(pixels.dtype),
              minimum=pixels.min(), maximum=pixels.max())


def record_result(mode, result):
    if _current.get() is None:
        return
    mask = result.mask_info
    event("result", mode=mode, bit_depth=result.bit_depth, method=mask.method,
          reference_rgb=(mask.ref_r, mask.ref_g, mask.ref_b),
          scales=(mask.scale_r, mask.scale_g, mask.scale_b), confidence=mask.confidence,
          points=mask.neutral_points, point_scales=mask.point_scales,
          confidences=mask.point_confidences, weights=mask.point_weights,
          warmth=result.warm_style, iterations=result.iterations, cast_source=result.cast_source,
          final_cast=asdict(result.final_cast) if result.iterations and result.final_cast is not None else None,
          warning=result.detector_warning)


@contextmanager
def debug_session(source, targets, config, warning, *, entry):
    """在解码前创建日志，成功和失败均结束记录，日志名与导出文件一起去重。"""
    if not config.debug.enabled:
        yield
        return

    path = targets["log"]
    start = monotonic()
    with path.open("x", encoding="utf-8", buffering=1, errors="backslashreplace") as stream:
        write_error = None

        def write(name, fields):
            # 日志写入失败不能触发模型重试或改变选点。在本张图处理结束后报告。
            nonlocal write_error
            if write_error is not None:
                return
            record = {
                "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "elapsed_ms": round((monotonic() - start) * 1000, 3),
                "event": name, **_clean(fields, config.vlm_api_key),
            }
            try:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            except OSError as exc:
                write_error = exc

        token = _current.set((write, config.vlm_api_key))
        try:
            settings = {key: getattr(config, key) for key in (
                "film_type", "levels_percentile", "warmth_enabled",
                "warmth_style", "warmth_strength", "detector_mode", "cast_threshold",
                "max_iterations", "vlm_model", "vlm_reasoning_effort", "vlm_timeout",
                "vlm_allow_keyless", "review_points",
            )}
            settings["debug"] = asdict(config.debug)
            settings["vlm_host"] = urlsplit(config.vlm_api_base).hostname
            event("start", entry=entry, source=Path(source).name, config=settings,
                  files={mode: p.name for mode, p in targets.items()}, warning=warning)
            yield
        except Exception as exc:
            event("failure", error_type=type(exc).__name__, error=str(exc),
                  traceback=traceback.format_exc())
            raise
        else:
            event("complete")
            if write_error is not None:
                raise OSError(f"调试日志 {path.name} 写入失败: {write_error}") from write_error
        finally:
            _current.reset(token)
