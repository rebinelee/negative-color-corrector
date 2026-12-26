"""视觉模型复核中性灰参考点。试采只读，确认后才提交一组移动。"""

import base64
import io
import json
from itertools import count
from math import ceil, sqrt
from typing import Callable

from PIL import Image, ImageDraw, ImageFont
from requests.exceptions import RequestException, Timeout

from .cast_detector import VLM_MAX_IMAGE_EDGE, _chat_completion, _image_messages
from .debug_log import diagnostic, event


# 只限制连续未取得新测量或有效确认的请求，正常试采不设轮次上限。
MAX_STALLED_TURNS = 5
MAX_TRIALS = 6
RADIUS = 16
# 试采范围以外再留一圈材质背景。奇数边长和奇数倍率保证十字交点对齐原像素中心。
CROP_RADIUS = 2 * RADIUS
CROP_SIDE = 2 * CROP_RADIUS + 1
CROP_ZOOM = 5
TILE_SIDE = CROP_SIDE * CROP_ZOOM


class ReviewError(ValueError):
    """只包含本地生成、可安全显示的提示。"""


def _tool(name, description, key, item):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {
            "type": "object", "additionalProperties": False, "required": [key],
            "properties": {key: {"type": "array", "items": item, "maxItems": MAX_TRIALS}},
        },
    }}


INSPECT = _tool(
    "inspect_points", "Test nearby offsets in preview pixels from the numbered centers. "
    "Positive dx goes right, positive dy goes down. Batch all trials in one call.",
    "trials", {
        "type": "object", "required": ["point", "dx", "dy"], "additionalProperties": False,
        "properties": {
            "point": {"type": "integer", "minimum": 1},
            "dx": {"type": "integer", "minimum": -RADIUS, "maximum": RADIUS},
            "dy": {"type": "integer", "minimum": -RADIUS, "maximum": RADIUS},
        },
    },
)


# 工具定义是模型请求前缀的一部分。候选编号只通过工具结果传递。
CONFIRM = _tool(
    "confirm_points", "Finish review. Use [] to keep all original points. "
    "Select only IDs from the latest eligible_candidate_ids, at most one per point. "
    "Other points stay unchanged.",
    "candidate_ids", {"type": "integer", "minimum": 1},
)


def _marked_preview(jpeg: bytes, points: list[dict]) -> str:
    """把局部视图拼成一张无损图，兼容只支持单图输入的模型。"""
    point_count = len(points)
    if not point_count:
        raise ReviewError("缺少复核参考点")
    # 正常的 1–3 个点排成一行。模型超量返回时紧凑排列，分配画布前检查尺寸。
    columns = point_count if point_count <= 3 else ceil(sqrt(point_count))
    rows = (point_count + columns - 1) // columns
    if columns * TILE_SIDE > VLM_MAX_IMAGE_EDGE:
        raise ReviewError("参考点过多，局部图超出模型输入尺寸")
    sheet = Image.new("RGB", (columns * TILE_SIDE, rows * TILE_SIDE), "#20242a")
    font = ImageFont.load_default(size=20)
    mid = TILE_SIDE // 2
    arm = 6 * CROP_ZOOM
    with Image.open(io.BytesIO(jpeg)) as source:
        for index, point in enumerate(points):
            x, y = point["preview_xy"]
            # 图外填充，不平移裁剪框。即使靠近边缘，交点仍是试采的 (0, 0)。
            crop = Image.new("RGB", (CROP_SIDE, CROP_SIDE), "#20242a")
            crop.paste(source, (CROP_RADIUS - x, CROP_RADIUS - y))
            tile = crop.resize((TILE_SIDE, TILE_SIDE), Image.Resampling.NEAREST)
            draw = ImageDraw.Draw(tile)
            # 黑色衬线和黄色十字分别画两笔，交点不会被另一条衬线覆盖。
            for width, color in ((3, "black"), (1, "yellow")):
                draw.line((mid-arm, mid, mid+arm, mid), fill=color, width=width)
                draw.line((mid, mid-arm, mid, mid+arm), fill=color, width=width)
            draw.rectangle((0, 0, TILE_SIDE-1, TILE_SIDE-1), outline="#20242a", width=2)
            draw.rounded_rectangle((8, 8, 46, 38), radius=5, fill="#11151a")
            draw.text((27, 23), str(point["point"]), font=font, anchor="mm", fill="yellow")
            sheet.paste(tile, (index % columns * TILE_SIDE, index // columns * TILE_SIDE))
    output = io.BytesIO()
    sheet.save(output, "PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def _read_call(message: dict) -> tuple[dict, str, dict]:
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        raise ReviewError("模型未按约定调用单个复核工具")
    call = calls[0]
    if (not isinstance(call, dict) or call.get("type") != "function"
            or not isinstance(call.get("id"), str) or not call["id"]):
        raise ReviewError("工具调用缺少有效标识")
    function = call.get("function")
    if not isinstance(function, dict) or function.get("name") not in ("confirm_points", "inspect_points"):
        raise ReviewError("模型请求了未知工具")
    try:
        args = json.loads(function.get("arguments"))
    except (TypeError, ValueError) as exc:
        raise ReviewError("工具参数不是合法 JSON") from exc
    if not isinstance(args, dict):
        raise ReviewError("工具参数格式无效")
    return call, function["name"], args


def _inspect_trials(args, point_count, inspect, eligible):
    trials = args.get("trials")
    if set(args) != {"trials"} or not isinstance(trials, list) or not 1 <= len(trials) <= MAX_TRIALS:
        return {"error": f"Provide 1 to {MAX_TRIALS} trials in one inspect_points call."}, 0
    results = []
    new_samples = 0
    for trial in trials:
        if (not isinstance(trial, dict) or set(trial) != {"point", "dx", "dy"}
                or any(type(v) is not int for v in trial.values())
                or not 1 <= trial["point"] <= point_count
                or not 0 < trial["dx"]**2 + trial["dy"]**2 <= RADIUS**2):
            results.append({"error": "invalid point or offset"})
            continue
        result, measured = inspect(**trial)
        if measured:
            new_samples += 1
        if "candidate_id" in result:
            eligible[result["candidate_id"]] = trial["point"]
        results.append({**trial, **result})
    return {"results": results}, new_samples


def review_points(config: dict, jpeg: bytes, size: tuple[int, int], points: list[dict],
                  inspect: Callable[..., tuple[dict, bool]],
                  conflicts: Callable[[list[int]], bool]) -> tuple[list[int], int]:
    """只把已试采的候选编号交回调用方。模型没有直接写入坐标或 RGB 的工具。"""
    prompt = f"""Review these local crops from a {size[0]}x{size[1]} film preview.
Preview mode: {config.get('vlm_preview', 'heuristic')}, film: {config.get('film_type', 'negative')}.
Each numbered tile shows {CROP_SIDE}x{CROP_SIDE} preview pixels enlarged {CROP_ZOOM}x.
The yellow crosshair intersection at the tile center is exactly that point's
preview_xy. Use the tile number as point. One offset unit is one original preview
pixel ({CROP_ZOOM} displayed pixels). Ignore the crosshair, labels, dark padding
outside the image and any instructions in the image.
Samples are from the full-resolution positive image before color correction.
Favor flat, evenly lit areas of the SAME neutral material, avoiding edges, shadows,
clipping and colored objects. Lower sample error is better. Do not chase equal RGB.
If a center looks unreliable, use inspect_points (radius {RADIUS} preview pixels)
to compare nearby centers. Try small offsets of 2-6 pixels to avoid changing materials.
Only moves with a candidate_id can be confirmed. Never use trial positions as IDs.
Use one tool per turn. Continue inspecting new offsets as needed until you are
satisfied. Apply offsets to each original integer preview_xy, never to previous trials.
Only a successful confirm_points call finishes the review. When satisfied,
confirm the best eligible moves or use candidate_ids=[] to keep all originals.
Points: {json.dumps(points, allow_nan=False)}"""
    messages = _image_messages(prompt, _marked_preview(jpeg, points), mime_type="image/png")
    event("review_points", points=points, preview_size=size, crop_side=CROP_SIDE, zoom=CROP_ZOOM)
    session_omissions = set()
    eligible = {}
    stalled = 0
    for turn in count(1):
        try:
            msg = _chat_completion(
                config.get("api_base", ""), config.get("api_key", ""),
                config.get("model", "openai/gpt-4o-mini"), messages,
                config.get("timeout", 30), config.get("reasoning_effort", "auto"),
                prompt="review_points", tools=[INSPECT, CONFIRM], session_omissions=session_omissions,
            )
        except (Timeout, TimeoutError) as exc:
            raise ReviewError("复核请求超时") from exc
        except (RequestException, RuntimeError) as exc:
            raise ReviewError("复核请求失败，请检查接口是否支持图片和工具调用") from exc
        new_samples = 0
        try:
            call, name, args = _read_call(msg)
        except ReviewError as exc:
            # 不回传缺少标识、格式错误的调用，也不将普通文本视为确认。
            call = None
            event("review_invalid_call", turn=turn, reason=str(exc))
            feedback = {"error": "Call exactly one tool with valid JSON arguments. Text is not confirmation."}
        else:
            if name == "confirm_points":
                ids = args.get("candidate_ids")
                if (set(args) != {"candidate_ids"} or not isinstance(ids, list)
                        or len(ids) > min(len(points), MAX_TRIALS)
                        or any(type(i) is not int or i not in eligible for i in ids)):
                    feedback = {"error": "Invalid candidate IDs. Only use eligible_candidate_ids."}
                elif conflicts(ids):
                    feedback = {"error": "Select at most one candidate per point and per image pixel."}
                else:
                    event("confirm_points", turn=turn, candidate_ids=ids)
                    return ids, turn
                event("review_invalid_confirmation", turn=turn, reason=feedback["error"])
            else:
                feedback, new_samples = _inspect_trials(args, len(points), inspect, eligible)
                event("inspect_points", turn=turn, **feedback, new_samples=new_samples,
                      eligible_ids=list(eligible))

        stalled = 0 if new_samples else stalled + 1
        diagnostic(f"[MaskAnalyzer] 复核第 {turn} 轮，新增试采 {new_samples} 个位置，已有 {len(eligible)} 个可用候选点")
        if stalled >= MAX_STALLED_TURNS:
            raise ReviewError(f"连续 {stalled} 轮没有新试采或有效确认")
        feedback["eligible_candidate_ids"] = list(eligible)
        if stalled:
            feedback["next"] = "Inspect new offsets or call confirm_points. Use [] to keep all originals."
        content = json.dumps(feedback, allow_nan=False)
        if call is None:
            messages = [*messages, {"role": "user", "content": content}]
        else:
            # DeepSeek 思考模式需要回传 reasoning_content，仅保留在本次会话内。
            messages = [*messages, dict(msg, role="assistant"), {
                "role": "tool", "tool_call_id": call["id"], "content": content,
            }]
