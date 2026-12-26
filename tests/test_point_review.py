import base64
import io
import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from core.cast_detector import _encode_image_bytes
from core.config_manager import DebugConfig
from core.engine import CorrectionConfig, Engine
from core.mask_analyzer import _sample_neighborhood_adaptive, analyze_mask
from core.point_review import CROP_ZOOM, MAX_STALLED_TURNS, TILE_SIDE


def reply(**message):
    response = Mock(ok=True, status_code=200)
    response.json.return_value = {"choices": [{"message": {"role": "assistant", **message}}]}
    return response


def tool(name, **args):
    return reply(content=None, reasoning_content="private reasoning", tool_calls=[{
        "type": "function", "id": "call_" + name,
        "function": {"name": name, "arguments": json.dumps(args)},
    }])


def inspect(*offsets):
    return tool("inspect_points", trials=[dict(point=p, dx=x, dy=y) for p, x, y in offsets])


def confirm(*ids):
    return tool("confirm_points", candidate_ids=list(ids))


class PointReviewTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"NCC_DISABLE_CACHE": "1"})
        env.start()
        self.addCleanup(env.stop)
        requests = patch("core.cast_detector.requests.post")
        self.post = requests.start()
        self.addCleanup(requests.stop)
        self.config = dict(api_key="test-secret", api_base="https://api.deepseek.com",
                           model="deepseek-flash", timeout=55, reasoning_effort="high",
                           review_points=True, film_type="positive")
        self.image = np.full((129, 129, 3), 120, dtype=np.float32)
        self.image[64, 64] = 80
        self.image[58:71, 70:83] = [125, 115, 120]
        self.regions = [{"center": [0.5, 0.5], "confidence": 0.9}]

    def responses(self, *turns):
        self.post.reset_mock()
        self.post.side_effect = [reply(content=json.dumps({"regions": self.regions})), *turns]

    def payload(self, index):
        return self.post.call_args_list[index].kwargs["json"]

    def test_preview_and_tool_history_use_same_service_and_original_rgb(self):
        self.responses(inspect((1, 12, 0)), confirm(1))
        result = analyze_mask(self.image, self.config)
        self.assertEqual(result.neutral_points, ((76 / 128, 0.5),))
        self.assertEqual((result.ref_r, result.ref_g, result.ref_b), (125, 115, 120))
        self.assertIn("微调 1 个", result.review_status)
        self.assertEqual(self.post.call_count, 3)
        for request in self.post.call_args_list:
            self.assertEqual(request.args[0], "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer test-secret")
            self.assertEqual(request.kwargs["timeout"], 55)
            self.assertEqual(request.kwargs["json"]["model"], "deepseek-flash")
            self.assertEqual(request.kwargs["json"]["reasoning_effort"], "high")
        first, review, finish = map(self.payload, range(3))
        self.assertNotIn("tools", first)
        self.assertNotIn("response_format", review)
        self.assertEqual([t["function"]["name"] for t in review["tools"]],
                         ["inspect_points", "confirm_points"])
        content = review["messages"][0]["content"]
        self.assertIn('"confidence": 0.9', content[0]["text"])
        self.assertIn('"preview_xy": [64, 64]', content[0]["text"])
        self.assertIn('"error":', content[0]["text"])
        self.assertTrue(first["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;"))
        self.assertEqual(len(content), 2)
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;"))
        self.assertIn("crosshair", content[0]["text"])
        self.assertIn(f"{CROP_ZOOM} displayed pixels", content[0]["text"])
        binary = base64.b64decode(content[1]["image_url"]["url"].split(",")[1])
        with Image.open(io.BytesIO(binary)) as preview:
            self.assertEqual(preview.format, "PNG")
            self.assertEqual(preview.size, (TILE_SIDE, TILE_SIDE))
        user, assistant, feedback = finish["messages"]
        self.assertEqual(user, review["messages"][0])
        self.assertEqual(assistant["reasoning_content"], "private reasoning")
        self.assertEqual(feedback["role"], "tool")
        self.assertEqual(feedback["tool_call_id"], "call_inspect_points")
        candidate, = json.loads(feedback["content"])["results"]
        self.assertEqual(json.loads(feedback["content"])["eligible_candidate_ids"], [1])
        self.assertEqual(candidate["candidate_id"], 1)
        self.assertEqual(candidate["rgb"], [125, 115, 120])

    def test_review_crops_are_centered_on_preview_pixels_even_at_edges(self):
        y, x = np.indices((128, 192), dtype=np.uint8)
        cached = _encode_image_bytes(np.stack((x, y, x // 2 + y), axis=-1))
        self.regions = [{"center": [0.5, 0.5]}, {"center": [1/191, 2/127]},
                        {"center": [190/191, 126/127]}]
        self.responses(confirm())
        result = analyze_mask(np.full((128, 192, 3), 120, np.float32),
                              dict(self.config, cached_preprocessed_jpeg=cached))
        self.assertIn("模型已确认 3 个", result.review_status)
        content = self.payload(1)["messages"][0]["content"]
        self.assertEqual(len(content), 2)
        sheet = base64.b64decode(content[1]["image_url"]["url"].split(",")[1])
        with Image.open(io.BytesIO(sheet)) as tiles, Image.open(io.BytesIO(cached)) as source:
            self.assertEqual(tiles.size, (3 * TILE_SIDE, TILE_SIDE))
            cy = TILE_SIDE // 2
            for index, (px, py) in enumerate(((96, 64), (1, 2), (190, 126))):
                cx = index * TILE_SIDE + cy
                for offset in range(-15, 16):
                    self.assertEqual(tiles.getpixel((cx + offset, cy)), (255, 255, 0))
                    self.assertEqual(tiles.getpixel((cx, cy + offset)), (255, 255, 0))
                # 粗细和倍率都为奇数，中心像素放大后的四角仍能看到原始颜色。
                self.assertEqual(tiles.getpixel((cx + 2, cy + 2)), source.getpixel((px, py)))
                for dx, dy in ((-9, -7), (9, 7), (16, 0), (0, -16)):
                    sx, sy = px + dx, py + dy
                    expected = (source.getpixel((sx, sy)) if 0 <= sx < 192 and 0 <= sy < 128
                                else (32, 36, 42))
                    self.assertEqual(tiles.getpixel((cx + dx*CROP_ZOOM, cy + dy*CROP_ZOOM)), expected)

    def test_only_local_pixels_are_sent_for_review(self):
        preview = np.full((256, 256, 3), 120, np.uint8)
        requests = []
        for shade in (20, 220):
            preview[:, :64] = shade
            self.responses(confirm())
            analyze_mask(self.image, dict(self.config, cached_preprocessed_jpeg=_encode_image_bytes(preview)))
            requests.append((self.payload(0), self.payload(1)))
        # 远处的变化必须影响初选图，但不能出现在任何复核输入中。
        self.assertNotEqual(requests[0][0], requests[1][0])
        self.assertEqual(requests[0][1], requests[1][1])

    def test_review_preserves_tool_and_message_prefixes_as_candidates_grow(self):
        self.responses(inspect((1, 12, 0)), inspect((1, 0, 12)), confirm(3), confirm(2))
        responses = self.post.side_effect
        snapshots = []

        def send(url, **kwargs):
            # 在发送时快照，避免复用并原地修改工具定义时所有 mock 记录一起改变。
            payload = kwargs["json"]
            if "tools" in payload:
                snapshots.append((json.dumps(payload["tools"]), json.dumps(payload["messages"])))
            return next(responses)

        self.post.side_effect = send
        result = analyze_mask(self.image, self.config)
        self.assertEqual(result.neutral_points, ((0.5, 76/128),))
        self.assertEqual(len(snapshots), 4)
        self.assertEqual(len({tools for tools, _ in snapshots}), 1)
        for turn, expected in enumerate(([1], [1, 2], [1, 2]), 1):
            messages = json.loads(snapshots[turn][1])
            self.assertEqual(json.dumps(messages[:-2]), snapshots[turn - 1][1])
            feedback = json.loads(messages[-1]["content"])
            self.assertEqual(feedback["eligible_candidate_ids"], expected)
        self.assertIn("error", feedback)  # 第三轮尝试确认不存在的编号 3。

    def test_temperature_rejection_is_remembered_only_for_this_review(self):
        rejected = Mock(ok=False, status_code=400)
        rejected.json.return_value = {"error": {"param": "temperature", "message": "Unsupported"}}
        self.responses(rejected, inspect((1, 12, 0)), inspect((1, 0, 12)), confirm(1))
        result = analyze_mask(self.image, self.config)
        self.assertEqual(result.neutral_points, ((76/128, 0.5),))
        self.assertEqual(self.post.call_count, 5)  # 首次选点 + 三轮复核 + 一次重试。
        first, retry, second, third = map(self.payload, range(1, 5))
        self.assertEqual(first, {**retry, "temperature": 0.1})
        for payload in (retry, second, third):
            self.assertNotIn("temperature", payload)

        self.responses(confirm())
        analyze_mask(self.image, self.config)
        self.assertEqual(self.payload(1)["temperature"], 0.1)

    def test_approval_is_required_even_after_valid_inspection(self):
        for end in (confirm(), TimeoutError("test")):
            with self.subTest(end=end):
                self.responses(inspect((1, 12, 0)), end)
                result = analyze_mask(self.image, self.config)
                self.assertEqual(result.method, "vlm_gray")
                self.assertEqual(result.neutral_points, ((0.5, 0.5),))
                self.assertEqual(self.post.call_count, 3)

    def test_invalid_confirmation_is_recoverable_and_never_commits_a_move(self):
        for invalid in (confirm(2), confirm(True), confirm(1, 1),
                        reply(content='{"candidate_ids":[1]}'), tool("unknown", path="test"),
                        reply(tool_calls=[{}])):
            with self.subTest(invalid=invalid):
                self.responses(inspect((1, 12, 0)), invalid, confirm())
                result = analyze_mask(self.image, self.config)
                self.assertEqual(result.neutral_points, ((0.5, 0.5),))
                self.assertIn("微调 0 个，共复核 3 轮", result.review_status)
                self.assertEqual(self.post.call_count, 4)
                feedback = json.loads(self.payload(3)["messages"][-1]["content"])
                self.assertIn("error", feedback)
                self.assertEqual(feedback["eligible_candidate_ids"], [1])

    def test_no_extra_calls_if_disabled_or_no_points(self):
        self.responses()
        result = analyze_mask(self.image, dict(self.config, review_points=False))
        self.assertEqual(result.review_status, "")
        self.post.assert_called_once()
        self.regions = [{"center": [0, 0]}]
        self.responses()
        self.assertEqual(analyze_mask(self.image, self.config).method, "edge")
        self.post.assert_called_once()

    def test_invalid_review_flags_are_rejected_before_any_model_request(self):
        for value in ("false", "true", 0, 1, None, []):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "review_points"):
                    CorrectionConfig(vlm_api_key="test", review_points=value)
                with self.assertRaisesRegex(ValueError, "review_points"):
                    analyze_mask(self.image, dict(self.config, review_points=value))
                self.post.assert_not_called()

    def test_review_deduplicates_initial_source_pixels_before_sampling(self):
        self.regions = [{"center": [0.25, 0.25], "confidence": 0.7},
                        {"center": [0.251, 0.251], "confidence": 0.9},
                        {"center": [76/128, 0.5], "confidence": 0.6}]
        for response, status in ((confirm(), "模型已确认 2 个"), (TimeoutError(), "复核未完成")):
            with self.subTest(status=status):
                self.responses(response)
                with patch("core.mask_analyzer._sample_neighborhood_adaptive",
                           wraps=_sample_neighborhood_adaptive) as sample:
                    result = analyze_mask(self.image, self.config)
                self.assertIn(status, result.review_status)
                self.assertEqual(sample.call_count, 2)
                self.assertEqual(result.neutral_points, ((0.25, 0.25), (76/128, 0.5)))
                self.assertEqual(result.point_confidences, (0.7, 0.6))
                self.assertEqual(result.point_weights, (0.5, 0.5))
                self.assertEqual((result.ref_r, result.ref_g, result.ref_b), (122.5, 117.5, 120))

    def test_review_renumbers_remaining_points_after_duplicate_is_removed(self):
        self.regions = [{"center": [0.25, 0.25]}, {"center": [0.251, 0.251]}, *self.regions]
        self.responses(inspect((2, 12, 0)), confirm(1))
        result = analyze_mask(self.image, self.config)
        self.assertEqual(result.neutral_points, ((0.25, 0.25), (76/128, 0.5)))
        self.assertIn("模型已确认 2 个参考点，微调 1 个", result.review_status)
        self.assertEqual(self.post.call_count, 3)

    def test_bad_offsets_occupied_pixels_and_non_improvements_have_no_ids(self):
        self.regions += [{"center": [76/128, 0.5]}]
        self.responses(inspect((True, 12, 0), (1, 12, 12), (0, 12, 0),
                               (1, -1.5, 3), (1, 12, 0), (2, 0, -6)), confirm())
        result = analyze_mask(self.image, self.config)
        self.assertIn("微调 0 个", result.review_status)
        feedback = json.loads(self.payload(2)["messages"][-1]["content"])
        self.assertEqual(feedback["eligible_candidate_ids"], [])
        results = feedback["results"]
        self.assertEqual(len(results), 6)
        self.assertTrue(all("candidate_id" not in item for item in results))
        self.assertIn("in use", results[4]["reason"])
        self.assertIn("no error improvement", results[5]["reason"])

    def test_offsets_start_at_the_displayed_pixel_on_even_previews(self):
        y, x = np.indices((128, 128), dtype=np.float32)
        image = np.stack((x, y, x + y), axis=-1)
        self.responses(inspect((1, 1, 0), (1, 2, 0), (1, 3, 0)), confirm())
        analyze_mask(image, self.config)
        self.assertIn('"preview_xy": [64, 64]', self.payload(1)["messages"][0]["content"][0]["text"])
        results = json.loads(self.payload(2)["messages"][-1]["content"])["results"]
        for trial, x in zip(results, (65, 66, 67), strict=True):
            self.assertEqual(trial.get("preview_xy"), [x, 64])
            self.assertEqual(trial["rgb"], [x, 64, x + 64])

    def test_different_offsets_reuse_one_source_sample_and_candidate(self):
        # 放大两倍的预览中，偏移 15、16 都落在原图 x=72。
        cached = _encode_image_bytes(np.full((257, 257, 3), 120, dtype=np.uint8))
        self.responses(inspect((1, 15, 0)), inspect((1, 16, 0)), confirm(1))
        with patch("core.mask_analyzer._sample_neighborhood_adaptive",
                   wraps=_sample_neighborhood_adaptive) as sample:
            result = analyze_mask(self.image, dict(self.config, cached_preprocessed_jpeg=cached))
        self.assertEqual(sample.call_count, 2)  # 初选一次，试采一次。
        self.assertIn("微调 1 个", result.review_status)
        feedback = json.loads(self.payload(3)["messages"][-1]["content"])
        self.assertEqual(feedback["eligible_candidate_ids"], [1])
        self.assertEqual(feedback["results"][0]["candidate_id"], 1)

    def test_conflicting_moves_require_new_confirmation(self):
        self.regions += [{"center": [88/128, 0.5]}]
        self.image[64, 88] = 80
        self.responses(inspect((1, 12, 0), (2, -12, 0)), confirm(1, 2), confirm(2))
        result = analyze_mask(self.image, self.config)
        self.assertEqual(result.neutral_points, ((0.5, 0.5), (76/128, 0.5)))
        self.assertIn("微调 1 个，共复核 3 轮", result.review_status)
        self.assertIn("pixel", json.loads(self.payload(3)["messages"][-1]["content"])["error"])

    def test_long_review_keeps_both_tools_and_can_confirm_first_candidate(self):
        self.responses(inspect((1, 12, 0)), *(inspect((1, 0, dy)) for dy in range(1, 15)), confirm(1))
        result = analyze_mask(self.image, self.config)
        self.assertIn("共复核 16 轮", result.review_status)
        self.assertEqual(result.neutral_points, ((76/128, 0.5),))
        self.assertEqual(self.post.call_count, 17)
        for turn in range(1, 17):
            payload = self.payload(turn)
            self.assertEqual([t["function"]["name"] for t in payload["tools"]],
                             ["inspect_points", "confirm_points"])
            self.assertEqual(len(payload["messages"]), 2 * turn - 1)
        feedback = json.loads(self.payload(16)["messages"][-1]["content"])
        self.assertEqual(feedback["results"][0]["preview_xy"], [64, 78])
        self.assertIn(1, feedback["eligible_candidate_ids"])

    def test_repeated_inspections_do_not_create_new_ids_or_auto_confirm(self):
        trial = inspect((1, 12, 0))
        self.responses(*([trial] * (1 + MAX_STALLED_TURNS)))
        result = analyze_mask(self.image, self.config)
        self.assertEqual(self.post.call_count, MAX_STALLED_TURNS + 2)
        self.assertIn("未完成", result.review_status)
        self.assertIn("没有新试采", result.review_status)
        self.assertEqual(result.neutral_points, ((0.5, 0.5),))
        feedback = json.loads(self.payload(-1)["messages"][-1]["content"])
        self.assertEqual(feedback["eligible_candidate_ids"], [1])

    def test_new_trials_reset_stall_detection_even_if_they_are_rejected(self):
        self.image[:] = 120
        pause = [reply(content="Confirmed")] * (MAX_STALLED_TURNS - 1)
        self.responses(*pause, inspect((1, 12, 0)), *pause, confirm())
        result = analyze_mask(self.image, self.config)
        self.assertIn("模型已确认", result.review_status)
        self.assertEqual(self.post.call_count, MAX_STALLED_TURNS * 2 + 1)

    def test_out_of_bounds_and_occupied_offsets_do_not_reset_stalls(self):
        for origins, offsets in (
            ([1], [(1, -dx, 0) for dx in range(1, MAX_STALLED_TURNS + 1)]),
            ([64, 66, 68], [(1, 2, 0), (1, 4, 0), (2, -2, 0), (2, 2, 0), (3, -4, 0)]),
        ):
            with self.subTest(origins=origins):
                self.regions = [{"center": [x / 128, 0.5]} for x in origins]
                self.responses(*(inspect(offset) for offset in offsets), confirm())
                result = analyze_mask(self.image, self.config)
                self.assertEqual(self.post.call_count, MAX_STALLED_TURNS + 1)
                self.assertIn("没有新试采", result.review_status)

    def test_color_limit_is_checked_on_full_resolution_samples_at_all_depths(self):
        for scale in (1, 257, 1/255):
            with self.subTest(scale=scale):
                image = self.image.copy()
                image[58:71, 70:83, 0] = 155
                self.responses(inspect((1, 12, 0)), confirm())
                result = analyze_mask(image * scale, dict(self.config, normalized_preview=scale < 1))
                self.assertIn("微调 0 个", result.review_status)
                trial, = json.loads(self.payload(2)["messages"][-1]["content"])["results"]
                self.assertIn("color shift", trial["reason"])
                self.assertNotIn("candidate_id", trial)

    def test_cached_review_uses_initial_point_and_skips_local_search(self):
        image = np.full((257, 257, 3), 120, dtype=np.float32)
        image[128, 128] = 40
        image[122:135, 146:159] = [128, 116, 124]
        image[146:159, 122:135] = [200, 115, 120]
        image /= 255
        cached = _encode_image_bytes(np.full((129, 129, 3), 180, dtype=np.uint8))
        self.responses(inspect((1, 12, 0), (1, 0, 12)), confirm(1))
        debug = DebugConfig(enabled=True, vlm_preview="original", refine_points=True)
        engine = Engine(CorrectionConfig(
            film_type="positive", vlm_api_key="test", warmth_style="none", review_points=True,
            debug=debug,
        ))
        self.assertTrue(debug.refine_points)
        self.assertFalse(engine.config.debug.refine_points)
        with patch.dict(os.environ, {"NCC_DISABLE_CACHE": ""}), \
             patch("core.engine.load_preprocessed_jpeg", return_value=cached), \
             patch("core.mask_analyzer._preview_jpeg") as prepare, \
             patch("core.mask_analyzer._local_candidate") as local:
            mask = engine.correct(image).mask_info
        prepare.assert_not_called()
        local.assert_not_called()
        self.assertEqual(mask.neutral_points, ((152/256, 0.5),))
        self.assertAlmostEqual(mask.ref_r, 128/255, places=5)
        feedback = json.loads(self.payload(2)["messages"][-1]["content"])
        self.assertIn("color shift", feedback["results"][1]["reason"])
        original, review = [self.payload(i)["messages"][0]["content"] for i in (0, 1)]
        self.assertEqual(base64.b64decode(original[1]["image_url"]["url"].split(",")[1]), cached)
        self.assertIn('"preview_xy": [64, 64]', review[0]["text"])
        marked = base64.b64decode(review[1]["image_url"]["url"].split(",")[1])
        with Image.open(io.BytesIO(marked)) as preview:
            self.assertEqual(preview.size, (TILE_SIDE, TILE_SIDE))
            self.assertEqual(preview.getpixel((64, 64)), (180, 180, 180))

    def test_review_failure_keeps_initial_point_without_local_refinement(self):
        self.responses(TimeoutError("review timeout"))
        with patch("core.mask_analyzer._local_candidate", return_value=[76/128, 0.5]) as local:
            result = analyze_mask(self.image, dict(self.config, refine_points=True))
        local.assert_not_called()
        self.assertEqual(result.neutral_points, ((0.5, 0.5),))
        self.assertIn("超时", result.review_status)

    def test_disabled_review_allows_debug_refinement(self):
        self.responses()
        with patch("core.mask_analyzer._local_candidate", return_value=[76/128, 0.5]) as local:
            result = analyze_mask(self.image, dict(self.config, review_points=False, refine_points=True))
        local.assert_called_once()
        self.assertEqual(result.neutral_points, ((76/128, 0.5),))
        self.post.assert_called_once()

    def test_invalid_arguments_or_provider_errors_do_not_leak_response(self):
        invalid = reply(tool_calls=[{
            "type": "function", "id": "call", "function": {
                "name": "confirm_points", "arguments": "private invalid payload",
            },
        }])
        unsupported = Mock(ok=False, status_code=400, text="private error text")
        unsupported.json.return_value = {"error": {"message": "private error text"}}
        for response, reason, attempts in [(invalid, "没有新试采", MAX_STALLED_TURNS), (unsupported, "接口", 1)]:
            with self.subTest(reason=reason):
                self.responses(*([response] * attempts))
                mask = analyze_mask(self.image, self.config)
                self.assertIn(reason, mask.review_status)
                self.assertNotIn("private", mask.review_status)
                self.assertEqual(mask.neutral_points, ((0.5, 0.5),))
                self.assertEqual(self.post.call_count, 1 + attempts)

    def test_engine_both_modes_share_reviewed_negative_samples(self):
        self.regions += [{"center": [0.25, 0.25], "confidence": 0.3}]
        self.responses(inspect((1, 12, 0)), confirm(1))
        engine = Engine(CorrectionConfig(
            vlm_allow_keyless=True, vlm_api_base="http://localhost:11434/v1",
            warmth_style="none", review_points=True,
            debug=DebugConfig(enabled=True, reference_weighting="both", vlm_preview="original"),
        ))
        scan = ((255 - self.image) * 257).astype(np.uint16)
        outputs = dict(engine.correct_outputs(scan, point_previews=True))
        self.assertEqual(self.post.call_count, 3)
        for result in outputs.values():
            self.assertEqual(result.mask_info.neutral_points, ((76/128, 0.5), (0.25, 0.25)))
            self.assertEqual(result.bit_depth, 16)
            self.assertEqual(len(result.point_luts), 2)
            np.testing.assert_allclose(result.mask_info.point_scales[0], [120/125, 120/115, 1])
        np.testing.assert_allclose(outputs["weighted"].mask_info.point_weights, [0.75, 0.25])
        self.assertAlmostEqual(outputs["equal"].mask_info.ref_r, 122.5 * 257)
        self.assertAlmostEqual(outputs["weighted"].mask_info.ref_r, 123.75 * 257)
