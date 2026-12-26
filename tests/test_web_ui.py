"""在不安装 Gradio 的 CLI 环境中也能验证网页参数与实际校色结果。"""

import base64
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import requests
from PIL import Image, ImageOps

from core import CastResult, ConfigManager, Engine
from core.image_io import BATCH_LIMIT, load_image, read_rgb
from core.model_provider import PROVIDERS
from core.pipeline import PipelineOptions, build_correction_config
from main import main
from ui.app import INHERIT, _compare, _config_summary, _options
from ui.processing import BatchDownloads, PointPreviews, Upload, correct_files, package_outputs, preview


class WebPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "config.json5"
        self.config.write_text("""{
            correction: {
                film_type: "positive", warmth_enabled: true,
                warmth_style: "cool", warmth_strength: 1.6, levels_percentile: 0.4,
            },
            detector: {
                mode: "heuristic", max_iterations: 4, cast_threshold: 0.35,
                timeout: 63, provider: "local", model: 'llava:13b', reasoning_effort: "high",
            },
        }""", encoding="utf-8")
        env = patch.dict(os.environ, {
            "NCC_CONFIG_PATH": str(self.config), "NCC_CACHE_DIR": str(self.root / "cache"),
            "OPENAI_API_KEY": "", "OPENROUTER_API_KEY": "", "GEMINI_API_KEY": "",
            "DEEPSEEK_API_KEY": "", "NCC_API_KEY": "",
        })
        env.start()
        self.addCleanup(env.stop)
        self.source = self.root / "scan.png"
        self.pixels = np.random.default_rng(42).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        Image.fromarray(self.pixels).save(self.source)
        mock_post = patch("core.cast_detector.requests.post")
        self.post = mock_post.start()
        self.addCleanup(mock_post.stop)
        self.post.return_value.json.return_value = {
            "choices": [{"message": {"content": '{"regions":[{"center":[0.5,0.5]}],"cast":"ok"}'}}],
        }

    def web(self, **kwargs):
        return correct_files([self.source], _options(kwargs), self.root)

    def cli(self, *flags):
        out = self.root / ("cli" + self.source.suffix)
        argv = ["main.py", str(self.source), "-o", str(out), *flags]
        with patch("sys.argv", argv):
            main()
        return out

    def test_empty_form_inherits_all_config_fields_and_matches_cli(self):
        options = _options({
            "film_type": INHERIT, "warmth_enabled": INHERIT, "warmth_style": INHERIT,
            "warmth_strength": "", "levels_percentile": None, "detector_mode": INHERIT,
            "cast_threshold": "", "max_iterations": "", "timeout": "",
            "provider": INHERIT, "model": "", "api_base": "", "default_base": False,
            "api_key": "", "reasoning_effort": INHERIT,
        })
        self.assertEqual(options, PipelineOptions())
        cfg, warning = build_correction_config(ConfigManager(), options)
        self.assertFalse(warning)
        self.assertEqual((cfg.film_type, cfg.warmth_style, cfg.warmth_enabled,
                          cfg.warmth_strength, cfg.levels_percentile),
                         ("positive", "cool", True, 1.6, 0.4))
        self.assertEqual((cfg.detector_mode, cfg.max_iterations, cfg.cast_threshold,
                          cfg.vlm_model, cfg.vlm_reasoning_effort, cfg.vlm_timeout),
                         ("heuristic", 4, 0.35, "llava:13b", "high", 63))
        pairs, report = self.web()
        self.assertIn("正片", report)
        self.assertIn("cool × 1.6", report)
        with patch("core.Engine", wraps=Engine) as engine:
            np.testing.assert_array_equal(load_image(pairs[0][1]), load_image(self.cli()))
        self.assertEqual(engine.call_args.args[0], cfg)
        self.post.assert_not_called()

    def test_explicit_auto_zero_false_and_default_values_do_override(self):
        saved = self.config.read_bytes()
        values = dict(
            film_type="negative", warmth_style="none", warmth_enabled="off",
            warmth_strength="0", levels_percentile="0.2", max_iterations="0",
            cast_threshold="0", detector_mode="auto", provider="auto", model="gpt-4o",
            reasoning_effort="auto", timeout="30",
        )
        cfg, _ = build_correction_config(ConfigManager(), _options(values))
        self.assertEqual((cfg.film_type, cfg.warmth_style, cfg.warmth_enabled,
                          cfg.warmth_strength, cfg.levels_percentile),
                         ("negative", "none", False, 0, 0.2))
        self.assertEqual((cfg.detector_mode, cfg.max_iterations, cfg.cast_threshold,
                          cfg.vlm_reasoning_effort, cfg.vlm_timeout), ("auto", 0, 0, "auto", 30))
        self.assertEqual(cfg.vlm_api_base, PROVIDERS["openai"].base_url)
        pairs, report = self.web(**values)
        self.assertIn("已跳过", report)
        out = self.cli("-f", "negative", "-w", "none", "--percentile", "0.2", "-d", "auto")
        np.testing.assert_array_equal(load_image(pairs[0][1]), load_image(out))
        self.assertEqual(self.config.read_bytes(), saved)
        self.post.assert_not_called()

    def test_vlm_markers_follow_valid_regions_and_only_affect_source_preview(self):
        regions = [{"center": [0.75, 0.25]}, {"center": [-1, 0]}, {"center": [0.25, 0.75]}]
        with patch("core.mask_analyzer._request_vlm_json",
                   side_effect=[{"regions": regions}, {"regions": []}]):
            pairs, report = correct_files(
                [self.source, self.source], _options({"film_type": "negative", "warmth_style": "none",
                                                      "detector_mode": "vlm_api", "provider": "local"}),
                self.root,
            )
        self.assertEqual(len(pairs), 2, report)
        self.assertEqual(pairs[0].points, ((0.75, 0.25), (0.25, 0.75)))
        self.assertEqual(len(pairs[0].point_luts), 2)
        self.assertFalse(pairs[1].point_luts)
        with patch("PIL.ImageDraw.ImageDraw.text") as text:
            before, after = _compare(pairs, 0)
            self.assertEqual([call.args[1] for call in text.call_args_list], ["1", "2"])
        for x, y in [(47, 12), (16, 35)]:
            self.assertEqual(before.getpixel((x + 3, y)), (56, 245, 255))
        np.testing.assert_array_equal(after, load_image(pairs[0][1]))
        np.testing.assert_array_equal(_compare(pairs, 1)[0], self.pixels)
        np.testing.assert_array_equal(load_image(self.source), self.pixels)

    def test_three_valid_points_still_enable_previews_after_filtering(self):
        regions = [{"center": [x, 0.5]} for x in (0.25, -1, 0.5, 0.75)]
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}):
            pairs, report = self.web(detector_mode="vlm_api", provider="local", warmth_style="none")
        self.assertEqual(len(pairs), 1, report)
        self.assertEqual(pairs[0].points, ((0.25, 0.5), (0.5, 0.5), (0.75, 0.5)))
        self.assertEqual(len(pairs[0].point_luts), 3)

    def test_marker_hits_follow_displaced_numbers_and_nearest_center(self):
        from ui.processing import _marker_at

        size = (1600, 900)
        points = ((1.0, 0.0), (0.5, 0.5), (0.51, 0.5))
        # 右上角的编号挪到了左下方。x=802 在点 3 的环线上，804 和 812 在两环间的空白处。
        for position, expected in [
            ((1599, 0), 1), ((1533, 66), 1), ((1566, 33), 1),
            ((802, 450), 3), ((804, 450), 2), ((812, 450), 3), ((400, 200), None),
            ((1600, 0), None), ((None, None), None), (None, None),
        ]:
            with self.subTest(position=position):
                self.assertEqual(_marker_at(size, points, position), expected)

    def test_visible_connector_beats_another_points_click_padding(self):
        from ui.processing import _marker_at, _mark_neutral_points

        image = Image.new("RGB", (1600, 900))
        points = ((0.1, 0.09), (0.1, 0.04))
        _mark_neutral_points(image, points, selected=2)
        self.assertEqual(image.getpixel((134, 62)), (255, 207, 64))
        self.assertEqual(_marker_at(image.size, points, (134, 62)), 2)

    def test_visible_ring_beats_closer_reference_center(self):
        from ui.processing import _marker_at, _mark_neutral_points

        image = Image.new("RGB", (1600, 1000), "gray")
        points = ((800 / 1599, 500 / 999), (824 / 1599, 500 / 999), (0.76, 0.6))
        _mark_neutral_points(image, points, selected=1)
        self.assertEqual(image.getpixel((813, 497)), (255, 207, 64))
        self.assertEqual(_marker_at(image.size, points, (813, 497)), 1)
        self.assertEqual(image.getpixel((810, 497)), (56, 245, 255))
        self.assertEqual(_marker_at(image.size, points, (810, 497)), 2)

    @unittest.skipUnless(find_spec("tifffile"), "需要 tifffile")
    def test_excess_references_skip_lut_allocation_but_keep_combined_result(self):
        import tifffile

        self.source = self.root / "many.tif"
        pixels = np.random.default_rng(8).integers(0, 65536, (100, 160, 3), dtype=np.uint16)
        tifffile.imwrite(self.source, pixels, photometric="rgb")
        options = _options({"detector_mode": "vlm_api", "provider": "local", "warmth_style": "none"})
        config, _ = build_correction_config(ConfigManager(), options)
        for count in (4, 128):
            points = tuple((i / 160, 0.5) for i in range(1, count + 1))
            response = {"regions": [{"center": list(point)} for point in points]}
            with self.subTest(count=count), \
                 patch("core.mask_analyzer._request_vlm_json", return_value=response), \
                 patch.object(Engine, "_point_luts", return_value=()) as allocate:
                expected = Engine(config).correct(pixels).image
                pairs, report = correct_files([self.source], options, self.root)
                self.assertEqual(len(pairs), 1, report)
                self.assertEqual(allocate.call_count, 0)
                self.assertIn("仅提供综合预览", report)
                self.assertEqual(pairs[0].points, points)
                self.assertFalse(pairs[0].point_luts)
                np.testing.assert_array_equal(tifffile.imread(pairs[0].target), expected)
                np.testing.assert_array_equal(_compare(pairs, 0, 1)[1], expected >> 8)

    def test_null_description_keeps_both_points_in_response_order(self):
        self.post.return_value.json.return_value = {
            "choices": [{"message": {"content": (
                '{"regions":[{"center":[0.75,0.75],"description":null},'
                '{"center":[0.25,0.25],"description":"gray card"}]}'
            )}}],
        }
        pairs, report = self.web(detector_mode="vlm_api", provider="local", warmth_style="none")
        self.assertEqual(len(pairs), 1, report)
        self.assertIn("vlm_gray", report)
        self.assertEqual(pairs[0].points, ((0.75, 0.75), (0.25, 0.25)))
        self.assertEqual(len(pairs[0].point_luts), 2)
        first, one = _compare(pairs, 0, 1)
        second, two = _compare(pairs, 0, 2)
        self.assertEqual(first.getpixel((50, 35)), (255, 207, 64))
        self.assertEqual(second.getpixel((19, 12)), (255, 207, 64))
        self.assertFalse(np.array_equal(one, two))
        self.post.assert_called_once()

    def test_point_files_are_lazy_lossless_and_scoped_to_each_result(self):
        regions = [{"center": [0.25, 0.25]}, {"center": [0.75, 0.75]}]
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}), \
             patch("ui.processing._point_thumbnail", side_effect=AssertionError("提前生成单点预览")):
            pairs, report = correct_files([self.source, self.source],
                                          PipelineOptions(detector_mode="vlm_api", provider="local",
                                                          warmth_style="none"), self.root)
            self.assertEqual(len(pairs), 2, report)
            views = PointPreviews(pairs[0])
            combined = views.render()
        first = views.render(1)
        second = views.render(2)
        for point, paths in enumerate((combined, first, second)):
            for path, expected in zip(paths, _compare(pairs, 0, point)):
                with Image.open(path) as saved:
                    np.testing.assert_array_equal(saved, expected)
        with patch("ui.processing.read_rgb", side_effect=AssertionError("重复读取原图")), \
             patch("PIL.Image.Image.save", side_effect=AssertionError("重复编码")):
            self.assertEqual(views.render(), combined)
            self.assertEqual(views.render(1), first)
            self.assertEqual(PointPreviews(pairs[0]).render(2), second)
        other = PointPreviews(pairs[1])
        other.render()
        # 切回已有综合预览的图片，再打开一个尚未查看的点，只读一次原图。
        revisited = PointPreviews(pairs[1])
        with patch("ui.processing.read_rgb", wraps=read_rgb) as read:
            self.assertEqual(revisited.render(), other.render())
            self.assertTrue(set(first).isdisjoint(revisited.render(1)))
            read.assert_called_once_with(pairs[1].source)
        Path(first[1]).unlink()
        self.assertEqual(views.render(1), first)
        self.assertTrue(Path(first[1]).is_file())

    def test_parallel_point_thumbnail_matches_full_rgb_lookup_before_resizing(self):
        from ui.processing import _point_thumbnail

        rng = np.random.default_rng(19)
        for dtype in (np.uint8, np.uint16):
            levels = np.iinfo(dtype).max + 1
            pixels = rng.integers(0, levels, (407, 3351, 3), dtype=dtype)[:, ::-1]
            lut = rng.integers(0, 256, (levels, 3), dtype=np.uint8)
            mapped = np.stack([lut[pixels[:, :, c], c] for c in range(3)], axis=2)
            expected = Image.fromarray(mapped)
            expected.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            np.testing.assert_array_equal(_point_thumbnail(pixels, lut), expected)

    def test_matching_points_use_pre_encoding_pixels_for_jpeg_previews(self):
        self.source = self.root / "scan.jpg"
        pixels = np.random.default_rng(42).integers(0, 256, (160, 200, 3), dtype=np.uint8)
        # 两处采样区均落在相同的纯色 JPEG 块内部，外围纹理会受二次编码影响。
        pixels[16:64, 16:80] = pixels[96:144, 112:176] = (150, 100, 50)
        Image.fromarray(pixels).save(self.source)
        regions = [{"center": [0.25, 0.25]}, {"center": [0.75, 0.75]}]
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}):
            pairs, report = self.web(detector_mode="vlm_api", provider="local", warmth_style="none")
        self.assertEqual(len(pairs), 1, report)
        self.assertEqual(len(pairs[0].point_luts), 2)
        combined = _compare(pairs, 0)[1]
        for point in (1, 2):
            np.testing.assert_array_equal(_compare(pairs, 0, point)[1], combined)
        target = Path(pairs[0].target)
        with Image.open(target) as exported:
            self.assertEqual(exported.format, "JPEG")
            self.assertFalse(np.array_equal(combined, exported))
        with ZipFile(package_outputs([str(target)])) as archive:
            self.assertEqual(archive.namelist(), [target.name])
            self.assertEqual(archive.read(target.name), target.read_bytes())

    def test_confidence_changes_export_but_keeps_point_previews_and_order(self):
        self.pixels[:] = self.pixels // 2 + 30
        self.pixels[6:19, 10:23] = (120, 100, 80)
        self.pixels[29:42, 41:54] = (80, 100, 120)
        Image.fromarray(self.pixels).save(self.source)
        outputs = []
        for score in (0.25, 0.75):
            regions = [{"center": [0.25, 0.25], "confidence": score},
                       {"center": [0.75, 0.75], "confidence": 1 - score}]
            with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}):
                pairs, report = self.web(detector_mode="vlm_api", provider="local",
                                         warmth_style="none", debug_enabled="on", reference_weighting="weighted")
            self.assertIn(f"参考点 1 · 置信度 {score:.2f} · 综合权重 {score:.1%}", report)
            outputs.append((read_rgb(pairs[0].target), pairs[0].point_luts))
        (first, luts_a), (second, luts_b) = outputs
        self.assertGreater(first[12, 16, 0], second[12, 16, 0])
        self.assertLess(first[12, 16, 2], second[12, 16, 2])
        np.testing.assert_array_equal(luts_a, luts_b)

    def test_debug_both_reuses_points_and_matches_single_modes(self):
        self.pixels[:] = self.pixels // 2 + 30
        self.pixels[6:19, 10:23] = (120, 100, 80)
        self.pixels[29:42, 41:54] = (80, 100, 120)
        Image.fromarray(self.pixels).save(self.source)
        regions = [{"center": [0.25, 0.25], "confidence": 0.75},
                   {"center": [0.75, 0.75], "confidence": 0.25}]
        self.config.write_text("""{
            detector: {mode: 'vlm_api', provider: 'local'},
            correction: {film_type: 'positive', warmth_style: 'none'},
            debug: {enabled: true, reference_weighting: 'both'},
        }""", encoding="utf-8")
        saved = self.config.read_bytes()
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}) as locate:
            pairs, report = self.web(debug_enabled=INHERIT, reference_weighting=INHERIT)
            locate.assert_called_once()
            self.assertIn("完成 1/1 张", report)
            self.assertIn("综合权重 50.0%", report)
            self.assertIn("综合权重 75.0%", report)
            self.assertEqual([Path(p.target).name for p in pairs],
                             ["scan_debug_equal.png", "scan_debug_weighted.png"])
            self.assertEqual(pairs[0].points, pairs[1].points)
            self.assertNotEqual(pairs[0].combined_preview, pairs[1].combined_preview)
            self.assertFalse(np.array_equal(read_rgb(pairs[0].target), read_rgb(pairs[1].target)))
            for i, mode in enumerate(("equal", "weighted")):
                single, _ = self.web(reference_weighting=mode)
                self.assertEqual(len(single), 1)
                expected = read_rgb(single[0].target)
                np.testing.assert_array_equal(read_rgb(pairs[i].target), expected)
                np.testing.assert_array_equal(_compare(pairs, i)[1], expected)
            normal, _ = self.web(debug_enabled="off")
            self.assertEqual(Path(normal[0].target).name, "scan.png")
            np.testing.assert_array_equal(read_rgb(normal[0].target), read_rgb(pairs[0].target))
            self.cli("--reference-weighting", "weighted")
            np.testing.assert_array_equal(read_rgb(self.root / "cli_debug_weighted.png"),
                                          read_rgb(pairs[1].target))
        self.assertEqual(self.config.read_bytes(), saved)

    def test_refinement_web_override(self):
        for value, suffix in [("on", "_refined"), ("off", "")]:
            pairs, report = self.web(debug_enabled="on", refine_points=value)
            self.assertEqual(Path(pairs[0].target).name, f"scan_debug_equal{suffix}.png")
            self.assertNotIn("参考点局部优化开启", report)

    def test_review_points_configuration_cli_web_and_logs(self):
        self.config.write_text("""{
            detector: {provider: "local", mode: "heuristic", review_points: true},
            correction: {warmth_style: "none"},
        }""", encoding="utf-8")
        self.assertIn("参考点复核开启", _config_summary())
        location = {"choices": [{"message": {"content": '{"regions":[{"center":[0.5,0.5]}]}'}}]}
        confirm = {"choices": [{"message": {
            "content": None, "reasoning_content": "private tool reasoning", "tool_calls": [{
                "type": "function", "id": "review", "function": {
                    "name": "confirm_points", "arguments": '{"candidate_ids":[]}',
                },
            }],
        }}]}
        self.post.return_value.json.side_effect = [location, confirm, location, confirm]
        batch = BatchDownloads()
        pairs, report = correct_files(
            [self.source], _options({"review_points": INHERIT, "debug_enabled": "on",
                                     "api_key": "secret-test-key"}), self.root, downloads=batch)
        self.assertEqual(len(pairs), 1, report)
        self.assertIn("模型已确认 1 个参考点", report)
        log = Path(batch.logs[0]).read_text(encoding="utf-8")
        self.assertIn('"review_points": true', log)
        self.assertIn('"event": "point_review"', log)
        for forbidden in ("private tool reasoning", "secret-test-key", "data:image/"):
            self.assertNotIn(forbidden, log)
        self.cli("--review-points", "--no-debug")
        self.assertEqual(self.post.call_count, 4)
        self.assertIn("tools", self.post.call_args.kwargs["json"])
        self.post.reset_mock()
        self.cli("--no-review-points")
        self.web(review_points="off")
        self.post.assert_not_called()
        self.assertTrue(_options({"review_points": "on"}).review_points)

    def test_invalid_review_option_does_not_enable_requests(self):
        self.config.write_text("{detector:{review_points:'false'}}", encoding="utf-8")
        pairs, report = self.web()
        self.assertFalse(pairs)
        self.assertIn("detector.review_points", report)
        self.post.assert_not_called()

    def test_review_takes_precedence_over_debug_refinement_for_the_current_batch(self):
        self.config.write_text("""{
            detector: {provider: "local", mode: "vlm_api", review_points: true},
            correction: {warmth_style: "none"},
            debug: {enabled: true, refine_points: true, vlm_preview: "original", reference_weighting: "both"},
        }""", encoding="utf-8")
        saved = self.config.read_bytes()
        confirm = {"role": "assistant", "content": None, "tool_calls": [{
            "type": "function", "id": "review",
            "function": {"name": "confirm_points", "arguments": '{"candidate_ids":[]}'},
        }]}
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": [{"center": [0.5, 0.5]}]}), \
             patch("core.point_review._chat_completion", return_value=confirm) as review, \
             patch("core.mask_analyzer._local_candidate", return_value=None) as local:
            batch = BatchDownloads()
            pairs, report = correct_files([self.source], PipelineOptions(), self.root, downloads=batch)
            self.assertIn("跳过 Debug 参考点局部优化", report)
            self.assertEqual([Path(p.target).name for p in pairs],
                             ["scan_debug_equal_original.png", "scan_debug_weighted_original.png"])
            self.assertEqual(batch.debug_suffix, "_debug_both_original")
            self.assertEqual(Path(batch.logs[0]).name, "scan_debug_both_original.log")
            records = [json.loads(line) for line in Path(batch.logs[0]).read_text(encoding="utf-8").splitlines()]
            self.assertFalse(records[0]["config"]["debug"]["refine_points"])
            self.assertNotIn("point_refinement", [r["event"] for r in records])
            self.assertEqual(sum(r["event"] == "point_review" for r in records), 1)
            self.cli("--refine-points")
            self.assertTrue((self.root / "cli_debug_both_original.log").is_file())
            local.assert_not_called()
            self.assertEqual(review.call_count, 2)

            # 关闭模型复核时，应恢复配置中的局部优化及后缀。
            self.cli("--no-review-points")
            self.assertTrue((self.root / "cli_debug_both_original_refined.log").is_file())
            pairs, report = self.web(review_points="off")
            self.assertNotIn("跳过 Debug 参考点局部优化", report)
            self.assertEqual(Path(pairs[0].target).name, "scan_debug_equal_original_refined.png")
            self.assertEqual(local.call_count, 2)
            self.assertEqual(review.call_count, 2)
        self.assertEqual(self.config.read_bytes(), saved)

    def test_cli_and_web_can_override_invalid_review_setting_before_validation(self):
        self.config.write_text("""{
            detector: {provider: 'local', mode: 'heuristic', review_points: 'false'},
            correction: {warmth_style: 'none'},
        }""", encoding="utf-8")
        saved = self.config.read_bytes()
        self.post.return_value.json.return_value = {
            "choices": [{"message": {"content": '{"regions":[]}'}}],
        }
        for flag, choice, expected in [("--no-review-points", "off", 0), ("--review-points", "on", 1)]:
            with self.subTest(flag=flag):
                self.post.reset_mock()
                self.assertTrue(self.cli(flag).is_file())
                self.assertEqual(self.post.call_count, expected)
            with self.subTest(choice=choice):
                self.post.reset_mock()
                pairs, report = self.web(review_points=choice)
                self.assertEqual(len(pairs), 1, report)
                self.assertEqual(self.post.call_count, expected)
        self.assertEqual(self.config.read_bytes(), saved)
        with self.assertRaisesRegex(SystemExit, "detector.review_points"):
            self.cli()

    def test_debug_batch_duplicate_names_and_archive(self):
        batch = BatchDownloads()
        pairs, report = correct_files([self.source, self.source], PipelineOptions(debug_enabled=True, reference_weighting="both"),
                                      self.root, downloads=batch)
        self.assertIn("完成 2/2 张", report)
        names = ["scan_debug_equal.png", "scan_debug_weighted.png",
                 "scan_2_debug_equal.png", "scan_2_debug_weighted.png"]
        self.assertEqual([Path(p.target).name for p in pairs], names)
        self.assertEqual([Path(path).name for path in batch.logs],
                         ["scan_debug_both.log", "scan_2_debug_both.log"])
        archive = package_outputs([p.target for p in pairs] + batch.logs, batch.debug_suffix)
        self.assertEqual(Path(archive).name, "校色结果_debug_both.zip")
        with ZipFile(archive) as bundle:
            self.assertEqual(bundle.namelist(), names + [Path(path).name for path in batch.logs])
            self.assertEqual(bundle.read(names[0]), bundle.read(names[1]))

    def test_debug_log_records_model_retry_samples_and_exports_without_secrets(self):
        secret = "sensitive-test-credential"
        self.config.write_text("""{
            providers: {custom_api_base: "https://localhost:8080/v1?key=privatequery",
                        custom_api_key: "sensitive-test-credential"},
            detector: {mode: "vlm_api", provider: "custom", model: "test-vlm"},
            correction: {warmth_style: "none"},
        }""", encoding="utf-8")
        data = {"regions": [
            {"center": [-1, 0.5], "confidence": 1.0},
            {"center": [0.25, 0.25], "confidence": 0.9,
             "description": "备注 " + secret + " data:image/jpeg;base64,YWJjZA=="},
            {"center": [0.75, 0.75], "confidence": 0.4},
        ]}
        self.post.return_value.status_code = 200
        self.post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": "bad JSON"}}]},
            {"model": "actual-vlm", "choices": [{"message": {
                "content": json.dumps(data, ensure_ascii=False), "reasoning": "private-reasoning",
            }}]},
        ]
        batch = BatchDownloads()
        pairs, report = correct_files([self.source], PipelineOptions(debug_enabled=True, reference_weighting="both"),
                                      self.root, downloads=batch)
        self.assertEqual(len(pairs), 2, report)
        self.assertEqual(len(batch.logs), 1)
        text = Path(batch.logs[0]).read_text(encoding="utf-8")
        for forbidden in (secret, "privatequery", "private-reasoning", "YWJjZA==",
                          "data:image/", "Authorization", "vlm_api_key"):
            self.assertNotIn(forbidden, text)
        entries = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(entries[0]["config"]["vlm_host"], "localhost")
        self.assertEqual(entries[0]["config"]["vlm_model"], "test-vlm")
        self.assertEqual(entries[-1]["event"], "complete")
        self.assertTrue(all("time" in e and e["elapsed_ms"] >= 0 for e in entries))
        events = [e["event"] for e in entries]
        self.assertEqual(events.count("vlm_request"), 2)
        self.assertEqual(events.count("vlm_response"), 2)
        self.assertEqual(events.count("sample"), 2)
        self.assertEqual(events.count("saved"), 2)
        for name in ("decoded", "preprocess", "vlm_error", "rejected", "window", "levels", "feedback"):
            self.assertIn(name, events)
        equal, weighted = [e for e in entries if e["event"] == "result"]
        for result in (equal, weighted):
            self.assertEqual(result["cast_source"], "skipped")
            self.assertIsNone(result["final_cast"])
            self.assertEqual(result["iterations"], 0)
        self.assertEqual(equal["weights"], [0.5, 0.5])
        self.assertNotEqual(equal["weights"], weighted["weights"])
        self.assertEqual(weighted["confidences"], [0.9, 0.4])
        self.assertEqual(equal["points"], weighted["points"])

    def test_inline_reasoning_is_removed_before_logging_and_parsing(self):
        answer = '{"regions":[{"center":[0.5,0.5]}]}'
        responses = [
            '<think>private-first\n<THINK>private-nested</THINK>private-tail</think>'
            '<thinking>private-next</thinking>\n```json\n' + answer + '\n```',
            '<reasoning>private-cast</reasoning>bad JSON<think>private-truncated',
        ]
        self.post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": text}}]} for text in responses
        ]
        batch = BatchDownloads()
        with redirect_stdout(StringIO()) as console:
            pairs, report = correct_files([self.source], PipelineOptions(
                detector_mode="vlm_api", provider="local", debug_enabled=True,
            ), self.root, downloads=batch)
        self.assertEqual(self.post.call_count, 2)
        self.assertEqual(pairs[0].points, ((0.5, 0.5),))
        log = Path(batch.logs[0]).read_text(encoding="utf-8")
        for output in (log, report, console.getvalue()):
            self.assertNotIn("private-", output)
        self.assertIn("响应解析失败: bad JSON", log)
        records = [json.loads(line) for line in log.splitlines()]
        replies = [r["content"] for r in records if r["event"] == "vlm_response"]
        self.assertIn(answer, replies[0])
        self.assertEqual(replies[1], "bad JSON")

    def test_vlm_connection_error_redacts_query_in_log_and_report(self):
        # urllib3 的连接失败消息通常只包含请求路径，密钥也可能与 Authorization 不同。
        self.post.side_effect = requests.ConnectionError(
            "Max retries exceeded with url: /v1?key=privatequery&sig=othersecret/chat/completions "
            "(Caused by NewConnectionError)"
        )
        for enabled in (False, True):
            batch = BatchDownloads()
            options = PipelineOptions(detector_mode="vlm_api", provider="custom",
                                      api_base="https://example.invalid/v1?key=privatequery&sig=othersecret",
                                      api_key="header-secret", debug_enabled=enabled)
            with self.subTest(debug=enabled), redirect_stdout(StringIO()) as console:
                pairs, report = correct_files([self.source], options, self.root, downloads=batch)
                self.assertFalse(pairs)
                self.assertEqual(len(batch.logs), int(enabled))
                text = Path(batch.logs[0]).read_text(encoding="utf-8") if enabled else ""
                if enabled:
                    records = [json.loads(line) for line in text.splitlines()]
                    self.assertTrue({"vlm_error", "mask_error", "message", "failure"} <=
                                    {record["event"] for record in records})
                    self.assertIn("ConnectionError", records[-1]["traceback"])
                for output in (text, console.getvalue(), report):
                    self.assertNotIn("privatequery", output)
                    self.assertNotIn("othersecret", output)
                self.assertIn("Max retries exceeded with url: /v1", report)
                self.assertIn("NewConnectionError", report)

    def test_cli_redacts_queries_on_connection_failure(self):
        self.post.side_effect = requests.ConnectionError(
            "POST https://example.invalid/v1?sig=firstsecret failed at /?key=secondsecret"
        )
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            with self.assertRaises(SystemExit) as error:
                self.cli("--debug", "-d", "vlm_api", "--provider", "local")
        self.assertEqual(error.exception.code, 1)
        self.assertIn("POST https://example.invalid/v1 failed at /", stderr.getvalue())
        for secret in ("firstsecret", "secondsecret"):
            self.assertNotIn(secret, stdout.getvalue() + stderr.getvalue())

    def test_debug_log_download_even_when_no_image_can_be_exported(self):
        broken = self.root / "bad.png"
        broken.write_bytes(b"bad image")
        batch = BatchDownloads()
        pairs, report = correct_files([broken], PipelineOptions(debug_enabled=True, reference_weighting="weighted"),
                                      self.root, downloads=batch)
        self.assertFalse(pairs)
        self.assertIn("bad_debug_weighted.log", report)
        self.assertEqual(len(batch.logs), 1)
        last = json.loads(Path(batch.logs[0]).read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(last["event"], "failure")
        self.assertIn("traceback", last)
        normal = BatchDownloads()
        correct_files([self.source], PipelineOptions(), self.root, downloads=normal)
        self.assertFalse(normal.logs)
        self.assertEqual(normal.debug_suffix, "")

    def test_debug_single_point_shares_final_vlm_call(self):
        pairs, report = correct_files([self.source], PipelineOptions(
            debug_enabled=True, reference_weighting="both", detector_mode="vlm_api", provider="local",
        ), self.root, filename="night.test.png")
        self.assertEqual(self.post.call_count, 2, report)
        self.assertEqual([Path(p.target).name for p in pairs],
                         ["night.test_debug_equal.png", "night.test_debug_weighted.png"])
        self.assertEqual(pairs[0].points, ((0.5, 0.5),))
        self.assertIn("没有权重差异", report)
        self.assertEqual(report.count("未独立检测"), 1)
        self.assertEqual(report.count("偏色检测 1 次"), 1)
        np.testing.assert_array_equal(read_rgb(pairs[0].target), read_rgb(pairs[1].target))

    def test_both_marks_shared_feedback_without_copying_equal_diagnosis(self):
        self.pixels[6:19, 10:23] = (150, 100, 50)
        self.pixels[29:42, 41:54] = (50, 100, 150)
        Image.fromarray(self.pixels).save(self.source)
        regions = [{"center": [0.25, 0.25], "confidence": 0.9},
                   {"center": [0.75, 0.75], "confidence": 0.1}]
        options = PipelineOptions(debug_enabled=True, reference_weighting="both",
                                  detector_mode="vlm_api", provider="local")
        cfg, _ = build_correction_config(ConfigManager(), options)
        cast = CastResult("ok", 0, 1, 1, "equal-only observation")
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}), \
             patch("core.cast_detector.VLModelCastDetector.detect", return_value=cast) as detect:
            results = dict(Engine(cfg).correct_outputs(self.pixels))
            detect.assert_called_once()
            self.assertIs(results["equal"].final_cast, cast)
            self.assertIsNone(results["weighted"].final_cast)
            self.assertEqual(results["weighted"].iterations, 0)
            self.assertEqual(results["weighted"].cast_source, "shared_equal")

            batch = BatchDownloads()
            pairs, report = correct_files([self.source], options, self.root, downloads=batch)
            self.assertEqual(len(pairs), 2, report)
            self.assertEqual(report.count("equal-only observation"), 1)
            self.assertIn("未独立检测", report)
            records = [json.loads(line) for line in Path(batch.logs[0]).read_text(encoding="utf-8").splitlines()]
            equal, weighted = [e for e in records if e["event"] == "result"]
            self.assertEqual(equal["cast_source"], "self")
            self.assertEqual(equal["final_cast"]["detail"], cast.detail)
            self.assertEqual(weighted["cast_source"], "shared_equal")
            self.assertEqual(weighted["iterations"], 0)
            self.assertIsNone(weighted["final_cast"])

            with redirect_stdout(StringIO()) as console:
                self.cli("--debug", "--reference-weighting", "both", "-d", "vlm_api")
            self.assertEqual(console.getvalue().count("最终偏色"), 1)
            self.assertIn("未独立检测", console.getvalue())
            self.assertEqual(detect.call_count, 3)  # 引擎、Web、CLI 各一次

            single, report = self.web(debug_enabled="on", reference_weighting="weighted",
                                      detector_mode="vlm_api", provider="local")
            self.assertEqual(len(single), 1, report)
            self.assertIn("equal-only observation", report)
            self.assertNotIn("未独立检测", report)
            self.assertEqual(detect.call_count, 4)

    @unittest.skipUnless(find_spec("tifffile"), "需要 tifffile")
    def test_debug_16bit_uses_same_warmth_and_final_adjustment(self):
        import tifffile
        self.source = self.root / "scan.tif"
        pixels = np.random.default_rng(5).integers(0, 65536, self.pixels.shape, dtype=np.uint16)
        pixels[6:19, 10:23] = (31000, 30000, 29000)
        pixels[29:42, 41:54] = (29000, 30000, 31000)
        tifffile.imwrite(self.source, pixels, photometric="rgb")
        regions = [{"center": [0.25, 0.25], "confidence": 0.8},
                   {"center": [0.75, 0.75], "confidence": 0.2}]
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}) as locate, \
             patch("core.cast_detector.VLModelCastDetector.detect",
                   return_value=CastResult("blue", 0.6, 1, 0.4)) as detect:
            options = dict(detector_mode="vlm_api", provider="local", film_type="negative",
                           warmth_enabled="on", warmth_style="natural")
            pairs, report = self.web(debug_enabled="on", reference_weighting="both", **options)
            self.assertEqual(len(pairs), 2, report)
            locate.assert_called_once()
            detect.assert_called_once()
            for pair, mode in zip(pairs, ("equal", "weighted")):
                single, _ = self.web(debug_enabled="on", reference_weighting=mode, **options)
                actual = read_rgb(pair.target)
                self.assertEqual(actual.dtype, np.uint16)
                np.testing.assert_array_equal(actual, read_rgb(single[0].target))
            self.assertFalse(np.array_equal(read_rgb(pairs[0].target), read_rgb(pairs[1].target)))

    def test_invalid_debug_configuration_rejected_before_processing(self):
        for value in ("{enabled:'false'}", "{enabled:true,reference_weighting:'typo'}",
                      "{vlm_preview:'typo'}", "true"):
            with self.subTest(value=value):
                self.config.write_text("{debug:" + value + "}", encoding="utf-8")
                pairs, report = self.web()
                self.assertFalse(pairs)
                self.assertIn("debug", report)
        self.post.assert_not_called()

    def test_point_previews_change_only_the_selected_compensation(self):
        # 两个采样区分别偏红和偏蓝。固定黑白场后，单点补偿应向相反方向变化。
        self.pixels[6:19, 10:23] = (150, 100, 50)
        self.pixels[29:42, 41:54] = (50, 100, 150)
        Image.fromarray(self.pixels).save(self.source)
        regions = [{"center": [0.25, 0.25]}, {"center": [0.75, 0.75]}]
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}) as locate:
            pairs, report = self.web(detector_mode="vlm_api", provider="local",
                                     warmth_style="none", levels_percentile="0")
            self.assertEqual(len(pairs), 1, report)
            exported = Path(pairs[0].target).read_bytes()
            original, combined = _compare(pairs, 0)
            first, one = _compare(pairs, 0, 1)
            second, two = _compare(pairs, 0, 2)
            restored, actual = _compare(pairs, 0, 0)
            locate.assert_called_once()
        self.post.assert_not_called()
        self.assertEqual(first.getpixel((19, 12)), (255, 207, 64))
        self.assertEqual(second.getpixel((19, 12)), (56, 245, 255))
        self.assertEqual(second.getpixel((50, 35)), (255, 207, 64))
        self.assertEqual(one.getpixel((16, 12)), (100, 100, 100))
        self.assertEqual(two.getpixel((47, 35)), (100, 100, 100))
        self.assertFalse(np.array_equal(one, two))
        np.testing.assert_array_equal(original, restored)
        np.testing.assert_array_equal(combined, actual)
        self.assertEqual(Path(pairs[0].target).read_bytes(), exported)

    @unittest.skipUnless(find_spec("tifffile"), "需要 tifffile")
    def test_normalized_float_tiff_preview_preserves_gradient_and_sampling(self):
        import tifffile

        self.source = self.root / "normalized.tif"
        row = np.linspace(0.01, 0.99, 256, dtype=np.float32)
        pixels = np.tile(row[None, :, None], (48, 1, 3))
        tifffile.imwrite(self.source, pixels, photometric="rgb")
        with patch("core.mask_analyzer._request_vlm_json",
                   return_value={"regions": [{"center": [0.5, 0.5]}]}) as locate:
            for film in ("negative", "positive"):
                options = dict(film_type=film, detector_mode="vlm_api", warmth_style="none")
                baseline, _ = self.web(**options)
                for mode in ("invert", "original"):
                    with self.subTest(film=film, mode=mode):
                        pairs, report = self.web(**options, debug_enabled="on", vlm_preview=mode)
                        self.assertEqual(len(pairs), 1, report)
                        jpeg = base64.b64decode(locate.call_args.kwargs["image_b64"])
                        with Image.open(BytesIO(jpeg)) as preview:
                            actual = np.asarray(preview)[0, :, 0]
                        expected = 1 - row if film == "negative" and mode == "invert" else row
                        np.testing.assert_allclose(actual, expected * 255, atol=2)
                        np.testing.assert_array_equal(read_rgb(pairs[0].target), read_rgb(baseline[0].target))

    def test_dark_uint8_is_not_treated_as_normalized_float(self):
        Image.new("RGB", (32, 32), (1, 1, 1)).save(self.source)
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": []}) as locate:
            self.web(detector_mode="vlm_api", warmth_style="none", debug_enabled="on", vlm_preview="original")
        with Image.open(BytesIO(base64.b64decode(locate.call_args.kwargs["image_b64"]))) as preview:
            self.assertEqual(preview.getpixel((0, 0)), (1, 1, 1))

    @unittest.skipUnless(find_spec("tifffile"), "需要 tifffile")
    def test_float32_tiff_keeps_markers_and_ignores_stale_point_selections(self):
        import tifffile

        self.source = self.root / "float.tif"
        pixels = np.random.default_rng(17).uniform(1000, 60000, self.pixels.shape).astype(np.float32)
        tifffile.imwrite(self.source, pixels, photometric="rgb")
        regions = [{"center": [0.25, 0.25]}, {"center": [0.75, 0.75]}]
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}):
            pairs, report = self.web(detector_mode="vlm_api", provider="local", warmth_style="none")
        self.assertEqual(len(pairs), 1, report)
        pair = pairs[0]
        self.assertEqual(pair.points, ((0.25, 0.25), (0.75, 0.75)))
        exported = tifffile.imread(pair.target)
        self.assertEqual(exported.dtype, np.uint16)
        before, combined = _compare(pairs, 0)
        np.testing.assert_array_equal(combined, exported >> 8)
        for pos in ((19, 12), (50, 35)):
            self.assertEqual(before.getpixel(pos), (56, 245, 255))

        # 切换图片时，前一张图片的选点值或旧会话中的查找表仍可能存在。
        stale = pair._replace(point_luts=(np.zeros((65536, 3), dtype=np.uint8),) * 2)
        for item in (pair, stale):
            for point in (1, 2):
                original, corrected = _compare([item], 0, point)
                np.testing.assert_array_equal(original, before)
                np.testing.assert_array_equal(corrected, combined)
        self.assertFalse(pair.point_luts)
        np.testing.assert_array_equal(tifffile.imread(self.source), pixels)

    @unittest.skipUnless(find_spec("tifffile"), "需要 tifffile")
    def test_matching_points_reproduce_16bit_export_with_warmth_and_feedback(self):
        import tifffile
        self.source = self.root / "negative.tif"
        pixels = np.random.default_rng(5).integers(0, 65536, self.pixels.shape, dtype=np.uint16)
        pixels[6:19, 10:23] = pixels[29:42, 41:54] = (31450, 20420, 24235)
        tifffile.imwrite(self.source, pixels, photometric="rgb")
        regions = [{"center": [0.25, 0.25]}, {"center": [0.75, 0.75]}]
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}), \
             patch("core.cast_detector.VLModelCastDetector.detect",
                   return_value=CastResult("blue", 0.6, 1, 0.4)) as detect:
            pairs, report = self.web(detector_mode="vlm_api", provider="local",
                                     film_type="negative", warmth_enabled="on", warmth_style="natural")
            self.assertEqual(len(pairs), 1, report)
            self.assertEqual(len(pairs[0].point_luts), 2)
            expected = _compare(pairs, 0)[1]
            for point in (1, 2):
                np.testing.assert_array_equal(_compare(pairs, 0, point)[1], expected)
            detect.assert_called_once()

    def test_custom_config_keeps_port_model_and_only_target_key_in_both_requests(self):
        self.config.write_text("""{
            providers: { // 冒号、斜杠和注释不能破坏 JSON5 字符串
                custom_api_base: 'http://localhost:8000/v1', custom_api_key: "saved-key",
                openrouter_api_key: "other-key",
            },
            detector: { mode: "vlm_api", provider: "custom", timeout: 51,
                        model: "local/vision:latest", reasoning_effort: "high", },
        }""", encoding="utf-8")
        pairs, report = self.web()
        self.assertEqual(len(pairs), 1, report)
        self.assertIn("vlm_gray", report)
        self.assertEqual(pairs[0].points, ((0.5, 0.5),))
        self.assertFalse(pairs[0].point_luts)
        with patch("PIL.ImageDraw.ImageDraw.text") as text:
            before, _ = _compare(pairs, 0)
            text.assert_not_called()
        self.assertFalse(np.array_equal(before, self.pixels))
        self.assertIn("localhost:8000", report)
        self.assertEqual(self.post.call_count, 2)
        for call in self.post.call_args_list:
            self.assertEqual(call.args[0], "http://localhost:8000/v1/chat/completions")
            self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer saved-key")
            self.assertEqual(call.kwargs["json"]["model"], "local/vision:latest")
            self.assertEqual(call.kwargs["json"]["reasoning_effort"], "high")
            self.assertEqual(call.kwargs["json"]["temperature"], 0.1)
            self.assertEqual(call.kwargs["timeout"], 51)
        for secret in ("saved-key", "other-key"):
            self.assertNotIn(secret, report + _config_summary())

    def test_changed_custom_origin_cannot_reuse_saved_key(self):
        self.config.write_text("""{
            providers: { custom_api_base: "https://a.example/v1", custom_api_key: "saved-key" },
            detector: { mode: "vlm_api", provider: "custom" },
        }""", encoding="utf-8")
        base = "https://b.example/v1"
        pairs, report = self.web(api_base=base)
        self.assertFalse(pairs)
        self.assertIn("不匹配", report)
        self.post.assert_not_called()

        _, report = self.web(api_base=base, api_key="temporary-key", model="test-vl",
                             reasoning_effort="auto", timeout="5", warmth_style="none")
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args[0], base + "/chat/completions")
        request = self.post.call_args.kwargs
        self.assertEqual(request["headers"]["Authorization"], "Bearer temporary-key")
        self.assertEqual(request["timeout"], 5)
        self.assertNotIn("reasoning_effort", request["json"])
        self.assertNotIn("temporary-key", report + self.config.read_text(encoding="utf-8"))

    def test_switching_legacy_ollama_to_custom_requires_bound_or_temporary_key(self):
        self.config.write_text("""{
            detector: {mode: "vlm_api", provider: "ollama", api_base: "http://localhost:11434/v1"},
        }""", encoding="utf-8")
        with patch.dict(os.environ, NCC_API_KEY="unrelated-key"):
            pairs, report = self.web(provider="custom", warmth_style="none")
            self.assertFalse(pairs)
            self.assertIn("--api-key", report)
            self.post.assert_not_called()
            pairs, report = self.web(provider="custom", api_key="temporary", warmth_style="none")
            self.assertEqual(len(pairs), 1, report)
            self.post.assert_called_once()
            self.assertEqual(self.post.call_args.kwargs["headers"]["Authorization"], "Bearer temporary")

    def test_null_local_key_stays_offline_and_invalid_types_are_rejected(self):
        for key in (None, False, True, 0, [], {}):
            with self.subTest(key=key):
                self.config.write_text(json.dumps({
                    "providers": {"local_api_key": key},
                    "detector": {"provider": "local", "mode": "heuristic"},
                }), encoding="utf-8")
                pairs, report = self.web()
                self.post.assert_not_called()
                if key is None:
                    self.assertEqual(len(pairs), 1, report)
                    self.assertEqual(ConfigManager().load().providers.local_api_key, "")
                else:
                    self.assertFalse(pairs)
                    self.assertIn("providers.local_api_key", report)

    def test_local_saved_key_is_bound_to_configured_origin(self):
        self.config.write_text("""{
            providers: {local_api_key: "${LOCAL_API_KEY}", custom_api_key: "unrelated"},
            detector: {mode: "vlm_api", provider: "local", model: "my-vl",
                       api_base: "http://localhost:1234/v1"},
        }""", encoding="utf-8")
        with patch.dict(os.environ, LOCAL_API_KEY="saved-key"):
            for overrides, expected in [
                ({}, "Bearer saved-key"),
                ({"api_base": "http://localhost:8000/v1"}, None),
                ({"api_base": "http://localhost:8000/v1", "api_key": "temporary"}, "Bearer temporary"),
            ]:
                with self.subTest(expected=expected):
                    self.post.reset_mock()
                    pairs, report = self.web(warmth_style="none", **overrides)
                    self.assertEqual(len(pairs), 1, report)
                    self.post.assert_called_once()
                    request = self.post.call_args.kwargs
                    self.assertEqual(request["headers"].get("Authorization"), expected)
                    self.assertEqual(request["json"]["model"], "my-vl")
                    self.assertNotIn("saved-key", report + _config_summary())

    def test_legacy_ollama_config_keeps_model_when_selecting_local(self):
        self.config.write_text("""{
            detector: {mode: "vlm_api", provider: "ollama", model: "llava:13b"},
        }""", encoding="utf-8")
        self.assertEqual(ConfigManager().load().detector.provider, "local")
        pairs, report = self.web(provider="local", warmth_style="none")
        self.assertEqual(len(pairs), 1, report)
        self.assertEqual(self.post.call_args.kwargs["json"]["model"], "llava:13b")

    def test_keyless_local_runs_and_can_ignore_configured_base(self):
        self.config.write_text("""{
            detector: { provider: "openai", api_base: "https://api.openai.com/v1" },
        }""", encoding="utf-8")
        pairs, report = self.web(detector_mode="vlm_api", provider="local",
                                 default_base=True, warmth_style="none")
        self.assertEqual(len(pairs), 1, report)
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args[0], "http://localhost:11434/v1/chat/completions")
        self.assertNotIn("Authorization", self.post.call_args.kwargs["headers"])

    def test_invalid_or_missing_credentials_and_offline_warnings(self):
        self.config.write_text("""{
            providers: { openai_api_key: "a-different-key" },
            detector: { provider: "gemini", mode: "vlm_api" },
        }""", encoding="utf-8")
        for opts, expected in [
            ({}, "缺少 API Key"), ({"api_base": "  "}, "空白"),
            ({"api_base": "https://openrouter.ai/api/v1"}, "不匹配"),
            ({"provider": "custom"}, "需要 API 地址"),
        ]:
            pairs, report = self.web(**opts)
            self.assertFalse(pairs)
            self.assertIn(expected, report)
        pairs, report = self.web(provider="custom", detector_mode="heuristic")
        self.assertEqual(len(pairs), 1)
        self.assertIn("继续离线校色", report)
        _, report = self.web(detector_mode="auto")
        self.assertIn("已回退到启发式算法", report)
        self.post.assert_not_called()

    def test_reload_and_malformed_config_never_falls_back_to_another_provider(self):
        self.assertIn("正片", self.web()[1])
        self.config.write_text('{detector:{provider:"local"}}', encoding="utf-8")
        self.assertIn("负片", self.web()[1])
        self.config.write_text('{providers:{custom_api_key:"private-value",', encoding="utf-8")
        with patch.dict(os.environ, OPENROUTER_API_KEY="other"), redirect_stdout(StringIO()) as log:
            pairs, report = self.web()
            self.assertFalse(pairs)
            self.assertIn("解析失败", report)
            self.assertNotIn("private-value", log.getvalue() + report + _config_summary())
        self.post.assert_not_called()

    def test_batch_limit_naming_partial_failure_and_selection(self):
        bad = self.root / "broken.png"
        bad.write_bytes(b"invalid")
        for paths, filename in [
            ([], ""), ([self.source] * (BATCH_LIMIT + 1), ""),
            ([self.source] * 2, "file.png"), ([self.source], "../escape.png"),
            ([self.source], "C:\\outside.tiff"), ([self.source], "unsafe.exe"),
        ]:
            with self.subTest(filename=filename, count=len(paths)):
                pairs, report = correct_files(paths, PipelineOptions(), self.root, filename)
                self.assertFalse(pairs, report)
        pairs, report = correct_files([bad, self.source, self.source], PipelineOptions(), self.root)
        self.assertIn("完成 2/3", report)
        self.assertIn("broken.png", report)
        self.assertNotEqual(pairs[0][1], pairs[1][1])
        targets = [pair.target for pair in pairs]
        with ZipFile(package_outputs(targets)) as archive:
            self.assertEqual(archive.namelist(), ["scan.png", "scan_2.png"])
            for path in targets:
                self.assertEqual(archive.read(Path(path).name), Path(path).read_bytes())
        before, after = _compare(pairs, 1)
        self.assertEqual(before.size, after.size)
        self.assertEqual(_compare(pairs, 3), (None, None))
        np.testing.assert_array_equal(load_image(self.source), self.pixels)
        self.post.assert_not_called()

    def test_numeric_fields_reject_invalid_inputs(self):
        for name, value in (("warmth_strength", "2.1"), ("levels_percentile", "nan"),
                            ("max_iterations", "11"),
                            ("max_iterations", "1.5"), ("cast_threshold", "-0.1"),
                            ("timeout", "0")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _options({name: value})

    def test_inherited_iteration_limit_and_explicit_overrides(self):
        self.config.write_text("""{
            detector: {mode: "heuristic", provider: "local", max_iterations: 50},
            correction: {film_type: "positive", warmth_style: "natural", warmth_enabled: false},
        }""", encoding="utf-8")
        biased = np.full((100, 100, 3), [25, 30, 220], dtype=np.uint8)
        biased[:5] = [220, 230, 35]
        Image.fromarray(biased).save(self.source)
        for override, expected in [("", "偏色检测 10 次"), ("2", "偏色检测 2 次"),
                                   ("0", "迭代次数为 0")]:
            with self.subTest(override=override):
                self.assertIn(expected, self.web(max_iterations=override)[1])
        self.assertIn("最多迭代 10 次", _config_summary())
        with patch("core.Engine", wraps=Engine) as engine:
            self.cli("--max-iter", "50")
        self.assertEqual(engine.call_args.args[0].max_iterations, 10)
        self.post.assert_not_called()

    def test_cli_explicit_defaults_and_web_form_match(self):
        cfg, _ = build_correction_config(ConfigManager(), _options({
            "detector_mode": "auto", "film_type": "negative", "warmth_strength": "1",
            "max_iterations": "10", "cast_threshold": "0.15", "levels_percentile": "0.2",
            "provider": "auto", "model": "gpt-4o", "reasoning_effort": "auto", "timeout": "30",
        }))
        with patch("core.Engine", wraps=Engine) as engine:
            self.cli("-f", "negative", "-d", "auto", "-s", "1.0", "--max-iter", "10",
                     "--threshold", "0.15", "--percentile", "0.2", "--provider", "auto",
                     "--model", "gpt-4o", "--reasoning-effort", "auto", "--timeout", "30")
        self.assertEqual(engine.call_args.args[0], cfg)
        self.post.assert_not_called()

    def test_low_cast_threshold_applies_in_both_detector_paths(self):
        cast = CastResult("blue", 0.1, 0.8, 0.7)
        with patch("core.cast_detector.HeuristicCastDetector.detect", return_value=cast) as detect:
            _, report = self.web(cast_threshold="0.05", max_iterations="2")
        self.assertEqual(detect.call_count, 2)
        self.assertIn("偏色检测 2 次 · blue", report)
        with patch("core.cast_detector.VLModelCastDetector.detect", return_value=cast):
            _, report = self.web(detector_mode="vlm_api", cast_threshold="0.05")
        self.assertIn("VLM 单次修正", report)

    def test_invalid_sections_and_timeouts_fail_before_requests(self):
        for section in ("correction", "detector", "providers"):
            self.config.write_text("{" + section + ": null}", encoding="utf-8")
            pairs, report = self.web()
            self.assertFalse(pairs)
            self.assertIn(section, report)
        self.config.write_text(
            '{detector: {mode:"vlm_api", provider:"local", timeout:0}}', encoding="utf-8")
        self.assertIn("超时", self.web()[1])
        self.post.assert_not_called()

    def test_tiff_preview_and_export_use_rgb_colors(self):
        indices = np.tile(np.repeat(np.arange(5, dtype=np.uint8), 20), (60, 1))
        palette = Image.fromarray(indices)
        palette.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255])
        rgb = palette.convert("RGB")
        for image in (rgb.convert("CMYK"), palette, rgb):
            for orientation in (1, 6):
                with self.subTest(mode=image.mode, orientation=orientation):
                    self.source = self.root / f"{image.mode}.tif"
                    image.save(self.source, tiffinfo={274: orientation})
                    pairs, report = self.web(warmth_style="none", warmth_enabled="off")
                    self.assertEqual(len(pairs), 1, report)
                    before, after = _compare(pairs, 0)
                    expected = rgb if orientation == 1 else np.rot90(rgb, -1)
                    np.testing.assert_array_equal(before, expected)
                    np.testing.assert_array_equal(after, expected)
                    with patch.dict("sys.modules", {"tifffile": None}):
                        np.testing.assert_array_equal(load_image(self.source), expected)

    @unittest.skipUnless(find_spec("tifffile"), "需 tifffile")
    def test_16bit_tiff_color_samples(self):
        import tifffile

        path = self.root / "scan.tif"
        cmyk = np.array([[[0, 65535, 65535, 0], [125, 0, 0, 1000], [0, 0, 0, 65535]]], np.uint16)
        tifffile.imwrite(path, cmyk, photometric="separated")
        np.testing.assert_array_equal(
            load_image(path), [[[65535, 0, 0], [64412, 64535, 64535], [0, 0, 0]]],
        )
        indices = np.array([[0, 1, 65535]], np.uint16)
        table = np.zeros((3, 65536), np.uint16)
        table[0, 0], table[1, 1], table[2, 65535] = 15, 333, 55555
        tifffile.imwrite(path, indices, photometric="palette", colormap=table)
        np.testing.assert_array_equal(load_image(path), [[[15, 0, 0], [0, 333, 0], [0, 0, 55555]]])
        tifffile.imwrite(path, indices, photometric="miniswhite")
        np.testing.assert_array_equal(load_image(path)[:, :, 0], [[65535, 65534, 0]])

    def test_exif_orientation_applied_once_in_preview_and_export(self):
        self.source = self.root / "scan.jpg"
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                exif[274] = orientation
                Image.fromarray(self.pixels).save(self.source, exif=exif)
                with Image.open(self.source) as image:
                    expected = ImageOps.exif_transpose(image)
                pairs, report = self.web(warmth_style="none")
                self.assertEqual(len(pairs), 1, report)
                before, after = _compare(pairs, 0)
                np.testing.assert_array_equal(before, expected)
                self.assertEqual(after.size, expected.size)
                with Image.open(pairs[0][1]) as image:
                    self.assertEqual(image.getexif().get(274, 1), 1)

    @unittest.skipUnless(find_spec("imagecodecs") and find_spec("tifffile"), "需 16 位图像依赖")
    def test_16bit_orientation_preserves_samples(self):
        import tifffile

        pixels = self.pixels.astype(np.uint16) * 231
        tif = self.root / "scan.tiff"
        tifffile.imwrite(tif, pixels, photometric="rgb", extratags=[(274, "H", 1, 6, False)])
        np.testing.assert_array_equal(load_image(tif), np.rot90(pixels, -1))
        exif = Image.Exif()
        exif[274] = 8
        Image.fromarray(pixels[:, :, 0]).save(self.source, exif=exif)
        expected = np.repeat(np.rot90(pixels[:, :, :1]), 3, axis=2)
        np.testing.assert_array_equal(load_image(self.source), expected)

    @unittest.skipUnless(find_spec("imagecodecs") and find_spec("tifffile"), "需 16 位图像依赖")
    def test_full_resolution_download_matches_cli_for_16bit_tiff_and_png(self):
        import imagecodecs
        import tifffile

        pixels = np.random.default_rng(51).integers(0, 65536, (96, 128, 3), dtype=np.uint16)
        for ext in (".TIF", ".png"):
            with self.subTest(ext=ext):
                self.source = self.root / ("底片" + ext)
                if ext == ".png":
                    self.source.write_bytes(imagecodecs.png_encode(pixels))
                else:
                    tifffile.imwrite(self.source, pixels, photometric="rgb", compression="lzw")
                pairs, report = correct_files(
                    [self.source], PipelineOptions(), self.root, "导出",
                )
                self.assertIn("16 位", report)
                target = Path(pairs[0][1])
                self.assertEqual(target.name, "导出" + ext)
                result = load_image(target)
                self.assertEqual(result.dtype, np.uint16)
                self.assertEqual(result.shape, pixels.shape)
                np.testing.assert_array_equal(result, load_image(self.cli()))
                np.testing.assert_array_equal(load_image(self.source), pixels)
                self.assertTrue(np.any(result % 257 != 0))
                before, after = _compare(pairs, 0)
                for display in (before, after):
                    self.assertEqual(np.asarray(display).dtype, np.uint8)

    def test_vlm_preview_config_and_batch_overrides(self):
        self.config.write_text("""{
            detector: {mode: 'vlm_api', provider: 'local'},
            correction: {film_type: 'negative', warmth_style: 'none'},
            debug: {enabled: true, vlm_preview: 'original', reference_weighting: 'both'},
        }""", encoding="utf-8")
        saved = self.config.read_bytes()
        with patch("core.mask_analyzer._request_vlm_json",
                   return_value={"regions": [{"center": [0.5, 0.5]}]}) as locate:
            pairs, report = self.web(vlm_preview=INHERIT)
            self.assertNotIn("VLM 预览 original", report)
            self.assertEqual([Path(p.target).name for p in pairs],
                             ["scan_debug_equal_original.png", "scan_debug_weighted_original.png"])
            self.assertTrue(Path(pairs[0].target).with_name("scan_debug_both_original.log").exists())
            self.assertIn("uninverted", locate.call_args.kwargs["prompt"])
            self.web(vlm_preview="invert")
            self.assertIn("Only inversion", locate.call_args.kwargs["prompt"])
            self.cli("--vlm-preview", "invert")
            self.assertEqual(locate.call_args_list[-2], locate.call_args_list[-1])
            self.assertTrue((self.root / "cli_debug_both_invert.log").exists())
            normal, report = self.web(debug_enabled="off", vlm_preview="original")
            self.assertIn("Debug 已关闭", report)
            self.assertEqual(Path(normal[0].target).name, "scan.png")
            self.assertIn("white-balanced", locate.call_args.kwargs["prompt"])
            self.cli("--vlm-preview", "heuristic")
            self.assertEqual(locate.call_args_list[-2], locate.call_args_list[-1])
            self.assertEqual(locate.call_count, 5)
        self.assertEqual(self.config.read_bytes(), saved)

    def test_mask_preview_cache_respects_each_override_but_reuses_across_models(self):
        with patch.dict(os.environ, NCC_DISABLE_CACHE=""):
            for overrides in ({}, {"model": "llava"}, {"film_type": "negative"},
                              {"film_type": "negative", "levels_percentile": "4"}):
                self.web(detector_mode="vlm_api", warmth_style="none", **overrides)
        previews = [
            call.kwargs["json"]["messages"][0]["content"][1]["image_url"]["url"]
            for call in self.post.call_args_list
        ]
        self.assertEqual(len(previews), 4)
        self.assertEqual(previews[0], previews[1])
        self.assertNotEqual(previews[1], previews[2])
        self.assertNotEqual(previews[2], previews[3])

    def test_mask_fallback_and_error_report_do_not_return_credentials(self):
        self.post.return_value.ok = False
        self.post.return_value.status_code = 401
        self.post.return_value.json.return_value = {
            "error": {"message": "invalid key temporary-key"},
        }
        for style in ("none", "natural"):
            with redirect_stdout(StringIO()) as output:
                pairs, report = self.web(detector_mode="vlm_api", provider="gemini",
                                         warmth_style=style, api_key="temporary-key")
            if style == "none":
                self.assertTrue(pairs)
                self.assertIn("回退到本地算法", report)
            else:
                self.assertFalse(pairs)
                self.assertIn("校色失败", report)
                self.assertIn("401", report)
            self.assertNotIn("temporary-key", report + output.getvalue())

    def test_incomplete_upload_times_out_without_decoding_or_blocking_other_files(self):
        upload = Upload(str(self.source), self.source.stat().st_size + 1)
        with patch("ui.processing.monotonic", return_value=float("inf")), patch("ui.processing.sleep") as wait:
            with self.assertRaisesRegex(TimeoutError, "上传缓存"):
                preview(upload)
            pairs, report = correct_files([upload, self.source], PipelineOptions(), self.root)
        wait.assert_not_called()
        self.assertEqual(len(pairs), 1, report)
        self.assertIn("上传缓存", report)
        self.assertNotIn("imagecodecs", report)

    @unittest.skipUnless(find_spec("tifffile"), "需 tifffile")
    def test_truncated_16_bit_tiff_reports_incomplete_pixels(self):
        import tifffile

        self.source = self.root / "scan.tif"
        tifffile.imwrite(self.source, self.pixels.astype(np.uint16), photometric="rgb")
        self.source.write_bytes(self.source.read_bytes()[:-1024])
        pairs, report = self.web()
        self.assertFalse(pairs)
        self.assertIn("像素数据不完整", report)
        self.assertNotIn("imagecodecs", report)
        self.post.assert_not_called()

    @unittest.skipUnless(find_spec("tifffile"), "需 tifffile")
    def test_tiff_grayscale_rgba_and_missing_codec(self):
        import tifffile

        self.source = self.root / "scan.tiff"
        gray = self.pixels[:, :, 0].astype(np.uint16) * 180
        tifffile.imwrite(self.source, gray)
        np.testing.assert_array_equal(load_image(self.source), np.repeat(gray[:, :, None], 3, axis=2))
        rgba = np.stack([gray, gray + 1, gray + 2, gray + 3], axis=0)
        tifffile.imwrite(self.source, rgba, photometric="rgb", planarconfig="separate")
        np.testing.assert_array_equal(load_image(self.source), np.moveaxis(rgba[:3], 0, -1))
        with patch.object(tifffile.TiffPage, "asarray", side_effect=ValueError("codec")):
            pairs, report = self.web()
        self.assertFalse(pairs)
        self.assertIn("imagecodecs", report)
        self.post.assert_not_called()
