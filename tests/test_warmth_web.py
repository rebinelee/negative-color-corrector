"""从网页覆盖项验证暖调的预览、导出和检测报告。"""

import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from core import CastResult, MaskResult
from core.image_io import read_rgb
from ui.app import INHERIT, _compare, _config_summary, _options, _warmth_defaults
from ui.processing import correct_files


class WebWarmthTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = self.root / "config.json5"
        config.write_text("""{
            correction: {film_type: "positive", levels_percentile: 0, warmth_style: "none"},
            detector: {mode: "heuristic", provider: "local"},
        }""", encoding="utf-8")
        env = patch.dict(os.environ, {"NCC_CONFIG_PATH": str(config), "NCC_DISABLE_CACHE": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.source = self.root / "ramp.png"
        self.ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (48, 1, 3))
        Image.fromarray(self.ramp).save(self.source)

    def test_style_switch_and_strength_control_export_and_report(self):
        for switch, style, strength, applied, skipped in (
            (INHERIT, "natural", "", True, False),
            ("on", INHERIT, "", True, False),
            ("off", "natural", "", False, False),
            ("on", "natural", "0", False, False),
            ("on", "none", "", False, True),
        ):
            with self.subTest(switch=switch, style=style, strength=strength):
                options = _options(dict(warmth_enabled=switch, warmth_style=style, warmth_strength=strength))
                pairs, report = correct_files([self.source], options, self.root)
                self.assertEqual(len(pairs), 1, report)
                self.assertIn("暖调 natural × 1" if applied else "暖调 未叠加", report)
                self.assertIn("已跳过偏色检测" if skipped else "偏色检测 1 次", report)
                pixels = read_rgb(pairs[0].target)
                np.testing.assert_array_equal(pixels[0, 100], [104, 102, 94] if applied else [100] * 3)
                np.testing.assert_array_equal(_compare(pairs, 0)[1], pixels)
        self.assertIn("暖调 未叠加", _config_summary())

    def test_overriding_invalid_review_setting_preserves_live_warmth_and_export(self):
        path = self.root / "config.json5"
        path.write_text("""{
            correction: {film_type: "positive", levels_percentile: 0,
                         warmth_enabled: true, warmth_style: "cool", warmth_strength: 0.75},
            detector: {mode: "heuristic", provider: "local", review_points: "false"},
        }""", encoding="utf-8")
        saved = path.read_bytes()
        self.assertIn("detector.review_points", _config_summary())
        initial = _warmth_defaults()
        pairs, report = correct_files([self.source], _options({"review_points": "off"}),
                                      self.root, live_warmth=True)
        self.assertEqual(len(pairs), 1, report)
        self.assertIn("暖调 cool × 0.75", report)
        self.assertEqual(_warmth_defaults(), initial)
        settings, slider = initial
        defaults = json.loads(settings)
        self.assertTrue(defaults["enabled"])
        self.assertEqual((defaults["style"], defaults["strength"], slider), ("cool", 0.75, 0.75))
        self.assertEqual(_compare(pairs, 0)[1].getpixel((100, 0)), (100, 100, 100))
        np.testing.assert_array_equal(read_rgb(pairs[0].target)[0, 100], [100, 100, 101])
        self.assertEqual(path.read_bytes(), saved)

    def test_vlm_sees_unstyled_pixels_and_report_keeps_measured_severity(self):
        regions = [{"center": [0.25, 0.5]}, {"center": [0.75, 0.5]}]
        cast = CastResult("yellow", 0.4, 1, 0.6, "yellow cast")
        with patch("core.mask_analyzer._request_vlm_json", return_value={"regions": regions}), \
             patch("core.cast_detector.VLModelCastDetector.detect", return_value=cast) as detect:
            options = _options(dict(warmth_style="natural", detector_mode="vlm_api"))
            pairs, report = correct_files([self.source], options, self.root)
        self.assertEqual(len(pairs), 1, report)
        detect.assert_called_once()
        np.testing.assert_array_equal(detect.call_args.args[0], self.ramp)
        self.assertIn("偏色检测 1 次 · yellow · 程度 0.400", report)
        self.assertIn("VLM 单次修正，未复测", report)
        self.assertIn("yellow cast", report)
        pixels = read_rgb(pairs[0].target)
        # 纠偏先将高光蓝通道裁到 255，随后自然暖调乘 0.94。
        self.assertEqual(pixels[0, 255, 2], 239)
        self.assertEqual(len(pairs[0].point_luts), 2)
        for point in (0, 1, 2):
            np.testing.assert_array_equal(_compare(pairs, 0, point)[1], pixels)

    def test_live_preview_retains_feedback_but_excludes_style_in_both_versions(self):
        scales = ((1., 1., 1.), (0.95, 1., 1.05))
        weighted = MaskResult("vlm_gray", 128, 128, 128, *scales[1], 1)
        mask = MaskResult("vlm_gray", 128, 128, 128, *scales[0], 1,
                          point_scales=scales, weighted_variant=weighted)
        options = _options(dict(warmth_style="natural", debug_enabled="on",
                                reference_weighting="both", detector_mode="vlm_api"))
        with patch("core.engine.analyze_mask", return_value=mask), \
             patch("core.cast_detector.VLModelCastDetector.detect",
                   return_value=CastResult("yellow", 1, 1, 0.6)) as detect:
            pairs, report = correct_files([self.source], options, self.root, live_warmth=True)
        self.assertEqual(len(pairs), 2, report)
        detect.assert_called_once()
        for i in (0, 1):
            base = np.asarray(_compare(pairs, i)[1])
            point = np.asarray(_compare(pairs, i, i + 1)[1])
            np.testing.assert_array_equal(point, base)
            self.assertEqual(base[0, 255, 2], 255)
            self.assertGreater(base[0, 100, 2], 100)
            self.assertEqual(read_rgb(pairs[i].target)[0, 255, 2], 239)
        self.assertNotEqual(_compare(pairs, 0)[1].getpixel((100, 0)),
                            _compare(pairs, 1)[1].getpixel((100, 0)))

    @unittest.skipUnless(find_spec("tifffile"), "需要 tifffile")
    def test_live_16_bit_preview_does_not_reapply_style_or_reduce_export_depth(self):
        import tifffile

        path = self.root / "ramp.tif"
        tifffile.imwrite(path, self.ramp.astype(np.uint16) * 257, photometric="rgb")
        options = _options(dict(warmth_style="kodak_gold", warmth_strength="2",
                                debug_enabled="on", reference_weighting="both"))
        pairs, report = correct_files([path], options, self.root, live_warmth=True)
        self.assertEqual(len(pairs), 2, report)
        for index, pair in enumerate(pairs):
            np.testing.assert_array_equal(_compare(pairs, index)[1], self.ramp)
            exported = read_rgb(pair.target)
            self.assertEqual(exported.dtype, np.uint16)
            self.assertEqual(exported[0, 255, 2], int(65535 * 0.84))
