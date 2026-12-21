"""从网页覆盖项验证暖调的预览、导出和检测报告。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from core import CastResult
from core.image_io import read_rgb
from ui.app import INHERIT, _compare, _config_summary, _options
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
