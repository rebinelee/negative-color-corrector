import json
import unittest
from unittest.mock import patch

import numpy as np

from core.cast_detector import HeuristicCastDetector, VLModelCastDetector


class HeuristicCastTests(unittest.TestCase):
    def detect(self, rgb):
        return HeuristicCastDetector().detect(np.full((16, 16, 3), rgb, np.uint8))

    def test_cast_directions_preserve_severity_scale(self):
        cases = [
            ((140, 140, 110), "yellow"),
            ((133, 130, 120), "yellow"),
            ((110, 110, 140), "blue"),
            ((120, 150, 120), "green"),
            ((120, 150, 150), "cyan"),
            ((150, 120, 150), "magenta"),
            ((150, 120, 120), "warm"),
        ]
        for rgb, expected in cases:
            with self.subTest(rgb=rgb):
                cast = self.detect(rgb)
                self.assertEqual(cast.cast_type, expected)
                mean = sum(rgb) / 3
                self.assertAlmostEqual(cast.severity, max(abs(c - mean) for c in rgb) / 255)

    def test_small_green_fluctuations_keep_temperature_direction(self):
        for green in (127, 128, 129):
            with self.subTest(green=green):
                self.assertEqual(self.detect((148, green, 108)).cast_type, "warm")
                self.assertEqual(self.detect((108, green, 148)).cast_type, "cool")

    def test_near_neutral_cutoff_uses_total_absolute_deviation(self):
        self.assertEqual(self.detect((128, 128, 128)).cast_type, "ok")
        self.assertEqual(self.detect((130, 128, 126)).cast_type, "ok")
        self.assertEqual(self.detect((131, 128, 125)).cast_type, "warm")


class VLMCastTests(unittest.TestCase):
    def parse(self, data):
        with patch("core.cast_detector.diagnostic"):
            return VLModelCastDetector()._parse_response(json.dumps(data))

    def test_invalid_directions_and_severity_skip_adjustment(self):
        invalid = [None, [], {"cast": "red", "severity": 0.5},
                   {"cast": ["blue"], "severity": 1}]
        for value in (-0.01, 1.01, "NaN", "Infinity", "-Infinity", None, True, [], 10**400):
            invalid.append({"cast": "blue", "severity": value})
        for data in invalid:
            with self.subTest(data=data):
                cast = self.parse(data)
                self.assertEqual((cast.cast_type, cast.severity, cast.confidence), ("ok", 0, 0))
                self.assertIn("解析失败", cast.detail)

    def test_valid_endpoints_and_numeric_strings(self):
        for severity in (0, "0.4", 1):
            with self.subTest(severity=severity):
                cast = self.parse({"cast": "warm", "severity": severity, "detail": "warm sky"})
                self.assertEqual(cast.cast_type, "warm")
                self.assertEqual(cast.severity, float(severity))
                self.assertEqual(cast.detail, "warm sky")


if __name__ == "__main__":
    unittest.main()
