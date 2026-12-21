import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.config_manager import ConfigManager
from core.warmth import apply_warmth


class WarmthPresetTests(unittest.TestCase):
    def test_rgb_gains_on_neutral_gray(self):
        image = np.full((1, 1, 3), 100, dtype=np.float32)
        for style, rgb in (
            ("natural", (104, 102, 94)),
            ("kodak_gold", (106, 103, 92)),
            ("fuji_superia", (103, 101, 95)),
            ("cool", (100, 100, 102)),
        ):
            with self.subTest(style=style):
                result = apply_warmth(image, style)
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_allclose(result[0, 0], rgb)
                np.testing.assert_array_equal(image, 100)

    def test_strength_and_clipping_at_both_bit_depths(self):
        for dtype, maximum in ((np.uint8, 255), (np.uint16, 65535)):
            with self.subTest(dtype=dtype):
                image = np.array([[[100] * 3, [maximum] * 3]], dtype=dtype)
                result = apply_warmth(image, "cool", 2, maximum)
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_array_equal(result, [[[100, 100, 104], [maximum] * 3]])
                half = apply_warmth(image, "fuji_superia", np.float32(0.5), maximum)
                np.testing.assert_allclose(half[0, 0], [101.5, 100.5, 97.5])

    def test_none_and_zero_strength_preserve_pixels_without_aliasing(self):
        image = np.array([[[0, 32768.5, 65535]]], dtype=np.float32)
        for style, strength in (("none", 2), ("natural", 0)):
            with self.subTest(style=style):
                result = apply_warmth(image, style, strength, max_val=65535)
                np.testing.assert_array_equal(result, image)
                self.assertFalse(np.shares_memory(result, image))

    def test_invalid_direct_calls_raise_even_for_no_op(self):
        image = np.ones((1, 1, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "warmth_style"):
            apply_warmth(image, "nnoe", 0)
        for strength in (True, "1", -0.01, 2.01, np.nan, np.inf, -np.inf):
            with self.subTest(strength=strength), self.assertRaisesRegex(ValueError, "warmth_strength"):
                apply_warmth(image, "none", strength)


class WarmthConfigTests(unittest.TestCase):
    def test_invalid_json5_fields_are_not_coerced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json5"
            for name, values in (
                ("warmth_enabled", ("'false'", "0", "null")),
                ("warmth_style", ("'nnoe'", "[]", "null")),
                ("warmth_strength", ("true", "'1'", "NaN", "Infinity", "-1", "2.01")),
            ):
                for value in values:
                    with self.subTest(name=name, value=value):
                        path.write_text(f"{{correction: {{{name}: {value}}}}}", encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, name):
                            ConfigManager(str(path)).load()
