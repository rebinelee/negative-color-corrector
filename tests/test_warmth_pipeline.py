"""离线验证暖调覆盖规则、纠偏顺序和不同导出路径。"""

import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from core import CastResult, CorrectionConfig, Engine, MaskResult
from core.config_manager import DebugConfig
from main import main


def gray_ramp(dtype=np.uint8):
    ramp = np.linspace(0, np.iinfo(dtype).max, 256, dtype=dtype)
    return np.tile(ramp[None, :, None], (16, 1, 3))


class WarmthCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "gray.png"
        Image.fromarray(gray_ramp()).save(self.source)
        self.path = root / "config.json5"
        self.path.write_text("""{
            detector: {mode: 'heuristic', provider: 'local'},
            correction: {film_type: 'positive', warmth_style: 'none', warmth_enabled: false}
        }""", encoding="utf-8")

    def cli(self, *flags):
        argv = ["main.py", str(self.source), *flags]
        with patch.dict(os.environ, NCC_CONFIG_PATH=str(self.path)), patch("sys.argv", argv), \
             redirect_stdout(StringIO()) as console:
            main()
        return console.getvalue()

    def test_explicit_style_and_switches_only_affect_this_run(self):
        saved = self.path.read_bytes()
        for flags, mid, checks in [
            ([], (128, 128, 128), 0),
            (["-w", "natural"], (133, 130, 120), 1),
            (["--enable-warmth"], (133, 130, 120), 1),
            (["-w", "cool", "--max-iter", "0"], (128, 128, 130), 0),
            (["-w", "natural", "--disable-warmth"], (128, 128, 128), 1),
            (["-w", "natural", "-s", "0"], (128, 128, 128), 1),
            (["-w", "none", "--enable-warmth"], (128, 128, 128), 0),
        ]:
            with self.subTest(flags=flags), patch("main.save_image") as save, \
                 patch("core.cast_detector.HeuristicCastDetector.detect",
                       return_value=CastResult("ok", 0, 1, 1)) as detect:
                console = self.cli(*flags)
                self.assertEqual(detect.call_count, checks)
                np.testing.assert_array_equal(save.call_args.args[1][0, 128], mid)
                self.assertEqual("暖调: none" in console, mid == (128, 128, 128))
                self.assertEqual(self.path.read_bytes(), saved)

    def test_cli_overrides_invalid_saved_fields_before_validation(self):
        for invalid, flags, expected in [
            ("warmth_strength: 3", ["-s", "1", "-w", "natural"], "natural × 1"),
            ("warmth_style: 'natrual'", ["-w", "none"], "none"),
            ("warmth_enabled: 'false'", ["--disable-warmth"], "none"),
        ]:
            with self.subTest(invalid=invalid), patch("main.save_image") as save:
                saved = "{detector:{provider:'local'}, correction:{" + invalid + "}}"
                self.path.write_text(saved, encoding="utf-8")
                self.assertIn(f"暖调: {expected}", self.cli(*flags))
                save.assert_called_once()
                self.assertEqual(self.path.read_text(encoding="utf-8"), saved)
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    self.cli()

    def test_bad_strength_rejected_before_decoding(self):
        for value in ("-1", "2.1", "nan", "inf"):
            with self.subTest(value=value), patch("main.load_image") as load, \
                 redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.cli("-w", "natural", "-s", value)
            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()


class WarmthOrderTests(unittest.TestCase):
    def test_feedback_sees_unstyled_image_and_precedes_clipping_on_all_outputs(self):
        # 色阶后白点先补蓝再减蓝，顺序颠倒会使高光蓝通道偏亮。
        scales = ((1., 1., 1.), (0.95, 1., 1.05))
        variant = MaskResult("vlm_gray", 128, 128, 128, *scales[1], 1)
        mask = MaskResult("vlm_gray", 128, 128, 128, *scales[0], 1,
                          point_scales=scales, weighted_variant=variant)
        cast = CastResult("yellow", 1, 0.7, 0.42, "yellow cast")
        for dtype in (np.uint8, np.uint16):
            high = np.iinfo(dtype).max
            ramp = gray_ramp(dtype)
            for film in ("positive", "negative"):
                source = ramp if film == "positive" else high - ramp
                for backend in ("heuristic", "vlm_api"):
                    with self.subTest(dtype=dtype, film=film, backend=backend), \
                         patch("core.engine.analyze_mask", return_value=mask):
                        engine = Engine(CorrectionConfig(
                            film_type=film, warmth_enabled=True, max_iterations=1,
                            debug=DebugConfig(enabled=True, reference_weighting="both")))
                        engine.detector = Mock()
                        engine.detector.name.return_value = backend
                        engine.detector.detect.return_value = cast
                        results = dict(engine.correct_outputs(source, point_previews=True))
                        engine.detector.detect.assert_called_once()
                        observed = engine.detector.detect.call_args.args[0]
                        np.testing.assert_array_equal(observed[0, -1], [255, 255, 255])
                        np.testing.assert_array_equal(observed[:, :, 0], observed[:, :, 2])
                        equal = results["equal"]
                        self.assertEqual(equal.final_cast.severity, 1)
                        self.assertEqual(equal.final_cast.neutral_score, 0.42)
                        self.assertIn("yellow cast", equal.final_cast.detail)
                        self.assertEqual(results["weighted"].cast_source, "shared_equal")
                        for lut, result in zip(equal.point_luts, results.values()):
                            self.assertEqual(result.image.dtype, dtype)
                            self.assertEqual(result.image[0, -1, 2], int(high * 0.94))
                            preview = lut[source, np.arange(3)]
                            expected = result.image if dtype == np.uint8 else result.image >> 8
                            np.testing.assert_array_equal(preview, expected)

    def test_vlm_selection_independent_of_final_detection(self):
        for style, limit, expected in (("none", 10, 128), ("natural", 0, 133)):
            config = CorrectionConfig(film_type="positive", warmth_enabled=True,
                                      warmth_style=style, max_iterations=limit,
                                      detector_mode="vlm_api", vlm_allow_keyless=True,
                                      vlm_api_base="http://localhost:1234/v1")
            with self.subTest(style=style), patch("core.engine.cache_enabled", return_value=False), \
                 patch("core.mask_analyzer._request_vlm_json",
                       return_value={"regions": [{"center": [0.5, 0.5]}]}) as select, \
                 patch("core.engine.DetectorFactory.create") as create:
                result = Engine(config).correct(gray_ramp())
                select.assert_called_once()
                create.assert_not_called()
                self.assertEqual(result.image[0, 128, 0], expected)
                self.assertIsNone(result.final_cast)

    def test_feedback_reduces_yellow_instead_of_increasing_it(self):
        pixels = np.full((256, 256, 3), [200, 200, 100], dtype=np.uint8)
        pixels[:13] = 255
        pixels[-2:] = 0
        config = CorrectionConfig(film_type="positive", detector_mode="heuristic")
        result = Engine(config).correct(pixels)
        self.assertGreater(result.iterations, 0)
        self.assertLess(np.ptp(result.image[20, 20]), 100)

    def test_dark_gray_sample_switch_stops_on_warm_to_cyan_reversal(self):
        # 首轮压红使暗部候选的均值降至 30，下一轮会回退到偏青的全图均值。
        pixels = np.full((128, 128, 3), [80, 160, 160], dtype=np.uint16) * 257
        pixels[65:68] = np.array([69.1, 20.95, 2.1]) * 257
        pixels[65] = np.array([68.1, 20.95, 3.1]) * 257
        pixels[:20], pixels[-3:] = 65535, 0
        config = CorrectionConfig(film_type="positive", detector_mode="heuristic")
        result = Engine(config).correct(pixels)
        self.assertEqual((result.iterations, result.final_cast.cast_type), (2, "cyan"))
        config.max_iterations = 1
        first = Engine(config).correct(pixels)
        self.assertEqual(first.final_cast.cast_type, "warm")
        np.testing.assert_array_equal(result.image, first.image)

    def test_cyan_to_warm_also_stops_before_second_adjustment(self):
        detector = Mock()
        detector.detect.side_effect = [CastResult(name, 0.5, 1, 1) for name in ("cyan", "warm")]
        steps = []
        Engine()._heuristic_feedback(detector, gray_ramp().astype(np.float32), 255, steps)
        self.assertEqual(len(steps), 1)

    def test_feedback_steps_are_bounded_and_proportional(self):
        engine = Engine()
        gray = np.full((1, 1, 3), 128, dtype=np.float32)
        for direction in ("yellow", "blue", "green", "magenta", "cyan", "warm", "cool"):
            for severity in (0., 0.5, 1.):
                with self.subTest(direction=direction, severity=severity):
                    cast = CastResult(direction, severity, 1, 1)
                    _, *gains = engine._adjust_img(gray, cast)
                    self.assertAlmostEqual(max(abs(g - 1) for g in gains), 0.03 * severity)
                    self.assertAlmostEqual(sum(gains), 3.)
