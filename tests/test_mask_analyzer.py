import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from core import mask_analyzer
from core.auto_levels import level_bounds
from core.channel_comp import manual_compensation


class MaskAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self._cache_dir = tempfile.TemporaryDirectory()
        self._cache_env = patch.dict(os.environ, {
            "NCC_CACHE_DIR": self._cache_dir.name,
            "NCC_DISABLE_CACHE": "",
        })
        self._cache_env.start()

    def tearDown(self):
        self._cache_env.stop()
        self._cache_dir.cleanup()

    def test_local_candidate_limits_displacement_and_rejects_color_change(self):
        preview = np.full((65, 65, 3), 120, dtype=np.uint8)
        center = [0.5, 0.5]
        self.assertIsNone(mask_analyzer._local_candidate(preview, center))
        self.assertIsNone(mask_analyzer._local_candidate(preview, [0.02, 0.5]))
        preview[32, 32] = 0
        shifted = mask_analyzer._local_candidate(preview, center)
        distance = np.linalg.norm((np.array(shifted) - center) * 64)
        self.assertGreater(distance, 6)
        self.assertLessEqual(distance, 16)
        # 邻近的中性背景再平坦，也不能代替原点所在的纯色纸面。
        preview[26:39, 26:39] = [220, 120, 120]
        self.assertIsNone(mask_analyzer._local_candidate(preview, center))

    def test_refinement_requires_lower_full_resolution_error(self):
        image = np.full((65, 65, 3), 100, dtype=np.float32)
        center = [0.5, 0.5]
        candidate = [0.5, 0.75]
        response = {"regions": [{"center": center}]}
        with patch.object(mask_analyzer, "_request_vlm_json", return_value=response), \
             patch.object(mask_analyzer, "_local_candidate", return_value=candidate):
            for old, new, expected in [(100, 100, center), (100, 0, center), (0, 100, candidate)]:
                image[32, 32], image[48, 32] = old, new
                result = mask_analyzer._vlm_find_neutral_gray(image, {"refine_points": True})
                self.assertEqual(result.neutral_points, (tuple(expected),))
                self.assertEqual(response["regions"][0]["center"], center)

    def test_refinement_checks_original_color_in_input_range(self):
        # 模拟预览裁剪后通过初筛的平坦异色块。原点有噪声，但均值始终是 140。
        center, candidate = [0.5, 0.5], [0.75, 0.5]
        with patch.object(mask_analyzer, "_request_vlm_json", return_value={"regions": [{"center": center}]}), \
             patch.object(mask_analyzer, "_local_candidate", return_value=candidate):
            for limit in (255, 65535, 1):
                cfg = dict(refine_points=True, max_val=65535 if limit == 65535 else 255,
                           normalized_preview=limit == 1, sample_side_max=3)
                for red, expected in [(1, center), (115, center), (117, candidate)]:
                    with self.subTest(limit=limit, red=red):
                        image = np.full((65, 65, 3), 140, dtype=np.float32)
                        image[32, 31:34, 0] = [130, 140, 150]
                        image[31:34, 47:50] = (red, 90, 90) if red == 1 else (red, 140, 140)
                        image *= limit / 255
                        result = mask_analyzer._vlm_find_neutral_gray(image, cfg)
                        self.assertEqual(result.neutral_points, (tuple(expected),))

    def test_refinement_reserves_original_and_accepted_pixels(self):
        image = np.full((129, 129, 3), 120, dtype=np.float32)
        image[64, [56, 72]] = 100
        left, right = [56/128, 0.5], [72/128, 0.5]
        middle = [0.5, 0.5]
        # 不同归一化坐标在原图上都舍入到 (64, 64)。
        same_pixel = [0.501, 0.5]
        for second, candidates, expected in [
            (right, [middle, same_pixel], [middle, right]),
            (middle, [same_pixel, None], [left, middle]),
        ]:
            regions = [{"center": left}, {"center": second}, {"center": [0.25, 0.25]}]
            with patch.object(mask_analyzer, "_request_vlm_json", return_value={"regions": regions}), \
                 patch.object(mask_analyzer, "_local_candidate", side_effect=candidates + [None]):
                result = mask_analyzer._vlm_find_neutral_gray(image, {"refine_points": True})
                self.assertEqual(result.neutral_points, tuple(map(tuple, expected + [[0.25, 0.25]])))

    def test_find_gray_pixels_supports_16bit_images(self):
        image = np.full((20, 20, 3), 40000.0, dtype=np.float32)

        mask = mask_analyzer._find_gray_pixels(image)

        self.assertEqual(mask.shape, image.shape[:2])
        self.assertTrue(mask.all())

    def test_vlm_neutral_gray_retries_after_transient_failure(self):
        image = np.full((20, 20, 3), 40000.0, dtype=np.float32)
        attempts = 0

        def fake_call(**_kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("temporary API failure")
            return json.dumps({
                "regions": [{
                    "description": "neutral gray wall",
                    "center": [0.5, 0.5],
                    "rgb": [100, 110, 105],
                }]
            })

        with patch("core.cast_detector._call_vlm_api", side_effect=fake_call):
            result = mask_analyzer._vlm_find_neutral_gray(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertEqual(attempts, 2)
        self.assertIsNotNone(result)
        self.assertEqual(result.method, "vlm_gray")

    def test_vlm_neutral_gray_reports_empty_regions(self):
        image = np.full((20, 20, 3), 40000.0, dtype=np.float32)

        with patch(
            "core.cast_detector._call_vlm_api",
            return_value=json.dumps({"regions": []}),
        ):
            result = mask_analyzer._vlm_find_neutral_gray(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertIsNone(result)

    def test_vlm_invalid_regions_do_not_raise(self):
        image = np.full((20, 20, 3), 40000.0, dtype=np.float32)

        with patch(
            "core.cast_detector._call_vlm_api",
            return_value=json.dumps({"regions": [{"description": "bad"}]}),
        ):
            result = mask_analyzer._vlm_find_neutral_gray(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertIsNone(result)

    def test_analyze_mask_prefers_vlm_over_edge_reference(self):
        image = np.full((40, 40, 3), 40000.0, dtype=np.float32)
        vlm_result = mask_analyzer.MaskResult(
            method="vlm_gray",
            ref_r=100.0,
            ref_g=110.0,
            ref_b=105.0,
            scale_r=1.0,
            scale_g=1.0,
            scale_b=1.0,
            confidence=0.8,
            detail="neutral paper",
        )

        with patch.object(
            mask_analyzer,
            "_vlm_find_neutral_gray",
            return_value=vlm_result,
        ) as find_vlm:
            result = mask_analyzer.analyze_mask(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        find_vlm.assert_called_once()
        self.assertEqual(result.method, "vlm_gray")

    def test_neutral_gray_prompt_requests_primary_material_selection(self):
        image = np.full((40, 40, 3), 40000.0, dtype=np.float32)
        captured = {}

        def fake_call(**kwargs):
            captured["prompt"] = kwargs["prompt"]
            return json.dumps({
                "regions": [{
                    "description": "neutral paper",
                    "location": "upper left",
                    "center": [0.5, 0.5],
                    "rgb": [100, 110, 105],
                    "confidence": 0.9,
                }]
            })

        with patch("core.cast_detector._call_vlm_api", side_effect=fake_call):
            result = mask_analyzer._vlm_find_neutral_gray(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertEqual(result.method, "vlm_gray")
        self.assertIn("PRIMARY reference selector", captured["prompt"])
        self.assertIn("neutral white or gray paper/card", captured["prompt"])
        self.assertIn("strong shadows", captured["prompt"])

    def test_adaptive_sampling_returns_window_mean_and_bounded_radius(self):
        image = np.zeros((40, 40, 3), dtype=np.float32)
        image[18:22, 18:22, :] = [100.0, 200.0, 300.0]

        res = mask_analyzer._sample_neighborhood_adaptive(
            image, [0.5, 0.5], side_min=3, side_max=11)

        self.assertIsNotNone(res)
        ref, r, error = res
        self.assertGreaterEqual(error, 0.0)
        self.assertGreaterEqual(r, 1)     # side>=3 -> r>=1
        self.assertLessEqual(r, 5)        # side<=11 -> r<=5
        self.assertEqual(ref.shape, (3,))

    def test_flat_color_keeps_equal_weight_when_only_3x3_fits(self):
        image = np.full((40, 40, 3), 100, dtype=np.float32)
        image[:, :20] = [180, 100, 20]
        for x in (1, 2):
            with self.subTest(x=x):
                regions = [{"center": [px / 39, 0.5], "confidence": 0.8} for px in (x, 30)]
                with patch.object(mask_analyzer, "_request_vlm_json", return_value={"regions": regions}):
                    mask = mask_analyzer._vlm_find_neutral_gray(image, {"reference_weighting": "weighted"})
                np.testing.assert_allclose(mask.point_weights, [0.5, 0.5])
                np.testing.assert_allclose([mask.ref_r, mask.ref_g, mask.ref_b], [140, 100, 60])

    def test_3x3_noise_measures_spatial_variation_per_channel(self):
        image = np.full((3, 3, 3), [180, 100, 20], dtype=np.float32)
        image[:, :, 0] += [-3, 0, 3]
        _, _, error = mask_analyzer._sample_neighborhood_adaptive(image, [0.5, 0.5])
        # 红通道块内标准差和块均值的标准差都是 1.5，另外两通道均为 0。
        noise = np.sqrt(2) * (1.5 / 3) / 100 / 3
        bias = (1.5 / 180) / 3
        self.assertAlmostEqual(error, np.hypot(noise, bias))

    def test_window_error_includes_all_four_edges(self):
        for side in (3, 5, 7, 9, 11):
            image = np.full((side, side, 3), [160, 100, 60], dtype=np.float32)
            image[-1] = [20, 230, 70]
            errors = []
            for rotation in range(4):
                with self.subTest(side=side, rotation=rotation):
                    window = np.rot90(image, rotation)
                    mean, _, error = mask_analyzer._sample_neighborhood_adaptive(
                        window, [0.5, 0.5], side_min=side, side_max=side)
                    np.testing.assert_allclose(mean, image.mean(axis=(0, 1)))
                    self.assertGreater(error, 0)
                    errors.append(error)
            np.testing.assert_allclose(errors, errors[0], rtol=1e-6)

    def test_adaptive_window_excludes_contaminated_last_row(self):
        image = np.full((11, 11, 3), [160, 100, 60], dtype=np.float32)
        image[7:] = [20, 230, 70]
        mean, radius, error = mask_analyzer._sample_neighborhood_adaptive(image, [0.5, 0.5])
        self.assertEqual(radius, 1)
        np.testing.assert_array_equal(mean, [160, 100, 60])
        self.assertEqual(error, 0)

    def test_adaptive_window_expands_for_uniformly_distributed_noise(self):
        image = np.full((11, 11, 3), [160, 100, 60], dtype=np.float32)
        image[::2] += 2
        image[1::2] -= 2
        _, radius, error = mask_analyzer._sample_neighborhood_adaptive(image, [0.5, 0.5])
        self.assertEqual(radius, 5)
        self.assertGreater(error, 0)

    def test_confidence_weights_rgb_after_invalid_centers_are_removed(self):
        image = np.full((40, 40, 3), [120, 100, 80], dtype=np.float32)
        image[:, 20:] = [80, 100, 120]
        regions = [
            {"center": [0.25, 0.5], "confidence": "0.25"},
            {"center": [2, 0.5], "confidence": 1},
            {"center": [0.75, 0.5], "confidence": 0.75},
        ]
        with patch.object(mask_analyzer, "_request_vlm_json", return_value={"regions": regions}):
            mask = mask_analyzer._vlm_find_neutral_gray(image, {"reference_weighting": "weighted"})
        self.assertEqual(mask.neutral_points, ((0.25, 0.5), (0.75, 0.5)))
        self.assertEqual(mask.point_confidences, (0.25, 0.75))
        self.assertEqual(mask.point_weights, (0.25, 0.75))
        self.assertEqual(mask.confidence, 0.5)
        self.assertEqual((mask.ref_r, mask.ref_g, mask.ref_b), (90, 100, 110))
        self.assertEqual(mask.level_scales, (1, 1, 1))

    def test_noisy_window_gets_less_weight_at_equal_confidence(self):
        image = np.full((40, 40, 3), 100, dtype=np.float32)
        image[::2, 20:] = 130
        regions = [{"center": [x, 0.5], "confidence": 0.9} for x in (0.25, 0.75)]
        with patch.object(mask_analyzer, "_request_vlm_json", return_value={"regions": regions}):
            mask = mask_analyzer._vlm_find_neutral_gray(image, {"reference_weighting": "weighted"})
        self.assertGreater(mask.point_weights[0], mask.point_weights[1])
        self.assertAlmostEqual(sum(mask.point_weights), 1.0)

    def test_missing_invalid_and_zero_confidences(self):
        for bad in (None, True, "NaN", "inf", -0.1, 1.1, [], {}):
            self.assertIsNone(mask_analyzer._region_confidence(bad))
        for scores in ((None, None), (0, 0), (0.5, None)):
            _, weights = mask_analyzer._reference_weights(scores, [0, 0.03])
            np.testing.assert_allclose(weights, [2/3, 1/3])
        _, weights = mask_analyzer._reference_weights([0, 0.5], [0, 0.03])
        np.testing.assert_array_equal(weights, [0, 1])

    def test_scaled_bounds_match_equal_compensation_including_clipping(self):
        rng = np.random.default_rng(0)
        for maximum in (255.0, 65535.0):
            image = rng.uniform(0, maximum, (60, 50, 3)).astype(np.float32)
            scales = (1.3, 0.71, 1.0)
            image[:, :, 2] = 10
            expected = manual_compensation(image, *scales, max_val=maximum)
            self.assertEqual(level_bounds(image, 0.2, scales=scales, max_val=maximum),
                             level_bounds(expected, 0.2))

    def test_adaptive_sampling_returns_none_when_no_bounds_fit(self):
        # 2x2 图：最小 side=3 已在中心越界，全部候选不可用 -> None
        image = np.zeros((2, 2, 3), dtype=np.float32)
        res = mask_analyzer._sample_neighborhood_adaptive(
            image, [0.5, 0.5], side_min=3, side_max=11)
        self.assertIsNone(res)

    def test_adaptive_sampling_rejects_bad_center(self):
        image = np.zeros((20, 20, 3), dtype=np.float32)
        self.assertIsNone(mask_analyzer._sample_neighborhood_adaptive(
            image, [0.5], side_min=3, side_max=11))          # 长度不对
        self.assertIsNone(mask_analyzer._sample_neighborhood_adaptive(
            image, [1.5, 0.5], side_min=3, side_max=11))      # 越出 0-1
        self.assertIsNone(mask_analyzer._sample_neighborhood_adaptive(
            image, ["a", "b"], side_min=3, side_max=11))      # 非数值

    def test_uncorrected_previews_use_full_16bit_range_and_preserve_sampling_pixels(self):
        image = np.array([[[0, 127, 255], [65535, 32896, 514]]], dtype=np.float32)
        for film, mode, expected in (
            ("negative", "invert", [[0, 0, 0], [255, 128, 2]]),
            ("negative", "original", [[255, 254, 254], [0, 127, 253]]),
            ("positive", "original", [[0, 0, 0], [255, 128, 2]]),
            ("positive", "invert", [[0, 0, 0], [255, 128, 2]]),
        ):
            with self.subTest(film=film, mode=mode):
                original = image.copy()
                preview = mask_analyzer._prepare_vlm_preview(image, {
                    "film_type": film, "vlm_preview": mode, "max_val": 65535.0,
                })
                self.assertEqual(preview.dtype, np.uint8)
                np.testing.assert_array_equal(preview, [expected])
                np.testing.assert_array_equal(image, original)

    def test_vlm_receives_algorithmically_precorrected_preview(self):
        image = np.full((40, 40, 3), 40000.0, dtype=np.float32)
        captured = {}

        def fake_encode(preview, **kwargs):
            captured["preview"] = preview.copy()
            captured["kwargs"] = kwargs
            return b"encoded-jpeg"

        with patch(
                 "core.cast_detector._encode_image_bytes",
                 side_effect=fake_encode,
             ), \
             patch(
                 "core.cast_detector._call_vlm_api",
                 return_value=json.dumps({"regions": []}),
             ):
            result = mask_analyzer._vlm_find_neutral_gray(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
                "levels_percentile": 0.2,
            })

        self.assertIsNone(result)
        preview = captured["preview"]
        self.assertEqual(preview.dtype, np.uint8)
        self.assertEqual(preview.shape, image.shape)
        self.assertFalse(np.array_equal(preview, image.astype(np.uint8)))
        self.assertEqual(
            captured["kwargs"]["max_edge"],
            mask_analyzer.PREVIEW_MAX_EDGE,
        )

    def test_analyze_mask_falls_back_to_edge_after_vlm_failure(self):
        image = np.full((40, 40, 3), 40000.0, dtype=np.float32)

        with patch.object(
            mask_analyzer,
            "_vlm_find_neutral_gray",
            return_value=None,
        ):
            result = mask_analyzer.analyze_mask(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertEqual(result.method, "edge")

    def test_analyze_mask_falls_back_to_global_after_vlm_and_edge_failure(self):
        rng = np.random.default_rng(1234)
        image = rng.integers(0, 65535, size=(40, 40, 3)).astype(np.float32)

        with patch.object(
            mask_analyzer,
            "_vlm_find_neutral_gray",
            return_value=None,
        ):
            result = mask_analyzer.analyze_mask(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertEqual(result.method, "global")

    def test_16bit_edge_variation_uses_edge_fallback(self):
        image = np.full((40, 40, 3), 40000.0, dtype=np.float32)
        image[:, :2, :] += np.array([100.0, -100.0, 50.0], dtype=np.float32)

        with patch.object(
            mask_analyzer,
            "_vlm_find_neutral_gray",
            return_value=None,
        ):
            result = mask_analyzer.analyze_mask(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertEqual(result.method, "edge")

    def test_edge_fallback_checks_all_four_sides(self):
        image = np.zeros((40, 40, 3), dtype=np.float32)
        image[:, :20, 0] = np.tile(np.linspace(0, 65535, 20), (40, 1))
        image[:, :20, 1] = np.tile(np.linspace(65535, 0, 20), (40, 1))
        image[:, :20, 2] = 32768.0
        image[:, 20:, :] = [40000.0, 42000.0, 41000.0]

        with patch.object(
            mask_analyzer,
            "_vlm_find_neutral_gray",
            return_value=None,
        ):
            result = mask_analyzer.analyze_mask(image, {
                "api_base": "https://example.invalid/v1",
                "api_key": "test-key",
                "model": "test-model",
                "timeout": 1,
            })

        self.assertEqual(result.method, "edge")
        self.assertEqual(result.ref_r, 40000.0)
        self.assertEqual(result.ref_g, 42000.0)
        self.assertEqual(result.ref_b, 41000.0)

    def test_vlm_native_16bit_rgb_is_not_scaled_twice(self):
        restored = mask_analyzer._restore_vlm_rgb(
            np.array([30000, 36000, 37000]), 55511,
        )

        np.testing.assert_allclose(restored, [30000, 36000, 37000])


if __name__ == "__main__":
    unittest.main()
