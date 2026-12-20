"""从命令行调用，验证脚本实际收到的退出码。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from core.config_manager import DebugConfig
from core.image_io import reserve_output_paths


class CliExitCodeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "config.json5"
        self.config.write_text('{detector: {mode: "heuristic", provider: "ollama"}}', encoding="utf-8")
        Image.new("RGB", (64, 64), (90, 100, 110)).save(self.root / "good.png")
        (self.root / "bad.png").write_bytes(b"invalid")
        self.output = self.root / "_corrected" / "good.png"

    def cli(self, *args):
        script = Path(__file__).resolve().parents[1] / "main.py"
        return subprocess.run(
            [sys.executable, "-B", str(script), *args, "-w", "none"],
            cwd=self.root, capture_output=True, encoding="utf-8", timeout=30,
            env=dict(os.environ, NCC_CONFIG_PATH=str(self.config), PYTHONIOENCODING="utf-8",
                     OPENROUTER_API_KEY="", OPENAI_API_KEY="", GEMINI_API_KEY="",
                     DEEPSEEK_API_KEY="", NCC_API_KEY=""),
        )

    def test_refinement_cli_override_and_suffix(self):
        self.config.write_text("""{
            detector: {mode: 'heuristic', provider: 'ollama'},
            debug: {enabled: true, refine_points: true},
        }""", encoding="utf-8")
        for args, suffix in [([], "_debug_equal_refined"), (["--no-refine-points"], "_debug_equal"),
                             (["--refine-points", "--vlm-preview", "invert"], "_debug_equal_invert_refined"),
                             (["--no-debug"], "")]:
            result = self.cli("good.png", *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((self.output.parent / f"good{suffix}.png").exists())
            if suffix:
                log = (self.output.parent / f"good{suffix}.log").read_text(encoding="utf-8")
                entries = map(json.loads, log.splitlines())
                self.assertFalse(next(e for e in entries if e["event"] == "preprocess")["vlm_enabled"])

    def test_success(self):
        result = self.cli("good.png")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.output.is_file())
        self.assertFalse(list(self.output.parent.glob("*.log")))

    def test_debug_alone_records_log_without_changing_correction(self):
        normal = self.cli("good.png")
        self.assertEqual(normal.returncode, 0, normal.stderr)
        result = self.cli("--debug", "good.png")
        self.assertEqual(result.returncode, 0, result.stderr)
        folder = self.output.parent
        self.assertEqual((folder / "good_debug_equal.png").read_bytes(), self.output.read_bytes())
        self.assertFalse((folder / "good_debug_weighted.png").exists())
        log = (folder / "good_debug_equal.log").read_text(encoding="utf-8")
        entries = [json.loads(line) for line in log.splitlines()]
        self.assertEqual(entries[0]["config"]["debug"], {
            "enabled": True, "reference_weighting": "equal", "vlm_preview": "heuristic", "refine_points": False,
        })
        self.assertEqual(entries[-1]["event"], "complete")

    def test_weighting_does_not_enable_debug(self):
        result = self.cli("good.png", "--reference-weighting", "both")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Debug 已关闭", result.stderr)
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_debug_switch_preserves_saved_weighting(self):
        self.config.write_text("""{
            detector: {mode: 'heuristic', provider: 'ollama'},
            debug: {enabled: false, reference_weighting: 'both'},
        }""", encoding="utf-8")
        saved = self.config.read_bytes()
        result = self.cli("good.png")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])
        result = self.cli("good.png", "--debug")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({p.name for p in self.output.parent.iterdir()}, {
            "good.png", "good_debug_equal.png", "good_debug_weighted.png", "good_debug_both.log",
        })
        self.assertEqual(self.config.read_bytes(), saved)

    def test_debug_logs_decode_failure_and_keeps_each_retry(self):
        for suffix in ("", "_2"):
            result = self.cli("bad.png", "good.png", "--debug", "--reference-weighting", "both")
            self.assertEqual(result.returncode, 1, result.stderr)
            for stem, last in (("bad", "failure"), ("good", "complete")):
                log = self.output.parent / f"{stem}{suffix}_debug_both.log"
                entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(entries[0]["source"], stem + ".png")
                self.assertEqual(entries[0]["entry"], "cli")
                self.assertEqual(entries[-1]["event"], last)
                if last == "failure":
                    self.assertIn("Traceback", entries[-1]["traceback"])
                else:
                    self.assertEqual([e["mode"] for e in entries if e["event"] == "result"],
                                     ["equal", "weighted"])
                    self.assertEqual(sum(e["event"] == "saved" for e in entries), 2)

    def test_debug_naming_from_json_and_explicit_cli_override(self):
        self.config.write_text("""{
            detector: {mode: 'heuristic', provider: 'ollama'},
            debug: {enabled: true, reference_weighting: 'weighted'},
        }""", encoding="utf-8")
        for options, expected in [
            ([], ["good_debug_weighted.png"]),
            (["--debug", "--reference-weighting", "both"], ["good_2_debug_equal.png", "good_2_debug_weighted.png"]),
            (["--reference-weighting", "equal", "--filename", "test.1.PNG"], ["test.1_debug_equal.PNG"]),
            (["--no-debug"], ["good.png"]),
        ]:
            result = self.cli("good.png", *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            for filename in expected:
                self.assertTrue((self.output.parent / filename).exists(), result.stdout)

    def test_explicit_debug_output_does_not_overwrite_target(self):
        path = self.root / "custom.png"
        path.write_bytes(b"preserve")
        result = self.cli("good.png", "--debug", "--reference-weighting", "both", "-o", str(path))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(path.read_bytes(), b"preserve")
        for mode in ("equal", "weighted"):
            self.assertTrue((self.root / f"custom_debug_{mode}.png").exists())

    def test_parallel_cli_reserves_both_outputs_before_first_save(self):
        self.output.parent.mkdir()
        # 父进程的 both 还在等待模型时，子进程已经跑完单版。
        with reserve_output_paths(self.output, DebugConfig(True, "both")) as pending:
            for mode in ("weighted", "equal"):
                result = self.cli("good.png", "--debug", "--reference-weighting", mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(pending[mode].exists())
                target = self.output.parent / f"good_2_debug_{mode}.png"
                self.assertTrue(target.is_file(), result.stdout)
                records = target.with_suffix(".log").read_text(encoding="utf-8").splitlines()
                self.assertEqual(json.loads(records[0])["files"][mode], target.name)
                self.assertEqual(json.loads(records[-1])["event"], "complete")
        self.assertFalse(list(self.output.parent.glob("*.lock")))

    def test_failed_reservation_releases_lock_and_keeps_other_runs(self):
        self.output.parent.mkdir()
        with reserve_output_paths(self.output, DebugConfig(True, "weighted")) as first:
            with self.assertRaisesRegex(OSError, "save failed"):
                with reserve_output_paths(self.output, DebugConfig(True, "both")) as other:
                    self.assertEqual(other["equal"].name, "good_2_debug_equal.png")
                    self.assertEqual(other["weighted"].name, "good_2_debug_weighted.png")
                    self.assertEqual(other["log"].name, "good_2_debug_both.log")
                    raise OSError("save failed")
            with reserve_output_paths(self.output, DebugConfig(True, "both")) as retry:
                self.assertEqual(retry, other)
                self.assertNotEqual(retry["weighted"], first["weighted"])
        self.assertFalse(list(self.output.parent.iterdir()))

    def test_save_failure(self):
        result = self.cli("good.png", "-o", "missing/result.png")
        self.assertEqual(result.returncode, 1)
        self.assertIn("处理失败", result.stderr)

    def test_batch_continues_after_decode_failure(self):
        result = self.cli("bad.png", "good.png")
        self.assertTrue(self.output.is_file())
        self.assertEqual(result.returncode, 1)
        self.assertIn("bad.png", result.stderr)
        self.assertIn("成功 1 张，失败 1 张", result.stdout)

    def test_missing_path_among_valid_inputs(self):
        result = self.cli("missing.png", "good.png")
        self.assertTrue(self.output.is_file())
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing.png", result.stderr)
