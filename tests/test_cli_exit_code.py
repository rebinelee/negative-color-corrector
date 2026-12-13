"""从命令行调用，验证脚本实际收到的退出码。"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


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
            env=dict(os.environ, NCC_CONFIG_PATH=str(self.config), PYTHONIOENCODING="utf-8"),
        )

    def test_success(self):
        result = self.cli("good.png")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.output.is_file())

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
