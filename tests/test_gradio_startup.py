"""使用 tests/requirements-gradio-min.txt 验证最低版本，纯 CLI 环境跳过。"""

import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

from ui.app import build_demo


@unittest.skipUnless(find_spec("gradio"), "未安装可选的 Gradio 依赖")
class GradioStartupTests(unittest.TestCase):
    def test_local_page_starts(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False",
            "GRADIO_TEMP_DIR": str(Path(folder) / "gradio"),
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"),
            "NO_PROXY": "localhost,127.0.0.1",
        }):
            demo = build_demo()
            try:
                _, url, _ = demo.launch(server_name="127.0.0.1", share=False,
                                        prevent_thread_lock=True, quiet=True)
                with build_opener(ProxyHandler({})).open(url, timeout=10) as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn(b"gradio-app", response.read())
            finally:
                demo.close()
