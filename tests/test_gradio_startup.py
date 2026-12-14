"""使用 tests/requirements-gradio-min.txt 验证最低版本，纯 CLI 环境跳过。"""

import asyncio
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

import numpy as np
from PIL import Image

from ui.app import build_demo
from ui.processing import PreviewPair


@unittest.skipUnless(find_spec("gradio"), "未安装可选的 Gradio 依赖")
class GradioStartupTests(unittest.TestCase):
    def test_queued_point_after_switching_images(self):
        import gradio as gr
        from gradio.state_holder import SessionState

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": folder,
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"),
        }):
            path = str(Path(folder) / "scan.png")
            Image.new("RGB", (64, 48), "white").save(path)
            lut = np.zeros((256, 3), dtype=np.uint8)
            demo = build_demo()
            state = SessionState(demo)
            reference = next(c for c in demo.blocks.values()
                             if getattr(c, "label", None) == "中性灰参考点")
            handlers = {dep["targets"][0][0]: i for i, dep in enumerate(demo.config["dependencies"])
                        if dep["targets"]}
            event = handlers[reference._id]
            inputs = demo.config["dependencies"][event]["inputs"]
            pairs_id, selected_id = inputs[:2]
            points = ((0.25, 0.5), (0.5, 0.5), (0.75, 0.5))
            state[pairs_id] = [
                PreviewPair(path, path, points[:n], (lut,) * n, path) for n in (3, 2, 0)
            ]
            state[selected_id] = gr.Dropdown(choices=[0, 1, 2], value=0)

            async def check():
                for index in (0, 1, 2):
                    result = await demo.process_api(handlers[selected_id], [None, index], state=state)
                    combined = result["data"][1]["path"]
                    # 上一张图的第三个点在两点图或无单点预览的图上应回退到综合结果。
                    event_data = gr.SelectData(reference, {"index": 3, "value": 3})
                    result = await demo.process_api(event, [None, index], state=state, event_data=event_data)
                    self.assertEqual(result["data"][1]["path"] == combined, index != 0)

            asyncio.run(check())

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
