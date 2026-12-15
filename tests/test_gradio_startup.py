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

from core.pipeline import PipelineOptions
from ui.app import build_demo
from ui.processing import PreviewPair, correct_files


@unittest.skipUnless(find_spec("gradio"), "未安装可选的 Gradio 依赖")
class GradioStartupTests(unittest.TestCase):
    def test_repeated_upload_waits_for_cache_before_preview_and_correction(self):
        import gradio as gr
        from gradio.state_holder import SessionState

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": folder,
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"),
        }):
            Path(folder, "config.json5").write_text(
                '{detector:{mode:"heuristic",provider:"ollama"},correction:{warmth_style:"none"}}')
            path = Path(folder) / "scan.tif"
            if find_spec("tifffile"):
                import tifffile

                tifffile.imwrite(path, np.full((48, 64, 3), 32000, dtype=np.uint16), photometric="rgb")
            else:
                Image.new("RGB", (64, 48), "gray").save(path)
            complete = path.read_bytes()
            payload = [{"path": str(path), "size": len(complete), "meta": {"_type": "gradio.FileData"}}]
            demo = build_demo()
            state = SessionState(demo)
            files = next(c for c in demo.blocks.values() if isinstance(c, gr.File) and c.interactive)
            run = next(c for c in demo.blocks.values()
                       if isinstance(c, gr.Button) and c.value == "开始校色")
            deps = demo.config["dependencies"]
            handlers = {dep["targets"][0][0]: i for i, dep in enumerate(deps) if dep["targets"]}

            async def check():
                # 重复上传时，Gradio 返回原缓存路径后才在后台覆盖文件。
                for button in (files, run):
                    path.write_bytes(complete[:512])
                    event = handlers[button._id]
                    inputs = [payload if i == files._id else None for i in deps[event]["inputs"]]
                    with patch("ui.processing.sleep",
                               side_effect=lambda _: path.write_bytes(complete)) as wait:
                        result = await demo.process_api(event, inputs, state=state)
                    data = result["data"]
                    self.assertIn("已选择 1" if button is files else "完成 1/1", data[7])
                    self.assertIsNotNone(data[1])
                    wait.assert_called_once()

            asyncio.run(check())

    def test_batch_reports_progress_without_a_tracked_iterable(self):
        import gradio as gr

        updates = []

        class RecordingProgress(gr.Progress):
            def __call__(self, progress, desc=None):
                updates.append((progress, desc))
                return super().__call__(progress, desc=desc)

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"),
        }):
            paths = [Path(folder) / name for name in ("a.png", "b.png")]
            for path in paths:
                Image.new("RGB", (64, 48), "gray").save(path)
            options = PipelineOptions(provider="ollama", detector_mode="heuristic", warmth_style="none")
            pairs, report = correct_files(paths, options, folder, progress=RecordingProgress())
            self.assertEqual(len(pairs), 2, report)
            self.assertEqual(updates, [
                ((0, 2), "正在校色 1/2 · a.png"),
                ((1, 2), "正在校色 2/2 · b.png"),
            ])

    def test_queued_points_after_switching_images_or_batches(self):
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
            components = {getattr(c, "label", None): c for c in demo.blocks.values()}
            reference = components["中性灰参考点"]
            selected = components["切换对比图片"]
            run = next(c for c in demo.blocks.values()
                       if isinstance(c, gr.Button) and c.value == "开始校色")
            deps = demo.config["dependencies"]
            handlers = {dep["targets"][0][0]: i for i, dep in enumerate(deps) if dep["targets"]}
            point_event = handlers[reference._id]
            points = ((0.25, 0.5), (0.5, 0.5), (0.75, 0.5))
            pairs = []
            for n in (3, 2, 0):
                combined = Path(folder) / f"{n}.png"
                combined.write_bytes(Path(path).read_bytes())
                pairs.append(PreviewPair(path, path, points[:n], (lut,) * n, str(combined)))

            async def submit(batch):
                event = handlers[run._id]
                with patch("ui.app.correct_files", return_value=(batch, "ok")):
                    result = await demo.process_api(event, [None] * len(deps[event]["inputs"]), state=state)
                return result["data"][1:3]

            def click(index, point):
                # 保留点击当时的完整请求，切图后不能用新图索引或新选项重建事件。
                inputs = [index if i == selected._id else None for i in deps[point_event]["inputs"]]
                value = state[reference._id].choices[point][1]
                return inputs, gr.SelectData(reference, {"index": point, "value": value})

            async def deliver(request):
                inputs, event_data = request
                result = await demo.process_api(point_event, inputs, state=state, event_data=event_data)
                return result["data"]

            async def check():
                combined = await submit(pairs)
                reset, first, third = click(0, 0), click(0, 1), click(0, 3)
                single = await deliver(third)
                for original, changed in zip(combined, single):
                    self.assertNotEqual(original["path"], changed["path"])
                with patch("ui.processing.read_rgb", side_effect=AssertionError("重复读取原图")):
                    self.assertEqual(await deliver(reset), combined)
                    self.assertEqual(await deliver(third), single)

                for index in (1, 2):
                    result = await demo.process_api(handlers[selected._id], [None, index], state=state)
                    self.assertEqual(result["data"][2]["visible"], index == 1)
                    for old in (first, third):
                        with self.subTest(image=index, point=old[1].index):
                            self.assertEqual(await deliver(old), [gr.skip(), gr.skip()])
                    if index == 1:
                        current = await deliver(click(1, 1))
                        self.assertNotEqual(current[1]["path"], result["data"][1]["path"])
                        self.assertEqual(await deliver(reset), [gr.skip(), gr.skip()])

                # 新批次可以复用相同的图片、索引和参考点编号。
                await submit(pairs[:1])
                pending = click(0, 1)
                combined = await submit(pairs[:1])
                with self.subTest(batch="repeated"):
                    self.assertEqual(await deliver(pending), [gr.skip(), gr.skip()])
                current = click(0, 1)
                self.assertNotEqual((await deliver(current))[1]["path"], combined[1]["path"])

                uploader = next(c for c in demo.blocks.values() if isinstance(c, gr.File) and c.interactive)
                await demo.process_api(handlers[uploader._id], [None], state=state)
                self.assertEqual(await deliver(current), [gr.skip(), gr.skip()])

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
