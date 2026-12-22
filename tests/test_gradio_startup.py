"""使用 tests/requirements-gradio-min.txt 验证最低版本，纯 CLI 环境跳过。"""

import asyncio
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from io import BytesIO
from itertools import count
from pathlib import Path
from threading import Event
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

import numpy as np
from PIL import Image

from core.pipeline import PipelineOptions
from ui.app import _config_summary, build_demo, launch_options
from ui.processing import PointPreviews, PreviewPair, correct_files


@unittest.skipUnless(find_spec("gradio"), "未安装可选的 Gradio 依赖")
class GradioStartupTests(unittest.TestCase):
    def test_failed_batch_offers_zip_and_individual_debug_logs(self):
        import gradio as gr
        from gradio.state_holder import SessionState

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": folder,
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"),
        }):
            Path(folder, "config.json5").write_text(
                '{detector:{mode:"heuristic",provider:"local"},debug:{enabled:true,reference_weighting:"both"}}')
            payload = []
            for name in ("a.png", "b.png"):
                path = Path(folder, name)
                size = path.write_bytes(b"invalid PNG")
                payload.append({"path": str(path), "size": size, "meta": {"_type": "gradio.FileData"}})

            demo = build_demo()
            files = next(c for c in demo.blocks.values() if isinstance(c, gr.File) and c.interactive)
            controls = {getattr(c, "label", None): c for c in demo.blocks.values()}
            for label in ("Debug", "Debug 总开关", "参考点合并方式", "参考点局部优化", "VLM 选点预览"):
                self.assertNotIn(label, controls)
            self.assertNotIn("Debug", _config_summary())
            run = next(c for c in demo.blocks.values() if isinstance(c, gr.Button) and c.value == "开始校色")
            deps = demo.config["dependencies"]
            event = next(i for i, d in enumerate(deps) if d["targets"] and d["targets"][0][0] == run._id)

            async def check():
                state = SessionState(demo)
                for bundle, weighting, preview, refine in (
                    (True, "both", "heuristic", False), (True, "weighted", "invert", False),
                    (False, "both", "original", False), (True, "both", "original", True),
                ):
                    with self.subTest(bundle=bundle, weighting=weighting, preview=preview, refine=refine):
                        Path(folder, "config.json5").write_text(json.dumps({
                            "detector": {"mode": "heuristic", "provider": "local"},
                            "debug": {"enabled": True, "reference_weighting": weighting,
                                      "vlm_preview": preview, "refine_points": refine},
                        }))
                        values = {files._id: payload, controls["批量处理时同时生成 ZIP"]._id: bundle}
                        inputs = [values.get(i) for i in deps[event]["inputs"]]
                        result = await demo.process_api(event, inputs, state=state)
                        data = result["data"]
                        self.assertIn("完成 0/2 张", data[8])
                        self.assertNotIn("Debug 开启", data[8])
                        self.assertNotIn("Debug", data[10])
                        paths = [Path(item["path"]) for item in data[7]["value"]]
                        mode = weighting + (f"_{preview}" if preview != "heuristic" else "")
                        if refine:
                            mode += "_refined"
                        names = [f"{stem}_debug_{mode}.log" for stem in ("a", "b")]
                        if bundle:
                            archive = paths.pop(0)
                            self.assertEqual(archive.name, f"校色结果_debug_{mode}.zip")
                            with ZipFile(archive) as zipped:
                                self.assertEqual(zipped.namelist(), names)
                                for log in paths:
                                    self.assertEqual(zipped.read(log.name), log.read_bytes())
                        self.assertEqual([p.name for p in paths], names)
                        for log in paths:
                            last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
                            self.assertEqual(last["event"], "failure")

            asyncio.run(check())

    def test_repeated_upload_waits_for_cache_before_preview_and_correction(self):
        import gradio as gr
        from gradio.state_holder import SessionState

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": folder,
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"),
        }):
            Path(folder, "config.json5").write_text(
                '{detector:{mode:"heuristic",provider:"local"},correction:{warmth_style:"none"}}')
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
                    self.assertIn("已选择 1" if button is files else "完成 1/1", data[8])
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
            options = PipelineOptions(provider="local", detector_mode="heuristic", warmth_style="none")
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
            before = components["原图预览"]
            selected = components["切换对比图片"]
            run = next(c for c in demo.blocks.values()
                       if isinstance(c, gr.Button) and c.value == "开始校色")
            deps = demo.config["dependencies"]
            handlers = {dep["targets"][0][0]: i for i, dep in enumerate(deps) if dep["targets"]}
            radio_request = next(c for c in demo.blocks.values()
                                 if getattr(c, "elem_id", None) == "reference-request")
            point_event = handlers[radio_request._id]
            self.assertNotIn(reference._id, handlers)  # 程序同步选中值不会再触发切换。
            marker_event = handlers[before._id]
            skipped = [gr.skip()] * 3
            sequence = count(1)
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
                data = result["data"]
                self.assertEqual(data[4]["value"], data[6])
                return [*data[1:3], data[6]]

            def click(point):
                # 保留点击当时的完整请求，切图后不能用新图索引或新选项重建事件。
                value = state[reference._id].choices[point][1]
                return point_event, [None, f"{value}:{next(sequence)}"], None

            def marker(key, x, y):
                return (marker_event, [None, f"{key}:{next(sequence)}"],
                        gr.SelectData(before, {"index": [x, y], "value": None}))

            async def deliver(request):
                handler, inputs, event_data = request
                result = await demo.process_api(handler, inputs, state=state, event_data=event_data)
                return result["data"]

            async def check():
                combined = await submit(pairs)
                key = combined[2]
                # 三次操作均在首次渲染完成前发出，最后一次是主动选回综合校色。
                first, middle, reset = click(1), marker(key, 47, 24), click(0)
                first_preview = await deliver(first)
                single = await deliver(middle)
                self.assertEqual(await deliver(reset), combined)
                for original, changed in zip(combined[:2], single[:2]):
                    self.assertNotEqual(original["path"], changed["path"])
                self.assertEqual(single[2], state[reference._id].choices[3][1])
                with patch("ui.processing.read_rgb", side_effect=AssertionError("重复读取原图")):
                    # 标注渲染时页面仍显示综合校色，重选它也应提交新的操作。
                    pending, reselect = marker(key, 47, 24), click(0)
                    self.assertEqual(await deliver(pending), single)
                    self.assertEqual(await deliver(reselect), combined)
                    self.assertEqual(await deliver(pending), skipped)
                    # 点击第三个圆心、编号和连线，与单选控件的两张预览及选中值一致。
                    for x, y in ((47, 24), (57, 12), (52, 18)):
                        self.assertEqual(await deliver(marker(key, x, y)), single)
                        self.assertEqual(await deliver(click(0)), combined)
                    self.assertEqual(await deliver(marker(key, 1, 1)), skipped)
                    # 两种操作共用顺序，迟到的请求不能覆盖最后一次选择。
                    late_marker, late_radio = marker(key, 47, 24), click(0)
                    self.assertEqual(await deliver(click(1)), first_preview)
                    self.assertEqual(await deliver(late_marker), skipped)
                    self.assertEqual(await deliver(late_radio), skipped)

                first, third, reset = click(1), click(3), click(0)
                old_marker = marker(key, 16, 24)
                for index in (1, 2):
                    result = await demo.process_api(handlers[selected._id], [None, index], state=state)
                    self.assertEqual(result["data"][2]["visible"], index == 1)
                    for old in (first, third, old_marker):
                        with self.subTest(image=index, request=old):
                            self.assertEqual(await deliver(old), skipped)
                    key = result["data"][4]
                    if index == 1:
                        current = await deliver(click(1))
                        self.assertNotEqual(current[1]["path"], result["data"][1]["path"])
                        await deliver(click(0))
                        self.assertEqual(await deliver(marker(key, 16, 24)), current)
                        self.assertEqual(await deliver(reset), skipped)
                    else:
                        self.assertEqual(await deliver(marker(key, 16, 24)), skipped)

                # 新批次可以复用相同的图片、索引和参考点编号。
                previous_key = (await submit(pairs[:1]))[2]
                pending = click(1)
                combined = await submit(pairs[:1])
                key = combined[2]
                with self.subTest(batch="repeated"):
                    self.assertEqual(await deliver(pending), skipped)
                    self.assertEqual(await deliver(marker(previous_key, 16, 24)), skipped)
                single = await deliver(marker(key, 16, 24))
                self.assertNotEqual(single[1]["path"], combined[1]["path"])

                current, active = click(1), marker(key, 16, 24)
                uploader = next(c for c in demo.blocks.values() if isinstance(c, gr.File) and c.interactive)
                await demo.process_api(handlers[uploader._id], [None], state=state)
                self.assertEqual(await deliver(current), skipped)
                self.assertEqual(await deliver(active), skipped)

            asyncio.run(check())

    @unittest.skipUnless(os.getenv("NCC_BROWSER_TESTS") == "1", "设 NCC_BROWSER_TESTS=1，需 Playwright 和 Chrome")
    def test_reselect_combined_while_marker_is_rendering(self):
        """重选已勾选的单选项不会产生 input，必须在浏览器中验证请求确实发出。"""
        from playwright.sync_api import sync_playwright

        started, release, restored = Event(), Event(), Event()
        render = PointPreviews.render
        history = []

        def slow_render(previews, point=0):
            history.append(point)
            if point == 1:
                started.set()
                release.wait(10)
            images = render(previews, point)
            if point == 0 and started.is_set():
                restored.set()
            return images

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": folder,
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"), "NO_PROXY": "localhost,127.0.0.1",
        }), sync_playwright() as pw:
            path = str(Path(folder) / "scan.png")
            Image.new("RGB", (640, 400), "gray").save(path)
            lut = np.zeros((256, 3), dtype=np.uint8)
            pair = PreviewPair(path, path, ((0.5, 0.5), (0.75, 0.5)), (lut, lut), path)
            demo = build_demo()
            browser = pw.chromium.launch(channel="chrome", headless=True)
            try:
                _, url, _ = demo.launch(server_name="127.0.0.1", share=False,
                                        prevent_thread_lock=True, quiet=True, **launch_options(demo))
                page = browser.new_page()
                page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url)
                           else route.abort())
                page.goto(url)
                with patch("ui.app.correct_files", return_value=([pair], "ok")), \
                     patch.object(PointPreviews, "render", slow_render):
                    page.get_by_role("button", name="开始校色").click()
                    combined = page.get_by_text("综合校色", exact=True).first
                    combined.wait_for()
                    page.wait_for_function("document.querySelector('#compare img')?.naturalWidth === 640")
                    with page.expect_response("**/queue/join*", timeout=5000):
                        page.locator("#compare img").first.click()  # 参考点 1 在正中心
                    self.assertTrue(started.wait(5))
                    try:
                        with page.expect_response("**/queue/join*", timeout=5000):
                            combined.click()
                    finally:
                        release.set()
                    self.assertTrue(restored.wait(5))
                    self.assertEqual(history, [0, 1, 0])
            finally:
                release.set()
                browser.close()
                demo.close()

    @unittest.skipUnless(os.getenv("NCC_BROWSER_TESTS") == "1", "设 NCC_BROWSER_TESTS=1，需 Playwright 和 Chrome")
    def test_theme_follows_system_and_remembers_manual_choice(self):
        from playwright.sync_api import sync_playwright

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": folder,
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"), "NO_PROXY": "localhost,127.0.0.1",
        }), sync_playwright() as pw:
            demo = build_demo()
            browser = pw.chromium.launch(channel="chrome", headless=True)
            try:
                _, url, _ = demo.launch(server_name="127.0.0.1", share=False,
                                        prevent_thread_lock=True, quiet=True, **launch_options(demo))
                page = browser.new_page(color_scheme="light")
                page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url) else r.abort())
                page.goto(url)
                page.locator(".config-bar").wait_for()

                def expect_scheme(scheme):
                    page.wait_for_function(
                        "color => getComputedStyle(document.body).backgroundColor === color",
                        arg={"light": "rgb(239, 239, 239)", "dark": "rgb(18, 18, 18)"}[scheme],
                        timeout=5000,
                    )

                expect_scheme("light")
                page.emulate_media(color_scheme="dark")
                expect_scheme("dark")
                page.get_by_title("浅色", exact=True).click()
                expect_scheme("light")
                page.reload()
                page.locator(".config-bar").wait_for()
                expect_scheme("light")
                self.assertTrue(page.get_by_role("radio", name="浅色").is_checked())
                page.get_by_title("跟随系统", exact=True).click()
                expect_scheme("dark")
                page.emulate_media(color_scheme="light")
                expect_scheme("light")
            finally:
                browser.close()
                demo.close()

    @unittest.skipUnless(os.getenv("NCC_BROWSER_TESTS") == "1", "设 NCC_BROWSER_TESTS=1，需 Playwright 和 Chrome")
    def test_live_warmth_while_dragging_and_after_export(self):
        from playwright.sync_api import sync_playwright

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": folder,
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"), "NO_PROXY": "localhost,127.0.0.1",
        }), sync_playwright() as pw:
            Path(folder, "config.json5").write_text("""{
                correction:{film_type:'positive',warmth_style:'none',warmth_strength:0.8},
                detector:{provider:'local',mode:'heuristic'}
            }""")
            source = Path(folder, "scan.png")
            # 竖幅扫描图可复现窄屏纵向排列时图片撑高预览框的问题。
            pixels = np.full((880, 420, 3), 128, np.uint8)
            pixels[:10], pixels[-10:] = 0, 255
            Image.fromarray(pixels).save(source)
            demo = build_demo()
            browser = pw.chromium.launch(channel="chrome", headless=True)
            try:
                _, url, _ = demo.launch(server_name="127.0.0.1", share=False,
                                        prevent_thread_lock=True, quiet=True, **launch_options(demo))
                page = browser.new_page(viewport={"width": 1440, "height": 990})
                page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url) else r.abort())
                page.goto(url)
                panel = page.locator("#warmth-panel")
                slider = panel.locator("input[type=range]")
                image = page.locator("#warmth-output img").first
                run = page.get_by_role("button", name="开始校色")

                def mid_gray():
                    with Image.open(BytesIO(image.screenshot())) as shot:
                        return shot.getpixel((shot.width // 2, shot.height // 2))[:3]

                def preview_box(selector):
                    frame = page.locator(selector)
                    box = frame.bounding_box()
                    photo = frame.locator("img").first.bounding_box()
                    self.assertGreaterEqual(photo["y"], box["y"])
                    self.assertLessEqual(photo["y"] + photo["height"], box["y"] + box["height"])
                    return box

                page.wait_for_function("document.querySelector('#warmth-panel input[type=range]')?.value === '0.8'")
                page.locator("input[type=file]").first.set_input_files(str(source))
                page.wait_for_function("document.querySelector('#report textarea')?.value.includes('已选择')")
                run.click()
                image.wait_for()
                page.wait_for_function("document.querySelector('#warmth-output img')?.naturalWidth === 420")
                self.assertLess(preview_box("#original")["x"], preview_box("#warmth-output")["x"])
                self.assertIn("暖调 未叠加", page.locator("#report textarea").input_value())
                self.assertIn("已跳过偏色检测", page.locator("#report textarea").input_value())
                posts = []
                page.on("request", lambda r: posts.append(r.url) if r.method == "POST" else None)
                box = slider.bounding_box()
                y = box["y"] + box["height"] / 2
                page.mouse.move(box["x"] + box["width"] * 0.4, y)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"], y, steps=10)
                page.get_by_text("自然暖调 × 2.00", exact=True).wait_for()
                np.testing.assert_allclose(mid_gray(), [138, 133, 112], atol=1)
                page.mouse.up()
                panel.locator("input[role=combobox],input[role=listbox]").last.click()
                page.get_by_role("option", name="冷调").click()
                page.get_by_text("冷调 × 2.00", exact=True).wait_for()
                np.testing.assert_allclose(mid_gray(), [128, 128, 133], atol=1)
                page.get_by_title("深色", exact=True).click()
                np.testing.assert_allclose(mid_gray(), [128, 128, 133], atol=1)
                self.assertEqual(posts, [])
                run.click()
                page.wait_for_function("document.querySelector('#report textarea')?.value.includes('cool × 2')")
                config = Path(folder, "config.json5")
                config.write_text(config.read_text().replace("strength:0.8", "strength:1"))
                page.get_by_role("button", name="恢复配置文件设置").click()
                page.wait_for_function("document.querySelector('#warmth-panel input[type=range]').value === '1'")
                page.locator("#warmth-status").get_by_text("未叠加", exact=True).wait_for()
                np.testing.assert_allclose(mid_gray(), [128, 128, 128], atol=1)

                # 数字框重输同一个值，预览和实际提交都应继续跟随 none。
                number = panel.locator("#warmth-slider input[type=number]")
                number.press("Control+a")
                number.press("1")
                number.press("Tab")
                np.testing.assert_allclose(mid_gray(), [128, 128, 128], atol=1)

                started, release = Event(), Event()

                def slow_batch(*args, **kwargs):
                    started.set()
                    if not release.wait(10):
                        raise TimeoutError("未释放测试批次")
                    return correct_files(*args, **kwargs)

                with patch("ui.app.correct_files", slow_batch):
                    with page.expect_response("**/queue/join*", timeout=5000):
                        run.click()
                    try:
                        self.assertTrue(started.wait(5))
                        slider.press("End")
                        page.get_by_text("自然暖调 × 2.00", exact=True).wait_for(timeout=5000)
                    finally:
                        release.set()
                    page.wait_for_function("document.querySelector('#report textarea')?.value.includes('暖调 未叠加')")
                # 上一批仍按原参数导出，最新编辑应保留到下一次提交。
                self.assertEqual(slider.input_value(), "2")
                self.assertEqual(page.locator("#warmth-status").inner_text(), "自然暖调 × 2.00")
                run.click()
                page.wait_for_function("document.querySelector('#report textarea')?.value.includes('natural × 2')")

                # 窄屏下保留两张完整预览，切换布局不应丢失预览状态。
                page.set_viewport_size({"width": 390, "height": 844})
                original = preview_box("#original")
                corrected = preview_box("#warmth-output")
                self.assertLessEqual(original["y"] + original["height"], corrected["y"])
                self.assertLessEqual(page.locator("#compare").bounding_box()["height"], page.viewport_size["height"])
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                np.testing.assert_allclose(mid_gray(), [138, 133, 112], atol=1)
            finally:
                browser.close()
                demo.close()

    def test_local_page_starts(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "GRADIO_ANALYTICS_ENABLED": "False",
            "GRADIO_TEMP_DIR": str(Path(folder) / "gradio"),
            "NCC_CONFIG_PATH": str(Path(folder) / "config.json5"),
            "NO_PROXY": "localhost,127.0.0.1",
        }):
            demo = build_demo()
            try:
                provider = next(c for c in demo.blocks.values() if getattr(c, "label", None) == "服务商")
                choices = [value for _, value in provider.choices]
                self.assertIn("local", choices)
                self.assertNotIn("ollama", choices)
                _, url, _ = demo.launch(server_name="127.0.0.1", share=False,
                                        prevent_thread_lock=True, quiet=True, **launch_options(demo))
                with build_opener(ProxyHandler({})).open(url, timeout=10) as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn(b"gradio-app", response.read())
            finally:
                demo.close()
