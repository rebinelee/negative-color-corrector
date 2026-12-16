import os
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image

from core.cast_detector import _call_vlm_api
from core.config_manager import AppConfig
from core.model_provider import PROVIDERS
from core.pipeline import PipelineOptions, resolve_vlm
from main import main


class ProviderRoutingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig()
        self.args = PipelineOptions()
        self.manager = Mock()
        self.manager.get_api_key.side_effect = lambda provider: provider + "-key"

    def resolve(self):
        return resolve_vlm(self.args, self.cfg, self.manager)

    def test_auto_uses_only_model_provider_key(self):
        for model, provider in [
            ("google/gemini-flash", "openrouter"), ("gemini-flash", "gemini"),
            ("deepseek-chat", "deepseek"), ("gpt-4o", "openai"),
        ]:
            with self.subTest(model=model):
                self.manager.reset_mock()
                self.args.model = model
                self.assertEqual(self.resolve(), (
                    model, PROVIDERS[provider].base_url, provider + "-key"))
                self.manager.get_api_key.assert_called_once_with(provider)

    def test_no_key_fallback(self):
        self.manager.get_api_key.side_effect = {"openrouter": "", "gemini": "other"}.get
        self.assertEqual(self.resolve()[2], "")
        self.manager.get_api_key.assert_called_once_with("openrouter")

    def test_address_precedes_model_in_auto(self):
        self.cfg.detector.api_base = PROVIDERS["gemini"].base_url
        self.assertEqual(self.resolve()[2], "gemini-key")
        self.args.api_base = "https://proxy.example/openrouter"
        self.cfg.providers.custom_api_base = "https://proxy.example/v1"
        self.assertEqual(self.resolve()[2], "custom-key")

    def test_custom_key_requires_matching_origin(self):
        self.cfg.providers.custom_api_base = "https://a.example/v1"
        for provider in ("auto", "custom"):
            self.args.provider = provider
            for base in ("https://b.example/v1", "http://a.example/v1",
                         "https://a.example:8443/v1"):
                with self.subTest(provider=provider, base=base):
                    self.args.api_base = base
                    with self.assertRaisesRegex(ValueError, "--api-key"):
                        self.resolve()
        self.manager.get_api_key.assert_not_called()
        self.args.api_key = "override"
        self.assertEqual(self.resolve()[2], "override")
        self.manager.get_api_key.assert_not_called()

    def test_cli_address_alone_cannot_bind_stored_custom_key(self):
        self.args.api_base = "https://a.example:443/v2"
        with self.assertRaisesRegex(ValueError, "--api-key"):
            self.resolve()
        self.manager.get_api_key.assert_not_called()
        self.cfg.detector.api_base = "https://a.example/v1"
        self.assertEqual(self.resolve()[2], "custom-key")

    @patch("core.cast_detector.requests.post")
    def test_whitespace_base_never_sends_request(self, post):
        with self.assertRaisesRegex(RuntimeError, "空白"):
            _call_vlm_api(" \t ", "dummy", "gemini-flash", "prompt", "")
        post.assert_not_called()
        self.args.api_base = "  "
        with self.assertRaises(ValueError):
            self.resolve()
        self.manager.get_api_key.assert_not_called()

    def test_keyless_ollama_overrides(self):
        self.args.provider = "ollama"
        for base in ("http://127.0.0.1:11434/v1", "http://lan.example:9000/v1"):
            self.args.api_base = base
            self.assertEqual(self.resolve(), ("llava", base, ""))
        self.manager.get_api_key.assert_not_called()

    def run_cli(self, folder, *args):
        source = Path(folder) / "input.jpg"
        output = Path(folder) / "output.jpg"
        Image.new("RGB", (64, 64), (90, 100, 110)).save(source)
        self.manager.load.return_value = self.cfg
        argv = ["main.py", str(source), "-o", str(output), *args]
        with patch.dict(os.environ, NCC_CACHE_DIR=folder), \
                patch("core.ConfigManager", return_value=self.manager), \
                patch("sys.argv", argv), patch("sys.stdout", new_callable=StringIO) as stdout, \
                patch("sys.stderr", new_callable=StringIO) as stderr:
            main()
        self.stdout = stdout.getvalue()
        self.assertTrue(output.exists(), self.stdout)
        return stderr.getvalue()

    @patch("core.cast_detector.requests.post")
    def test_ollama_readme_command_uses_default_endpoint_for_mask_only(self, post):
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": '{"regions":[{"center":[0.5,0.5]}]}'}}]}
        with TemporaryDirectory() as folder:
            self.run_cli(folder, "-w", "none", "-d", "vlm_api",
                         "--provider", "ollama", "--model", "llava")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], "http://localhost:11434/v1/chat/completions")
        self.assertNotIn("Authorization", post.call_args.kwargs["headers"])
        self.assertIn("vlm_gray", self.stdout)

    @patch("core.cast_detector.requests.post")
    def test_keyless_ollama_not_enabled_for_offline_mode(self, post):
        for mode in ("heuristic", "auto"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                self.run_cli(folder, "-d", mode, "--provider", "ollama")
        post.assert_not_called()

    @patch("core.cast_detector.requests.post")
    def test_keyless_ollama_mask_failure_falls_back_locally(self, post):
        post.side_effect = ConnectionError("Ollama unavailable")
        with TemporaryDirectory() as folder:
            self.run_cli(folder, "-w", "none", "-d", "vlm_api", "--provider", "ollama")
        self.assertEqual(post.call_count, 2)
        self.assertRegex(self.stdout, r"色罩分析: (edge|global)")
        for request in post.call_args_list:
            self.assertEqual(request.args[0], "http://localhost:11434/v1/chat/completions")

    @patch("core.cast_detector.requests.post")
    def test_ollama_request_uses_override_without_authorization(self, post):
        post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": '{"regions":[{"center":[0.5,0.5]}]}'}}]},
            {"choices": [{"message": {"content": '{"cast":"ok"}'}}]},
        ]
        base = "http://127.0.0.1:11434/v1"
        with TemporaryDirectory() as folder:
            self.run_cli(folder, "-d", "vlm_api", "-w", "natural",
                         "--provider", "ollama", "--api-base", base)
        self.assertEqual(post.call_count, 2)
        self.assertIn("vlm_gray", self.stdout)
        for request in post.call_args_list:
            self.assertEqual(request.args[0], base + "/chat/completions")
            self.assertNotIn("Authorization", request.kwargs["headers"])
            self.assertEqual(request.kwargs["json"]["temperature"], 0.1)
            self.assertNotIn("max_tokens", request.kwargs["json"])
            self.assertNotIn("max_completion_tokens", request.kwargs["json"])

    @patch("core.cast_detector.requests.post")
    def test_invalid_optional_provider_allows_offline_correction(self, post):
        self.cfg.detector.provider = "custom"
        with TemporaryDirectory() as folder:
            warning = self.run_cli(folder, "-d", "heuristic")
        self.assertIn("VLM", warning)
        post.assert_not_called()

    @patch("core.cast_detector.requests.post")
    def test_explicit_vlm_requires_target_key_even_without_warmth(self, post):
        self.manager.get_api_key.side_effect = {"openai": "different-key"}.get
        with TemporaryDirectory() as folder, self.assertRaisesRegex(SystemExit, "OpenRouter"):
            self.run_cli(folder, "-d", "vlm_api", "-w", "none",
                         "--model", "openai/gpt-4o-mini")
        self.manager.get_api_key.assert_called_once_with("openrouter")
        post.assert_not_called()

    def test_custom_requires_address(self):
        self.cfg.detector.provider = "custom"
        with self.assertRaises(ValueError):
            self.resolve()
        self.manager.get_api_key.assert_not_called()
        self.cfg.providers.custom_api_base = "http://localhost:8000/v1"
        self.assertEqual(self.resolve()[1:], ("http://localhost:8000/v1", "custom-key"))

    def test_conflicting_address_rejected_before_key_lookup(self):
        self.args.provider = "gemini"
        self.cfg.detector.api_base = PROVIDERS["openrouter"].base_url
        with self.assertRaises(ValueError):
            self.resolve()
        self.manager.get_api_key.assert_not_called()

    def test_cli_overrides(self):
        self.cfg.detector.provider = "gemini"
        self.args.provider = "deepseek"
        self.args.api_key = "override"
        self.assertEqual(self.resolve()[1:], (PROVIDERS["deepseek"].base_url, "override"))
        self.manager.get_api_key.assert_not_called()

    @patch("core.cast_detector.requests.post")
    def test_openrouter_uses_final_address(self, post):
        post.return_value.json.return_value = {"choices": [{"message": {"content": "{}"}}]}
        for base in ("", None, "https://openrouter.ai/api/v1/"):
            _call_vlm_api(base, "", "vendor/model", "prompt", "", reasoning_effort="high")
            args, kwargs = post.call_args
            self.assertEqual(args[0], "https://openrouter.ai/api/v1/chat/completions")
            self.assertIn("HTTP-Referer", kwargs["headers"])
            self.assertIn("X-Title", kwargs["headers"])
            self.assertEqual(kwargs["json"]["reasoning"], {"effort": "high"})
            self.assertNotIn("reasoning_effort", kwargs["json"])

        _call_vlm_api("https://openrouter.ai.example/v1", "", "openrouter/model",
                      "prompt", "", reasoning_effort="high")
        kwargs = post.call_args.kwargs
        self.assertNotIn("X-Title", kwargs["headers"])
        self.assertEqual(kwargs["json"]["reasoning_effort"], "high")
