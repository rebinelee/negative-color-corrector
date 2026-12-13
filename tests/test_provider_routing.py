import unittest
from argparse import Namespace
from unittest.mock import Mock, patch

from core.cast_detector import _call_vlm_api
from core.config_manager import AppConfig
from core.model_provider import PROVIDERS
from main import _resolve_vlm


class ProviderRoutingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig()
        self.args = Namespace(provider="auto", model=None, api_key="", api_base="")
        self.manager = Mock()
        self.manager.get_api_key.side_effect = lambda provider: provider + "-key"

    def resolve(self):
        return _resolve_vlm(self.args, self.cfg, self.manager)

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
        self.assertEqual(self.resolve()[2], "custom-key")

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
