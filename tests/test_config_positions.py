import tempfile
import unittest
from pathlib import Path

from core.config_manager import parse_json5


class ConfigPositionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "config.json5"

    def test_reports_original_position_without_config_contents(self):
        prefix = "{ /* 第一行\n第二行\n第三行\n*/\n"
        for line in (
            '  detector: { model: "private-value", timeout: ? } }',
            "  model: 'private-value', /* 注释 */ timeout: ? }",
            r"""  model: 'private-value "demo" it\'s', timeout: ? }""",
            '  detector: { mode: "private-value", }, timeout: ? }',
        ):
            with self.subTest(column=line.index("?") + 1):
                self.path.write_text(prefix + line, encoding="utf-8")
                with self.assertRaises(ValueError) as error:
                    parse_json5(self.path)
                self.assertEqual(str(error.exception),
                                 f"config.json5 解析失败，请检查第 5 行第 {line.index('?') + 1} 列")

    def test_end_of_input_after_unquoted_key(self):
        text = "{ /* 注释 */ detector: { mode: "
        self.path.write_text(text, encoding="utf-8")
        with self.assertRaises(ValueError) as error:
            parse_json5(self.path)
        self.assertIn(f"第 1 行第 {len(text) + 1} 列", str(error.exception))

    def test_comments_and_quotes_inside_strings_are_preserved(self):
        text = r"""{
            /* 注释 */ model: 'it\'s "demo" /* not a comment */',
            apiBase: "https://example.org/v1", // 行末注释
        }"""
        self.path.write_text(text, encoding="utf-8")
        self.assertEqual(parse_json5(self.path), {
            "model": """it's "demo" /* not a comment */""",
            "api_base": "https://example.org/v1",
        })
