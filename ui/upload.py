"""Keep browser file sizes alongside Gradio's validated local paths."""

import gradio as gr

from ui.processing import Upload


class ScanFiles(gr.File):
    is_template = True

    def preprocess(self, payload):
        paths = super().preprocess(payload)
        if not paths:
            return []
        return [Upload(path, item.size) for path, item in zip(paths, payload)]
