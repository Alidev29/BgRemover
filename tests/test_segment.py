import numpy as np
import onnxruntime as ort
import pytest

from bgremover import segment
from bgremover.modes import MODEL_FILES
from bgremover.segment import OnnxSegmenter, default_factory


def test_predict_shape_and_sigmoid(tiny_model):
    s = OnnxSegmenter(tiny_model, ["CPUExecutionProvider"])
    white = s.predict(np.full((300, 500, 3), 255, np.uint8))
    black = s.predict(np.zeros((300, 500, 3), np.uint8))
    assert white.shape == (1024, 1024) and white.dtype == np.float32
    assert white.mean() > 0.8 and black.mean() < 0.2
    assert s.provider == "CPUExecutionProvider"


def test_falls_back_to_cpu_when_dml_fails(tiny_model, monkeypatch):
    real = ort.InferenceSession

    def fake(path, sess_options=None, providers=None):
        if providers and "DmlExecutionProvider" in providers:
            raise RuntimeError("DirectML unavailable")
        return real(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(segment.ort, "InferenceSession", fake)
    monkeypatch.setattr(segment.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    s = OnnxSegmenter(tiny_model, ["DmlExecutionProvider", "CPUExecutionProvider"])
    s.predict(np.zeros((10, 10, 3), np.uint8))
    assert s.provider == "CPUExecutionProvider"


def test_falls_back_when_first_run_fails(tiny_model, monkeypatch):
    real = ort.InferenceSession

    class FlakyDml:
        def __init__(self, inner):
            self.inner = inner

        def get_inputs(self):
            return self.inner.get_inputs()

        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        def run(self, *a, **k):
            raise RuntimeError("DML kernel failed")

    def fake(path, sess_options=None, providers=None):
        inner = real(path, sess_options=sess_options, providers=["CPUExecutionProvider"])
        return FlakyDml(inner) if "DmlExecutionProvider" in providers else inner

    monkeypatch.setattr(segment.ort, "InferenceSession", fake)
    monkeypatch.setattr(segment.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    s = OnnxSegmenter(tiny_model, ["DmlExecutionProvider", "CPUExecutionProvider"])
    out = s.predict(np.full((10, 10, 3), 255, np.uint8))
    assert out.mean() > 0.8 and s.provider == "CPUExecutionProvider"


def test_factory_caches_and_reports_missing(tmp_path, monkeypatch, tiny_model, copy_model):
    monkeypatch.setenv("BGREMOVER_MODELS", str(tmp_path))
    copy_model(tiny_model, tmp_path / MODEL_FILES["birefnet-lite"])
    f = default_factory()
    assert f("birefnet-lite") is f("birefnet-lite")
    with pytest.raises(FileNotFoundError, match="BiRefNet-general-epoch_244.onnx"):
        f("birefnet-general")


def test_unavailable_provider_is_never_requested(tiny_model, monkeypatch):
    real = ort.InferenceSession
    requested = []

    def spy(path, sess_options=None, providers=None):
        requested.append(list(providers))
        return real(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(segment.ort, "InferenceSession", spy)
    monkeypatch.setattr(segment.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    s = OnnxSegmenter(tiny_model, ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert requested == [["CPUExecutionProvider"]]
    assert s.provider == "CPUExecutionProvider"
