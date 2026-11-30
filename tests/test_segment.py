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
    copy_model(tiny_model, tmp_path / MODEL_FILES["isnet-general"])
    f = default_factory()
    assert f("isnet-general") is f("isnet-general")
    with pytest.raises(FileNotFoundError, match="BiRefNet-general-epoch_244-dc-w16.onnx"):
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


def test_probability_model_without_sigmoid(tiny_model):
    # ISNet-style: std 1, output already a probability -> no sigmoid, just clipped.
    s = OnnxSegmenter(tiny_model, ["CPUExecutionProvider"], std=(1.0, 1.0, 1.0), sigmoid=False)
    white = s.predict(np.full((20, 20, 3), 255, np.uint8))
    expected = np.mean([1 - 0.485, 1 - 0.456, 1 - 0.406])
    assert abs(float(white.mean()) - expected) < 0.01
    black = s.predict(np.zeros((20, 20, 3), np.uint8))
    assert (black == 0).all()  # negative values clipped to 0


def test_cpu_arena_disabled_to_save_memory(tiny_model, monkeypatch):
    real = ort.InferenceSession
    seen = []

    def spy(path, sess_options=None, providers=None):
        seen.append(sess_options)
        return real(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(segment.ort, "InferenceSession", spy)
    OnnxSegmenter(tiny_model, ["CPUExecutionProvider"])
    assert seen[0].enable_cpu_mem_arena is False and seen[0].enable_mem_pattern is False


def test_factory_keeps_only_one_model_loaded(tmp_path, monkeypatch, tiny_model, copy_model):
    monkeypatch.setenv("BGREMOVER_MODELS", str(tmp_path))
    for key in ("birefnet-general", "isnet-general"):
        copy_model(tiny_model, tmp_path / MODEL_FILES[key])
    f = default_factory()
    first = f("birefnet-general")
    f("isnet-general")
    assert f("birefnet-general") is not first


def test_downscale_is_antialiased(tiny_model):
    # 1-px black/white stripes at 4096 px must average to grey, not alias into bands.
    stripes = np.zeros((1024, 4096, 3), np.uint8)
    stripes[:, ::2] = 255
    out = OnnxSegmenter(tiny_model, ["CPUExecutionProvider"]).predict(stripes)
    assert out.std() < 0.01


def test_factory_can_release_model(tmp_path, monkeypatch, tiny_model, copy_model):
    monkeypatch.setenv("BGREMOVER_MODELS", str(tmp_path))
    copy_model(tiny_model, tmp_path / MODEL_FILES["isnet-general"])
    f = default_factory()
    first = f("isnet-general")
    f.release()
    assert f("isnet-general") is not first
