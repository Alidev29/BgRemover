import cv2
import numpy as np
import pytest

from bgremover.imageio import LoadedImage
from bgremover.modes import MODEL_FILES, Mode
from bgremover.paths import models_dir
from bgremover.pipeline import remove_background
from bgremover.segment import default_factory

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(
        not all((models_dir() / f).exists() for f in MODEL_FILES.values()),
        reason="real ONNX models not downloaded (python scripts/fetch_models.py)",
    ),
]


def _ellipse_on_gradient(h=1200, w=1600):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top, bottom = np.array([200, 220, 240], np.float32), np.array([90, 110, 140], np.float32)
    img = np.broadcast_to(top * (1 - t) + bottom * t, (h, w, 3)).astype(np.uint8).copy()
    cv2.ellipse(img, (w // 2, h // 2), (int(w * 0.32), int(h * 0.38)), 0, 0, 360, (200, 40, 30), -1)
    inside = np.zeros((h, w), np.uint8)
    cv2.ellipse(inside, (w // 2, h // 2), (int(w * 0.28), int(h * 0.34)), 0, 0, 360, 1, -1)
    return img, inside.astype(bool)


@pytest.fixture(scope="module")
def factory():
    return default_factory()


@pytest.mark.parametrize("mode", [Mode.ACCURATE, Mode.FAST])
def test_real_model_separates_subject(mode, factory):
    img, inside = _ellipse_on_gradient()
    alpha = remove_background(LoadedImage(img, None, None), mode, factory).rgba[..., 3] / 255.0
    corners = np.concatenate([alpha[:100, :100].ravel(), alpha[-100:, -100:].ravel()])
    assert alpha[inside].mean() > 0.9
    assert corners.mean() < 0.1


ORIGINALS = {"birefnet-general": "BiRefNet-general-epoch_244.onnx"}


def _natural_input():
    img, _ = _ellipse_on_gradient(1024, 1024)
    noise = np.random.default_rng(3).normal(0, 12, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("key", ["birefnet-general"])
def test_converted_model_matches_original(key):
    from bgremover.segment import OnnxSegmenter

    original = models_dir() / ORIGINALS[key]
    if not original.exists():
        pytest.skip("original export not present")
    img = _natural_input()
    a = OnnxSegmenter(original, ["CPUExecutionProvider"]).predict(img)
    b = OnnxSegmenter(models_dir() / MODEL_FILES[key], ["CPUExecutionProvider"]).predict(img)
    assert np.abs(a - b).max() < 2e-3


def test_model_conversion_fits_in_laptop_memory(tmp_path):
    """The installer converts BiRefNet on the user's 8 GB laptop: peak RAM must stay < 3 GB."""
    import subprocess
    import sys

    original = models_dir() / ORIGINALS["birefnet-general"]
    if not original.exists():
        pytest.skip("original export not present")
    out = tmp_path / "converted.onnx"
    code = (
        "import resource, sys\n"
        "from bgremover.modelprep import convert\n"
        f"convert(r'{original}', r'{out}', fp16_weights=True)\n"
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)\n"
    )
    peak_mb = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
    assert peak_mb < 3000, f"conversion peaked at {peak_mb} MB"
    reference = models_dir() / MODEL_FILES["birefnet-general"]
    img = _natural_input()
    from bgremover.segment import OnnxSegmenter

    a = OnnxSegmenter(reference, ["CPUExecutionProvider"]).predict(img)
    b = OnnxSegmenter(out, ["CPUExecutionProvider"]).predict(img)
    assert np.abs(a - b).max() < 1e-4  # same model as the one already validated against the original
