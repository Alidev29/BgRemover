"""BiRefNet inference through ONNX Runtime, DirectML first with automatic CPU fallback."""

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from bgremover.modes import MODELS, PROVIDER_PREFERENCE
from bgremover.paths import models_dir

log = logging.getLogger(__name__)

INPUT_SIZE = 1024
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_CPU = "CPUExecutionProvider"


class Segmenter(Protocol):
    def predict(self, rgb: np.ndarray) -> np.ndarray: ...


SegmenterFactory = Callable[[str], Segmenter]


class OnnxSegmenter:
    def __init__(
        self,
        model_path: Path,
        providers: list[str],
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        sigmoid: bool = True,
    ):
        self.model_path = Path(model_path)
        self._std = np.asarray(std, np.float32)
        self._sigmoid = sigmoid
        self._session = None
        self.provider = _CPU
        self._open(list(providers))

    def _open(self, providers: list[str]) -> None:
        available = set(ort.get_available_providers()) | {_CPU}
        wanted = [p for p in providers if p in available] or [_CPU]
        try:
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=self._options(wanted), providers=wanted
            )
        except Exception as exc:  # noqa: BLE001 - any provider failure falls back to CPU
            if wanted == [_CPU]:
                raise
            log.warning("could not start %s (%s); using CPU", wanted[0], exc)
            wanted = [_CPU]
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=self._options(wanted), providers=wanted
            )
        self.provider = self._session.get_providers()[0]

    @staticmethod
    def _options(providers: list[str]) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = (os.cpu_count() or 2) // 2 or 1
        # Measured on BiRefNet-general: the CPU arena raises peak RAM from 3.8 GB to 4.5 GB
        # for ~10% speed; on an 8 GB laptop the memory matters more.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        if "DmlExecutionProvider" in providers:
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return opts

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        # INTER_AREA averages when shrinking big photos (no aliasing on fine patterns like a
        # shemagh's checks); INTER_LINEAR for small images being enlarged.
        interp = cv2.INTER_AREA if h * w > INPUT_SIZE * INPUT_SIZE else cv2.INTER_LINEAR
        x = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=interp)
        x = (x.astype(np.float32) / 255.0 - _MEAN) / self._std
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
        try:
            out = self._run(x)
        except Exception as exc:  # noqa: BLE001
            if self.provider == _CPU:
                raise
            log.warning("%s failed during inference (%s); retrying on CPU", self.provider, exc)
            self._open([_CPU])
            out = self._run(x)
        pred = out[0][0, 0].astype(np.float32)
        if self._sigmoid:
            pred = 1.0 / (1.0 + np.exp(-pred))
        return np.clip(pred, 0.0, 1.0).astype(np.float32)

    def _run(self, x: np.ndarray):
        name = self._session.get_inputs()[0].name
        return self._session.run(None, {name: x})


def default_factory() -> SegmenterFactory:
    """Keeps at most one model loaded, so mixing levels in one batch never doubles RAM."""
    cache: dict[str, OnnxSegmenter] = {}

    def get(key: str) -> Segmenter:
        if key not in cache:
            spec = MODELS[key]
            path = models_dir() / spec.file
            if not path.exists():
                raise FileNotFoundError(f"model file missing: {path}")
            cache.clear()  # release the previous model before loading the next
            cache[key] = OnnxSegmenter(path, PROVIDER_PREFERENCE[key], spec.std, spec.sigmoid)
            log.info("loaded %s on %s", spec.file, cache[key].provider)
        return cache[key]

    get.release = cache.clear  # free the loaded model (called before the worker lock is released)
    return get
