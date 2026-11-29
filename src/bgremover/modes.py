"""The four quality levels and their settings."""

from dataclasses import dataclass
from enum import Enum


class Mode(str, Enum):
    ACCURATE = "accurate"
    MAX = "max"
    LOGO = "logo"
    FAST = "fast"


MENU_TITLE = "إزالة الخلفية"

MENU_ORDER = [Mode.ACCURATE, Mode.MAX, Mode.LOGO, Mode.FAST]

LABELS = {
    Mode.ACCURATE: "أشخاص / منتجات",
    Mode.MAX: "دقة قصوى (شماغ، شعر، حواف)",
    Mode.LOGO: "شعار / QR / ملصق",
    Mode.FAST: "سريع",
}


@dataclass(frozen=True)
class ModeSettings:
    model: str | None
    tta_flip: bool
    refine: bool
    decontaminate: bool
    gf_eps: float


SETTINGS = {
    Mode.ACCURATE: ModeSettings("birefnet-general", False, True, False, 1e-3),
    Mode.MAX: ModeSettings("birefnet-general", True, True, True, 1e-4),
    Mode.LOGO: ModeSettings(None, False, False, False, 0.0),
    Mode.FAST: ModeSettings("isnet-general", False, False, False, 0.0),
}


@dataclass(frozen=True)
class ModelSpec:
    file: str
    std: tuple[float, float, float]  # input normalisation (mean is always ImageNet's)
    sigmoid: bool  # True when the model outputs logits, False when it outputs probabilities


MODELS = {
    # BiRefNet (MIT), rewritten by scripts/fix_deformconv.py: native DeformConv (half the RAM)
    # and weights stored as float16 (half the download; computed in float32).
    "birefnet-general": ModelSpec("BiRefNet-general-epoch_244-dc-w16.onnx", (0.229, 0.224, 0.225), True),
    # IS-Net / DIS general use (Apache-2.0): ~0.7 GB RAM, ~2 s — the fast level.
    "isnet-general": ModelSpec("isnet-general-use.onnx", (1.0, 1.0, 1.0), False),
}

MODEL_FILES = {key: spec.file for key, spec in MODELS.items()}

# CPU only: the app ships plain onnxruntime because onnxruntime-directml has no DeformConv
# kernel (needed by the low-memory BiRefNet). If a future DirectML build adds it, install that
# package, run scripts/benchmark.py --dml on the laptop, and put "DmlExecutionProvider" first.
PROVIDER_PREFERENCE: dict[str, list[str]] = {
    "birefnet-general": ["CPUExecutionProvider"],
    "isnet-general": ["CPUExecutionProvider"],
}
