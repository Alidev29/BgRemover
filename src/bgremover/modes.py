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
    Mode.FAST: ModeSettings("birefnet-lite", False, False, False, 0.0),
}

MODEL_FILES = {
    "birefnet-general": "BiRefNet-general-epoch_244.onnx",
    "birefnet-lite": "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
}

PROVIDER_PREFERENCE: dict[str, list[str]] = {
    "birefnet-general": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "birefnet-lite": ["DmlExecutionProvider", "CPUExecutionProvider"],
}
