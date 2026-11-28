"""Per-mode background removal: image in, full-resolution RGBA out."""

from dataclasses import dataclass

import numpy as np

from bgremover.colorkey import border_ring, border_stats, color_key, protect_qr
from bgremover.imageio import LoadedImage
from bgremover.modes import SETTINGS, Mode
from bgremover.refine import estimate_foreground, upsample_alpha
from bgremover.segment import SegmenterFactory


@dataclass
class Result:
    rgba: np.ndarray  # (H, W, 4) uint8
    note: str | None


def _ai(rgb: np.ndarray, mode: Mode, get_segmenter: SegmenterFactory) -> tuple[np.ndarray, np.ndarray]:
    s = SETTINGS[mode]
    seg = get_segmenter(s.model)
    a_lr = seg.predict(rgb)
    if s.tta_flip:
        a_lr = (a_lr + np.fliplr(seg.predict(np.ascontiguousarray(np.fliplr(rgb))))) / 2
    alpha = upsample_alpha(a_lr, rgb, s.refine, s.gf_eps)
    out_rgb = estimate_foreground(rgb, alpha) if s.decontaminate else rgb
    return alpha, out_rgb


def remove_background(img: LoadedImage, mode: Mode, get_segmenter: SegmenterFactory) -> Result:
    mode = Mode(mode)
    rgb = img.rgb
    note = None
    if mode is Mode.LOGO and img.alpha is not None and (border_ring(img.alpha) == 0).mean() >= 0.95:
        # Background already transparent: keying the hidden RGB under it would erase the logo.
        alpha, out_rgb = np.ones(rgb.shape[:2], np.float32), rgb
        note = "logo: background already transparent, kept as is"
    elif mode is Mode.LOGO:
        stats = border_stats(rgb, None if img.alpha is None else img.alpha > 0)
        if stats.uniform:
            alpha, out_rgb = color_key(rgb, stats.color)
            alpha, protected = protect_qr(rgb, alpha)
            out_rgb = np.where(protected[..., None], rgb, out_rgb)
        else:
            note = "logo: background not uniform, used accurate"
            alpha, out_rgb = _ai(rgb, Mode.ACCURATE, get_segmenter)
    else:
        alpha, out_rgb = _ai(rgb, mode, get_segmenter)
    if img.alpha is not None:
        alpha = alpha * (img.alpha.astype(np.float32) / 255.0)
    a8 = np.clip(np.round(alpha * 255), 0, 255).astype(np.uint8)
    return Result(rgba=np.dstack([out_rgb, a8]), note=note)
