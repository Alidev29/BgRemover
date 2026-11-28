"""Full-resolution alpha refinement and edge colour decontamination."""

import cv2
import numpy as np


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Grey guided filter (He et al.). guide/src: (H, W) float32."""
    k = (2 * radius + 1, 2 * radius + 1)

    def box(x):
        return cv2.boxFilter(x, -1, k, normalize=True, borderType=cv2.BORDER_REFLECT)

    mean_i = box(guide)
    mean_p = box(src)
    cov_ip = box(guide * src) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return (box(a) * guide + box(b)).astype(np.float32)


def gf_radius(h: int, w: int) -> int:
    return max(4, round(4 * max(h, w) / 1024))


def upsample_alpha(alpha_lr: np.ndarray, rgb: np.ndarray, refine: bool, eps: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    alpha = cv2.resize(alpha_lr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    if refine:
        # Refine only the mask's soft band: filtering confident areas adds a halo
        # (fades solid edges), while inside the band it pulls the edge onto the photo's edge.
        band = (alpha > 0.02) & (alpha < 0.98)
        if band.any():
            guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            refined = guided_filter(guide, alpha, gf_radius(h, w), eps)
            alpha = np.where(band, refined, alpha)
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha[alpha < 0.02] = 0.0
    alpha[alpha > 0.98] = 1.0
    return alpha.astype(np.float32)


def _fb_blur(image, F, B, alpha, r):
    ba = cv2.blur(alpha, (r, r))[..., None]
    a3 = alpha[..., None]
    bF = cv2.blur(F * a3, (r, r)) / (ba + 1e-5)
    bB = cv2.blur(B * (1 - a3), (r, r)) / ((1 - ba) + 1e-5)
    F = np.clip(bF + a3 * (image - a3 * bF - (1 - a3) * bB), 0, 1)
    return F, bB


def _blur_fusion(image: np.ndarray, alpha: np.ndarray, r1: int, r2: int) -> np.ndarray:
    """Forte & Pitié, 'Approximate fast foreground colour estimation' (ICIP 2021)."""
    F, bB = _fb_blur(image, image, image, alpha, r1)
    F, _ = _fb_blur(image, F, bB, alpha, r2)
    return F


def estimate_foreground(rgb: np.ndarray, alpha: np.ndarray, tile: int = 2048) -> np.ndarray:
    """Remove background colour bleed at semi-transparent edges. Returns uint8 (H, W, 3)."""
    h, w = alpha.shape
    long_side = max(h, w)
    r1 = max(90, round(90 * long_side / 2000))
    r2 = max(6, round(6 * long_side / 2000))
    pad = 2 * r1
    out = rgb.copy()
    partial = (alpha > 0) & (alpha < 1)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            if not partial[y0:y1, x0:x1].any():
                continue
            py0, px0 = max(0, y0 - pad), max(0, x0 - pad)
            py1, px1 = min(h, y1 + pad), min(w, x1 + pad)
            img = rgb[py0:py1, px0:px1].astype(np.float32) / 255.0
            a = np.ascontiguousarray(alpha[py0:py1, px0:px1], dtype=np.float32)
            F = _blur_fusion(img, a, r1, r2)
            crop = F[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
            sub = partial[y0:y1, x0:x1]
            out[y0:y1, x0:x1][sub] = np.round(crop[sub] * 255).astype(np.uint8)
    return out
