"""Non-AI background removal for logos, QR codes and stickers on a uniform background."""

from dataclasses import dataclass

import cv2
import numpy as np

T_LO = 12.0  # RGB distance at or below which a pixel is background
T_HI = 40.0  # RGB distance above which a pixel is solid foreground
UNIFORM_P95 = 20.0
QR_MARGIN = 0.15  # quiet zone kept around a detected QR, as a fraction of its side
# A picture that holds nothing but QR codes (no text or design outside a small band around
# them) IS the code: the user wants its white removed, so it is not protected.
QR_ONLY_BAND = 0.05  # band around each code, as a fraction of its side
QR_ONLY_OUTSIDE = 0.01  # max share of the foreground allowed outside that band


@dataclass
class BorderStats:
    color: np.ndarray  # (3,) float32 RGB 0-255
    uniform: bool


def border_ring(arr: np.ndarray) -> np.ndarray:
    """Pixels of the outer 2-px ring, flattened to (N, C) or (N,)."""
    tail = arr.shape[2:]
    return np.concatenate(
        [
            arr[:2].reshape(-1, *tail),
            arr[-2:].reshape(-1, *tail),
            arr[2:-2, :2].reshape(-1, *tail),
            arr[2:-2, -2:].reshape(-1, *tail),
        ]
    )


def border_stats(rgb: np.ndarray, valid: np.ndarray | None = None) -> BorderStats:
    """Background colour from the border; `valid` (H,W bool) excludes e.g. transparent pixels."""
    ring = border_ring(rgb).astype(np.float32)
    if valid is not None:
        ring = ring[border_ring(valid)]
        if len(ring) == 0:
            return BorderStats(color=np.zeros(3, np.float32), uniform=False)
    color = np.median(ring, axis=0).astype(np.float32)
    dist = np.linalg.norm(ring - color, axis=1)
    return BorderStats(color=color, uniform=bool(np.percentile(dist, 95) < UNIFORM_P95))


def color_key(rgb: np.ndarray, bg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha float32 (H,W), unmixed rgb uint8). Keys globally, so holes become transparent."""
    c = rgb.astype(np.float32)
    bg = np.asarray(bg, np.float32)
    diff = c - bg
    d = np.linalg.norm(diff, axis=2)

    solid = d > T_HI
    alpha = np.where(solid, 1.0, np.clip((d - T_LO) / (T_HI - T_LO), 0.0, 1.0)).astype(np.float32)

    # Anti-aliased boundary pixels (even ones far from the background colour, like 50% grey on
    # white) are unmixed against the colour of the shape's interior: solid pixels whose 3x3
    # neighbourhood is all solid. Thin strokes with no interior stay as keyed above.
    core = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    k = core.astype(np.float32)
    core_count = cv2.blur(k, (5, 5))
    edge = (~core) & (core_count > 0) & (d > T_LO)
    if edge.any():
        core_color = cv2.blur(c * k[..., None], (5, 5)) / np.maximum(core_count, 1e-6)[..., None]
        fg_dir = core_color - bg
        denom = np.maximum((fg_dir * fg_dir).sum(axis=2), 1e-6)
        a_edge = np.clip((diff * fg_dir).sum(axis=2) / denom, 0.0, 1.0)
        alpha = np.where(edge, a_edge, alpha).astype(np.float32)

    a3 = alpha[..., None]
    unmixed = np.where(a3 > 0, (c - (1 - a3) * bg) / np.maximum(a3, 1e-6), c)
    unmixed = np.where(core[..., None] | (a3 >= 1), c, unmixed)
    return alpha, np.clip(np.round(unmixed), 0, 255).astype(np.uint8)


def _find_qr_quads(rgb: np.ndarray) -> list[np.ndarray]:
    """Corners of the QR codes that actually decode (a logo with three framed squares can look
    like a QR to the detector, but it doesn't decode, and it shouldn't get a white box)."""
    detector = cv2.QRCodeDetector()
    found, texts, points, _ = detector.detectAndDecodeMulti(rgb)
    if found and points is not None:
        quads = [np.asarray(q, np.float32).reshape(4, 2) for t, q in zip(texts, points) if t]
        if quads:
            return quads
    # detectAndDecodeMulti misses some codes that the single-code detector reads (seen on a menu)
    text, points, _ = detector.detectAndDecode(rgb)
    if text and points is not None:
        return [np.asarray(points, np.float32).reshape(4, 2)]
    return []


def _grown(quads: list[np.ndarray], factor: float, shape: tuple[int, int]) -> np.ndarray:
    """Mask of the quads, each grown about its centre by `factor` of its side on every side."""
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    for quad in quads:
        centre = quad.mean(axis=0)
        grown = centre + (quad - centre) * (1 + 2 * factor)
        grown[:, 0] = np.clip(grown[:, 0], 0, w - 1)
        grown[:, 1] = np.clip(grown[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [np.round(grown).astype(np.int32)], 1)
    return mask.astype(bool)


def protect_qr(rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep QR codes that are part of a bigger design (plus a quiet zone) fully opaque, so they
    still scan wherever the design is placed. A picture that is only QR codes is left alone.

    Returns (alpha, protected_mask bool (H,W)).
    """
    quads = _find_qr_quads(rgb)
    nothing = np.zeros(alpha.shape, bool)
    if not quads:
        return alpha.copy(), nothing
    foreground = alpha > 0.5
    outside = foreground & ~_grown(quads, QR_ONLY_BAND, alpha.shape)
    if outside.sum() <= QR_ONLY_OUTSIDE * max(foreground.sum(), 1):
        return alpha.copy(), nothing  # only QR codes in the picture: remove their white too
    mask = _grown(quads, QR_MARGIN, alpha.shape)
    out = alpha.copy()
    out[mask] = 1.0
    return out, mask
