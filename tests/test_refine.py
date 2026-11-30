import cv2
import numpy as np

from bgremover.refine import estimate_foreground, gf_radius, upsample_alpha


def test_gf_radius_scales_with_size():
    assert gf_radius(500, 500) == 4
    assert gf_radius(4000, 6000) == round(4 * 6000 / 1024)


def test_upsample_keeps_full_size_and_range():
    rgb = np.zeros((3000, 2000, 3), np.uint8)
    a = np.random.default_rng(0).random((1024, 1024)).astype(np.float32)
    out = upsample_alpha(a, rgb, refine=True, eps=1e-3)
    assert out.shape == (3000, 2000) and out.dtype == np.float32
    assert 0 <= out.min() and out.max() <= 1


def _step_and_soft_mask(h=64, w=4096, off=510):
    # Realistic scale: 4096-px-wide photo, 1024 mask => edge soft over ~12 px after upsampling.
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:, 2048:] = 255
    xl = np.arange(1024, dtype=np.float32)
    a_lr = np.tile(np.clip((xl - off) / 4, 0, 1), (1024, 1))
    ideal = np.zeros((h, w), np.float32)
    ideal[:, 2048:] = 1
    return rgb, a_lr, ideal


def test_guided_refine_moves_soft_edge_toward_image_edge():
    for off in (508, 510, 512):
        rgb, a_lr, ideal = _step_and_soft_mask(off=off)
        plain = upsample_alpha(a_lr, rgb, refine=False, eps=0)
        out = upsample_alpha(a_lr, rgb, refine=True, eps=1e-4)
        assert np.abs(out - ideal).sum() < 0.9 * np.abs(plain - ideal).sum()


def test_guided_refine_adds_no_halo_outside_soft_band():
    rgb, a_lr, _ = _step_and_soft_mask()
    plain = upsample_alpha(a_lr, rgb, refine=False, eps=0)
    out = upsample_alpha(a_lr, rgb, refine=True, eps=1e-4)
    solid = (plain == 0) | (plain == 1)
    assert (out[solid] == plain[solid]).all()


def test_snapping_gives_exact_zero_and_one():
    rgb = np.full((50, 60, 3), 128, np.uint8)
    lo = upsample_alpha(np.full((1024, 1024), 0.01, np.float32), rgb, refine=False, eps=0)
    hi = upsample_alpha(np.full((1024, 1024), 0.99, np.float32), rgb, refine=False, eps=0)
    assert (lo == 0.0).all() and (hi == 1.0).all()


def _red_on_green(h=200, w=300):
    x = np.arange(w, dtype=np.float32)
    alpha = np.tile(np.clip((x - 140) / 20, 0, 1), (h, 1))  # ramp 0→1 over 20 px
    red = np.array([230, 20, 20], np.float32)
    green = np.array([20, 220, 20], np.float32)
    obs = alpha[..., None] * red + (1 - alpha[..., None]) * green
    return obs.round().astype(np.uint8), alpha


def test_foreground_removes_green_bleed():
    observed, alpha = _red_on_green()
    fg = estimate_foreground(observed, alpha)
    mid = (alpha > 0.3) & (alpha < 0.7)
    assert fg[..., 1][mid].max() < 60
    assert fg[..., 0][mid].min() > 180


def _smooth_image_and_soft_circle(h=1800, w=2600):
    rng = np.random.default_rng(1)
    small = rng.integers(0, 256, (18, 26, 3), dtype=np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    a = np.clip((700 - d) / 40, 0, 1).astype(np.float32)
    return img, a


def test_foreground_tiled_matches_untiled():
    img, a = _smooth_image_and_soft_circle()
    tiled = estimate_foreground(img, a, tile=1024).astype(int)
    whole = estimate_foreground(img, a, tile=10_000).astype(int)
    assert np.abs(tiled - whole).max() <= 2


def test_foreground_untouched_where_opaque():
    img, a = _smooth_image_and_soft_circle(600, 800)
    a = np.clip((250 - np.sqrt((np.mgrid[0:600, 0:800][0] - 300) ** 2 + (np.mgrid[0:600, 0:800][1] - 400) ** 2)) / 20, 0, 1).astype(np.float32)
    fg = estimate_foreground(img, a)
    assert (fg[a == 1] == img[a == 1]).all()
