import numpy as np
import pytest

from bgremover.imageio import LoadedImage
from bgremover.modes import Mode
from bgremover.pipeline import remove_background
from fakes import FakeFactory


def _photo(h=1500, w=900, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_accurate_full_size_and_model():
    f = FakeFactory()
    res = remove_background(LoadedImage(_photo(), None, None), Mode.ACCURATE, f)
    assert res.rgba.shape == (1500, 900, 4) and res.rgba.dtype == np.uint8
    assert f.requested == ["birefnet-general"]
    assert len(f.segmenters["birefnet-general"].calls) == 1
    assert res.rgba[750, 450, 3] == 255 and res.rgba[5, 5, 3] == 0


def test_max_uses_flip_tta():
    f = FakeFactory()
    img = _photo()
    remove_background(LoadedImage(img, None, None), Mode.MAX, f)
    calls = f.segmenters["birefnet-general"].calls
    assert len(calls) == 2
    assert (calls[1] == np.fliplr(img)).all()


def test_fast_uses_lite_model():
    f = FakeFactory()
    remove_background(LoadedImage(_photo(), None, None), Mode.FAST, f)
    assert f.requested == ["isnet-general"]


def test_logo_uniform_uses_no_model():
    f = FakeFactory()
    img = np.full((200, 300, 3), 255, np.uint8)
    img[50:150, 100:200] = 0
    res = remove_background(LoadedImage(img, None, None), Mode.LOGO, f)
    assert f.requested == []
    assert res.rgba[100, 150, 3] == 255 and res.rgba[5, 5, 3] == 0
    assert res.note is None


def test_logo_nonuniform_falls_back():
    f = FakeFactory()
    res = remove_background(LoadedImage(_photo(300, 300), None, None), Mode.LOGO, f)
    assert f.requested == ["birefnet-general"]
    assert res.note.startswith("logo:")


@pytest.mark.parametrize("mode", list(Mode))
def test_existing_alpha_multiplied(mode):
    img = np.full((200, 300, 3), 255, np.uint8)
    img[50:150, 100:200] = 0
    res = remove_background(LoadedImage(img, np.zeros((200, 300), np.uint8), None), mode, FakeFactory())
    assert (res.rgba[..., 3] == 0).all()


def test_opaque_region_rgb_unchanged_in_max():
    img = _photo()
    res = remove_background(LoadedImage(img, None, None), Mode.MAX, FakeFactory())
    opaque = res.rgba[..., 3] == 255
    assert opaque.any()
    assert (res.rgba[..., :3][opaque] == img[opaque]).all()


def test_logo_qr_area_keeps_original_rgb():
    import qrcode

    import cv2

    flyer = np.full((1400, 1000, 3), 255, np.uint8)
    cv2.putText(flyer, "MENU", (220, 300), cv2.FONT_HERSHEY_SIMPLEX, 6, (20, 40, 160), 20, cv2.LINE_AA)
    qr = np.array(qrcode.make("https://example.com/qr").convert("RGB").resize((420, 420)))
    flyer[800:1220, 290:710] = qr
    res = remove_background(LoadedImage(flyer, None, None), Mode.LOGO, FakeFactory())
    centre = (slice(900, 1120), slice(390, 610))
    assert (res.rgba[centre][..., 3] == 255).all()
    assert (res.rgba[centre][..., :3] == flyer[centre]).all()


def test_logo_on_image_that_is_only_a_qr_removes_the_white():
    from test_colorkey import qr_filling_the_picture

    img = qr_filling_the_picture()
    res = remove_background(LoadedImage(img, None, None), Mode.LOGO, FakeFactory())
    alpha = res.rgba[..., 3]
    assert (alpha == 0).mean() > 0.4
    black = (img == 0).all(axis=2)
    assert (alpha[black] == 255).all()  # every black module stays black and opaque


def test_logo_on_already_transparent_png_keeps_logo():
    # Transparent background whose hidden RGB is black, with black text on top (review finding 1).
    rgb = np.zeros((200, 300, 3), np.uint8)
    alpha = np.zeros((200, 300), np.uint8)
    alpha[60:140, 50:250] = 255  # black text block, opaque
    rgb[90:110, 100:200] = (220, 30, 30)
    alpha[90:110, 100:200] = 255
    res = remove_background(LoadedImage(rgb, alpha, None), Mode.LOGO, FakeFactory())
    assert (res.rgba[..., 3] == alpha).all()


def test_logo_transparent_png_with_uniform_visible_border_still_keys():
    rgb = np.full((200, 300, 3), 255, np.uint8)
    alpha = np.full((200, 300), 255, np.uint8)
    alpha[:, :5] = 0  # a few transparent columns, rest is a white sheet
    rgb[:, :5] = 0
    rgb[80:120, 100:200] = 0  # black mark on white
    res = remove_background(LoadedImage(rgb, alpha, None), Mode.LOGO, FakeFactory())
    assert res.rgba[100, 150, 3] == 255 and res.rgba[20, 150, 3] == 0
