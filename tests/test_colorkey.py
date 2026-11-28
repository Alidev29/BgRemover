import cv2
import numpy as np
import qrcode

from bgremover.colorkey import border_stats, color_key, protect_qr

PAYLOAD = "https://example.com/test"


def _white_with_black_logo():
    img = np.full((120, 160, 3), 255, np.uint8)
    img[40:80, 50:110] = 0
    return img


def test_uniform_white_detected():
    bs = border_stats(_white_with_black_logo())
    assert bs.uniform
    assert np.allclose(bs.color, [255, 255, 255])


def test_photo_background_not_uniform():
    noise = np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    assert not border_stats(noise).uniform


def test_logo_hole_is_transparent():
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.circle(img, (100, 100), 60, (0, 0, 0), thickness=20)
    alpha, _ = color_key(img, np.array([255, 255, 255], np.float32))
    assert alpha[100, 100] == 0.0  # hole of the "O"
    assert alpha[100, 40] == 1.0  # ring stroke
    assert alpha[5, 5] == 0.0  # outside


def test_antialiased_edge_unmixed():
    img = np.full((60, 60, 3), 255, np.uint8)
    img[20:40, 20:40] = 0
    img[20:40, 40] = 128  # one-pixel 50% grey edge
    alpha, fg = color_key(img, np.array([255, 255, 255], np.float32))
    assert abs(alpha[30, 40] - 0.5) <= 0.1
    assert (fg[30, 40].astype(int) <= 20).all()
    assert alpha[30, 30] == 1.0 and (fg[30, 30] == 0).all()


def test_light_coloured_logo_stays_opaque():
    img = np.full((60, 60, 3), 255, np.uint8)
    img[20:40, 20:40] = (255, 210, 0)  # yellow on white
    alpha, fg = color_key(img, np.array([255, 255, 255], np.float32))
    assert alpha[30, 30] == 1.0 and tuple(fg[30, 30]) == (255, 210, 0)


def _qr_image():
    return np.array(qrcode.make(PAYLOAD).convert("RGB"))


def _on_black(fg, alpha):
    return (fg.astype(np.float32) * alpha[..., None]).astype(np.uint8)


def test_qr_still_scans_on_black():
    img = _qr_image()
    bs = border_stats(img)
    a, fg = color_key(img, bs.color)
    a, protected = protect_qr(img, a)
    assert protected.any()
    fg = np.where(protected[..., None], img, fg)
    text, *_ = cv2.QRCodeDetector().detectAndDecode(_on_black(fg, a))
    assert text == PAYLOAD


def test_qr_unprotected_does_not_scan_on_black():
    # Documents why protect_qr exists.
    img = _qr_image()
    a, fg = color_key(img, border_stats(img).color)
    text, *_ = cv2.QRCodeDetector().detectAndDecode(_on_black(fg, a))
    assert text != PAYLOAD


def test_no_qr_leaves_alpha_unchanged():
    img = _white_with_black_logo()
    a, _ = color_key(img, border_stats(img).color)
    a2, protected = protect_qr(img, a)
    assert not protected.any() and (a2 == a).all()
