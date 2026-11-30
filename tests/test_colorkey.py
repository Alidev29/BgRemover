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


def qr_filling_the_picture():
    """Like the owner's file: a QR that fills a 1000x1000 picture with a narrow white margin."""
    qr = qrcode.QRCode(border=1, box_size=1, error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data("https://example.com/menu/table-12")
    small = np.array(qr.make_image().convert("RGB"))
    return cv2.resize(small, (1000, 1000), interpolation=cv2.INTER_NEAREST)


def _qr_image():
    return np.array(qrcode.make(PAYLOAD).convert("RGB"))


def _qr_on_flyer():
    """A QR that is a small part of a bigger design (e.g. a menu or a sticker)."""
    flyer = np.full((1400, 1000, 3), 255, np.uint8)
    cv2.putText(flyer, "MENU", (220, 300), cv2.FONT_HERSHEY_SIMPLEX, 6, (20, 40, 160), 20, cv2.LINE_AA)
    qr = cv2.resize(_qr_image(), (420, 420), interpolation=cv2.INTER_NEAREST)
    flyer[800:1220, 290:710] = qr
    return flyer


def _on(bg_value, fg, alpha):
    a = alpha[..., None]
    return (fg.astype(np.float32) * a + bg_value * (1 - a)).astype(np.uint8)


def test_qr_inside_a_design_still_scans_on_black():
    img = _qr_on_flyer()
    a, fg = color_key(img, border_stats(img).color)
    a, protected = protect_qr(img, a)
    assert protected.any()
    fg = np.where(protected[..., None], img, fg)
    text, *_ = cv2.QRCodeDetector().detectAndDecode(_on(0, fg, a))
    assert text == PAYLOAD


def test_qr_inside_a_design_unprotected_does_not_scan_on_black():
    # Documents why protect_qr exists.
    img = _qr_on_flyer()
    a, fg = color_key(img, border_stats(img).color)
    text, *_ = cv2.QRCodeDetector().detectAndDecode(_on(0, fg, a))
    assert text != PAYLOAD


def test_image_that_is_only_a_qr_loses_its_white_background():
    # Same layout as the owner's file, reported as "QR not working" (nothing was removed).
    img = qr_filling_the_picture()
    a, fg = color_key(img, border_stats(img).color)
    a2, protected = protect_qr(img, a)
    assert not protected.any()
    assert (a2 == 0).mean() > 0.4  # the white is transparent
    # placed on white it looks like the original again (so it scans like the original did);
    # near-white pixels within the keying tolerance (T_LO) become pure white
    diff = np.abs(_on(255, fg, a2).astype(int) - img.astype(int))
    assert diff.max() <= 12 and diff.mean() < 0.5


def test_qr_only_with_a_wide_margin_loses_its_white_background():
    qr = qrcode.QRCode(border=8, box_size=1)
    qr.add_data("https://ex.com")
    img = cv2.resize(np.array(qr.make_image().convert("RGB")), (1000, 1000), interpolation=cv2.INTER_NEAREST)
    a, _ = color_key(img, border_stats(img).color)
    a2, protected = protect_qr(img, a)
    assert not protected.any() and (a2 == 0).mean() > 0.5


def test_two_qr_codes_alone_lose_their_white_background():
    one = cv2.resize(_qr_image(), (450, 450), interpolation=cv2.INTER_NEAREST)
    img = np.full((500, 1000, 3), 255, np.uint8)
    img[25:475, 25:475] = one
    img[25:475, 525:975] = one
    a, _ = color_key(img, border_stats(img).color)
    _, protected = protect_qr(img, a)
    assert not protected.any()


def test_scan_me_sticker_keeps_its_qr_protected():
    # QR plus a line of text: the QR is most of the picture, but it is part of a design
    img = np.full((1100, 900, 3), 255, np.uint8)
    img[40:880, 30:870] = cv2.resize(_qr_image(), (840, 840), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, "SCAN ME", (190, 1030), cv2.FONT_HERSHEY_SIMPLEX, 3.5, (0, 0, 0), 12, cv2.LINE_AA)
    a, fg = color_key(img, border_stats(img).color)
    a, protected = protect_qr(img, a)
    assert protected.any()
    fg = np.where(protected[..., None], img, fg)
    text, *_ = cv2.QRCodeDetector().detectAndDecode(_on(0, fg, a))
    assert text == PAYLOAD


def test_logo_with_three_framed_squares_is_not_mistaken_for_a_qr():
    img = np.full((1000, 1000, 3), 255, np.uint8)
    for x, y in ((350, 350), (550, 350), (350, 550)):  # finder-pattern look-alikes
        cv2.rectangle(img, (x, y), (x + 100, y + 100), (0, 0, 0), -1)
        cv2.rectangle(img, (x + 15, y + 15), (x + 85, y + 85), (255, 255, 255), -1)
        cv2.rectangle(img, (x + 30, y + 30), (x + 70, y + 70), (0, 0, 0), -1)
    a, _ = color_key(img, border_stats(img).color)
    _, protected = protect_qr(img, a)
    assert not protected.any()


def test_no_qr_leaves_alpha_unchanged():
    img = _white_with_black_logo()
    a, _ = color_key(img, border_stats(img).color)
    a2, protected = protect_qr(img, a)
    assert not protected.any() and (a2 == a).all()
