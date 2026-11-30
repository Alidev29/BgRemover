import numpy as np
from PIL import Image, ImageCms

from bgremover.imageio import load_image, output_path_for, save_rgba


def test_arabic_path_roundtrip(tmp_path):
    d = tmp_path / "صور"
    d.mkdir()
    src = d / "أحمد بالشماغ.jpg"
    Image.new("RGB", (40, 30), (200, 10, 10)).save(src)
    img = load_image(src)
    assert img.rgb.shape == (30, 40, 3) and img.alpha is None
    out = output_path_for(src)
    assert out == d / "أحمد بالشماغ_nobg.png"
    save_rgba(out, np.dstack([img.rgb, np.full((30, 40), 255, np.uint8)]), None)
    with Image.open(out) as im:
        assert im.mode == "RGBA"


def test_exif_orientation_applied(tmp_path):
    im = Image.new("RGB", (40, 30), "white")
    exif = im.getexif()
    exif[0x0112] = 6
    p = tmp_path / "phone.jpg"
    im.save(p, exif=exif)
    assert load_image(p).rgb.shape == (40, 30, 3)  # rotated: H=40, W=30


def test_output_name_collision(tmp_path):
    src = tmp_path / "a.png"
    Image.new("RGB", (2, 2)).save(src)
    (tmp_path / "a_nobg.png").write_bytes(b"x")
    (tmp_path / "a_nobg (2).png").write_bytes(b"x")
    assert output_path_for(src) == tmp_path / "a_nobg (3).png"


def test_existing_alpha_and_palette(tmp_path):
    rgba = Image.new("RGBA", (4, 4), (0, 255, 0, 128))
    rgba.save(tmp_path / "t.png")
    img = load_image(tmp_path / "t.png")
    assert img.alpha[0, 0] == 128
    pal = Image.new("P", (4, 4), 0)
    pal.putpalette([0, 0, 0, 255, 0, 0])
    pal.putpixel((1, 1), 1)
    pal.save(tmp_path / "p.png", transparency=0)
    loaded = load_image(tmp_path / "p.png")
    assert loaded.alpha is not None
    assert loaded.alpha[0, 0] == 0 and loaded.alpha[1, 1] == 255
    assert tuple(loaded.rgb[1, 1]) == (255, 0, 0)


def test_opaque_rgba_has_no_alpha(tmp_path):
    Image.new("RGBA", (4, 4), (1, 2, 3, 255)).save(tmp_path / "o.png")
    assert load_image(tmp_path / "o.png").alpha is None


def test_cmyk_and_16bit_gray(tmp_path):
    Image.new("CMYK", (4, 4), (0, 255, 255, 0)).save(tmp_path / "c.jpg")
    r, g, b = load_image(tmp_path / "c.jpg").rgb[0, 0]
    assert r > 200 and g < 60 and b < 60
    Image.new("I;16", (4, 4), 65535).save(tmp_path / "g.png")
    g16 = load_image(tmp_path / "g.png")
    assert g16.rgb.dtype == np.uint8 and (g16.rgb == 255).all()


def test_icc_profile_kept(tmp_path):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    src = tmp_path / "icc.jpg"
    Image.new("RGB", (4, 4), "blue").save(src, icc_profile=icc)
    img = load_image(src)
    assert img.icc == icc
    out = output_path_for(src)
    save_rgba(out, np.dstack([img.rgb, np.full((4, 4), 255, np.uint8)]), img.icc)
    with Image.open(out) as im:
        assert im.info["icc_profile"] == icc


def test_save_is_atomic_and_leaves_no_temp(tmp_path):
    out = tmp_path / "x_nobg.png"
    save_rgba(out, np.zeros((3, 3, 4), np.uint8), None)
    assert [p.name for p in tmp_path.iterdir()] == ["x_nobg.png"]


def test_cmyk_profile_not_copied_to_rgb_output(tmp_path):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("CMYK", (4, 4), (0, 0, 0, 0)).save(tmp_path / "c.jpg", icc_profile=icc)
    assert load_image(tmp_path / "c.jpg").icc is None
