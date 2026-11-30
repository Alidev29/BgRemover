"""Unicode-safe image loading/saving through Pillow only."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class LoadedImage:
    rgb: np.ndarray  # (H, W, 3) uint8
    alpha: np.ndarray | None  # (H, W) uint8, None when fully opaque
    icc: bytes | None


def _to_8bit_gray(im: Image.Image) -> Image.Image:
    arr = np.asarray(im)
    if im.mode.startswith("I;16"):
        arr = (arr.astype(np.uint32) >> 8).astype(np.uint8)
    else:  # "I" (32-bit int): assume 16-bit range when above 255
        arr = arr.astype(np.int64)
        if arr.max() > 255:
            arr = arr >> 8
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "L")


def load_image(path: Path) -> LoadedImage:
    with Image.open(path) as im:
        im.load()
        # A CMYK/gray profile would be wrong on the RGB output, so keep RGB-family profiles only.
        icc = im.info.get("icc_profile") if im.mode in ("RGB", "RGBA", "P") else None
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
            im = _to_8bit_gray(im)
        has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        if has_alpha:
            rgba = np.asarray(im.convert("RGBA"))
            rgb = np.ascontiguousarray(rgba[..., :3])
            alpha = np.ascontiguousarray(rgba[..., 3])
            if (alpha == 255).all():
                alpha = None
        else:
            rgb = np.asarray(im.convert("RGB"))
            alpha = None
    return LoadedImage(rgb=np.ascontiguousarray(rgb), alpha=alpha, icc=icc or None)


def output_path_for(src: Path) -> Path:
    src = Path(src)
    candidate = src.with_name(f"{src.stem}_nobg.png")
    n = 2
    while candidate.exists():
        candidate = src.with_name(f"{src.stem}_nobg ({n}).png")
        n += 1
    return candidate


def save_rgba(path: Path, rgba: np.ndarray, icc: bytes | None) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    kwargs = {"format": "PNG"}
    if icc is not None:
        kwargs["icc_profile"] = icc
    try:
        Image.fromarray(np.ascontiguousarray(rgba, dtype=np.uint8), "RGBA").save(tmp, **kwargs)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
