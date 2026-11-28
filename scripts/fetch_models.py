"""Download the BiRefNet ONNX models (MIT licence) into models/ and verify them.

Usage:
    python scripts/fetch_models.py               # download missing models, verify against SHA256SUMS
    python scripts/fetch_models.py --write-sums  # (re)write models/SHA256SUMS from the files present
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
FILES = [
    "BiRefNet-general-epoch_244.onnx",
    "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
]
MODELS = Path(__file__).resolve().parents[1] / "models"
SUMS = MODELS / "SHA256SUMS"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str) -> None:
    target = MODELS / name
    if target.exists():
        print(f"present: {name}")
        return
    part = target.with_name(name + ".part")
    print(f"downloading {name} ...", flush=True)
    with urllib.request.urlopen(BASE + name) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(target)


def read_sums() -> dict[str, str]:
    sums = {}
    for line in SUMS.read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            sums[name.strip()] = digest
    return sums


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-sums", action="store_true")
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    for name in FILES:
        download(name)
    actual = {name: sha256(MODELS / name) for name in FILES}
    if args.write_sums:
        SUMS.write_text("".join(f"{actual[n]}  {n}\n" for n in FILES))
        print(f"wrote {SUMS}")
        return 0
    if SUMS.exists():
        expected = read_sums()
        bad = [n for n in FILES if expected.get(n) != actual[n]]
        if bad:
            print("CHECKSUM MISMATCH: " + ", ".join(bad), file=sys.stderr)
            return 1
        print("checksums OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
