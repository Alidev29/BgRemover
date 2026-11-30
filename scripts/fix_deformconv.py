"""Command-line wrapper: python scripts/fix_deformconv.py SRC.onnx DST.onnx [--fp16-weights]

The conversion code lives in bgremover.modelprep, because the installed app also runs it
(it downloads the original BiRefNet once and converts it on the user's PC).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bgremover.modelprep import convert, main  # noqa: E402,F401

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
