"""Filesystem locations used by BgRemover."""

import os
import sys
from pathlib import Path

# The big model is shipped as a second download (each file must stay under 500 MB).
MODEL_ZIP_NAME = "BgRemover-model.zip"

# Set by app/run.py in the portable package (Windows Python + this app, no PyInstaller).
PORTABLE_SCRIPT: Path | None = None


def launcher() -> list[Path] | None:
    """What Explorer must run to start BgRemover; None when running from source."""
    if PORTABLE_SCRIPT is not None:
        root = Path(PORTABLE_SCRIPT).parent.parent
        return [root / "python" / "pythonw.exe", Path(PORTABLE_SCRIPT)]
    if getattr(sys, "frozen", False):
        return [Path(sys.executable).resolve()]
    return None


def console_launcher() -> list[Path] | None:
    """Like launcher(), but with a visible console window (portable package only)."""
    if PORTABLE_SCRIPT is not None:
        root = Path(PORTABLE_SCRIPT).parent.parent
        return [root / "python" / "python.exe", Path(PORTABLE_SCRIPT)]
    return None


def package_root() -> Path:
    """Folder of the installed/unzipped package (exe or python/ + app/ + models/)."""
    if PORTABLE_SCRIPT is not None:
        return Path(PORTABLE_SCRIPT).parent.parent
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def app_home() -> Path:
    """Per-user data folder (queue, lock, log). Created if missing."""
    env = os.environ.get("BGREMOVER_HOME")
    if env:
        home = Path(env)
    elif sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        home = Path(base) / "BgRemover"
    else:
        home = Path.home() / ".bgremover"
    home.mkdir(parents=True, exist_ok=True)
    return home


def models_dir() -> Path:
    """Folder holding the ONNX model files."""
    env = os.environ.get("BGREMOVER_MODELS")
    if env:
        return Path(env)
    own = package_root() / "models"
    if launcher() is not None and not any(own.glob("*.onnx")):
        # e.g. images dropped on the unzipped BgRemover.cmd: the models live in the installed copy
        installed = install_dir() / "models"
        if installed.is_dir() and package_root().resolve() != install_dir().resolve():
            return installed
    return own


def install_dir() -> Path:
    """Where a double-clicked BgRemover.exe installs itself."""
    env = os.environ.get("BGREMOVER_INSTALL_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Programs" / "BgRemover"


def log_path() -> Path:
    return app_home() / "log.txt"
