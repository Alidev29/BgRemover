"""Filesystem locations used by BgRemover."""

import os
import sys
from pathlib import Path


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
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "models"
    return Path(__file__).resolve().parents[2] / "models"


def install_dir() -> Path:
    """Where a double-clicked BgRemover.exe installs itself."""
    env = os.environ.get("BGREMOVER_INSTALL_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Programs" / "BgRemover"


def log_path() -> Path:
    return app_home() / "log.txt"
