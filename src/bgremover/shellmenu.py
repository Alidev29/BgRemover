"""Explorer right-click submenu, registered per user (HKCU, no admin rights)."""

import sys
from dataclasses import dataclass
from pathlib import Path

from bgremover.imageio import SUPPORTED_EXTS
from bgremover.modes import LABELS, MENU_ORDER, MENU_TITLE

BASE = r"Software\Classes\SystemFileAssociations\{ext}\shell\BgRemover"


@dataclass(frozen=True)
class RegValue:
    key: str  # relative to HKEY_CURRENT_USER
    name: str  # "" = the key's default value
    value: str


def _launcher_list(launcher: Path | list[Path]) -> list[Path]:
    return [Path(launcher)] if isinstance(launcher, (str, Path)) else [Path(p) for p in launcher]


def menu_entries(launcher: Path | list[Path]) -> list[RegValue]:
    """launcher: the exe, or [pythonw.exe, run.py] for the portable package."""
    parts = _launcher_list(launcher)
    exe = parts[0]
    prefix = " ".join(f'"{p}"' for p in parts)
    entries = []
    for ext in sorted(SUPPORTED_EXTS):
        base = BASE.format(ext=ext)
        entries += [
            RegValue(base, "MUIVerb", MENU_TITLE),
            RegValue(base, "SubCommands", ""),
            RegValue(base, "Icon", f"{exe},0"),
        ]
        for i, mode in enumerate(MENU_ORDER):
            item = f"{base}\\shell\\{i + 1}{mode.value}"
            entries += [
                RegValue(item, "MUIVerb", LABELS[mode]),
                RegValue(item + "\\command", "", f'{prefix} --mode {mode.value} "%1"'),
            ]
    return entries


def _require_windows():
    if sys.platform != "win32":
        raise OSError("Windows only")


def install(launcher: Path | list[Path]) -> None:
    _require_windows()
    import winreg

    uninstall()
    for e in menu_entries(launcher):
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, e.key, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, e.name or None, 0, winreg.REG_SZ, e.value)


def _delete_tree(winreg, root, key: str) -> None:
    try:
        with winreg.OpenKey(root, key, 0, winreg.KEY_READ) as k:
            children = []
            i = 0
            while True:
                try:
                    children.append(winreg.EnumKey(k, i))
                except OSError:
                    break
                i += 1
    except FileNotFoundError:
        return
    for child in children:
        _delete_tree(winreg, root, f"{key}\\{child}")
    winreg.DeleteKey(root, key)


def uninstall() -> None:
    _require_windows()
    import winreg

    for ext in SUPPORTED_EXTS:
        _delete_tree(winreg, winreg.HKEY_CURRENT_USER, BASE.format(ext=ext))
