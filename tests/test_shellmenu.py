import sys
from pathlib import Path

import pytest

from bgremover import cli
from bgremover.imageio import SUPPORTED_EXTS
from bgremover.modes import LABELS, MENU_ORDER, MENU_TITLE
from bgremover.shellmenu import BASE, RegValue, install, menu_entries, uninstall

EXE = Path(r"C:\Apps\BgRemover\BgRemover.exe")


def _values(entries, key, name=""):
    return [e.value for e in entries if e.key == key and e.name == name]


def test_jpg_has_titled_cascading_menu():
    entries = menu_entries(EXE)
    base = BASE.format(ext=".jpg")
    assert _values(entries, base, "MUIVerb") == [MENU_TITLE]
    assert _values(entries, base, "SubCommands") == [""]
    assert _values(entries, base, "Icon") == [rf"{EXE},0"]


def test_submenu_items_in_order():
    entries = menu_entries(EXE)
    base = BASE.format(ext=".jpg")
    labels = [e.value for e in entries if e.key.startswith(base + "\\shell\\") and e.name == "MUIVerb"]
    assert labels == [LABELS[m] for m in MENU_ORDER]


def test_fast_command_exact():
    entries = menu_entries(EXE)
    key = BASE.format(ext=".jpg") + r"\shell\4fast\command"
    assert _values(entries, key) == [r'"C:\Apps\BgRemover\BgRemover.exe" --mode fast "%1"']


def test_all_extensions_covered():
    keys = {e.key for e in menu_entries(EXE) if e.name == "MUIVerb" and e.value == MENU_TITLE}
    assert keys == {BASE.format(ext=ext) for ext in SUPPORTED_EXTS}
    assert len(SUPPORTED_EXTS) == 7


def test_entries_are_regvalues():
    assert all(isinstance(e, RegValue) for e in menu_entries(EXE))


@pytest.mark.skipif(sys.platform == "win32", reason="non-Windows behaviour")
def test_install_is_windows_only():
    with pytest.raises(OSError, match="Windows only"):
        install(EXE)
    with pytest.raises(OSError, match="Windows only"):
        uninstall()


def test_cli_install_outside_packaged_exe_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path))
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert cli.main(["--install"]) == 2


def test_cli_install_calls_shellmenu_when_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    calls, toasts = [], []
    monkeypatch.setattr(cli.shellmenu, "install", lambda exe: calls.append(("install", exe)))
    monkeypatch.setattr(cli.shellmenu, "uninstall", lambda: calls.append(("uninstall",)))
    monkeypatch.setattr(cli.notify, "notify", lambda t, m: toasts.append(m))
    assert cli.main(["--install"]) == 0
    assert cli.main(["--uninstall"]) == 0
    assert calls == [("install", [Path(sys.executable).resolve()]), ("uninstall",)]
    assert toasts == ["تم تثبيت قائمة إزالة الخلفية", "تمت إزالة قائمة إزالة الخلفية"]


@pytest.mark.skipif(
    sys.platform != "win32" or not __import__("os").environ.get("BGREMOVER_REGISTRY_TEST"),
    reason="writes HKCU; runs on Windows CI only (BGREMOVER_REGISTRY_TEST=1)",
)
def test_install_uninstall_roundtrip_in_registry():
    import winreg

    install(EXE)
    key = BASE.format(ext=".png") + r"\shell\1accurate\command"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
        assert winreg.QueryValueEx(k, None)[0] == rf'"{EXE}" --mode accurate "%1"'
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, BASE.format(ext=".png")) as k:
        assert winreg.QueryValueEx(k, "MUIVerb")[0] == MENU_TITLE
    uninstall()
    with pytest.raises(FileNotFoundError):
        winreg.OpenKey(winreg.HKEY_CURRENT_USER, BASE.format(ext=".png"))
    uninstall()  # second uninstall is a no-op
