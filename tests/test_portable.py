"""The portable package: Windows Python + app/run.py instead of a PyInstaller exe."""

import sys
from pathlib import Path

import pytest

from bgremover import cli, paths
from bgremover.shellmenu import BASE, menu_entries


@pytest.fixture
def portable(tmp_path, monkeypatch):
    root = tmp_path / "Downloads" / "BgRemover"
    (root / "python").mkdir(parents=True)
    (root / "python" / "pythonw.exe").write_bytes(b"py")
    (root / "app").mkdir()
    (root / "app" / "run.py").write_text("# launcher", encoding="utf-8")
    (root / "models").mkdir()
    (root / "models" / "m.onnx").write_bytes(b"model")
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(paths, "PORTABLE_SCRIPT", root / "app" / "run.py")
    monkeypatch.delenv("BGREMOVER_MODELS", raising=False)
    return root


def test_launcher_and_dirs_in_portable_mode(portable):
    assert paths.launcher() == [portable / "python" / "pythonw.exe", portable / "app" / "run.py"]
    assert paths.package_root() == portable
    assert paths.models_dir() == portable / "models"


def test_launcher_in_frozen_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PORTABLE_SCRIPT", None)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "BgRemover.exe"))
    assert paths.launcher() == [(tmp_path / "BgRemover.exe").resolve()]
    assert paths.package_root() == tmp_path.resolve()


def test_launcher_in_dev_mode(monkeypatch):
    monkeypatch.setattr(paths, "PORTABLE_SCRIPT", None)
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.launcher() is None


def test_menu_command_for_portable_launcher():
    launcher = [Path(r"C:\P\BgRemover\python\pythonw.exe"), Path(r"C:\P\BgRemover\app\run.py")]
    entries = menu_entries(launcher)
    key = BASE.format(ext=".jpg") + r"\shell\4fast\command"
    cmd = [e.value for e in entries if e.key == key and e.name == ""]
    assert cmd == [r'"C:\P\BgRemover\python\pythonw.exe" "C:\P\BgRemover\app\run.py" --mode fast "%1"']


def test_portable_double_click_installs_copy(portable, tmp_path, monkeypatch):
    target = tmp_path / "LocalAppData" / "Programs" / "BgRemover"
    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BGREMOVER_INSTALL_DIR", str(target))
    calls, toasts = [], []
    monkeypatch.setattr(cli.shellmenu, "install", lambda launcher: calls.append(launcher))
    monkeypatch.setattr(cli.notify, "notify", lambda t, m: toasts.append(m))
    from bgremover import modelprep

    monkeypatch.setattr(modelprep, "ensure_models", lambda models_dir: [])  # no network in tests
    spawned = []
    monkeypatch.setattr(cli, "_spawn", lambda cmd: spawned.append(cmd))
    assert cli.main([]) == 0
    assert (target / "models" / "m.onnx").read_bytes() == b"model"
    launcher = [target / "python" / "pythonw.exe", target / "app" / "run.py"]
    assert calls == [launcher]
    assert spawned == [[str(p) for p in launcher] + ["--download-models"]]
    assert any(m.startswith("تم التثبيت") for m in toasts)


def test_unzipped_copy_uses_the_installed_models(portable, tmp_path, monkeypatch):
    # e.g. images dropped on the unzipped BgRemover.cmd after installing
    (portable / "models" / "m.onnx").unlink()
    target = tmp_path / "installed"
    (target / "models").mkdir(parents=True)
    monkeypatch.setenv("BGREMOVER_INSTALL_DIR", str(target))
    assert paths.models_dir() == target / "models"
