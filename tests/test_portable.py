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

    monkeypatch.setattr(modelprep, "ensure_models", lambda models_dir, ui=None: [])  # no network in tests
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


def test_setup_shows_progress_in_a_console_and_downloads_in_the_installed_copy(portable, tmp_path, monkeypatch, capsys):
    target = tmp_path / "LocalAppData" / "Programs" / "BgRemover"
    (portable / "python" / "python.exe").write_bytes(b"py")
    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BGREMOVER_INSTALL_DIR", str(target))
    monkeypatch.setattr(cli.shellmenu, "install", lambda launcher: None)
    monkeypatch.setattr(cli.notify, "notify", lambda t, m: None)
    ran = []
    monkeypatch.setattr(cli, "_run", lambda cmd: ran.append(cmd) or 0)
    assert cli.main(["--setup"]) == 0
    out = capsys.readouterr().out
    assert "Installing to" in out and "Right-click menu" in out
    # the installed copy downloads, in this same window, so the unzipped folder isn't needed
    assert ran == [[str(target / "python" / "python.exe"), str(target / "app" / "run.py"), "--download-models", "--console"]]


def test_console_launcher(portable):
    assert paths.console_launcher() == [portable / "python" / "python.exe", portable / "app" / "run.py"]


def test_console_download_prints_progress(portable, tmp_path, monkeypatch, capsys):
    from bgremover import modelprep

    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(cli.notify, "notify", lambda t, m: None)

    def fake_ensure(models_dir, ui):
        ui.start_model(1, 1, "isnet-general-use.onnx")
        ui.progress(10, 10)

    monkeypatch.setattr(modelprep, "ensure_models", fake_ensure)
    assert cli.main(["--download-models", "--console"]) == 0
    out = capsys.readouterr().out
    assert "[1/1] isnet-general-use.onnx" in out and "All done" in out


def test_console_download_explains_network_errors(portable, tmp_path, monkeypatch, capsys):
    import urllib.error

    from bgremover import modelprep

    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(cli.notify, "notify", lambda t, m: None)

    def offline(models_dir, ui):
        raise urllib.error.URLError("[Errno 11001] getaddrinfo failed")

    monkeypatch.setattr(modelprep, "ensure_models", offline)
    assert cli.main(["--download-models", "--console"]) == 1
    out = capsys.readouterr().out
    assert "FAILED: no internet connection" in out and "getaddrinfo failed" in out


def test_launcher_cmd_shows_a_window_for_setup():
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("build_portable", root / "scripts" / "build_portable.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    cmd = bp.LAUNCHER_CMD
    assert '"%~dp0python\\python.exe" "%~dp0app\\run.py" --setup' in cmd  # double-click: visible window
    assert 'start "" "%~dp0python\\pythonw.exe" "%~dp0app\\run.py" %*' in cmd  # dropped files: no window
