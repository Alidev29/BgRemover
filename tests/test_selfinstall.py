import sys
from pathlib import Path

import pytest

from bgremover import cli


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    """A fake unzipped package: BgRemover.exe + models/, run as a frozen exe."""
    src = tmp_path / "Downloads" / "BgRemover"
    (src / "models").mkdir(parents=True)
    (src / "BgRemover.exe").write_bytes(b"exe")
    (src / "models" / "m.onnx").write_bytes(b"model")
    (src / "README-ar.txt").write_text("اقرأني", encoding="utf-8")
    target = tmp_path / "LocalAppData" / "Programs" / "BgRemover"
    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BGREMOVER_INSTALL_DIR", str(target))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(src / "BgRemover.exe"))
    calls, toasts = [], []
    monkeypatch.setattr(cli.shellmenu, "install", lambda exe: calls.append(exe))
    monkeypatch.setattr(cli.notify, "notify", lambda title, message: toasts.append(message))
    return src, target, calls, toasts


def test_double_click_copies_itself_and_registers_menu(packaged):
    src, target, calls, toasts = packaged
    assert cli.main([]) == 0
    assert (target / "BgRemover.exe").read_bytes() == b"exe"
    assert (target / "models" / "m.onnx").read_bytes() == b"model"
    assert calls == [[target / "BgRemover.exe"]]
    assert any(m.startswith("تم التثبيت") for m in toasts)
    assert (src / "BgRemover.exe").exists()  # the unzipped copy is left alone


def test_double_click_replaces_an_older_install(packaged):
    src, target, calls, _ = packaged
    (target / "models").mkdir(parents=True)
    (target / "models" / "m.onnx").write_bytes(b"old")
    assert cli.main([]) == 0
    assert (target / "models" / "m.onnx").read_bytes() == b"model"


def test_double_click_inside_install_dir_only_registers(packaged, monkeypatch):
    src, target, calls, toasts = packaged
    target.parent.mkdir(parents=True)
    src.rename(target)
    monkeypatch.setattr(sys, "executable", str(target / "BgRemover.exe"))
    assert cli.main([]) == 0
    assert calls == [[target / "BgRemover.exe"]]
    assert any(m.startswith("تم التثبيت") for m in toasts)


def test_copy_failure_is_reported(packaged, monkeypatch):
    _, _, calls, toasts = packaged

    def boom(*a, **k):
        raise PermissionError("denied")

    monkeypatch.setattr(cli.shutil, "copytree", boom)
    assert cli.main([]) == 1
    assert calls == []
    assert any("تعذّر التثبيت" in m for m in toasts)
