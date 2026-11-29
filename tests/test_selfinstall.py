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


def _model_zip(path, name):
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"models/{name}", b"big model")


def test_double_click_picks_up_model_zip_next_to_folder(packaged):
    from bgremover.modes import MODEL_FILES
    from bgremover.paths import MODEL_ZIP_NAME

    src, target, _, toasts = packaged
    big = MODEL_FILES["birefnet-general"]
    _model_zip(src.parent / MODEL_ZIP_NAME, big)  # e.g. both files in Downloads
    assert cli.main([]) == 0
    assert (target / "models" / big).read_bytes() == b"big model"
    assert not any("النموذج" in m for m in toasts)


def test_double_click_without_model_zip_warns_but_installs(packaged):
    src, target, calls, toasts = packaged
    assert cli.main([]) == 0
    assert calls  # menu installed anyway: fast and logo levels still work
    assert any("BgRemover-model.zip" in m for m in toasts)


def test_model_zip_only_extracts_models_folder(packaged):
    import zipfile

    from bgremover.paths import MODEL_ZIP_NAME

    src, target, _, _ = packaged
    with zipfile.ZipFile(src.parent / MODEL_ZIP_NAME, "w") as z:
        z.writestr("../evil.txt", b"x")
        z.writestr("models/../../evil2.txt", b"x")
    assert cli.main([]) == 0
    assert not (target.parent / "evil.txt").exists() and not (target.parent.parent / "evil2.txt").exists()
