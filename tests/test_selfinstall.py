import sys
from pathlib import Path

import pytest

from bgremover import cli, modelprep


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
    downloads.clear()
    spawned.clear()
    monkeypatch.setattr(modelprep, "ensure_models", lambda models_dir, ui=None: downloads.append(models_dir) or [])
    monkeypatch.setattr(cli, "_spawn", lambda cmd: spawned.append(cmd))
    return src, target, calls, toasts


spawned = []  # background processes the installer started


downloads = []  # model downloads requested by the installer (never real network in tests)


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
    (src / "models" / MODEL_FILES["isnet-general"]).write_bytes(b"small")  # offline package with both
    _model_zip(src.parent / MODEL_ZIP_NAME, big)  # e.g. both files in Downloads
    assert cli.main([]) == 0
    assert (target / "models" / big).read_bytes() == b"big model"
    assert not any("النموذج" in m for m in toasts)


def test_install_from_unzipped_folder_downloads_in_the_installed_copy(packaged):
    src, target, calls, toasts = packaged
    assert cli.main([]) == 0
    assert calls  # menu is installed first, so fast and logo work during the download
    # the unzipped folder may be deleted right away: the installed copy does the download
    assert spawned == [[str(target / "BgRemover.exe"), "--download-models"]]
    assert downloads == []


def test_double_click_inside_install_dir_downloads_directly(packaged, monkeypatch):
    src, target, calls, toasts = packaged
    target.parent.mkdir(parents=True)
    src.rename(target)
    monkeypatch.setattr(sys, "executable", str(target / "BgRemover.exe"))
    assert cli.main([]) == 0
    assert downloads == [target / "models"]
    assert any(m.startswith("جارٍ تحميل النموذج") for m in toasts)
    assert any(m.startswith("تم تحميل النموذج") for m in toasts)


def test_download_models_flag(packaged):
    src, target, calls, toasts = packaged
    assert cli.main(["--download-models"]) == 0
    assert downloads == [src / "models"]


def test_failed_download_is_reported_in_arabic(packaged, monkeypatch):
    import urllib.error

    src, target, calls, toasts = packaged

    def offline(models_dir, ui=None):
        raise urllib.error.URLError("[WinError 10060] timed out")

    monkeypatch.setattr(modelprep, "ensure_models", offline)
    assert cli.main(["--download-models"]) == 1
    assert any("تعذّر تحميل النموذج" in m and "الإنترنت" in m for m in toasts)
    assert not any("WinError" in m for m in toasts)


def test_busy_download_is_explained(packaged, monkeypatch):
    src, target, calls, toasts = packaged

    def busy(models_dir, ui=None):
        raise modelprep.DownloadBusy("busy")

    monkeypatch.setattr(modelprep, "ensure_models", busy)
    assert cli.main(["--download-models"]) == 0
    assert any("شغّال" in m for m in toasts)


def test_update_replaces_old_files_but_keeps_downloaded_models(packaged):
    from bgremover.modes import MODEL_FILES

    src, target, calls, toasts = packaged
    big = MODEL_FILES["birefnet-general"]
    (target / "models").mkdir(parents=True)
    (target / "models" / big).write_bytes(b"downloaded")
    (target / "stale.txt").write_text("from the old version")
    assert cli.main([]) == 0
    assert not (target / "stale.txt").exists()
    assert (target / "models" / big).read_bytes() == b"downloaded"
    assert (target / "BgRemover.exe").read_bytes() == b"exe"


def test_model_zip_means_no_download(packaged):
    from bgremover.modes import MODEL_FILES
    from bgremover.paths import MODEL_ZIP_NAME

    src, target, _, _ = packaged
    (src / "models" / MODEL_FILES["isnet-general"]).write_bytes(b"small")
    _model_zip(src.parent / MODEL_ZIP_NAME, MODEL_FILES["birefnet-general"])
    assert cli.main([]) == 0
    assert downloads == []  # both models present: nothing to download


def test_model_zip_only_extracts_known_model_names(packaged):
    import zipfile

    from bgremover.paths import MODEL_ZIP_NAME

    src, target, _, _ = packaged
    with zipfile.ZipFile(src.parent / MODEL_ZIP_NAME, "w") as z:
        z.writestr("../evil.txt", b"x")
        z.writestr("models/../../evil2.txt", b"x")
        z.writestr("models/x:stream", b"x")
        z.writestr("models/other.onnx", b"x")
    assert cli.main([]) == 0
    assert not (target.parent / "evil.txt").exists() and not (target.parent.parent / "evil2.txt").exists()
    assert sorted(p.name for p in (target / "models").iterdir()) == ["m.onnx"]


def test_update_closes_a_running_old_version_and_replaces_it(packaged, monkeypatch):
    src, target, calls, toasts = packaged
    (target / "models").mkdir(parents=True)
    (target / "old.txt").write_text("old version")
    stopped, attempts = [], []
    real_rename = cli._rename

    def rename_busy_once(a, b):
        attempts.append(a)
        if len(attempts) == 1:
            raise PermissionError("in use by the running old version")
        real_rename(a, b)

    monkeypatch.setattr(cli, "_rename", rename_busy_once)
    monkeypatch.setattr(cli, "_stop_processes_in", lambda folder: stopped.append(folder) or 1)
    # (the old copy is closed first, even though Windows would let its folder be renamed)
    monkeypatch.setattr(cli, "RENAME_RETRY_DELAY", 0)
    assert cli.main([]) == 0
    assert stopped == [target]
    assert not (target / "old.txt").exists() and (target / "BgRemover.exe").exists()


def test_update_keeps_an_interrupted_download_so_it_resumes(packaged):
    src, target, calls, toasts = packaged
    (target / "models").mkdir(parents=True)
    (target / "models" / "BiRefNet-general-epoch_244.onnx.download").write_bytes(b"half")
    assert cli.main([]) == 0
    assert (target / "models" / "BiRefNet-general-epoch_244.onnx.download").read_bytes() == b"half"


def test_powershell_query_for_processes_in_the_install_folder():
    query = cli._process_query(Path(r"C:\Users\x\AppData\Local\Programs\BgRemover"))
    assert query == (
        "Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith("
        r"'C:\Users\x\AppData\Local\Programs\BgRemover" "\\', "
        "[StringComparison]::OrdinalIgnoreCase) } | ForEach-Object { $_.Id }"
    )
    assert query.count("{") == query.count("}")


def test_powershell_query_escapes_quotes_in_folder_names():
    assert r"'C:\Users\O''Neil\BgRemover\'" in cli._process_query(Path(r"C:\Users\O'Neil\BgRemover"))
