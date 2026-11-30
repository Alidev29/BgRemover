import numpy as np
import pytest
from PIL import Image

from bgremover import cli, notify
from fakes import FakeFactory


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("BGREMOVER_HOME", str(tmp_path / "home"))
    factory = FakeFactory()
    monkeypatch.setattr(cli, "default_factory", lambda: factory)
    toasts = []
    monkeypatch.setattr(notify, "notify", lambda title, message: toasts.append((title, message)))
    return tmp_path, factory, toasts


def _img(path):
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)).save(path)
    return path


def test_fast_mode_writes_output(env):
    tmp, factory, toasts = env
    src = _img(tmp / "صورة.jpg")
    assert cli.main(["--mode", "fast", str(src)]) == 0
    out = tmp / "صورة_nobg.png"
    with Image.open(out) as im:
        assert im.size == (160, 120) and im.mode == "RGBA"
    assert factory.requested == ["isnet-general"]
    assert toasts == [("إزالة الخلفية", "جارٍ المعالجة…"), ("إزالة الخلفية", "تمت إزالة الخلفية من 1 صورة")]
    assert src.exists()


def test_default_mode_is_accurate(env):
    tmp, factory, _ = env
    assert cli.main([str(_img(tmp / "a.png"))]) == 0
    assert factory.requested == ["birefnet-general"]


def test_unsupported_file_reported_not_queued(env):
    tmp, factory, toasts = env
    gif = tmp / "a.gif"
    gif.write_bytes(b"GIF89a")
    assert cli.main([str(gif)]) == 1
    assert factory.requested == []
    assert len(toasts) == 1 and "a.gif" in toasts[0][1]
    assert not list((tmp / "home" / "jobs").glob("*.json")) if (tmp / "home" / "jobs").exists() else True


def test_corrupt_image_fails_and_logs(env):
    tmp, _, toasts = env
    bad = tmp / "bad.jpg"
    bad.write_text("not an image")
    assert cli.main([str(bad)]) == 1
    assert "bad.jpg" in toasts[-1][1]
    assert "bad.jpg" in (tmp / "home" / "log.txt").read_text(encoding="utf-8")


def test_no_arguments_is_usage_error(env):
    assert cli.main([]) == 2


def test_unknown_mode_is_usage_error(env):
    tmp, _, _ = env
    assert cli.main(["--mode", "turbo", str(_img(tmp / "a.png"))]) == 2


def test_cli_import_does_not_load_heavy_libraries():
    import subprocess
    import sys

    code = "import sys, bgremover.cli; print('onnxruntime' in sys.modules, 'cv2' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False False"


def test_missing_big_model_tells_user_how_to_get_it(env, monkeypatch):
    tmp, _, toasts = env

    def no_model():
        def get(key):
            raise FileNotFoundError("model file missing: C:/x/models/big.onnx")

        return get

    monkeypatch.setattr(cli, "default_factory", no_model)
    monkeypatch.setattr(cli.paths, "launcher", lambda: [cli.Path("C:/P/BgRemover.exe")])
    spawned = []
    monkeypatch.setattr(cli, "_spawn", lambda cmd: spawned.append(cmd))
    assert cli.main(["--mode", "accurate", str(_img(tmp / "a.png"))]) == 1
    assert spawned == [[str(cli.Path("C:/P/BgRemover.exe")), "--download-models"]]  # starts the download
    assert any("بدأ تحميله" in m for _, m in toasts)


def test_missing_model_opens_a_progress_window_in_the_portable_package(env, monkeypatch):
    tmp, _, toasts = env

    def no_model():
        def get(key):
            raise FileNotFoundError("model file missing: C:/x/models/big.onnx")

        return get

    monkeypatch.setattr(cli, "default_factory", no_model)
    py = [cli.Path("C:/P/python/python.exe"), cli.Path("C:/P/app/run.py")]
    monkeypatch.setattr(cli.paths, "launcher", lambda: [cli.Path("C:/P/python/pythonw.exe"), py[1]])
    monkeypatch.setattr(cli.paths, "console_launcher", lambda: py)
    windows = []
    monkeypatch.setattr(cli, "_spawn_console", lambda cmd: windows.append(cmd))
    monkeypatch.setattr(cli, "_spawn", lambda cmd: windows.append(("hidden", cmd)))
    assert cli.main(["--mode", "accurate", str(_img(tmp / "a.png"))]) == 1
    assert windows == [[str(p) for p in py] + ["--download-models", "--console", "--pause"]]
