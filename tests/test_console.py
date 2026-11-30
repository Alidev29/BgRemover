import io

from bgremover.console import ConsoleUI, format_progress


def test_format_progress():
    line = format_progress(done=77 * 2**20, total=170 * 2**20, bytes_per_s=4.8 * 2**20)
    assert line == "  45.3%   77.0 / 170.0 MB   4.8 MB/s   about 20 s left"


def test_format_progress_minutes_and_unknown_speed():
    assert format_progress(0, 973 * 2**20, 0).endswith("0.0 / 973.0 MB   starting...")
    assert format_progress(100 * 2**20, 973 * 2**20, 2 * 2**20).endswith("about 8 min left")


def test_console_ui_messages():
    out = io.StringIO()
    ui = ConsoleUI(out)
    ui.start_model(2, 2, "BiRefNet-general-epoch_244-dc-w16.onnx")
    ui.retry("connection lost (timed out)", 1, 5, 5)
    ui.resume(77 * 2**20)
    ui.step("converting")
    text = out.getvalue()
    assert "[2/2] BiRefNet-general-epoch_244-dc-w16.onnx" in text
    assert "connection lost (timed out) - retrying in 5 s (attempt 2 of 5)" in text
    assert "resuming from 77.0 MB" in text
    assert "converting for low memory use" in text


def test_format_progress_when_complete():
    assert format_progress(170 * 2**20, 170 * 2**20, 23.5 * 2**20) == "  100.0%   170.0 / 170.0 MB   done"
