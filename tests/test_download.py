"""Robust model download: lock, resume, retries, on-disk checksum, cleanup, disk space."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from filelock import FileLock

from bgremover import modelprep

DATA = bytes(range(256)) * 4096  # 1 MiB of known bytes
SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def server(monkeypatch):
    """Local HTTP server with Range support; can drop the first response half-way."""
    for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setattr(modelprep, "RETRY_DELAY", 0)
    state = {"ranges": [], "drop_next": False, "data": DATA}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = state["data"]
            start = 0
            rng = self.headers.get("Range")
            if rng:
                start = int(rng.split("=")[1].split("-")[0])
                state["ranges"].append(start)
                if start >= len(data):
                    self.send_response(416)
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            else:
                self.send_response(200)
            body = data[start:]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["drop_next"]:
                state["drop_next"] = False
                self.wfile.write(body[: len(body) // 2])  # connection dies half-way
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}/isnet.onnx"
    yield state
    httpd.shutdown()
    httpd.server_close()


def test_dropped_connection_is_resumed(tmp_path, server):
    server["drop_next"] = True
    out = modelprep.download_and_prepare(tmp_path, url=server["url"], sha256=SHA, out_name="m.onnx", convert_model=False)
    assert out.read_bytes() == DATA
    assert server["ranges"] == [len(DATA) // 2]  # second attempt asked only for the rest


def test_partial_file_from_an_earlier_run_is_resumed(tmp_path, server):
    (tmp_path / "isnet.onnx.download").write_bytes(DATA[:1000])
    modelprep.download_and_prepare(tmp_path, url=server["url"], sha256=SHA, out_name="m.onnx", convert_model=False)
    assert server["ranges"] == [1000]
    assert (tmp_path / "m.onnx").read_bytes() == DATA


def test_checksum_is_computed_on_the_file_on_disk(tmp_path, server):
    (tmp_path / "isnet.onnx.download").write_bytes(b"\0" * 1000)  # corrupted earlier partial
    with pytest.raises(ValueError, match="checksum"):
        modelprep.download_and_prepare(tmp_path, url=server["url"], sha256=SHA, out_name="m.onnx", convert_model=False)
    assert not (tmp_path / "isnet.onnx.download").exists()  # next try starts clean
    assert not (tmp_path / "m.onnx").exists()


def _stub_downloads(monkeypatch, calls):
    monkeypatch.setattr(
        modelprep, "download_and_prepare",
        lambda d, url, sha256, out_name, convert_model: calls.append(out_name),
    )


def test_second_download_process_is_refused(tmp_path, monkeypatch):
    calls = []
    _stub_downloads(monkeypatch, calls)
    tmp_path.mkdir(exist_ok=True)
    lock = FileLock(str(tmp_path / ".download.lock"))
    lock.acquire()
    try:
        with pytest.raises(modelprep.DownloadBusy):
            modelprep.ensure_models(tmp_path)
    finally:
        lock.release()
    assert calls == []


def test_stale_temporary_files_are_removed(tmp_path, monkeypatch):
    _stub_downloads(monkeypatch, [])
    (tmp_path / ".convert-abc").mkdir()
    (tmp_path / ".convert-abc" / "weights.data").write_bytes(b"x")
    (tmp_path / "BiRefNet.onnx.part").write_bytes(b"x")
    (tmp_path / "isnet-general-use.onnx.download").write_bytes(b"keep for resume")
    modelprep.ensure_models(tmp_path)
    assert not (tmp_path / ".convert-abc").exists() and not (tmp_path / "BiRefNet.onnx.part").exists()
    assert (tmp_path / "isnet-general-use.onnx.download").exists()


def test_not_enough_disk_space_is_reported_in_arabic(tmp_path, monkeypatch):
    calls = []
    _stub_downloads(monkeypatch, calls)
    monkeypatch.setattr(modelprep.shutil, "disk_usage", lambda p: type("U", (), {"free": 100 * 2**20})())
    with pytest.raises(modelprep.NotEnoughSpace, match="المساحة"):
        modelprep.ensure_models(tmp_path)
    assert calls == []
