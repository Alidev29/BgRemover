import importlib.util
from pathlib import Path

import onnx
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fix_deformconv", ROOT / "scripts" / "fix_deformconv.py")
fix_deformconv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fix_deformconv)


def test_interrupted_conversion_leaves_no_model(tiny_model, tmp_path, monkeypatch):
    dst = tmp_path / "out-dc.onnx"

    def broken_save(model, path):
        Path(path).write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(fix_deformconv.onnx, "save", broken_save)
    with pytest.raises(KeyboardInterrupt):
        fix_deformconv.convert(tiny_model, dst)
    assert not dst.exists()


def test_convert_without_deform_blocks_writes_valid_opset19(tiny_model, tmp_path):
    dst = tmp_path / "out-dc.onnx"
    assert fix_deformconv.convert(tiny_model, dst) == 0
    assert onnx.load(str(dst)).opset_import[0].version == 19
