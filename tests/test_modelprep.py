import hashlib
from pathlib import Path

import onnx
import pytest

from bgremover import modelprep as fix_deformconv  # conversion code (was scripts/fix_deformconv.py)
from bgremover import modelprep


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


def _conv_model(path):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    w = np.random.default_rng(0).normal(0, 0.1, (8, 3, 3, 3)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    node = helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1], name="conv")
    graph = helper.make_graph([node], "c", [x], [y], [numpy_helper.from_array(w, "w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_fp16_weights_halve_storage_and_keep_output(tmp_path):
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto

    src, dst = tmp_path / "c.onnx", tmp_path / "c16.onnx"
    _conv_model(src)
    fix_deformconv.convert(src, dst, fp16_weights=True, min_size=1)
    inits = {i.name: i for i in onnx.load(str(dst)).graph.initializer}
    assert inits["w__fp16"].data_type == TensorProto.FLOAT16 and "w" not in inits
    x = np.random.default_rng(1).normal(size=(1, 3, 16, 16)).astype(np.float32)
    run = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.abs(run(src) - run(dst)).max() < 1e-2


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_download_verifies_and_converts(tmp_path):
    original = tmp_path / "srv" / "original.onnx"
    original.parent.mkdir()
    _conv_model(original)
    models = tmp_path / "models"
    out = modelprep.download_and_prepare(
        models, url=original.as_uri(), sha256=_sha(original), out_name="big.onnx", min_size=1
    )
    assert out == models / "big.onnx"
    loaded = onnx.load(str(out))
    assert loaded.opset_import[0].version == 19
    assert any(i.name == "w__fp16" for i in loaded.graph.initializer)
    assert sorted(p.name for p in models.iterdir()) == ["big.onnx"]  # download removed, no .part


def test_wrong_checksum_rejected_and_cleaned_up(tmp_path):
    original = tmp_path / "original.onnx"
    _conv_model(original)
    models = tmp_path / "models"
    with pytest.raises(ValueError, match="checksum"):
        modelprep.download_and_prepare(models, url=original.as_uri(), sha256="0" * 64, out_name="big.onnx")
    assert not models.exists() or list(models.iterdir()) == []


def test_download_without_conversion_keeps_file_as_is(tmp_path):
    original = tmp_path / "isnet.onnx"
    original.write_bytes(b"onnx bytes")
    models = tmp_path / "models"
    out = modelprep.download_and_prepare(
        models, url=original.as_uri(), sha256=_sha(original), out_name="isnet.onnx", convert_model=False
    )
    assert out.read_bytes() == b"onnx bytes"
    assert sorted(p.name for p in models.iterdir()) == ["isnet.onnx"]


def test_downloads_match_checksums_and_model_names():
    from bgremover.modes import MODEL_FILES

    root = Path(__file__).resolve().parents[1]
    sums = dict(line.split()[::-1] for line in (root / "models" / "SHA256SUMS").read_text().splitlines())
    assert set(modelprep.DOWNLOADS) == set(MODEL_FILES.values())
    big = modelprep.DOWNLOADS[MODEL_FILES["birefnet-general"]]
    assert big.url.endswith("/BiRefNet-general-epoch_244.onnx") and big.convert
    assert big.sha256 == sums["BiRefNet-general-epoch_244.onnx"]
    small = modelprep.DOWNLOADS[MODEL_FILES["isnet-general"]]
    assert small.url.endswith("/isnet-general-use.onnx") and not small.convert
    assert small.sha256 == sums["isnet-general-use.onnx"]
    assert list(modelprep.DOWNLOADS)[0] == MODEL_FILES["isnet-general"]  # small one first


def test_ensure_models_downloads_only_missing(tmp_path, monkeypatch):
    from bgremover.modes import MODEL_FILES

    models = tmp_path / "models"
    models.mkdir()
    (models / MODEL_FILES["isnet-general"]).write_bytes(b"present")
    calls = []
    monkeypatch.setattr(modelprep, "download_and_prepare", lambda d, url, sha256, out_name, convert_model, ui=None: calls.append(out_name))
    assert modelprep.ensure_models(models) == [MODEL_FILES["birefnet-general"]]
    assert calls == [MODEL_FILES["birefnet-general"]]
