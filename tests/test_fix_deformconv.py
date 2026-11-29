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
