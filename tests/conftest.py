import shutil

import onnx
import pytest
from onnx import TensorProto, helper


@pytest.fixture
def tiny_model(tmp_path):
    """Stand-in for BiRefNet: mean over RGB channels of the normalised input, as 'logits'."""
    inp = helper.make_tensor_value_info("input_image", TensorProto.FLOAT, [1, 3, 1024, 1024])
    out = helper.make_tensor_value_info("output_image", TensorProto.FLOAT, [1, 1, 1024, 1024])
    node = helper.make_node("ReduceMean", ["input_image"], ["output_image"], axes=[1], keepdims=1)
    graph = helper.make_graph([node], "tiny", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "tiny.onnx"
    onnx.save(model, path)
    return path


@pytest.fixture
def copy_model():
    def _copy(src, dst):
        shutil.copy(src, dst)
        return dst

    return _copy
