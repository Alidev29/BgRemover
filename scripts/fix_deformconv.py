"""Rewrite BiRefNet ONNX exports to use ONNX Runtime's native DeformConv.

The rembg BiRefNet exports implement each deformable convolution as an unrolled
gather (GatherND + Reshape/Transpose on 7x7-expanded tensors). With the 1024x1024
input that keeps several ~800 MB tensors alive at once: 6.6 GB peak for the lite
model, 7.9 GB for the general one, far too much for an 8 GB laptop. Replacing each
of the 20 blocks with a single DeformConv (opset 19) gives the same output with far
less memory.

Usage: python scripts/fix_deformconv.py SRC.onnx DST.onnx [--fp16-weights]
"""

import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, version_converter

SCOPE_RE = re.compile(r"^(.*/atrous_conv)/")


def _scopes(graph) -> dict[str, list]:
    scopes: dict[str, list] = {}
    for node in graph.node:
        m = SCOPE_RE.match(node.name)
        if m:
            scopes.setdefault(m.group(1), []).append(node)
    return scopes


def _attr(node, name):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return None


def _topo_sort(graph) -> None:
    available = {i.name for i in graph.input} | {i.name for i in graph.initializer} | {""}
    pending = list(graph.node)
    ordered = []
    while pending:
        progressed = False
        rest = []
        for node in pending:
            if all(i in available for i in node.input):
                ordered.append(node)
                available.update(node.output)
                progressed = True
            else:
                rest.append(node)
        if not progressed:
            raise RuntimeError(f"graph has unresolved inputs, e.g. node {rest[0].name}")
        pending = rest
    del graph.node[:]
    graph.node.extend(ordered)


def _store_weights_fp16(graph, min_size: int) -> None:
    """Store big float32 weights as float16 + a Cast back to float32.

    Halves the file (so it fits the 500 MB download limit). ONNX Runtime folds the Casts
    when it loads the model, so inference still runs in float32.
    """
    casts = []
    for init in list(graph.initializer):
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_size:
            half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "__fp16")
            casts.append(
                helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast")
            )
            graph.initializer.remove(init)
            graph.initializer.append(half)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)


def convert(src: Path, dst: Path, fp16_weights: bool = False, min_size: int = 1024) -> int:
    model = onnx.load(str(src))
    if model.opset_import[0].version < 19:
        model = version_converter.convert_version(model, 19)
    graph = model.graph
    for i, node in enumerate(graph.node):
        if not node.name:
            node.name = f"_unnamed_{i}"
    names = [n.name for n in graph.node]
    if len(set(names)) != len(names):
        raise RuntimeError("node names must be unique")
    inits = {i.name: i for i in graph.initializer}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for i in node.input:
            consumers.setdefault(i, []).append(node)
    graph_outputs = {o.name for o in graph.output}

    replaced = 0
    remove: set[str] = set()
    new_nodes = []
    for scope, nodes in _scopes(graph).items():
        by_suffix = {n.name[len(scope) + 1 :]: n for n in nodes}
        offset = by_suffix["offset_conv/Conv"]
        modulator = by_suffix["modulator_conv/Conv"]
        sigmoid = next(n for n in nodes if n.op_type == "Sigmoid" and n.input[0] == modulator.output[0])
        keep = {offset.name, modulator.name, sigmoid.name}
        drop = [n for n in nodes if n.name not in keep]
        drop_names = {n.name for n in drop}

        produced = {o for n in drop for o in n.output}
        leaving = sorted(
            t for t in produced
            if t in graph_outputs or any(c.name not in drop_names for c in consumers.get(t, []))
        )
        if len(leaving) != 1:
            raise RuntimeError(f"{scope}: expected one output, found {leaving}")
        weight_name = next(
            i for n in drop for i in n.input if i in inits and i.endswith("regular_conv.weight")
        )
        weight = inits[weight_name]
        k_h, k_w = weight.dims[2], weight.dims[3]
        bias_name = next(
            (i for n in drop for i in n.input if i in inits and i.endswith("regular_conv.bias")), ""
        )

        two = f"{scope}/dc_two"
        graph.initializer.append(numpy_helper.from_array(np.array(2.0, np.float32), two))
        mask = f"{scope}/dc_mask"
        new_nodes.append(helper.make_node("Mul", [sigmoid.output[0], two], [mask], name=f"{scope}/dc_mask_mul"))
        new_nodes.append(
            helper.make_node(
                "DeformConv",
                [offset.input[0], weight_name, offset.output[0], bias_name, mask],
                [leaving[0]],
                name=f"{scope}/DeformConv",
                kernel_shape=[k_h, k_w],
                pads=list(_attr(offset, "pads") or [0, 0, 0, 0]),
                strides=list(_attr(offset, "strides") or [1, 1]),
                dilations=[1, 1],
                group=1,
                offset_group=1,
            )
        )
        remove |= drop_names
        replaced += 1

    kept = [n for n in graph.node if n.name not in remove]
    del graph.node[:]
    graph.node.extend(kept + new_nodes)
    _topo_sort(graph)

    used = {i for n in graph.node for i in n.input}
    unused = [i for i in graph.initializer if i.name not in used]
    for i in unused:
        graph.initializer.remove(i)
    if fp16_weights:
        _store_weights_fp16(graph, min_size)

    part = Path(str(dst) + ".part")
    try:
        onnx.save(model, str(part))
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
    return replaced


def main(argv: list[str]) -> int:
    fp16 = "--fp16-weights" in argv
    argv = [a for a in argv if a != "--fp16-weights"]
    if len(argv) != 2:
        print(__doc__)
        return 2
    n = convert(Path(argv[0]), Path(argv[1]), fp16_weights=fp16)
    print(f"replaced {n} deformable conv blocks -> {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
