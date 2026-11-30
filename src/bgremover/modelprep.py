"""Prepare the BiRefNet model: download the original once, verify it, convert it.

The installed app runs download_and_prepare() on the user's PC (the converted model is
too big to ship in a chat download). The conversion rewrites the rembg export to use
ONNX Runtime's native DeformConv and stores the weights as float16.

The rembg BiRefNet exports implement each deformable convolution as an unrolled
gather (GatherND + Reshape/Transpose on 7x7-expanded tensors). With the 1024x1024
input that keeps several ~800 MB tensors alive at once: 6.6 GB peak for the lite
model, 7.9 GB for the general one, far too much for an 8 GB laptop. Replacing each
of the 20 blocks with a single DeformConv (opset 19) gives the same output with far
less memory.

Usage: python scripts/fix_deformconv.py SRC.onnx DST.onnx [--fp16-weights]
"""

import hashlib
import http.client
import re
import shutil
import time
import urllib.error
from dataclasses import dataclass
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import onnx
from onnx import TensorProto, external_data_helper, helper, numpy_helper, version_converter

from filelock import FileLock, Timeout

from bgremover.modes import MODEL_FILES

SCOPE_RE = re.compile(r"^(.*/atrous_conv)/")

RELEASES = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str
    convert: bool  # True: rewrite with convert() after downloading


# Downloaded once by the installer, in this order (the small fast model first, ~176 MB,
# then the original BiRefNet export, ~973 MB, converted on the PC to ~468 MB).
DOWNLOADS = {
    MODEL_FILES["isnet-general"]: Download(  # IS-Net, Apache-2.0
        RELEASES + "isnet-general-use.onnx",
        "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        convert=False,
    ),
    MODEL_FILES["birefnet-general"]: Download(  # BiRefNet, MIT
        RELEASES + "BiRefNet-general-epoch_244.onnx",
        "58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c",
        convert=True,
    ),
}
RETRIES = 5
RETRY_DELAY = 5.0  # seconds, multiplied by the attempt number
# Free disk space needed while preparing (download + temporary weights + result).
SPACE_NEEDED = {True: 2600 * 2**20, False: 250 * 2**20}  # by Download.convert


class DownloadUI:
    """Receives download progress; the base class ignores everything (toast-only mode)."""

    def start_model(self, index: int, count: int, name: str) -> None: ...

    def progress(self, done: int, total: int) -> None: ...

    def retry(self, reason: str, attempt: int, attempts: int, delay: float) -> None: ...

    def resume(self, offset: int) -> None: ...

    def step(self, text: str) -> None: ...


def _short_reason(exc: BaseException) -> str:
    """One English line for the progress window."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"server error {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        return f"connection problem ({exc.reason})"
    if isinstance(exc, http.client.IncompleteRead):
        return "connection dropped"
    if isinstance(exc, TimeoutError):
        return "connection timed out"
    return f"connection problem ({exc})"


class DownloadBusy(RuntimeError):
    """Another BgRemover process is already downloading the models."""


class NotEnoughSpace(OSError):
    """Not enough free disk space to prepare the models (message is in Arabic)."""


_BIG = DOWNLOADS[MODEL_FILES["birefnet-general"]]
ORIGINAL_URL, ORIGINAL_SHA256, OUTPUT_NAME = _BIG.url, _BIG.sha256, MODEL_FILES["birefnet-general"]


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


def _store_weights_fp16(graph, min_size: int, base_dir: Path) -> None:
    """Store big float32 weights as float16 + a Cast back to float32.

    Halves the file (so it fits the 500 MB download limit). ONNX Runtime folds the Casts
    when it loads the model, so inference still runs in float32.
    """
    casts = []
    for init in list(graph.initializer):
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_size:
            # to_array reads the weight from the temporary external-data file (one at a time)
            weights = numpy_helper.to_array(init, base_dir=str(base_dir))
            half = numpy_helper.from_array(weights.astype(np.float16), init.name + "__fp16")
            casts.append(
                helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast")
            )
            graph.initializer.remove(init)
            graph.initializer.append(half)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)


def _load_weightless(src: Path, tmp: Path):
    """Load the model with its weights moved to a file in tmp (the graph alone is small).

    Converting a 1 GB model in memory needs ~6.5 GB (the version converter and the save
    each copy everything); with the weights on disk the peak stays around 2 GB.
    """
    model = onnx.load(str(src))
    onnx.save_model(
        model, str(tmp / "weights.onnx"), save_as_external_data=True,
        all_tensors_to_one_file=True, location="weights.data", size_threshold=0,
    )
    del model
    return onnx.load(str(tmp / "weights.onnx"), load_external_data=False)


def convert(src: Path, dst: Path, fp16_weights: bool = False, min_size: int = 1024) -> int:
    dst = Path(dst)
    # ignore_cleanup_errors: on Windows an antivirus can briefly hold the temporary file
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".convert-", ignore_cleanup_errors=True) as tmp:
        return _convert(Path(src), dst, fp16_weights, min_size, Path(tmp))


def _convert(src: Path, dst: Path, fp16_weights: bool, min_size: int, tmp: Path) -> int:
    model = _load_weightless(src, tmp)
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
        _store_weights_fp16(graph, min_size, tmp)
    external_data_helper.load_external_data_for_model(model, str(tmp))  # the rest back inline

    part = Path(str(dst) + ".part")
    try:
        onnx.save(model, str(part))
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
    return replaced


def _fetch(url: str, path: Path, ui: DownloadUI) -> None:
    """Download url into path, resuming a partial file and retrying when the connection drops."""
    for attempt in range(RETRIES):
        have = path.stat().st_size if path.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = have and response.status == 206  # the server may ignore Range
                expected = int(response.headers.get("Content-Length", -1))
                start = have if resumed else 0
                if resumed:
                    ui.resume(have)
                total = start + expected if expected >= 0 else 0
                received = 0
                with open(path, "ab" if resumed else "wb") as f:
                    while chunk := response.read(1 << 20):
                        f.write(chunk)
                        received += len(chunk)
                        ui.progress(start + received, total)
                # a dropped connection can look like a normal end of data: compare sizes
                if expected >= 0 and received < expected:
                    raise http.client.IncompleteRead(b"", expected - received)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # nothing left to send: the file is already complete
                return
            if attempt == RETRIES - 1:
                raise
            reason = _short_reason(exc)
        except (OSError, http.client.HTTPException) as exc:  # dropped connection, timeout, ...
            if attempt == RETRIES - 1:
                raise
            reason = _short_reason(exc)
        delay = RETRY_DELAY * (attempt + 1)
        ui.retry(reason, attempt + 1, RETRIES, delay)
        time.sleep(delay)


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_prepare(
    models_dir: Path,
    url: str = ORIGINAL_URL,
    sha256: str = ORIGINAL_SHA256,
    out_name: str = OUTPUT_NAME,
    min_size: int = 1024,
    convert_model: bool = True,
    ui: DownloadUI | None = None,
) -> Path:
    """Download a model, check the SHA-256 of the file on disk, then convert it (or keep it).

    A partial download is kept between runs so the next try resumes; it is deleted when the
    checksum fails (corrupt) or once the final model is written.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    download = models_dir / (Path(urlparse(url).path).name + ".download")
    ui = ui or DownloadUI()
    _fetch(url, download, ui)
    ui.step("verifying")
    if _sha256_of(download) != sha256:
        download.unlink(missing_ok=True)
        raise ValueError("checksum mismatch: the downloaded model is damaged, try again")
    out = models_dir / out_name
    if convert_model:
        ui.step("converting")
        convert(download, out, fp16_weights=True, min_size=min_size)
        download.unlink(missing_ok=True)
    else:
        download.replace(out)
    return out


def _remove_stale_temporaries(models_dir: Path) -> None:
    """Leftovers of an interrupted run (partial downloads are kept: they resume)."""
    for d in models_dir.glob(".convert-*"):
        shutil.rmtree(d, ignore_errors=True)
    for f in models_dir.glob("*.part"):
        f.unlink(missing_ok=True)


def ensure_models(models_dir: Path, ui: DownloadUI | None = None) -> list[str]:
    """Download whatever model is missing in models_dir; returns the names downloaded.

    Only one process at a time: a second one raises DownloadBusy instead of writing the same files.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(models_dir / ".download.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise DownloadBusy("the models are already being downloaded") from None
    try:
        _remove_stale_temporaries(models_dir)
        missing = [(name, d) for name, d in DOWNLOADS.items() if not (models_dir / name).exists()]
        needed = sum(SPACE_NEEDED[d.convert] for _, d in missing)
        free = shutil.disk_usage(models_dir).free
        if missing and free < needed:
            raise NotEnoughSpace(
                f"المساحة غير كافية على القرص: يحتاج حوالي {needed / 2**30:.1f} جيجا فاضية "
                f"(المتوفر {free / 2**30:.1f} جيجا)"
            )
        ui = ui or DownloadUI()
        done = []
        for index, (name, d) in enumerate(missing, start=1):
            ui.start_model(index, len(missing), name)
            download_and_prepare(
                models_dir, url=d.url, sha256=d.sha256, out_name=name, convert_model=d.convert, ui=ui
            )
            done.append(name)
        return done
    finally:
        lock.release()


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
