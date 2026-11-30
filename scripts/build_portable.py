"""Assemble the portable Windows package without needing Windows or PyInstaller.

    python scripts/build_portable.py --out DIR [--model-zip]

Result: DIR/BgRemover/ and DIR/BgRemover-portable.zip (~110 MB) containing
    python/        Windows CPython 3.11 (from the official NuGet package)
    app/           bgremover + its Windows wheels, and run.py (the entry point)
    models/        empty: the installer downloads the models once (see bgremover.modelprep)
    BgRemover.cmd  double-click to install; drop images on it to process them
    README-ar.txt
--model-zip also writes DIR/BgRemover-model.zip (models/<BiRefNet>) for offline installs:
the installer picks it up when it sits next to the unzipped folder.
"""

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (check_dlls)
PYTHON_VERSION = "3.11.9"
NUGET_URL = f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON_VERSION}/python.{PYTHON_VERSION}.nupkg"

# Windows requirements, written out because pyproject markers (sys_platform == 'win32')
# are evaluated for the machine running pip, not for the target.
WINDOWS_REQUIREMENTS = [
    "numpy>=1.26",
    "pillow>=10.4",
    "opencv-python-headless>=4.10",
    "filelock>=3.15",
    "onnxruntime>=1.32",  # not -directml: it lacks the DeformConv kernel
    "onnx>=1.16",  # converts the downloaded BiRefNet on the user's PC
    "windows-toasts>=1.3",
]
sys.path.insert(0, str(ROOT / "src"))
from bgremover.modes import MODEL_FILES  # noqa: E402
from bgremover.paths import MODEL_ZIP_NAME  # noqa: E402

BIG_MODEL = MODEL_FILES["birefnet-general"]  # optional offline zip (--model-zip)

# Parts of the standard library the app never uses (keeps the download smaller).
STDLIB_TRIM = ["test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data"]

RUN_PY = '''"""Entry point of the portable package: pythonw.exe app\\\\run.py [args]."""
import sys
from pathlib import Path

from bgremover import paths

paths.PORTABLE_SCRIPT = Path(__file__).resolve()

from bgremover.cli import main  # noqa: E402

sys.exit(main())
'''

# Double-click: install. Drop images on it: process them at the default level.
# `start ""` returns at once so no console window stays open. The guard catches running it
# from inside the zip (Windows shows zip contents without extracting the other files).
LAUNCHER_CMD = (
    "@echo off\r\n"
    'if not exist "%~dp0python\\pythonw.exe" (\r\n'
    "  echo Please extract the zip first, then double-click BgRemover.cmd in the extracted folder.\r\n"
    "  pause\r\n"
    "  exit /b 1\r\n"
    ")\r\n"
    # double-click (no files): install with a visible window showing every step and the download
    'if "%~1"=="" (\r\n'
    "  title BgRemover setup\r\n"
    '  "%~dp0python\\python.exe" "%~dp0app\\run.py" --setup\r\n'
    "  if not defined BGREMOVER_NO_PAUSE pause\r\n"
    "  exit /b\r\n"
    ")\r\n"
    # files dropped on it: process them without any window
    'start "" "%~dp0python\\pythonw.exe" "%~dp0app\\run.py" %*\r\n'
)

# A ._pth file next to python311.dll makes this Python ignore PYTHONHOME/PYTHONPATH and the
# registry (another Python installed on the PC can't break it) and sets sys.path explicitly.
PTH_FILE = "python311.zip\r\n.\r\nLib\r\nDLLs\r\n..\\app\r\n"  # no "import site": user site-packages stay out


def fetch_python(dest: Path, cache: Path) -> None:
    pkg = cache / f"python.{PYTHON_VERSION}.nupkg"
    if not pkg.exists():
        print(f"downloading Python {PYTHON_VERSION} for Windows ...", flush=True)
        part = pkg.with_suffix(".part")
        urllib.request.urlretrieve(NUGET_URL, part)
        part.replace(pkg)
    with zipfile.ZipFile(pkg) as z:
        for info in z.infolist():
            if info.filename.startswith("tools/") and not info.is_dir():
                rel = Path(info.filename).relative_to("tools")
                if rel.parts[0] == "Lib" and len(rel.parts) > 1 and rel.parts[1] in STDLIB_TRIM:
                    continue
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)


# The Visual C++ runtime DLLs onnxruntime imports (MSVCP140*.dll). Python only ships
# vcruntime140*.dll, and many PCs don't have the VC++ redistributable installed, so the
# package carries its own copies next to pythonw.exe (Microsoft allows app-local deployment).
VC_RUNTIME = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "concrt140.dll"]


def add_vc_runtime(python_dir: Path, cache: Path) -> None:
    wheels = cache / "msvc-runtime"
    if not list(wheels.glob("*.whl")):
        subprocess.run(
            [
                sys.executable, "-m", "pip", "download", "--quiet", "--disable-pip-version-check",
                "--no-deps", "--platform", "win_amd64", "--python-version", "3.11",
                "--only-binary=:all:", "-d", str(wheels), "msvc-runtime",
            ],
            check=True,
        )
    with zipfile.ZipFile(next(wheels.glob("*.whl"))) as z:
        for info in z.infolist():
            parts = Path(info.filename).parts
            # take the copies from <name>.data/data/ (not the duplicates under Scripts/)
            if len(parts) == 3 and parts[1] == "data" and parts[2].lower() in VC_RUNTIME:
                with z.open(info) as src, open(python_dir / parts[2].lower(), "wb") as dst:
                    shutil.copyfileobj(src, dst)


def check_dlls(pkg: Path) -> None:
    from check_dlls import missing_imports

    missing = missing_imports(pkg)
    if missing:
        raise SystemExit(f"DLLs missing from the package (would fail on a clean PC): {sorted(missing)}")


def install_app(app: Path) -> None:
    print("downloading Windows wheels ...", flush=True)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
            "--target", str(app), "--platform", "win_amd64", "--python-version", "3.11",
            "--implementation", "cp", "--only-binary=:all:", *WINDOWS_REQUIREMENTS,
        ],
        check=True,
    )
    shutil.copytree(ROOT / "src" / "bgremover", app / "bgremover",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (app / "run.py").write_text(RUN_PY, encoding="utf-8")


def build(out: Path) -> Path:
    pkg = out / "BgRemover"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    fetch_python(pkg / "python", out)
    add_vc_runtime(pkg / "python", out)
    install_app(pkg / "app")
    (pkg / "models").mkdir()
    (pkg / "BgRemover.cmd").write_bytes(LAUNCHER_CMD.encode("ascii"))
    (pkg / "python" / "python311._pth").write_bytes(PTH_FILE.encode("ascii"))
    shutil.copy2(ROOT / "packaging" / "README-ar.txt", pkg / "README-ar.txt")
    shutil.copy2(ROOT / "LICENSE", pkg / "LICENSE.txt")
    check_dlls(pkg)
    return pkg


def make_model_zip(zip_path: Path) -> None:
    src = ROOT / "models" / BIG_MODEL
    if not src.exists():
        raise SystemExit(f"missing {src}: run scripts/fetch_models.py first")
    print(f"zipping {zip_path.name} ...", flush=True)
    part = zip_path.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        z.write(src, f"models/{BIG_MODEL}")
    part.replace(zip_path)


def make_zip(pkg: Path, zip_path: Path) -> None:
    print(f"zipping {zip_path.name} ...", flush=True)
    part = zip_path.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                # Already-compressed model weights barely shrink; store them to save time.
                kind = zipfile.ZIP_STORED if f.suffix == ".onnx" else zipfile.ZIP_DEFLATED
                z.write(f, f.relative_to(pkg), compress_type=kind)
    part.replace(zip_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-zip", action="store_true")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pkg = build(args.out)
    if not args.no_zip:
        make_zip(pkg, args.out / "BgRemover-portable.zip")
        if args.model_zip:
            make_model_zip(args.out / MODEL_ZIP_NAME)
    print(f"built {pkg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
