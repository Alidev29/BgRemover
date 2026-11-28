# PyInstaller spec: onedir, windowed (no console window). Models are NOT bundled;
# build.ps1 copies them into dist\BgRemover\models next to the exe.
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

hiddenimports = []
datas = []
for pkg in ("windows_toasts", "winrt"):
    try:
        hiddenimports += collect_submodules(pkg)
        datas += collect_data_files(pkg)
    except Exception:
        pass

a = Analysis(
    [os.path.join(ROOT, "src", "bgremover", "__main__.py")],
    pathex=[os.path.join(ROOT, "src")],
    binaries=collect_dynamic_libs("onnxruntime"),  # includes DirectML.dll on Windows
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "onnx", "pytest", "qrcode", "psutil"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BgRemover",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="BgRemover", upx=False)
