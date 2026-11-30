"""Check that every DLL the portable package's binaries import can be found on a clean PC.

    python scripts/check_dlls.py DIR/BgRemover

A DLL import is fine when the file is inside the package (python/ or next to the binary,
any folder: Python packages add their own folders) or when Windows itself always ships it.
Anything else (e.g. MSVCP140.dll from the Visual C++ redistributable) only works on PCs that
happen to have it installed, so the build must include it. Exit code 1 lists the missing ones.
"""

import sys
from pathlib import Path

import pefile

# DLLs that are part of every Windows 10/11 installation.
WINDOWS_DLLS = {
    "advapi32.dll", "bcrypt.dll", "cfgmgr32.dll", "combase.dll", "comctl32.dll", "comdlg32.dll",
    "crypt32.dll", "d3d11.dll", "d3d12.dll", "dbghelp.dll", "dnsapi.dll", "dwmapi.dll",
    "dxgi.dll", "gdi32.dll", "imm32.dll", "iphlpapi.dll", "kernel32.dll", "kernelbase.dll",
    "mpr.dll", "msvcrt.dll", "ncrypt.dll", "netapi32.dll", "normaliz.dll", "ntdll.dll",
    "ole32.dll", "oleaut32.dll", "opengl32.dll", "powrprof.dll", "psapi.dll", "rpcrt4.dll",
    "secur32.dll", "setupapi.dll", "shcore.dll", "shell32.dll", "shlwapi.dll", "ucrtbase.dll",
    "user32.dll", "userenv.dll", "uxtheme.dll", "version.dll", "winhttp.dll", "wininet.dll",
    "winmm.dll", "winspool.drv", "wintrust.dll", "wldap32.dll", "ws2_32.dll", "wtsapi32.dll",
    "dwrite.dll", "d2d1.dll", "windowscodecs.dll", "mfplat.dll", "mf.dll", "mfreadwrite.dll",
    "propsys.dll", "oleacc.dll", "usp10.dll", "msimg32.dll", "hid.dll", "ksuser.dll",
    "avicap32.dll", "msvfw32.dll", "cabinet.dll", "msi.dll",
}


def is_windows_dll(name: str) -> bool:
    name = name.lower()
    return name in WINDOWS_DLLS or name.startswith(("api-ms-win-", "ext-ms-"))


def missing_imports(package: Path) -> dict[str, list[str]]:
    """{missing dll: [binaries that import it]}"""
    binaries = [p for p in package.rglob("*") if p.suffix.lower() in (".dll", ".pyd", ".exe")]
    shipped = {p.name.lower() for p in binaries}
    missing: dict[str, list[str]] = {}
    for binary in binaries:
        try:
            pe = pefile.PE(str(binary), fast_load=True)
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        except pefile.PEFormatError:
            continue
        for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
            dll = entry.dll.decode(errors="replace")
            if dll.lower() not in shipped and not is_windows_dll(dll):
                missing.setdefault(dll, []).append(str(binary.relative_to(package)))
        pe.close()
    return missing


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    missing = missing_imports(Path(argv[0]))
    for dll, users in sorted(missing.items()):
        print(f"MISSING {dll}  (needed by {', '.join(users[:3])}{' ...' if len(users) > 3 else ''})")
    print("all DLL imports resolved" if not missing else f"{len(missing)} DLL(s) missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
