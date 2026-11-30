# Build BgRemover on Windows (Python 3.11 required: `py -3.11`).
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
# Result: dist\BgRemover\BgRemover.exe (+ models) and dist\BgRemover.zip
# -Python <path to python.exe> overrides the default `py -3.11` (used by CI).
param([switch]$SkipModels, [string]$Python = "")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path .venv-build)) {
    if ($Python) { & $Python -m venv .venv-build } else { py -3.11 -m venv .venv-build }
    if ($LASTEXITCODE) { throw "could not create the build venv (is Python 3.11 installed?)" }
}
$py = ".\.venv-build\Scripts\python.exe"
& $py -m pip install --upgrade pip
if ($LASTEXITCODE) { throw "pip upgrade failed" }
& $py -m pip install ".[build]"
if ($LASTEXITCODE) { throw "pip install failed" }

if (-not $SkipModels) { & $py scripts\fetch_models.py; if ($LASTEXITCODE) { throw "fetch_models failed" } }

& $py -m PyInstaller --noconfirm --clean packaging\BgRemover.spec --distpath dist --workpath build
if ($LASTEXITCODE) { throw "PyInstaller failed" }

$models = "dist\BgRemover\models"
New-Item -ItemType Directory -Force $models | Out-Null
if (-not $SkipModels) {
    Copy-Item models\BiRefNet-general-epoch_244-dc-w16.onnx, models\isnet-general-use.onnx, models\SHA256SUMS $models
}
Copy-Item packaging\README-ar.txt dist\BgRemover\
if (Test-Path dist\BgRemover.zip) { Remove-Item dist\BgRemover.zip }
# Zip the folder's contents (no extra top-level folder), so extracting into
# %LOCALAPPDATA%\Programs\BgRemover puts BgRemover.exe directly there, as README-ar.txt says.
Compress-Archive -Path dist\BgRemover\* -DestinationPath dist\BgRemover.zip
Write-Host "Built dist\BgRemover\BgRemover.exe and dist\BgRemover.zip"
