# Build BgRemover on Windows (Python 3.11 required: `py -3.11`).
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
# Result: dist\BgRemover\BgRemover.exe (+ models) and dist\BgRemover.zip
param([switch]$SkipModels)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path .venv-build)) { py -3.11 -m venv .venv-build }
$py = ".\.venv-build\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install ".[build]"

if (-not $SkipModels) { & $py scripts\fetch_models.py; if ($LASTEXITCODE) { throw "fetch_models failed" } }

& $py -m PyInstaller --noconfirm --clean packaging\BgRemover.spec --distpath dist --workpath build
if ($LASTEXITCODE) { throw "PyInstaller failed" }

$models = "dist\BgRemover\models"
New-Item -ItemType Directory -Force $models | Out-Null
if (-not $SkipModels) {
    Copy-Item models\BiRefNet-general-epoch_244-dc.onnx, models\isnet-general-use.onnx, models\SHA256SUMS $models
}
Copy-Item packaging\README-ar.txt dist\BgRemover\
if (Test-Path dist\BgRemover.zip) { Remove-Item dist\BgRemover.zip }
Compress-Archive -Path dist\BgRemover -DestinationPath dist\BgRemover.zip
Write-Host "Built dist\BgRemover\BgRemover.exe and dist\BgRemover.zip"
