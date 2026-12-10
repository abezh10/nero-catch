# Windows Python environment for the real-rig tools (rig/cameras/, rig/arm/). Run in PowerShell:
#   powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-24.04\home\abzhong\projects\nero-catch\env\setup_windows.ps1
# Installs Python 3.12 for this user with winget if it is missing, then makes a venv on the local Windows disk
# (%LOCALAPPDATA%\nero-catch\venv), where imports are much faster than from the WSL file system.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$base = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
if (-not (Test-Path $base)) {
    winget install --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
}
if (-not (Test-Path $base)) { throw "Python 3.12 not found at $base" }
$venv = Join-Path $env:LOCALAPPDATA "nero-catch\venv"
& $base -m venv $venv
$py = Join-Path $venv "Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r (Join-Path $root "env\requirements-windows.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
Write-Host "done. Run the rig tools from the repo root in PowerShell, for example:"
Write-Host "  cd $root"
Write-Host "  & `"$py`" rig\cameras\ball_detector.py --cam 0"
