<#
.SYNOPSIS
    Windows setup helper for bricksorteralpha (HP Z8 Workstation / Windows 10 & 11).

.PARAMETER Backend
    Mindstorms hardware backend to install: "nxt" (default), "ev3", or "both".

.PARAMETER Cuda
    Install PyTorch with CUDA support for your NVIDIA Quadro GPU + OpenCLIP + ONNX Runtime GPU.

.EXAMPLE
    .\scripts\setup_windows.ps1 -Backend nxt -Cuda
    .\scripts\setup_windows.ps1 -Backend ev3 -Cuda
#>
param(
    [ValidateSet("nxt", "ev3", "both")]
    [string]$Backend = "nxt",
    [switch]$Cuda
)

$ErrorActionPreference = "Stop"

Write-Host "=== bricksorteralpha Windows Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment (.venv)..."
    python -m venv .venv
}

$VenvPython = ".\.venv\Scripts\python.exe"
$VenvPip = ".\.venv\Scripts\pip.exe"

Write-Host "Upgrading pip..."
& $VenvPython -m pip install --upgrade pip

$Extras = @("dev")
if ($Backend -eq "nxt" -or $Backend -eq "both") { $Extras += "nxt" }
if ($Backend -eq "ev3" -or $Backend -eq "both") { $Extras += "ev3" }

$ExtrasStr = $Extras -join ","
Write-Host "Installing bricksorteralpha with extras: [$ExtrasStr]..."
& $VenvPip install -e ".[$ExtrasStr]"

if ($Cuda) {
    Write-Host "Installing CUDA-enabled PyTorch + OpenCLIP + ONNX Runtime GPU..." -ForegroundColor Green
    # Note: Verify CUDA driver version with `nvidia-smi`; cu121 works on Turing/Ampere/Ada (e.g. Quadro RTX 6000).
    # For legacy Fermi/Kepler Quadro 6000, omit -Cuda and run CPU inference on your dual Xeons.
    & $VenvPip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    & $VenvPip install open-clip-torch onnxruntime-gpu
} else {
    Write-Host "Installing CPU ML packages (OpenCLIP + ONNX Runtime)..."
    & $VenvPip install -e ".[ml]"
}

Write-Host "`nRunning offline smoke test (pytest)..." -ForegroundColor Cyan
& $VenvPython -m pytest

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Activate venv:   .\.venv\Scripts\Activate.ps1"
if ($Backend -eq "nxt" -or $Backend -eq "both") {
    Write-Host "  2. For NXT USB:     Install WinUSB driver via Zadig (https://zadig.akeo.ie/) and place libusb-1.0.dll in C:\Windows\System32"
}
Write-Host "  3. Preview cams:    bricksorter preview-cameras"
Write-Host "  4. Calibrate chute: bricksorter calibrate-chute"
Write-Host "  5. Dry-run sorter:  bricksorter run --mode local_combined --mock --max-bricks 5"
