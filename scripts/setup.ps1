# GeCo2 setup for Windows (uv-based).
#
# Prerequisites:
#   - uv (https://docs.astral.sh/uv/)
#   - NVIDIA CUDA Toolkit matching the torch build (cu128 -> CUDA 12.8) on disk
#   - Visual Studio 2022 (Community/BuildTools, with the C++ workload) for MSVC.
#     NOTE: nvcc 12.8 only supports VS 2017-2022 (NOT the VS 18 "Insiders"
#     preview), so this script explicitly selects the 2022 toolset.
#
# If the CUDA op build fails (no toolkit / no compiler / no GPU), GeCo2 still
# runs via the pure-PyTorch fallback (slower).
#
# Usage:  pwsh scripts/setup.ps1
$ErrorActionPreference = "Stop"

# Run from the repository root regardless of where the script is invoked.
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

Write-Host "==> uv sync (installs torch cu128 + deps)" -ForegroundColor Cyan
uv sync
uv pip install ninja | Out-Null   # faster, more reliable extension builds

Write-Host "==> Building Deformable-DETR MSDeformAttn CUDA op" -ForegroundColor Cyan
$buildOk = $false
try {
    # 1) Activate the VS 2022 (v17) developer environment for a supported cl.exe.
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found (Visual Studio not installed)" }
    $vsPath = & $vswhere -version "[17.0,18.0)" -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath | Select-Object -First 1
    if (-not $vsPath) { throw "Visual Studio 2022 with C++ tools not found" }
    & "$vsPath\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 | Out-Null
    Set-Location $repoRoot
    $env:DISTUTILS_USE_SDK = "1"

    # 2) Point CUDA_HOME at the toolkit matching torch (e.g. cu128 -> v12.8).
    $torchCuda = (uv run python -c "import torch;print(torch.version.cuda)").Trim()  # e.g. "12.8"
    $cudaRoot = "${env:ProgramFiles}\NVIDIA GPU Computing Toolkit\CUDA\v$torchCuda"
    if (-not (Test-Path $cudaRoot)) { throw "CUDA Toolkit v$torchCuda not found at $cudaRoot" }
    $env:CUDA_HOME = $cudaRoot
    $env:CUDA_PATH = $cudaRoot
    $env:PATH = "$cudaRoot\bin;$env:PATH"

    # 3) Limit archs to the installed GPUs (optional; speeds up the build).
    #    Set TORCH_CUDA_ARCH_LIST yourself to override (e.g. "12.0" for Blackwell).

    uv pip install --no-build-isolation --no-cache ./Deformable-DETR/models/ops
    if ($LASTEXITCODE -eq 0) { $buildOk = $true }
} catch {
    Write-Warning $_.Exception.Message
}
if (-not $buildOk) {
    Write-Warning "CUDA op build failed - GeCo2 will use the pure-PyTorch fallback."
}

Write-Host "==> Copying ops package into models/ops" -ForegroundColor Cyan
Set-Location $repoRoot
if (Test-Path models/ops) { Remove-Item -Recurse -Force models/ops }
Copy-Item -Recurse -Force Deformable-DETR/models/ops models/ops

Write-Host "==> Done. Verify with:" -ForegroundColor Green
Write-Host '   uv run python -c "import torch;print(torch.__version__, torch.cuda.is_available())"'
