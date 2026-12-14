# build-windows.ps1 - the engine on Windows for the card in this PC (docs/WINDOWS.md §3, automated).
# Dot-sources build-env.ps1 (vcvars, the TheRock venv, ROCM_HOME on PATH), runs the GPU pre-flight
# (`python -m strata_control.therock --check-build` - unsupported GPUs are refused with a reason BEFORE CMake),
# then builds strata + tune_rocblas for the detected/selected arch(es).
#
#   powershell -ExecutionPolicy Bypass -File .\terminal\tools\windows\build-windows.ps1 [-Arch gfx1030] [-Targets strata,tune_rocblas] [-ExtraArgs @("-DSTRATA_GEOMETRY=q4_lite")]
#   STRATA_HIP_ARCHS=gfx1030;gfx1031;gfx1032 (env) pre-selects several arches - one binary for every discrete RDNA2 sibling.
param(
    [string]$Arch = "",                                  # default: $env:STRATA_HIP_ARCHS, else auto-detected via therock --check-build
    [string[]]$Targets = @("strata", "tune_rocblas"),
    [string]$BuildDir = "",                              # default: <repo>\terminal\qwen4_lite_windows_build
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path    # <clone>\terminal\tools\windows -> <clone>
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
. (Join-Path $PSScriptRoot "build-env.ps1")

if (-not $Arch) { $Arch = $env:STRATA_HIP_ARCHS }

# the pre-flight: unsupported cards are named and refused here, and host GPUs / TheRock targets resolve automatically
$check = & python -m strata_control.therock --check-build --arch "$Arch" --repo-root $repoRoot
if ($LASTEXITCODE -ne 0) {
    throw "GPU pre-flight refused the build (see the [therock] REFUSED lines above)"
}
$Arch = ($check -split "\s+" | Where-Object { $_ }) -join ";"
Write-Host "build-windows: arch $Arch"
$primaryArch = ($Arch -split ";")[0]
try {
    & python -m strata_control.therock --audit --arch $primaryArch --repo-root $repoRoot | Out-Null
} catch {}

$clangExe = Join-Path $env:ROCM_HOME "lib\llvm\bin\clang.exe"
$clangxxExe = Join-Path $env:ROCM_HOME "lib\llvm\bin\clang++.exe"
if (-not (Test-Path $clangxxExe)) {
    $clangxxExe = Join-Path $env:ROCM_HOME "llvm\bin\clang++.exe"
    $clangExe = Join-Path $env:ROCM_HOME "llvm\bin\clang.exe"
}
if (-not (Test-Path $clangxxExe)) {
    throw "ROCm Clang++ compiler not found under $env:ROCM_HOME (checked lib\llvm\bin and llvm\bin)"
}

if (-not $BuildDir) { $BuildDir = Join-Path $terminalDir "qwen4_lite_windows_build" }
$cmakeArgs = @(
    "-S", "$repoRoot\engine", "-B", $BuildDir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_C_COMPILER=$clangExe", "-DCMAKE_CXX_COMPILER=$clangxxExe", "-DCMAKE_HIP_COMPILER=$clangxxExe",
    "-DROCM_HOME=$env:ROCM_HOME", "-DCMAKE_PREFIX_PATH=$env:ROCM_HOME\lib\cmake",
    "-DCMAKE_HIP_ARCHITECTURES=$Arch", "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_GEOMETRY=q4_lite",
    "-DSTRATA_INKLING2=ON", "-DSTRATA_MMQ=ON", "-DSTRATA_MMQ_TAB=ON", "-DSTRATA_PREFILL_MMQ=ON",
    "-DSTRATA_ORCA_Q4KS_MMQ=ON", "-DSTRATA_BUILD_INKLING=ON"
) + $ExtraArgs
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed with exit code $LASTEXITCODE" }
& cmake --build $BuildDir --config Release --target $Targets
if ($LASTEXITCODE -ne 0) { throw "cmake build failed with exit code $LASTEXITCODE" }
Write-Host "build-windows: done -> $BuildDir (STRATA_ROCBLAS_TUNING: run tune_rocblas, docs/WINDOWS.md §5)"
