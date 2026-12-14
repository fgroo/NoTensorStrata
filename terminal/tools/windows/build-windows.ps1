# build-windows.ps1 - the engine on Windows for the card in this PC (docs/WINDOWS.md §3, automated).
# Dot-sources build-env.ps1 (vcvars, the TheRock venv, ROCM_HOME on PATH), runs the GPU pre-flight
# (`python -m strata_control.therock --check-build` - unsupported GPUs are refused with a reason BEFORE CMake),
# then builds strata + tune_rocblas for the detected/selected arch(es).
#
#   powershell -ExecutionPolicy Bypass -File tools\windows\build-windows.ps1 [-Arch gfx1030] [-Targets strata,tune_rocblas] [-ExtraArgs @("-DSTRATA_GEOMETRY=q4_lite")]
#   STRATA_HIP_ARCHS=gfx1030;gfx1031;gfx1032 (env) pre-selects several arches - one binary for every discrete RDNA2 sibling.
param(
    [string]$Arch = "",                                  # default: $env:STRATA_HIP_ARCHS, else the card in this PC
    [string[]]$Targets = @("strata", "tune_rocblas"),
    [string]$BuildDir = "",                              # default: <repo>\terminal\qwen4_lite_windows_build
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path    # <clone>\terminal\tools\windows -> <clone>
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
. (Join-Path $PSScriptRoot "build-env.ps1")

if (-not $Arch) { $Arch = $env:STRATA_HIP_ARCHS }
if (-not $Arch) {
    $hostJson = $null
    try {
        $hostRaw = & python -m strata_control.therock --host-gpus
        if ($LASTEXITCODE -eq 0 -and $hostRaw) { $hostJson = $hostRaw | ConvertFrom-Json }
    } catch {}
    if ($hostJson) {
        $discrete = @($hostJson | Where-Object { $_.discrete } | ForEach-Object { $_.arch })
        $any = @($hostJson | Where-Object { $_.arch } | ForEach-Object { $_.arch })
        $Arch = if ($discrete.Count -gt 0) { ($discrete -join ";") } elseif ($any.Count -gt 0) { ($any -join ";") } else { "gfx1030" }
    } else {
        $Arch = "gfx1030"
    }
}

# the pre-flight: unsupported cards are named and refused here, not by a CMake error two minutes in
$check = & python -m strata_control.therock --check-build --arch $Arch --repo-root $repoRoot
if ($LASTEXITCODE -ne 0) {
    throw "GPU pre-flight refused the build (see the [therock] REFUSED lines above)"
}
$Arch = ($check -split "\s+" | Where-Object { $_ }) -join ";"
Write-Host "build-windows: arch $Arch"

if (-not $BuildDir) { $BuildDir = Join-Path $terminalDir "qwen4_lite_windows_build" }
$cmakeArgs = @(
    "-S", "$repoRoot\engine", "-B", $BuildDir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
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
