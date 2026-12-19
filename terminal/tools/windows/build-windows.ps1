# build-windows.ps1 - the engine on Windows for the card in this PC (docs/WINDOWS.md §3, automated).
# Dot-sources build-env.ps1 (vcvars, the TheRock venv, ROCM_HOME on PATH), then delegates configure,
# build, side-by-side DLL staging, and Tier-0 verification to strata_control.build_therock.
#
#   powershell -ExecutionPolicy Bypass -File .\terminal\tools\windows\build-windows.ps1 [-Arch gfx1030] [-Targets strata,tune_rocblas] [-ExtraArgs @("-DSTRATA_GEOMETRY=q4_lite")]
#   STRATA_HIP_ARCHS=gfx1030;gfx1031;gfx1032 (env) pre-selects several arches - one binary for every discrete RDNA2 sibling.
param(
    [string]$Arch = "",                                  # default: $env:STRATA_HIP_ARCHS, else auto-detected via therock --check-build
    [string[]]$Targets = @(),                            # empty = profile targets (+ tests when -Tests is passed)
    [string]$BuildDir = "",                              # default: <repo>\terminal\qwen4_lite_windows_build
    [string[]]$ExtraArgs = @(),
    [switch]$Tests,
    [switch]$NoVerify
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path    # <clone>\terminal\tools\windows -> <clone>
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
. (Join-Path $PSScriptRoot "build-env.ps1")

if (-not $Arch) { $Arch = $env:STRATA_HIP_ARCHS }
if (-not $BuildDir) { $BuildDir = Join-Path $terminalDir "qwen4_lite_windows_build" }

$pyArgs = @(
    "-m", "strata_control.build_therock",
    "--repo-root", $repoRoot,
    "--build",
    "--profile", "q4_lite",
    "--build-dir", $BuildDir,
    "--jobs", "$env:NUMBER_OF_PROCESSORS"
)
if ($env:ROCM_HOME) { $pyArgs += @("--root", $env:ROCM_HOME) }
if ($Arch) { $pyArgs += @("--arch", $Arch) }
if ($Targets.Count -gt 0) { $pyArgs += @("--targets", ($Targets -join ",")) }
if ($Tests) { $pyArgs += "--tests" }
if (-not $NoVerify) { $pyArgs += "--verify" }
foreach ($ea in $ExtraArgs) { $pyArgs += @("--extra-arg", $ea) }

& python @pyArgs
if ($LASTEXITCODE -ne 0) { throw "strata_control.build_therock failed with exit code $LASTEXITCODE" }
Write-Host "build-windows: done -> $BuildDir (STRATA_ROCBLAS_TUNING: run tune_rocblas, docs/WINDOWS.md §5)"
