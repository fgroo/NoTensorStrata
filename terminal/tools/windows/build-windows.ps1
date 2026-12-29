# build-windows.ps1 - build Strata engines on Windows hermetically against TheRock (docs/guides/WINDOWS.md).
# Dot-sources build-env.ps1 (vcvars via vswhere, Python venv, ROCM_HOME on PATH), then delegates configure,
# build, side-by-side DLL staging, and Tier-0 verification to strata_control.build_therock.
#
#   powershell -ExecutionPolicy Bypass -File .\terminal\tools\windows\build-windows.ps1 [-Profile q4_lite|flash_next|glimmer|nemochonk|vision_hip|all] [-Arch gfx1030] [-CheckOnly] [-Clean]
#   STRATA_HIP_ARCHS=gfx1030;gfx1031;gfx1032 (env) pre-selects several arches - one binary for every discrete RDNA2 sibling.
param(
    [ValidateSet("q4_lite", "flash_next", "glimmer", "nemochonk", "vision_hip", "all")]
    [string]$Profile = "q4_lite",
    [string]$Arch = "",                                  # default: $env:STRATA_HIP_ARCHS, else auto-detected via therock --check-build
    [string[]]$Targets = @(),                            # empty = profile targets (+ tests when -Tests is passed)
    [string]$BuildDir = "",                              # default: <repo>\terminal\<profile>_windows_build (q4_lite -> qwen4_lite_windows_build)
    [string[]]$ExtraArgs = @(),
    [switch]$Tests,
    [switch]$NoVerify,
    [switch]$CheckOnly,
    [switch]$Clean,
    [switch]$ContinueOnError
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
# Save -CheckOnly before dot-sourcing build-env.ps1 so its param([switch]$CheckOnly) cannot shadow it.
$winBuildCheckOnly = [bool]$CheckOnly
. (Join-Path $PSScriptRoot "build-env.ps1")

if (-not $Arch) { $Arch = $env:STRATA_HIP_ARCHS }
$pyExe = if ($script:strataPy) { $script:strataPy } else { "python" }

if ($winBuildCheckOnly) {
    Write-Host "=== Windows Build Pre-flight Check (no compilation) ===" -ForegroundColor Cyan
    $chkArgs = @("-m", "strata_control.therock", "--repo-root", $repoRoot, "--check-build")
    if ($env:ROCM_HOME) { $chkArgs += @("--root", $env:ROCM_HOME) }
    if ($Arch) { $chkArgs += @("--arch", $Arch) }
    & $pyExe @chkArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Pre-flight check reported issues (exit $LASTEXITCODE). See docs/guides/WINDOWS.md." -ForegroundColor Yellow
        exit $LASTEXITCODE
    }
    Write-Host "=== Pre-flight Check OK ===" -ForegroundColor Green
    exit 0
}

$profilesToBuild = if ($Profile -eq "all") {
    @("q4_lite", "flash_next", "glimmer", "nemochonk", "vision_hip")
} else {
    @($Profile)
}
if ($Profile -eq "all" -and $BuildDir) {
    throw "Do not pass -BuildDir with -Profile all; each profile uses its own build directory."
}

$total = $profilesToBuild.Count
$idx = 0
$failedProfiles = @()
foreach ($prof in $profilesToBuild) {
    $idx++
    $dir = if ($BuildDir) {
        $BuildDir
    } elseif ($prof -eq "q4_lite") {
        Join-Path $terminalDir "qwen4_lite_windows_build"
    } else {
        Join-Path $terminalDir "${prof}_windows_build"
    }

    if ($Clean) {
        $cacheFile = Join-Path $dir "CMakeCache.txt"
        $cmakeFiles = Join-Path $dir "CMakeFiles"
        if (Test-Path $cacheFile) {
            Remove-Item -Force $cacheFile
            Write-Host "  [clean] removed $cacheFile" -ForegroundColor DarkGray
        }
        if (Test-Path $cmakeFiles) {
            Remove-Item -Recurse -Force $cmakeFiles
            Write-Host "  [clean] removed $cmakeFiles" -ForegroundColor DarkGray
        }
    }

    $pyArgs = @(
        "-m", "strata_control.build_therock",
        "--repo-root", $repoRoot,
        "--build",
        "--profile", $prof,
        "--build-dir", $dir,
        "--jobs", "$env:NUMBER_OF_PROCESSORS"
    )
    if ($env:ROCM_HOME) { $pyArgs += @("--root", $env:ROCM_HOME) }
    if ($Arch) { $pyArgs += @("--arch", $Arch) }
    if ($Targets.Count -gt 0 -and $Profile -ne "all") { $pyArgs += @("--targets", ($Targets -join ",")) }
    if ($Tests) { $pyArgs += "--tests" }
    if (-not $NoVerify) { $pyArgs += "--verify" }
    foreach ($ea in $ExtraArgs) { $pyArgs += @("--extra-arg", $ea) }

    Write-Host ""
    Write-Host "=== [$idx/$total] Building $prof -> $dir ===" -ForegroundColor Cyan
    & $pyExe @pyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "BUILD FAILED for profile '$prof' (exit $LASTEXITCODE)." -ForegroundColor Red
        Write-Host "  Build dir : $dir" -ForegroundColor Red
        Write-Host "  Retry tips:" -ForegroundColor Yellow
        Write-Host "    - Re-run with -Clean to clear stale CMakeCache.txt" -ForegroundColor Yellow
        Write-Host "    - Run with -CheckOnly to verify MSVC / CMake / Ninja / TheRock" -ForegroundColor Yellow
        Write-Host "    - Check LongPathsEnabled and docs/guides/WINDOWS.md for troubleshooting" -ForegroundColor Yellow
        $failedProfiles += "$prof (exit $LASTEXITCODE)"
        if (-not $ContinueOnError) {
            throw "strata_control.build_therock ($prof) failed with exit code $LASTEXITCODE"
        }
    }
}
Write-Host ""
if ($failedProfiles.Count -gt 0) {
    Write-Host "build-windows: FAILED $($failedProfiles.Count)/$total profile(s): $($failedProfiles -join ', ')" -ForegroundColor Red
    exit 1
}
Write-Host "build-windows: done ($total/$total profile(s) OK). Pre-tuned tables live in terminal\tools\hip\ (see docs/guides/WINDOWS.md)." -ForegroundColor Green
