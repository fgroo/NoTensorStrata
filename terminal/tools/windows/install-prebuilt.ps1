# install-prebuilt.ps1 - Install a verified Windows RDNA1+2 prebuilt release artifact into a Strata repo checkout.
# Zero compilation needed: verifies SHA-256 of every file, installs engines + deduplicated TheRock runtime,
# and stages runtime DLLs beside each executable via NTFS hardlinks (zero extra disk; copy fallback).
param(
    [string]$RepoRoot = "",
    [string]$ArtifactDir = "",
    [switch]$SkipHashCheck
)

$ErrorActionPreference = "Stop"

if (-not $ArtifactDir) {
    $ArtifactDir = $PSScriptRoot
}
$ArtifactDir = (Resolve-Path $ArtifactDir).Path

if (-not $RepoRoot) {
    # Support running from repo's terminal\tools\windows\ OR from extracted artifact root
    $candRepo = Join-Path $PSScriptRoot "..\..\.."
    if (Test-Path (Join-Path $candRepo "terminal\strata_control")) {
        $RepoRoot = (Resolve-Path $candRepo).Path
    } else {
        $RepoRoot = (Get-Location).Path
    }
}
$RepoRoot = (Resolve-Path $RepoRoot).Path
$TerminalDir = Join-Path $RepoRoot "terminal"

$manifestPath = Join-Path $ArtifactDir "manifest.json"
if (-not (Test-Path $manifestPath)) {
    throw "manifest.json not found in $ArtifactDir. Pass -ArtifactDir pointing at the extracted prebuilt archive."
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json

Write-Host "=== Installing Strata Windows Prebuilt ($($manifest.tag)) ===" -ForegroundColor Cyan
Write-Host "  From : $ArtifactDir"
Write-Host "  Into : $RepoRoot"

# 1. Verify SHA-256 of every file in manifest.json
if (-not $SkipHashCheck) {
    Write-Host "  Verifying SHA-256 checksums ($($manifest.files.Count) files) ..."
    $bad = 0
    foreach ($entry in $manifest.files) {
        $src = Join-Path $ArtifactDir ($entry.rel_path.Replace("/", "\"))
        if (-not (Test-Path -LiteralPath $src)) {
            Write-Host "  [miss] $($entry.rel_path)" -ForegroundColor Red
            $bad++
            continue
        }
        $actual = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.sha256.ToLowerInvariant()) {
            Write-Host "  [bad]  SHA-256 mismatch on $($entry.rel_path)" -ForegroundColor Red
            $bad++
        }
    }
    if ($bad -gt 0) {
        throw "Artifact integrity check failed ($bad file(s) missing or corrupted)."
    }
    Write-Host "  [ok]   All $($manifest.files.Count) file checksums verified." -ForegroundColor Green
}

# 2. Install deduplicated runtime into terminal\therock-runtime\
$rtSrc = Join-Path $ArtifactDir "runtime"
$rtDst = Join-Path $TerminalDir "therock-runtime"
if (Test-Path $rtSrc) {
    New-Item -ItemType Directory -Force -Path $rtDst | Out-Null
    Copy-Item -Path (Join-Path $rtSrc "*") -Destination $rtDst -Recurse -Force
    Write-Host "  [ok]   Runtime installed -> $rtDst" -ForegroundColor Green
} else {
    throw "Artifact missing runtime\ directory: $rtSrc"
}

# 3. Install engines into terminal\*_windows_build\
$engineTargets = @(
    @{ Src = "engines\qwen4_lite\strata.exe"; Dst = "qwen4_lite_windows_build\strata.exe" },
    @{ Src = "engines\qwen4_lite\tune_rocblas.exe"; Dst = "qwen4_lite_windows_build\tune_rocblas.exe" },
    @{ Src = "engines\flash_next\strata.exe"; Dst = "flash_next_windows_build\strata.exe" },
    @{ Src = "engines\flash_next\src\inkling2\strata-inkling.exe"; Dst = "flash_next_windows_build\src\inkling2\strata-inkling.exe" },
    @{ Src = "engines\glimmer\strata-glimmer.exe"; Dst = "glimmer_windows_build\strata-glimmer.exe" },
    @{ Src = "engines\nemochonk\strata-nemochonk.exe"; Dst = "nemochonk_windows_build\strata-nemochonk.exe" },
    @{ Src = "engines\vision_hip\bin\strata-vision-hip.exe"; Dst = "vision_hip_windows_build\bin\strata-vision-hip.exe" }
)

$exeDirs = New-Object System.Collections.Generic.HashSet[string]
foreach ($item in $engineTargets) {
    $src = Join-Path $ArtifactDir $item.Src
    if (-not (Test-Path -LiteralPath $src)) { continue }
    $dst = Join-Path $TerminalDir $item.Dst
    $dstDir = Split-Path -Parent $dst
    New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst -Force
    [void]$exeDirs.Add($dstDir)
    Write-Host "  [ok]   Engine  -> $dst" -ForegroundColor Green
}

# 4. Stage runtime DLLs beside each executable (NTFS HardLink for zero extra disk, Copy-Item fallback)
$rtBin = Join-Path $rtDst "bin"
$dllList = @($manifest.runtime_dlls)
$linkMode = "hardlink"
foreach ($dir in $exeDirs) {
    foreach ($dll in $dllList) {
        $srcDll = Join-Path $rtBin $dll
        if (-not (Test-Path -LiteralPath $srcDll)) { continue }
        $dstDll = Join-Path $dir $dll
        if (Test-Path -LiteralPath $dstDll) {
            Remove-Item -LiteralPath $dstDll -Force
        }
        try {
            New-Item -ItemType HardLink -Path $dstDll -Target $srcDll -ErrorAction Stop | Out-Null
        } catch {
            $linkMode = "copy"
            Copy-Item -LiteralPath $srcDll -Destination $dstDll -Force
        }
    }
}
Write-Host "  [ok]   Staged $($dllList.Count) runtime DLLs beside $($exeDirs.Count) engine dirs ($linkMode mode)" -ForegroundColor Green

# 5. Copy any missing Windows V2 rocBLAS tables into terminal\tools\hip\
$tblSrc = Join-Path $ArtifactDir "tables"
$tblDst = Join-Path $TerminalDir "tools\hip"
if (Test-Path $tblSrc) {
    New-Item -ItemType Directory -Force -Path $tblDst | Out-Null
    $copied = 0
    foreach ($tf in (Get-ChildItem -Path $tblSrc -Filter "*.txt" -File)) {
        $dstFile = Join-Path $tblDst $tf.Name
        if (-not (Test-Path -LiteralPath $dstFile)) {
            Copy-Item -LiteralPath $tf.FullName -Destination $dstFile -Force
            $copied++
        }
    }
    Write-Host "  [ok]   Tables  -> $tblDst ($copied new table(s) added)" -ForegroundColor Green
}

Write-Host ""
Write-Host "Prebuilt installation complete (no compiler required)." -ForegroundColor Green
Write-Host "Next: .\setup.cmd -NoBuild -EnableLargePages -Models D:\Models" -ForegroundColor Cyan
