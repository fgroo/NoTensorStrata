# package-artifacts.ps1 - Package a deduplicated, zero-compile Windows RDNA1+2 prebuilt release artifact.
# Produces:
#   <OutDir>\strata-windows-rdna12-prebuilt-<Tag>.zip
#   <OutDir>\SHA256SUMS.txt
# Zero hardcoded operator paths; reads NOTENSOR_THEROCK_ROOT / NOTENSOR_STATE_DIR (legacy NOTENSOR_WIN) from environment or flags.
param(
    [string]$Tag = "",
    [string]$RepoRoot = "",
    [string]$TheRockRoot = "",
    [string]$OutDir = "",
    [string]$TablesDir = "",
    [switch]$KeepStage
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}
$TerminalDir = Join-Path $RepoRoot "terminal"

if (-not $Tag) {
    try {
        $shortSha = (& git -C $RepoRoot rev-parse --short HEAD 2>$null).Trim()
        if ($shortSha) { $Tag = "dev-$shortSha" } else { $Tag = "dev" }
    } catch {
        $Tag = "dev"
    }
}

if (-not $TheRockRoot) {
    if ($env:NOTENSOR_THEROCK_ROOT) {
        $TheRockRoot = $env:NOTENSOR_THEROCK_ROOT
    } elseif ($env:ROCM_HOME) {
        $TheRockRoot = $env:ROCM_HOME
    }
}
if (-not $TheRockRoot -or -not (Test-Path $TheRockRoot)) {
    throw "TheRock runtime root not found. Pass -TheRockRoot <dir> or set NOTENSOR_THEROCK_ROOT."
}
$TheRockRoot = (Resolve-Path $TheRockRoot).Path

if (-not $OutDir) {
    if ($env:NOTENSOR_STATE_DIR) {
        $OutDir = Join-Path $env:NOTENSOR_STATE_DIR "release-artifacts"
    } elseif ($env:NOTENSOR_WIN) {
        $OutDir = Join-Path $env:NOTENSOR_WIN "release-artifacts"
    } else {
        $OutDir = Join-Path $RepoRoot "logs\release-artifacts"
    }
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

$ArchiveName = "strata-windows-rdna12-prebuilt-$Tag.zip"
$ZipPath = Join-Path $OutDir $ArchiveName
$ShaSumsPath = Join-Path $OutDir "SHA256SUMS.txt"

$RuntimeDlls = @(
    "amd_comgr.dll",
    "amdhip64_7.dll",
    "hipblas.dll",
    "hipblaslt.dll",
    "hiprtc-builtins0719.dll",
    "hiprtc0719.dll",
    "origami.dll",
    "rocblas.dll",
    "rocm_kpack.dll",
    "rocm_sysdeps_liblzma.dll",
    "rocm_sysdeps_z.dll",
    "rocm_sysdeps_zstd.dll",
    "tensilelite-host.dll"
)

$EngineMap = @(
    @{ Src = "qwen4_lite_windows_build\strata-qwen4.exe"; Dst = "engines\qwen4_lite\strata-qwen4.exe"; Required = $true },
    @{ Src = "qwen4_lite_windows_build\tune_rocblas_v2.exe"; Dst = "engines\qwen4_lite\tune_rocblas_v2.exe"; Required = $false },
    @{ Src = "flash_next_windows_build\strata-qwen38fn.exe"; Dst = "engines\flash_next\strata-qwen38fn.exe"; Required = $true },
    @{ Src = "flash_next_windows_build\src\inkling2mini\strata-inkling2mini.exe"; Dst = "engines\flash_next\src\inkling2mini\strata-inkling2mini.exe"; Required = $true },
    @{ Src = "glimmer_windows_build\strata-glimmer15.exe"; Dst = "engines\glimmer\strata-glimmer15.exe"; Required = $true },
    @{ Src = "nemochonk_windows_build\strata-nemochonk.exe"; Dst = "engines\nemochonk\strata-nemochonk.exe"; Required = $true },
    @{ Src = "vision_hip_windows_build\bin\strata-vision-hip.exe"; Dst = "engines\vision_hip\bin\strata-vision-hip.exe"; Required = $true }
)

$StageDir = Join-Path $env:TEMP ("strata-prebuilt-stage-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

function Copy-FileIntoStage {
    param([string]$SrcPath, [string]$RelDst)
    $dstPath = Join-Path $StageDir $RelDst
    $dstParent = Split-Path -Parent $dstPath
    if (-not (Test-Path $dstParent)) { New-Item -ItemType Directory -Force -Path $dstParent | Out-Null }
    Copy-Item -LiteralPath $SrcPath -Destination $dstPath -Force
}

try {
    Write-Host "=== Packaging Strata Windows RDNA1+2 Prebuilt ($Tag) ===" -ForegroundColor Cyan
    Write-Host "  Repo    : $RepoRoot"
    Write-Host "  TheRock : $TheRockRoot"
    Write-Host "  Output  : $ZipPath"

    # 1. Engines (exe only; runtime DLLs are deduplicated in runtime\bin\)
    foreach ($item in $EngineMap) {
        $src = Join-Path $TerminalDir $item.Src
        if (Test-Path $src) {
            Copy-FileIntoStage -SrcPath $src -RelDst $item.Dst
            Write-Host "  [ok] engine  $($item.Dst)" -ForegroundColor Green
        } elseif ($item.Required) {
            throw "Required engine binary missing: $src"
        } else {
            Write-Host "  [skip] optional $($item.Src) not found" -ForegroundColor DarkGray
        }
    }

    # 2. Windows deterministic rocBLAS tuning tables
    $srcTablesDir = if ($TablesDir) { (Resolve-Path $TablesDir).Path } else { Join-Path $TerminalDir "tools\hip" }
    $winTables = Get-ChildItem -Path $srcTablesDir -Filter "*-windows*.txt" -File -ErrorAction SilentlyContinue
    if (-not $winTables -or $winTables.Count -eq 0) {
        throw "No Windows rocBLAS tables (*-windows*.txt) found in $srcTablesDir"
    }
    foreach ($tbl in $winTables) {
        Copy-FileIntoStage -SrcPath $tbl.FullName -RelDst (Join-Path "tables" $tbl.Name)
    }
    Write-Host "  [ok] tables  $($winTables.Count) Windows rocBLAS table(s) from $srcTablesDir" -ForegroundColor Green

    # 3. Deduplicated TheRock runtime DLLs + Tensile library + .kpack + .info + version header
    $trBin = Join-Path $TheRockRoot "bin"
    foreach ($dll in $RuntimeDlls) {
        $srcDll = Join-Path $trBin $dll
        if (-not (Test-Path $srcDll)) {
            throw "Missing required TheRock runtime DLL: $srcDll"
        }
        Copy-FileIntoStage -SrcPath $srcDll -RelDst (Join-Path "runtime\bin" $dll)
    }
    Write-Host "  [ok] runtime $($RuntimeDlls.Count) deduplicated DLLs" -ForegroundColor Green

    $trRocblas = Join-Path $trBin "rocblas"
    if (Test-Path $trRocblas) {
        $rbFiles = Get-ChildItem -Path $trRocblas -Recurse -File
        foreach ($rf in $rbFiles) {
            $rel = $rf.FullName.Substring($TheRockRoot.Length).TrimStart("\", "/")
            Copy-FileIntoStage -SrcPath $rf.FullName -RelDst (Join-Path "runtime" $rel)
        }
        Write-Host "  [ok] runtime bin\rocblas ($($rbFiles.Count) files)" -ForegroundColor Green
    }

    foreach ($sub in @(".kpack", ".info")) {
        $subDir = Join-Path $TheRockRoot $sub
        if (Test-Path $subDir) {
            $subFiles = Get-ChildItem -Path $subDir -Recurse -File
            foreach ($sf in $subFiles) {
                $rel = $sf.FullName.Substring($TheRockRoot.Length).TrimStart("\", "/")
                Copy-FileIntoStage -SrcPath $sf.FullName -RelDst (Join-Path "runtime" $rel)
            }
            Write-Host "  [ok] runtime $sub ($($subFiles.Count) files)" -ForegroundColor Green
        }
    }

    # Copy tiny version headers so therock.discover_therock reads exact rocBLAS version without full headers
    foreach ($hdrRel in @("include\rocblas\internal\rocblas-version.h", "include\rocblas\rocblas-version.h", "include\hip\hip_version.h")) {
        $hdrSrc = Join-Path $TheRockRoot $hdrRel
        if (Test-Path $hdrSrc) {
            Copy-FileIntoStage -SrcPath $hdrSrc -RelDst (Join-Path "runtime" $hdrRel)
        }
    }

    # 4. Bundle installer script inside the zip root
    $installerSrc = Join-Path $PSScriptRoot "install-prebuilt.ps1"
    if (-not (Test-Path $installerSrc)) {
        throw "Installer script missing: $installerSrc"
    }
    Copy-FileIntoStage -SrcPath $installerSrc -RelDst "install-prebuilt.ps1"

    # 5. Read pin metadata & rocBLAS version
    $gitCommit = ""
    try { $gitCommit = (& git -C $RepoRoot rev-parse HEAD 2>$null).Trim() } catch {}
    $therockPin = $null
    $lockPath = Join-Path $RepoRoot "therock.lock.json"
    if (Test-Path $lockPath) {
        try {
            $lockObj = Get-Content -LiteralPath $lockPath -Raw | ConvertFrom-Json
            $therockPin = if ($lockObj.pin_id) { $lockObj.pin_id } else { $lockObj.pin }
        } catch {}
    }
    $rbVersion = ""
    foreach ($hdrRel in @("include\rocblas\internal\rocblas-version.h", "include\rocblas\rocblas-version.h")) {
        $hdrSrc = Join-Path $TheRockRoot $hdrRel
        if (Test-Path $hdrSrc) {
            $hdrText = Get-Content -LiteralPath $hdrSrc -Raw
            if ($hdrText -match '#define\s+ROCBLAS_VERSION_STRING\s+"([^"]+)"') {
                $rbVersion = $Matches[1].Trim().TrimEnd(".")
                break
            }
        }
    }

    # 6. Build SHA-256 manifest of every staged file (excluding manifest.json itself)
    $allFiles = Get-ChildItem -Path $StageDir -Recurse -File | Sort-Object FullName
    $entries = New-Object System.Collections.Generic.List[object]
    $totalBytes = [int64]0
    foreach ($f in $allFiles) {
        $relPosix = $f.FullName.Substring($StageDir.Length).TrimStart("\", "/").Replace("\", "/")
        $hash = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $totalBytes += $f.Length
        $entries.Add([ordered]@{
            rel_path   = $relPosix
            size_bytes = [int64]$f.Length
            sha256     = $hash
        })
    }

    $manifest = [ordered]@{
        schema_version  = 1
        platform        = "windows-x64"
        backend         = "hip-therock"
        tag             = $Tag
        git_commit      = $gitCommit
        built_utc       = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        therock_pin     = $therockPin
        rocblas_version = $rbVersion
        gpu_archs       = @("gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032")
        runtime_dlls    = $RuntimeDlls
        file_count      = $entries.Count
        total_bytes     = $totalBytes
        files           = $entries
    }
    $manifestPath = Join-Path $StageDir "manifest.json"
    [System.IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json -Depth 6) + "`n", [System.Text.Encoding]::UTF8)

    # 7. Create zip archive (System.IO.Compression works reliably on PS 5.1 & PS 7+)
    if (Test-Path $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $StageDir,
        $ZipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false
    )

    $zipInfo = Get-Item -LiteralPath $ZipPath
    $zipSha = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    "$zipSha  $ArchiveName`n" | Set-Content -LiteralPath $ShaSumsPath -Encoding ASCII -NoNewline

    Write-Host ""
    Write-Host "[ok] Archive created : $ZipPath" -ForegroundColor Green
    Write-Host ("     Size            : {0:N2} MB (uncompressed {1:N2} MB, {2} files)" -f ($zipInfo.Length / 1MB), ($totalBytes / 1MB), $entries.Count)
    Write-Host "     SHA-256         : $zipSha"
    Write-Host "     Checksums file  : $ShaSumsPath"
    Write-Host "     rocBLAS version : $rbVersion"
} finally {
    if (-not $KeepStage -and (Test-Path $StageDir)) {
        Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
