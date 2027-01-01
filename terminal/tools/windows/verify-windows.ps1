# verify-windows.ps1 - Windows midphase verification gate (PS 5.1 + PS 7, pure ASCII).
# Checks:
#   1. PS 5.1 syntax + ASCII (or UTF-8 BOM) check on every .ps1 in the repo.
#   2. Windows V2 rocBLAS table identity (uniform lib=, tuned-on match, no dup keys, optional mirrors).
#   3. Windows-native Python contract checks (recommend_q40_pcie_frac float, Win engine/tuning paths).
#   4. Clean-room zip install + upgrade-dedup test under stripped PATH (when -ZipPath is given).
#   5. Optional pytest run on Issue #1 / HSACO tests (-RunPytest).
param(
    [string]$RepoRoot = "",
    [string]$ZipPath = "",
    [string]$TempRoot = "",
    [switch]$CheckMirrors,
    [switch]$RunPytest,
    [switch]$RunGpuSmoke,
    [switch]$KeepTemp
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}
$TerminalDir = Join-Path $RepoRoot "terminal"
$Pass = 0
$Warn = 0
$Fail = 0

function Ok([string]$Msg)   { $script:Pass++; Write-Host "  [ok]   $Msg" -ForegroundColor Green }
function Warn([string]$Msg) { $script:Warn++; Write-Host "  [warn] $Msg" -ForegroundColor Yellow }
function Bad([string]$Msg)  { $script:Fail++; Write-Host "  [FAIL] $Msg" -ForegroundColor Red }

function Get-V2TableInfo {
    param([string]$FilePath)
    $name = [System.IO.Path]::GetFileName($FilePath)
    $suffix = ""
    if ($name -match "(-windows(?:-[a-z0-9-]+)?\.txt)$") {
        $suffix = $Matches[1].ToLowerInvariant()
    } else {
        return $null
    }
    $arch = $null; $ver = $null; $os = $null; $lib = $null; $mp = ""; $tunedOn = $null
    foreach ($line in (Get-Content -LiteralPath $FilePath -TotalCount 30 -ErrorAction SilentlyContinue)) {
        if ($line -match "^#\s*tuned-on:\s*(\S+)") {
            $tunedOn = $Matches[1].Trim()
        }
        if ($line -match "^STRATA_ROCBLAS_TUNING_V2\s+(\S+)\s+(\S+)\s+os=(\S+)\s+lib=(\S+)(?:\s+mp=(\S+))?") {
            $arch = $Matches[1]; $ver = $Matches[2]; $os = $Matches[3]; $lib = $Matches[4]
            if ($Matches[5]) { $mp = "mp=$($Matches[5])" }
            break
        }
    }
    if (-not $arch) {
        return [pscustomobject]@{ Name = $name; Path = $FilePath; Valid = $false; Reason = "missing STRATA_ROCBLAS_TUNING_V2 header" }
    }
    $key = "$arch|os=$os|lib=$lib|$mp|$suffix"
    return [pscustomobject]@{
        Name    = $name
        Path    = $FilePath
        Valid   = $true
        Arch    = $arch
        Ver     = $ver
        Os      = $os
        Lib     = $lib
        Mp      = $mp
        Suffix  = $suffix
        TunedOn = $tunedOn
        Key     = $key
    }
}

function Test-V2TablesInDir {
    param([string]$DirPath, [string]$Label)
    $files = @(Get-ChildItem -LiteralPath $DirPath -Filter "*-windows*.txt" -File -ErrorAction SilentlyContinue | Sort-Object Name)
    if ($files.Count -eq 0) {
        Bad "${Label}: no *-windows*.txt tables in $DirPath"
        return @()
    }
    $infos = @()
    $libs = @{}
    $keys = @{}
    $localBad = 0
    foreach ($f in $files) {
        $info = Get-V2TableInfo -FilePath $f.FullName
        if (-not $info -or -not $info.Valid) {
            Bad "${Label}: invalid V2 header in $($f.Name)"
            $localBad++
            continue
        }
        if ($info.Os -ne "windows") {
            Bad "${Label}: $($f.Name) declares os=$($info.Os), expected windows"
            $localBad++
        }
        if ($info.TunedOn -and $info.TunedOn -ne $info.Lib) {
            Bad "${Label}: $($f.Name) tuned-on=$($info.TunedOn) != lib=$($info.Lib)"
            $localBad++
        }
        if ($keys.ContainsKey($info.Key)) {
            Bad "${Label}: duplicate V2 key $($info.Key): $($keys[$info.Key]) vs $($info.Name)"
            $localBad++
        } else {
            $keys[$info.Key] = $info.Name
        }
        if (-not $libs.ContainsKey($info.Lib)) { $libs[$info.Lib] = @() }
        $libs[$info.Lib] += $info.Name
        $infos += $info
    }
    if ($libs.Count -gt 1) {
        $desc = ($libs.Keys | Sort-Object | ForEach-Object { "$_ ($($libs[$_].Count))" }) -join ", "
        Bad "${Label}: mixed rocBLAS V2 lib= hashes: $desc"
        $localBad++
    }
    if ($localBad -eq 0) {
        $onlyLib = ($libs.Keys | Select-Object -First 1)
        Ok "${Label}: $($infos.Count) V2 table(s) consistent (lib=$onlyLib, 0 dup keys)"
    }
    return $infos
}

Write-Host "=== Strata Windows Verification Gate ===" -ForegroundColor Cyan
Write-Host "  Repo: $RepoRoot"

# 1. PowerShell 5.1 parse + pure-ASCII check on every .ps1 in repo
Write-Host "`n[1/4] PowerShell 5.1 parse & ASCII check" -ForegroundColor Cyan
$psFiles = @()
$gitExe = Get-Command git -ErrorAction SilentlyContinue
if ($gitExe) {
    $tracked = @(& git -C $RepoRoot ls-files "*.ps1" 2>$null)
    $untracked = @(& git -C $RepoRoot ls-files --others --exclude-standard "*.ps1" 2>$null)
    foreach ($rel in ($tracked + $untracked | Sort-Object -Unique)) {
        if ($rel -and (Test-Path -LiteralPath (Join-Path $RepoRoot $rel))) {
            $psFiles += (Join-Path $RepoRoot $rel)
        }
    }
}
if ($psFiles.Count -eq 0) {
    $psFiles = @(Get-ChildItem -Path $RepoRoot -Recurse -Filter "*.ps1" -File |
        Where-Object { $_.FullName -notmatch "\\(\.git|therock|.*_windows_build)\\" } |
        Select-Object -ExpandProperty FullName | Sort-Object)
}
$ps5 = (Get-Command powershell.exe -ErrorAction SilentlyContinue).Source
if (-not $ps5) { $ps5 = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" }
if (-not (Test-Path -LiteralPath $ps5)) {
    Bad "Windows PowerShell 5.1 not found at $ps5"
} else {
    $parsePayload = ($psFiles | ForEach-Object { $_ -replace "'", "''" }) -join "','"
    $parseCmd = "`$errsAny = 0; foreach (`$f in @('$parsePayload')) { `$t = `$null; `$e = `$null; [void][System.Management.Automation.Language.Parser]::ParseFile(`$f, [ref]`$t, [ref]`$e); if (`$e -and `$e.Count -gt 0) { Write-Output ('PARSE_FAIL|' + `$f + '|' + `$e[0].Extent.StartLineNumber + ':' + `$e[0].Message); `$errsAny = 1 } }; exit `$errsAny"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($parseCmd))
    $pOut = & $ps5 -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand $enc 2>$null
    $pRc = $LASTEXITCODE
    if ($pRc -ne 0) {
        foreach ($line in $pOut) {
            if ($line -match "^PARSE_FAIL\|") { Bad "PS 5.1 parse error: $($line.Substring(11))" }
        }
        if (-not ($pOut | Where-Object { $_ -match "^PARSE_FAIL\|" })) {
            Bad "PS 5.1 parser check exited $pRc"
        }
    } else {
        Ok "PS 5.1 parsed $($psFiles.Count) script(s) cleanly"
    }
}
$nonAscii = 0
foreach ($f in $psFiles) {
    $bytes = [System.IO.File]::ReadAllBytes($f)
    $hasBom = ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)
    if ($hasBom) { continue }
    $badIdx = -1
    for ($i = 0; $i -lt $bytes.Length; $i++) {
        if ($bytes[$i] -gt 127) { $badIdx = $i; break }
    }
    if ($badIdx -ge 0) {
        $rel = $f.Substring($RepoRoot.Length).TrimStart("\", "/")
        Bad "non-ASCII byte without UTF-8 BOM in $rel (byte offset $badIdx)"
        $nonAscii++
    }
}
if ($nonAscii -eq 0) {
    Ok "all $($psFiles.Count) .ps1 file(s) are pure ASCII (or UTF-8 BOM)"
}

# 2. Windows V2 rocBLAS tables (+ optional mirror check)
Write-Host "`n[2/4] Windows V2 rocBLAS table identity" -ForegroundColor Cyan
$hipDir = Join-Path $TerminalDir "tools\hip"
$repoTables = Test-V2TablesInDir -DirPath $hipDir -Label "repo tools/hip"
if ($CheckMirrors -and $repoTables.Count -gt 0) {
    $byName = @{}
    foreach ($rt in $repoTables) { $byName[$rt.Name] = $rt.Path }
    $mirrors = @(Get-ChildItem -Path (Join-Path $RepoRoot "models") -Recurse -Filter "*-windows*.txt" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Directory.Name -eq "tables" } | Sort-Object FullName)
    $drift = 0
    foreach ($m in $mirrors) {
        if (-not $byName.ContainsKey($m.Name)) {
            Warn "mirror table missing from tools/hip: $($m.FullName)"
            $drift++
            continue
        }
        $h1 = (Get-FileHash -LiteralPath $m.FullName -Algorithm SHA256).Hash
        $h2 = (Get-FileHash -LiteralPath $byName[$m.Name] -Algorithm SHA256).Hash
        if ($h1 -ne $h2) {
            Bad "mirror drift: $($m.Name) differs between models/*/tables and terminal/tools/hip"
            $drift++
        }
    }
    if ($drift -eq 0) {
        Ok "$($mirrors.Count) models/*/tables mirror(s) match terminal/tools/hip"
    }
}

# 3. Windows-native Python contracts (and optional pytest)
Write-Host "`n[3/4] Windows Python contract checks" -ForegroundColor Cyan
$pyExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pyExe) {
    Warn "python not on PATH - skipping Python contract checks"
} else {
    $oldPyPath = $env:PYTHONPATH
    try {
        $env:PYTHONPATH = $TerminalDir
        $pyCode = @'
import os, sys
from types import SimpleNamespace
assert os.name == "nt", f"expected nt, got {os.name}"
from strata_control import model_profiles, model_state
rx6800 = SimpleNamespace(backend="hip", family="rdna2", arch="gfx1030", is_uma=False, vram_total_mib=16384)
rx6800m = SimpleNamespace(backend="hip", family="rdna2", arch="gfx1031", is_uma=False, vram_total_mib=12288)
v0 = model_profiles.recommend_q40_pcie_frac(rx6800)
v1 = model_profiles.recommend_q40_pcie_frac(rx6800m)
assert isinstance(v0, float) and v0 == 0.0, (type(v0), v0)
assert isinstance(v1, float) and v1 == 0.3, (type(v1), v1)
for fam in ("glimmer15", "nemochonk"):
    spec = model_state.ENGINE_FAMILIES[fam]
    assert spec["win_engine_rel"].endswith(".exe"), spec
    assert "-windows-" in spec["win_tuning_file"], spec
print("OK")
'@
        $oldEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $out = ($pyCode | & $pyExe - 2>&1)
        $pyRc = $LASTEXITCODE
        $ErrorActionPreference = $oldEap
        if ($pyRc -eq 0) {
            Ok "model_profiles float contract & model_state Windows paths verified (os.name=nt)"
        } else {
            Bad "Python contract check failed: $($out -join ' ')"
        }
        if ($RunPytest) {
            $oldEapP = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            $null = (& $pyExe -c "import pytest" 2>&1)
            $hasPytest = ($LASTEXITCODE -eq 0)
            $ErrorActionPreference = $oldEapP
            if (-not $hasPytest) {
                Warn "pytest not installed in $pyExe - skipping -RunPytest"
            } else {
                Push-Location $RepoRoot
                try {
                    $oldEapPt = $ErrorActionPreference
                    $ErrorActionPreference = "Continue"
                    & $pyExe -m pytest terminal/tests/terminal/test_doctor_silicon_preflight.py terminal/tests/terminal/test_setup_phase2.py tools/tests/test_rdna2_w8_sdot4.py tools/tests/test_rdna2_w8_sdot4_hsacos.py -q
                    $ptRc = $LASTEXITCODE
                    $ErrorActionPreference = $oldEapPt
                    if ($ptRc -eq 0) { Ok "pytest Issue #1 & HSACO suite passed" }
                    else { Bad "pytest Issue #1 & HSACO suite failed (exit $ptRc)" }
                } finally {
                    Pop-Location
                }
            }
        }
    } finally {
        $env:PYTHONPATH = $oldPyPath
    }
}

# 4. Clean-room zip install + upgrade-dedup test under stripped PATH
Write-Host "`n[4/4] Clean-room zip install test" -ForegroundColor Cyan
if (-not $ZipPath) {
    Ok "skipped (pass -ZipPath <bundle.zip> to test fresh install + table dedup)"
} elseif (-not (Test-Path -LiteralPath $ZipPath)) {
    Bad "zip not found: $ZipPath"
} else {
    $ZipPath = (Resolve-Path -LiteralPath $ZipPath).Path
    $zipName = [System.IO.Path]::GetFileName($ZipPath)
    $actualSha = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $sumsPath = Join-Path ([System.IO.Path]::GetDirectoryName($ZipPath)) "SHA256SUMS.txt"
    if (Test-Path -LiteralPath $sumsPath) {
        $sumLine = Get-Content -LiteralPath $sumsPath | Where-Object { $_ -match ("^\s*[0-9a-fA-F]{64}\s+\*?" + [regex]::Escape($zipName) + "\s*$") } | Select-Object -First 1
        if (-not $sumLine) {
            Bad "SHA256SUMS.txt has no entry for $zipName"
        } elseif ($sumLine -match "^([0-9a-fA-F]{64})\s+") {
            $expSha = $Matches[1].ToLowerInvariant()
            if ($expSha -eq $actualSha) { Ok "SHA256SUMS.txt matches $zipName ($actualSha)" }
            else { Bad "SHA256SUMS.txt mismatch for $zipName (expected $expSha, got $actualSha)" }
        } else {
            Bad "malformed SHA256SUMS.txt line: $sumLine"
        }
    } else {
        Warn "no SHA256SUMS.txt alongside $ZipPath"
    }

    if (-not $TempRoot) { $TempRoot = $env:TEMP }
    $WorkDir = Join-Path $TempRoot ("strata-win-verify-" + [Guid]::NewGuid().ToString("N"))
    $ExtractDir = Join-Path $WorkDir "artifact"
    $FakeRepo = Join-Path $WorkDir "repo"
    try {
        New-Item -ItemType Directory -Force -Path $ExtractDir | Out-Null
        New-Item -ItemType Directory -Force -Path (Join-Path $FakeRepo "terminal\tools\hip") | Out-Null
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $ExtractDir)

        $manifestPath = Join-Path $ExtractDir "manifest.json"
        if (-not (Test-Path -LiteralPath $manifestPath)) {
            Bad "zip missing manifest.json"
        } else {
            $m = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
            if ($m.files.Count -ne $m.file_count) {
                Bad "manifest.json file_count=$($m.file_count) != files.Count=$($m.files.Count)"
            } else {
                Ok "manifest.json valid (tag=$($m.tag), commit=$($m.git_commit), rocblas=$($m.rocblas_version), files=$($m.file_count))"
            }
            $reqArches = @("gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032")
            $gotArches = @($m.gpu_archs)
            $missArches = @($reqArches | Where-Object { $gotArches -notcontains $_ })
            if ($missArches.Count -gt 0) {
                Bad "manifest.json missing gpu_archs: $($missArches -join ', ')"
            } else {
                Ok "manifest.json lists all 6 RDNA1/2 architectures"
            }
        }

        $zipTables = Test-V2TablesInDir -DirPath (Join-Path $ExtractDir "tables") -Label "zip tables/"
        # Seed minimal fake repo + one 7-char duplicate table to verify install-prebuilt dedup
        Copy-Item -LiteralPath (Join-Path $RepoRoot "notstrata.ps1") -Destination (Join-Path $FakeRepo "notstrata.ps1") -Force
        Copy-Item -Path (Join-Path $TerminalDir "strata_control") -Destination (Join-Path $FakeRepo "terminal\strata_control") -Recurse -Force
        $seededName = $null
        if ($zipTables.Count -gt 0) {
            $sample = $zipTables[0]
            if ($sample.Name -match "cd3e9b12c61-dirty") {
                $seededName = $sample.Name -replace "cd3e9b12c61-dirty", "cd3e9b1-dirty"
            } else {
                $seededName = $sample.Name -replace "^(gfx\d+-rocblas-[^.]+(?:\.\d+)*\.)([0-9a-f]{7})[0-9a-f]*(-dirty)", "`$1`$2`$3"
            }
            if ($seededName -and $seededName -ne $sample.Name) {
                Copy-Item -LiteralPath $sample.Path -Destination (Join-Path $FakeRepo "terminal\tools\hip\$seededName") -Force
            } else {
                $seededName = $null
            }
        }

        $installer = Join-Path $ExtractDir "install-prebuilt.ps1"
        if (-not (Test-Path -LiteralPath $installer)) {
            Bad "zip missing install-prebuilt.ps1"
        } else {
            $oldPath = $env:PATH
            $oldTr = $env:NOTENSOR_THEROCK_ROOT
            $oldRh = $env:ROCM_HOME
            try {
                $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
                $env:NOTENSOR_THEROCK_ROOT = $null
                $env:ROCM_HOME = $null
                $oldEap = $ErrorActionPreference
                $ErrorActionPreference = "Continue"
                $instOut = & $ps5 -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $installer -RepoRoot $FakeRepo -ArtifactDir $ExtractDir 2>&1
                $instRc = $LASTEXITCODE
                $ErrorActionPreference = $oldEap
            } finally {
                $env:PATH = $oldPath
                $env:NOTENSOR_THEROCK_ROOT = $oldTr
                $env:ROCM_HOME = $oldRh
            }
            if ($instRc -ne 0) {
                Bad "clean-room PS 5.1 install-prebuilt.ps1 failed (exit $instRc): $($instOut | Select-Object -Last 6 | Out-String)"
            } else {
                Ok "clean-room PS 5.1 install-prebuilt.ps1 succeeded under stripped PATH"
                $instHip = Join-Path $FakeRepo "terminal\tools\hip"
                $null = Test-V2TablesInDir -DirPath $instHip -Label "installed tools/hip (dedup test)"
                if ($seededName) {
                    $outJoined = ($instOut -join "`n")
                    if ($outJoined -match "duplicate\(s\) skipped") {
                        Ok "upgrade dedup skipped duplicate table alongside seeded $seededName"
                    } else {
                        Bad "upgrade dedup did not report skipped duplicate for seeded $seededName"
                    }
                }
                $expectedBins = @(
                    "qwen4_lite_windows_build\strata-qwen4.exe",
                    "qwen4_lite_windows_build\tune_rocblas_v2.exe",
                    "flash_next_windows_build\strata-qwen38fn.exe",
                    "flash_next_windows_build\src\inkling2mini\strata-inkling2mini.exe",
                    "glimmer_windows_build\strata-glimmer15.exe",
                    "nemochonk_windows_build\strata-nemochonk.exe",
                    "vision_hip_windows_build\bin\strata-vision-hip.exe"
                )
                $missBins = 0
                foreach ($rel in $expectedBins) {
                    $ep = Join-Path (Join-Path $FakeRepo "terminal") $rel
                    $edir = Split-Path -Parent $ep
                    if (-not (Test-Path -LiteralPath $ep)) { Bad "missing installed exe: $rel"; $missBins++ }
                    elseif (-not (Test-Path -LiteralPath (Join-Path $edir "amdhip64_7.dll"))) { Bad "missing amdhip64_7.dll beside $rel"; $missBins++ }
                    elseif (-not (Test-Path -LiteralPath (Join-Path $edir "rocblas"))) { Bad "missing rocblas dir/junction beside $rel"; $missBins++ }
                }
                if ($missBins -eq 0) {
                    Ok "all 7 exes staged with amdhip64_7.dll and rocblas/"
                    # Verify every staged exe actually loads its side-by-side DLLs under stripped PATH
                    $badLoad = 0
                    $loaderFailCodes = @(-1073741515, -1073741511, -1073741701, -1073741819, 3221225781, 3221225785, 3221225595, 3221225477)
                    $oldPath2 = $env:PATH
                    $oldTr2 = $env:NOTENSOR_THEROCK_ROOT
                    $oldRh2 = $env:ROCM_HOME
                    try {
                        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
                        $env:NOTENSOR_THEROCK_ROOT = $null
                        $env:ROCM_HOME = $null
                        foreach ($rel in $expectedBins) {
                            $ep = Join-Path (Join-Path $FakeRepo "terminal") $rel
                            $oldEap2 = $ErrorActionPreference
                            $ErrorActionPreference = "Continue"
                            $null = (& $ep --help 2>&1)
                            $rc = $LASTEXITCODE
                            $ErrorActionPreference = $oldEap2
                            if ($loaderFailCodes -contains $rc) {
                                Bad "exe failed DLL/loader smoke under stripped PATH ($rel, exit=$rc)"
                                $badLoad++
                            }
                        }
                    } finally {
                        $env:PATH = $oldPath2
                        $env:NOTENSOR_THEROCK_ROOT = $oldTr2
                        $env:ROCM_HOME = $oldRh2
                    }
                    if ($badLoad -eq 0) {
                        Ok "all 7 exes passed stripped-PATH --help DLL-load smoke (0 loader/crash codes)"
                    }
                    if ($RunGpuSmoke) {
                        $tuner = Join-Path $FakeRepo "terminal\qwen4_lite_windows_build\tune_rocblas_v2.exe"
                        $oldEap3 = $ErrorActionPreference
                        $ErrorActionPreference = "Continue"
                        $tOut = (& $tuner --case 256,256,256,256 --paired-rounds 1 --l2-flush-mib 16 2>&1)
                        $tRc = $LASTEXITCODE
                        $ErrorActionPreference = $oldEap3
                        if ($tRc -ne 0) {
                            Bad "RunGpuSmoke: tune_rocblas_v2.exe GEMM smoke failed (exit=$tRc)"
                        } else {
                            Ok "RunGpuSmoke: tune_rocblas_v2.exe real GPU rocBLAS GEMM smoke passed (exit=0)"
                        }
                    }
                }
            }
        }
    } finally {
        if (-not $KeepTemp -and (Test-Path -LiteralPath $WorkDir)) {
            Get-ChildItem -LiteralPath $WorkDir -Recurse -Attributes ReparsePoint -ErrorAction SilentlyContinue | ForEach-Object {
                [System.IO.Directory]::Delete($_.FullName, $false)
            }
            Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
        } elseif ($KeepTemp) {
            Write-Host "  [keep] temp dir retained: $WorkDir"
        }
    }
}

Write-Host "`n=== VERIFY WINDOWS: $Pass ok, $Warn warn, $Fail fail ===" -ForegroundColor $(if ($Fail -eq 0) { "Green" } else { "Red" })
if ($Fail -ne 0) { exit 1 }
exit 0
