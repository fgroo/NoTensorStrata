# setup.ps1 - rustup-style one-command setup and build bootstrap for NoTensorStrata on Windows.
# Recommended invocation (bypasses PowerShell ExecutionPolicy automatically):
#   .\setup.cmd [-Interactive|-i] [-Yes|-y] [-Check] [-Build] [-NoBuild] [-Profile q4_lite|flash_next|glimmer|nemochonk|vision_hip|all]
#               [-Models|-Path DIR] [-Family NAME] [-InstallPrereqs] [-SkipMigrate] [-Offline] [-Plan] [-Pull] [-Help]
[CmdletBinding()]
param(
    [Alias("i")][switch]$Interactive,
    [Alias("y")][switch]$Yes,
    [Alias("CheckOnly")][switch]$Check,
    [switch]$Build,
    [switch]$NoBuild,
    [ValidateSet("q4_lite", "flash_next", "glimmer", "nemochonk", "vision_hip", "all")]
    [string]$Profile = "q4_lite",
    [Alias("Path")][string]$Models = "",
    [string]$Family = "",
    [switch]$InstallPrereqs,
    [switch]$EnableLargePages,
    [string]$PrebuiltZip = "",
    [switch]$SkipMigrate,
    [switch]$Offline,
    [switch]$Plan,
    [switch]$Pull,
    [switch]$NoPath,
    [Alias("h")][switch]$Help
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
$TerminalDir = Join-Path $RepoRoot "terminal"
# Respect NOTENSOR_STATE_DIR (dev tree defaults to %USERPROFILE%\.notensor-dev, release tree to %USERPROFILE%\.notensor, matching setup.sh)
if (-not $env:NOTENSOR_STATE_DIR) {
    if ($env:NOTENSOR_WIN) {
        $env:NOTENSOR_STATE_DIR = $env:NOTENSOR_WIN
    } elseif (Test-Path (Join-Path $RepoRoot "docs\dev-log")) {
        $env:NOTENSOR_STATE_DIR = Join-Path $HOME ".notensor-dev"
    } else {
        $env:NOTENSOR_STATE_DIR = Join-Path $HOME ".notensor"
    }
}
if (-not $env:NOTENSOR_WIN) { $env:NOTENSOR_WIN = $env:NOTENSOR_STATE_DIR }

function Show-Usage {
    @"
NoTensorStrata Windows Setup & Build (setup.cmd / setup.ps1)

Usage:
  .\setup.cmd                           Pre-flight, venv/TheRock check, optional build, backup-safe migration & setup
  .\setup.cmd -Check                    Pre-flight diagnostics only (no installs, no build, no state writes)
  .\setup.cmd -Interactive              Interactive setup wizard (prompts before building/applying)
  .\setup.cmd -Yes -Build               Unattended setup + build missing engine binary for -Profile
  .\setup.cmd -NoBuild -Path D:\Models  Configure model folder without compiling
  .\setup.cmd -Profile all -Build       Build all five Windows profiles (q4_lite, flash_next, glimmer, nemochonk, vision_hip)
  .\setup.cmd -InstallPrereqs           Opt-in winget install for missing CMake / Ninja / Git / VS 2022 Build Tools
  .\setup.cmd -SkipMigrate              Defer legacy/pre-v2 config migration
  .\setup.cmd -PrebuiltZip FILE.zip     Install verified prebuilt Windows engines + runtime (no compiler needed)
  .\setup.cmd -EnableLargePages         Grant Windows 2 MiB Large Pages privilege (SeLockMemoryPrivilege) via UAC
  .\setup.cmd -Family glimmer15         Configure a specific model family (q40, q38, ink, glimmer15, nemochonk, all)
  .\setup.cmd -NoPath                   Skip adding %USERPROFILE%\.local\bin\notstrata.cmd to User PATH
"@ | Write-Host
}

if ($Help) { Show-Usage; exit 0 }

function Find-VsWhere {
    foreach ($p in @(
        (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"),
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio\Installer\vswhere.exe")
    )) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

function Test-VsCppBuildTools {
    $vsw = Find-VsWhere
    if ($vsw) {
        $inst = & $vsw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($inst) {
            $bat = Join-Path ($inst | Select-Object -First 1) "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $bat) { return $bat }
        }
    }
    foreach ($pf in @(${env:ProgramFiles(x86)}, $env:ProgramFiles)) {
        if (-not $pf) { continue }
        foreach ($yr in @("18", "2022")) {
            foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise")) {
                $bat = Join-Path $pf "Microsoft Visual Studio\$yr\$ed\VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $bat) { return $bat }
            }
        }
    }
    return $null
}

function Find-PythonCandidate {
    foreach ($vc in @(
        (Join-Path $env:NOTENSOR_STATE_DIR ".venv\Scripts\python.exe"),
        "C:\notensor-windows\.venv\Scripts\python.exe",
        (Join-Path $TerminalDir ".venv\Scripts\python.exe"),
        (Join-Path $TerminalDir "python\python.exe")
    )) {
        if (Test-Path $vc) { return $vc }
    }
    foreach ($cmd in @("python", "py")) {
        $found = Get-Command $cmd -All -ErrorAction SilentlyContinue |
            Where-Object { $_.Source -and $_.Source -notlike "*\\Microsoft\\WindowsApps\\*" } |
            Select-Object -First 1
        if ($found) { return $found.Source }
    }
    return $null
}

function Detect-GpuArch {
    param([string]$PyExe)
    if ($PyExe) {
        try {
            $env:PYTHONPATH = $TerminalDir
            $out = & $PyExe -m strata_control.therock --repo-root $RepoRoot --host-gpus 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                $m = [regex]::Match(($out -join " "), "gfx\d{3,4}")
                if ($m.Success) { return $m.Value }
            }
        } catch {}
    }
    try {
        $cards = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match "AMD|Radeon" } |
            Select-Object -ExpandProperty Name
        foreach ($name in $cards) {
            if ($name -match "RX 6600|6650 XT|6700S|6800S|W6600") { return "gfx1032" }
            if ($name -match "RX 6[67]00M|6700 XT|6750 XT|6800M|6850M") { return "gfx1031" }
            if ($name -match "RX 6[89]\d0|W6[78]00|6800|6900|6950") { return "gfx1030" }
            if ($name -match "RX 5[5-7]00") { return "gfx1010" }
            if ($name -match "RX 7900") { return "gfx1100" }
            if ($name -match "RX 7[78]00") { return "gfx1101" }
            if ($name -match "RX 7600") { return "gfx1102" }
            if ($name -match "RX 9070") { return "gfx1201" }
        }
    } catch {}
    return ""
}

function Confirm-Action {
    param([string]$Prompt, [bool]$DefaultYes = $true)
    if ($Yes) { return $true }
    if (-not $Interactive) { return $false }
    if ([Console]::IsInputRedirected) { return $false }
    $suffix = if ($DefaultYes) { " [Y/n]: " } else { " [y/N]: " }
    $ans = (Read-Host ($Prompt + $suffix)).Trim().ToLowerInvariant()
    if (-not $ans) { return $DefaultYes }
    return ($ans -eq "y" -or $ans -eq "yes")
}

Write-Host "=== NoTensorStrata Windows Setup ===" -ForegroundColor Cyan
Write-Host "  Repo  : $RepoRoot"
Write-Host "  State : $env:NOTENSOR_STATE_DIR"

Write-Host ""
Write-Host "== Step 1/4 Pre-flight check ==" -ForegroundColor Cyan
$missingPrereqs = @()

$pyCand = Find-PythonCandidate
if ($pyCand) {
    $pyVer = & $pyCand -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}'); sys.exit(0 if sys.version_info >= (3,10) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  [ok]   Python $pyVer ($pyCand)" -ForegroundColor Green
    } else {
        Write-Host "  [miss] Python 3.10+ required (found $pyVer at $pyCand)" -ForegroundColor Yellow
        $missingPrereqs += @{ Name = "Python 3.12"; Id = "Python.Python.3.12"; Override = "" }
    }
} else {
    Write-Host "  [miss] Python 3.10+ not found" -ForegroundColor Yellow
    $missingPrereqs += @{ Name = "Python 3.12"; Id = "Python.Python.3.12"; Override = "" }
}

foreach ($spec in @(
    @{ Cmd = "cmake"; Name = "CMake"; Id = "Kitware.CMake"; Override = "" },
    @{ Cmd = "ninja"; Name = "Ninja"; Id = "Ninja-build.Ninja"; Override = "" },
    @{ Cmd = "git";   Name = "Git";   Id = "Git.Git"; Override = "" }
)) {
    if (Get-Command $spec.Cmd -ErrorAction SilentlyContinue) {
        Write-Host "  [ok]   $($spec.Name)" -ForegroundColor Green
    } else {
        Write-Host "  [miss] $($spec.Name) (winget install --id $($spec.Id) -e)" -ForegroundColor Yellow
        $missingPrereqs += $spec
    }
}

$vsBat = Test-VsCppBuildTools
if ($vsBat) {
    Write-Host "  [ok]   VS C++ Build Tools ($vsBat)" -ForegroundColor Green
} else {
    Write-Host "  [miss] VS C++ Build Tools (vswhere.exe found no VC.Tools.x86.x64 workload)" -ForegroundColor Yellow
    $missingPrereqs += @{
        Name = "VS 2022 Build Tools"
        Id = "Microsoft.VisualStudio.2022.BuildTools"
        Override = "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    }
}

try {
    $lp = (Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -ErrorAction SilentlyContinue).LongPathsEnabled
    if ($lp -eq 1) {
        Write-Host "  [ok]   Windows LongPathsEnabled=1" -ForegroundColor Green
    } else {
        Write-Host "  [warn] Windows LongPathsEnabled is not 1 (CMake/Ninja/TheRock can hit MAX_PATH)" -ForegroundColor Yellow
        Write-Host "         Admin PowerShell: Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1" -ForegroundColor DarkGray
    }
} catch {}
if ($RepoRoot.Length -gt 80) {
    Write-Host "  [warn] Repo path is $($RepoRoot.Length) chars (>80); shorter path recommended (e.g. C:\ns)" -ForegroundColor Yellow
}

try {
    $privText = (& whoami /priv 2>$null) -join "`n"
    if ($privText -match "SeLockMemoryPrivilege") {
        Write-Host "  [ok]   Large pages privilege active (SeLockMemoryPrivilege)" -ForegroundColor Green
    } else {
        Write-Host "  [warn] SeLockMemoryPrivilege not active in this shell (2 MB large pages disabled -> error 1314)" -ForegroundColor Yellow
        $lpScript = Join-Path $TerminalDir "tools\windows\enable-large-pages.ps1"
        if (-not $Check -and (Test-Path $lpScript) -and ($EnableLargePages -or ($Interactive -and (Confirm-Action "Grant Windows 2 MiB Large Pages privilege (SeLockMemoryPrivilege) via UAC now?" -DefaultYes $true)))) {
            Write-Host "  [paging] Launching enable-large-pages.ps1 (UAC prompt may appear) ..." -ForegroundColor Cyan
            $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
            $shExe = if ($pwshCmd) { $pwshCmd.Source } else { "powershell" }
            & $shExe -NoProfile -ExecutionPolicy Bypass -File $lpScript
            if ($LASTEXITCODE -eq 0) {
                Write-Host "  [ok]   Large pages policy updated. Sign out/reboot once, then run '.\notstrata.cmd <model> -Admin' for 2 MiB pages." -ForegroundColor Green
            } else {
                Write-Host "  [warn] enable-large-pages.ps1 exited with $LASTEXITCODE" -ForegroundColor Yellow
            }
        } elseif (-not $Check) {
            Write-Host "         Run '.\setup.cmd -EnableLargePages' (or '.\notstrata.cmd enable-large-pages') once, then launch '.\notstrata.cmd <model> -Admin'" -ForegroundColor DarkGray
        }
    }
} catch {}

$gpuArch = Detect-GpuArch -PyExe $pyCand
if ($gpuArch) {
    Write-Host "  [ok]   Detected AMD GPU arch: $gpuArch" -ForegroundColor Green
} else {
    Write-Host "  [warn] Could not auto-detect AMD GPU arch via therock/WMI (pass -Arch when building)" -ForegroundColor Yellow
}

if ($InstallPrereqs -and $missingPrereqs.Count -gt 0) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host "  [err]  winget not available; install prerequisites manually (see docs/WINDOWS.md)." -ForegroundColor Red
        exit 1
    }
    foreach ($mp in $missingPrereqs) {
        Write-Host "  [install] winget install --id $($mp.Id) ..." -ForegroundColor Cyan
        $wArgs = @("install", "--id", $mp.Id, "-e", "--accept-package-agreements", "--accept-source-agreements")
        if ($mp.Override) { $wArgs += @("--override", $mp.Override) }
        & winget @wArgs
        if ($LASTEXITCODE -ne 0) { Write-Host "  [warn] winget failed for $($mp.Name) (exit $LASTEXITCODE)" -ForegroundColor Yellow }
    }
    $mPath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $uPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:PATH = (@($mPath, $uPath) | Where-Object { $_ }) -join ";"
} elseif ($missingPrereqs.Count -gt 0 -and -not $Check) {
    Write-Host "  [note] Re-run with -InstallPrereqs to install missing tools via winget." -ForegroundColor DarkGray
}

if ($Check) {
    $env:PYTHONPATH = $TerminalDir
    $trCheckOk = $false
    if ($env:NOTENSOR_THEROCK_ROOT -and (Test-Path $env:NOTENSOR_THEROCK_ROOT)) {
        Write-Host "  [ok]   TheRock root (NOTENSOR_THEROCK_ROOT): $env:NOTENSOR_THEROCK_ROOT" -ForegroundColor Green
        $trCheckOk = $true
    } elseif ($pyCand) {
        try {
            $trRaw = & $pyCand -m strata_control.therock --repo-root $RepoRoot --json 2>$null
            if ($LASTEXITCODE -eq 0 -and $trRaw) {
                $trObj = $trRaw | ConvertFrom-Json
                if ($trObj.stack -and $trObj.stack.root) {
                    Write-Host "  [ok]   TheRock stack: $($trObj.stack.root)" -ForegroundColor Green
                    $trCheckOk = $true
                }
            }
        } catch {}
    }
    if (-not $trCheckOk) {
        $wArch = if ($gpuArch) { $gpuArch } else { "<gfx-arch>" }
        Write-Host "  [miss] TheRock / ROCm stack not found (set NOTENSOR_THEROCK_ROOT or install wheel):" -ForegroundColor Yellow
        Write-Host "         pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ `"rocm[libraries,devel,device-$wArch]`"" -ForegroundColor DarkGray
    }
    Write-Host ""
    Write-Host "Check complete (no changes made)." -ForegroundColor Cyan
    exit $(if ($missingPrereqs.Count -gt 0 -or -not $trCheckOk) { 1 } else { 0 })
}

function Install-WindowsPathShim {
    if ($Check -or $Plan -or $NoPath) { return }
    $shimDir = Join-Path $env:USERPROFILE ".local\bin"
    New-Item -ItemType Directory -Force -Path $shimDir | Out-Null
    $isDev = Test-Path (Join-Path $RepoRoot "docs\dev-log")
    if ($isDev) {
        $shimName = "notstratadev.cmd"
        $shimBody = "@echo off`r`nif not defined NOTENSOR_STATE_DIR set `"NOTENSOR_STATE_DIR=%USERPROFILE%\.notensor-dev`"`r`ncall `"$RepoRoot\notstrata.cmd`" %*`r`n"
    } else {
        $shimName = "notstrata.cmd"
        $shimBody = "@echo off`r`ncall `"$RepoRoot\notstrata.cmd`" %*`r`n"
    }
    $shimPath = Join-Path $shimDir $shimName
    [System.IO.File]::WriteAllText($shimPath, $shimBody, (New-Object System.Text.UTF8Encoding($false)))
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $entries = @()
    if ($userPath) {
        $entries = $userPath -split ";" | Where-Object { $_ -and $_.Trim() }
    }
    $normShim = $shimDir.TrimEnd("\").ToLowerInvariant()
    $present = $false
    foreach ($e in $entries) {
        if ($e.Trim().TrimEnd("\").ToLowerInvariant() -eq $normShim) { $present = $true; break }
    }
    if (-not $present) {
        $newPath = (@($entries) + $shimDir) -join ";"
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    }
    if (-not (($env:PATH -split ";") | Where-Object { $_.Trim().TrimEnd("\").ToLowerInvariant() -eq $normShim })) {
        $env:PATH = "$shimDir;$env:PATH"
    }
    Write-Host "  [ok]   installed $shimPath and ensured $shimDir is on User PATH (run '$($shimName.Replace('.cmd',''))' from any new terminal)" -ForegroundColor Green
}

Install-WindowsPathShim

if ($PrebuiltZip) {
    if (-not (Test-Path -LiteralPath $PrebuiltZip)) {
        throw "Prebuilt archive not found: $PrebuiltZip"
    }
    Write-Host ""
    Write-Host "== Installing prebuilt Windows release artifact ==" -ForegroundColor Cyan
    $tmpArt = Join-Path (Join-Path $env:NOTENSOR_STATE_DIR "tmp") ("strata-prebuilt-unpack-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpArt | Out-Null
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::ExtractToDirectory((Resolve-Path -LiteralPath $PrebuiltZip).Path, $tmpArt)
        $instScript = Join-Path $tmpArt "install-prebuilt.ps1"
        if (-not (Test-Path -LiteralPath $instScript)) {
            $instScript = Join-Path $TerminalDir "tools\windows\install-prebuilt.ps1"
        }
        $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
        $shExe = if ($pwshCmd) { $pwshCmd.Source } else { "powershell" }
        & $shExe -NoProfile -ExecutionPolicy Bypass -File $instScript -ArtifactDir $tmpArt -RepoRoot $RepoRoot
        if ($LASTEXITCODE -ne 0) { throw "Prebuilt installation failed (exit $LASTEXITCODE)" }
    } finally {
        if (Test-Path -LiteralPath $tmpArt) {
            Remove-Item -LiteralPath $tmpArt -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host ""
Write-Host "== Step 2/4 Python venv & TheRock check ==" -ForegroundColor Cyan
$venvDir = if (Test-Path (Join-Path $env:NOTENSOR_STATE_DIR ".venv\Scripts\python.exe")) {
    Join-Path $env:NOTENSOR_STATE_DIR ".venv"
} elseif (Test-Path "C:\notensor-windows\.venv\Scripts\python.exe") {
    Write-Warning "Using legacy venv at C:\notensor-windows\.venv (deprecated; see docs/guides/UPDATE.md)"
    "C:\notensor-windows\.venv"
} elseif (Test-Path (Join-Path $TerminalDir ".venv\Scripts\python.exe")) {
    Join-Path $TerminalDir ".venv"
} else {
    Join-Path $TerminalDir ".venv"
}
$venvPy = Join-Path $venvDir "Scripts\python.exe"
$bundledPy = Join-Path $TerminalDir "python\python.exe"
if (-not (Test-Path $venvPy) -and (Test-Path $bundledPy)) {
    $venvPy = $bundledPy
} elseif (-not (Test-Path $venvPy)) {
    if (-not $pyCand) { throw "Python 3.10+ is required to create $venvDir" }
    Write-Host "  Creating virtual environment at $venvDir ..."
    & $pyCand -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create venv at $venvDir" }
}

$reqFile = Join-Path $TerminalDir "requirements.txt"
if (Test-Path $reqFile) {
    & $venvPy -c "import jinja2, yaml, regex, psutil, requests, numpy, PIL" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  Installing Python runtime packages from terminal\requirements.txt ..."
        & $venvPy -m pip install --disable-pip-version-check -r $reqFile
        if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements.txt failed" }
    } else {
        Write-Host "  [ok]   Python runtime packages present" -ForegroundColor Green
    }
}

$env:PYTHONPATH = $TerminalDir
$therockFound = $false
try {
    $trRaw = & $venvPy -m strata_control.therock --repo-root $RepoRoot --json 2>$null
    if ($LASTEXITCODE -eq 0 -and $trRaw) {
        $trObj = $trRaw | ConvertFrom-Json
        if ($trObj.stack -and $trObj.stack.root) {
            $therockFound = $true
            Write-Host "  [ok]   TheRock stack: $($trObj.stack.root)" -ForegroundColor Green
        }
    }
} catch {}

if (-not $therockFound) {
    $wheelArch = if ($gpuArch) { $gpuArch } else { "<gfx-arch>" }
    $pipCmd = "pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ `"rocm[libraries,devel,device-$wheelArch]`""
    Write-Host "  [miss] No TheRock stack found." -ForegroundColor Yellow
    Write-Host "         Matching install command for your GPU ($wheelArch):" -ForegroundColor Yellow
    Write-Host "           $pipCmd" -ForegroundColor White
    if ($gpuArch -and ($InstallPrereqs -or (Confirm-Action "Install TheRock wheel for $gpuArch into $venvDir now?" -DefaultYes $false))) {
        & $venvPy -m pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-$gpuArch]"
        if ($LASTEXITCODE -eq 0) { $therockFound = $true }
    }
}

Write-Host ""
Write-Host "== Step 3/4 Windows engine binaries ==" -ForegroundColor Cyan
function Resolve-FirstExe {
    param([string[]]$Candidates)
    foreach ($c in $Candidates) {
        if (Test-Path $c) { return $c }
    }
    return $Candidates[0]
}
$profMap = @{
    q4_lite    = @((Join-Path $TerminalDir "qwen4_lite_windows_build\strata-qwen4.exe"), (Join-Path $TerminalDir "qwen4_lite_windows_build\strata.exe"))
    flash_next = @((Join-Path $TerminalDir "flash_next_windows_build\strata-qwen38fn.exe"), (Join-Path $TerminalDir "flash_next_windows_build\strata.exe"))
    glimmer    = @((Join-Path $TerminalDir "glimmer_windows_build\strata-glimmer15.exe"), (Join-Path $TerminalDir "glimmer_windows_build\strata-glimmer.exe"))
    nemochonk  = @((Join-Path $TerminalDir "nemochonk_windows_build\strata-nemochonk.exe"))
    vision_hip = @((Join-Path $TerminalDir "vision_hip_windows_build\bin\strata-vision-hip.exe"))
}
$selectedProfiles = if ($Profile -eq "all") { @("q4_lite", "flash_next", "glimmer", "nemochonk", "vision_hip") } else { @($Profile) }
$missingProfiles = @()
foreach ($p in $selectedProfiles) {
    $exe = Resolve-FirstExe $profMap[$p]
    if (Test-Path $exe) {
        Write-Host "  [ok]   $p ($exe)" -ForegroundColor Green
    } else {
        Write-Host "  [miss] $p ($exe)" -ForegroundColor Yellow
        $missingProfiles += $p
    }
}

if ($missingProfiles.Count -gt 0) {
    if ($NoBuild) {
        Write-Host "  Skipping build (-NoBuild)." -ForegroundColor DarkGray
    } elseif ($Build -or (Confirm-Action "Build missing profile(s) ($($missingProfiles -join ', ')) now?" -DefaultYes $true)) {
        $buildScript = Join-Path $TerminalDir "tools\windows\build-windows.ps1"
        foreach ($mp in $missingProfiles) {
            $bArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $buildScript, "-Profile", $mp)
            if ($gpuArch) { $bArgs += @("-Arch", $gpuArch) }
            $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
            $shExe = if ($pwshCmd) { $pwshCmd.Source } else { "powershell" }
            & $shExe @bArgs
            if ($LASTEXITCODE -ne 0) { throw "Build failed for $mp (exit $LASTEXITCODE)" }
        }
    } else {
        Write-Host "  Build skipped. Build later with: .\setup.cmd -Build -Profile $Profile" -ForegroundColor DarkGray
    }
}

Write-Host ""
Write-Host "== Step 4/4 Setup, migration & diagnostics ==" -ForegroundColor Cyan
$setupArgs = @("-m", "strata_control.setup_cli")
$effFamily = if ($Family) { $Family } else { "all" }
$setupArgs += @("--family", $effFamily)
if ($Models) { $setupArgs += @("--models", $Models) }
if ($Interactive -and -not $Yes) { $setupArgs += "--interactive" }
if ($Yes) { $setupArgs += "--yes" }
if ($Offline) { $setupArgs += "--offline" }
if ($Plan) { $setupArgs += "--plan" }
if ($Pull) { $setupArgs += "--pull" }
if ($SkipMigrate) { $setupArgs += "--skip-migrate" }

& $venvPy @setupArgs
if ($LASTEXITCODE -ne 0) { Write-Host "  [warn] setup_cli exited with $LASTEXITCODE" -ForegroundColor Yellow }

if (-not $Plan) {
    $winModels = if ($Models) { $Models } elseif ($env:NOTENSOR_MODELS) { $env:NOTENSOR_MODELS } else { "" }
    if (-not $winModels) {
        $q4Prefs = Join-Path $env:NOTENSOR_STATE_DIR "q40-setup.json"
        if (Test-Path $q4Prefs) {
            try {
                $pfObj = Get-Content $q4Prefs -Raw | ConvertFrom-Json
                if ($pfObj.pack_dir) { $winModels = (Resolve-Path (Join-Path $pfObj.pack_dir "..\..\..")).Path }
            } catch {}
        }
    }
    if ($winModels) {
        $famArg = @("--family", $effFamily)
        $modelRoots = $winModels -split ";" | Where-Object { $_ }
        Write-Host "  Generating hardware-tuned Windows serve configs ($effFamily) ..." -ForegroundColor Cyan
        & $venvPy -m strata_control.windows_configs --models @modelRoots --out-dir $env:NOTENSOR_STATE_DIR @famArg
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  [warn] windows_configs exited with $LASTEXITCODE" -ForegroundColor Yellow
        }
    }
}

$docArgs = @("-m", "strata_control.doctor_cli")
if ($Family) { $docArgs += $Family }
& $venvPy @docArgs
if ($LASTEXITCODE -ne 0) { Write-Host "  [note] doctor reported warnings/missing items above." -ForegroundColor DarkGray }
