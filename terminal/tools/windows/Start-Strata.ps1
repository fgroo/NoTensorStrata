# Start-Strata.ps1 - Zero-flag interactive launcher for non-CLI Windows users.
# Invoke by double-clicking Start-Strata.cmd (bypasses ExecutionPolicy, prefers pwsh 7+).
param(
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 23420,
    [switch]$StatusOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$TerminalDir = Join-Path $RepoRoot "terminal"
$NotStrataCmd = Join-Path $RepoRoot "notstrata.cmd"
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

$Presets = @(
    @{ Key = "1"; Label = "Qwen4 256K";         Mode = "q40";            Config = "q40-windows.json" }
    @{ Key = "2"; Label = "Qwen4 512K";         Mode = "q40-512k";       Config = "q40-512k-windows.json" }
    @{ Key = "3"; Label = "Qwen4 1M";           Mode = "q40-1m";         Config = "q40-1m-windows.json" }
    @{ Key = "4"; Label = "Glimmer 1.5 32K";    Mode = "glimmer15";      Config = "glimmer15-windows.json" }
    @{ Key = "5"; Label = "Glimmer 1.5 128K";   Mode = "glimmer15-128k"; Config = "glimmer15-128k-windows.json" }
    @{ Key = "6"; Label = "NemoChonk 128K";     Mode = "nemochonk";      Config = "nemochonk-windows.json" }
    @{ Key = "7"; Label = "NemoChonk 512K";     Mode = "nemochonk-512k"; Config = "nemochonk-512k-windows.json" }
    @{ Key = "8"; Label = "NemoChonk 1M";       Mode = "nemochonk-1m";   Config = "nemochonk-1m-windows.json" }
    @{ Key = "9"; Label = "Inkling-2-Mini";     Mode = "inkling2mini";            Config = "ink-windows.json" }
    @{ Key = "0"; Label = "Qwen3.8 Flash-Next"; Mode = "q38";            Config = "q38-windows.json" }
)

function Find-StrataPython {
    $venv = Join-Path $env:NOTENSOR_STATE_DIR ".venv"
    $legacyVenv = "C:\notensor-windows\.venv"
    if (Test-Path "$venv\Scripts\Activate.ps1") {
        . "$venv\Scripts\Activate.ps1"
    } elseif (Test-Path "$legacyVenv\Scripts\Activate.ps1") {
        Write-Warning "Using legacy venv at $legacyVenv (deprecated; see docs/guides/UPDATE.md)"
        . "$legacyVenv\Scripts\Activate.ps1"
    }
    $env:PYTHONPATH = if ($env:PYTHONPATH) { "$TerminalDir;$env:PYTHONPATH" } else { $TerminalDir }
    $py = Get-Command python -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -and $_.Source -notlike "*\Microsoft\WindowsApps\*" } |
        Select-Object -First 1
    if ($py) { return $py.Source }
    return $null
}

function Get-SchedulerStatus {
    param([string]$PyExe)
    if (-not $PyExe) { return $null }
    try {
        $raw = & $PyExe -m strata_control.windows_scheduler --json 2>$null
        if ($LASTEXITCODE -eq 0 -and $raw) {
            return ($raw | ConvertFrom-Json)
        }
    } catch {}
    return $null
}

function Get-LargePagesValue {
    param($Report)
    if (-not $Report -or -not $Report.checks) { return "unknown" }
    $lp = $Report.checks | Where-Object { $_.id -eq "large_pages" } | Select-Object -First 1
    if ($lp -and $lp.value) { return [string]$lp.value }
    return "unknown"
}

function Show-MenuHeader {
    param($Report)
    Write-Host "=================================================================" -ForegroundColor Cyan
    Write-Host "  NoTensorStrata Windows Launcher (http://${ListenHost}:${Port}/v1)" -ForegroundColor Cyan
    Write-Host "  Configs dir: $env:NOTENSOR_STATE_DIR" -ForegroundColor DarkGray
    Write-Host "=================================================================" -ForegroundColor Cyan
    if ($Report) {
        $summaryColor = if ($Report.counts -and $Report.counts.warn -gt 0) { "Yellow" } else { "Green" }
        Write-Host ("Scheduler hygiene: {0}" -f $Report.summary) -ForegroundColor $summaryColor
        foreach ($chk in @($Report.checks)) {
            if ($chk.status -eq "warn") {
                Write-Host ("  [warn] {0}: {1}" -f $chk.id, $chk.summary) -ForegroundColor Yellow
            } elseif ($chk.id -eq "large_pages" -and $chk.value -eq "present_disabled") {
                Write-Host ("  [info] {0}: {1}" -f $chk.id, $chk.summary) -ForegroundColor Cyan
            }
        }
    } else {
        Write-Host "Scheduler hygiene: unavailable (Python not detected or skipped)" -ForegroundColor DarkGray
    }
    Write-Host ""
    Write-Host "Models:" -ForegroundColor White
    foreach ($p in $Presets) {
        $cfgPath = Join-Path $env:NOTENSOR_STATE_DIR $p.Config
        $tag = if (Test-Path $cfgPath) { "[ready]" } else { "[no config]" }
        $color = if (Test-Path $cfgPath) { "Green" } else { "DarkGray" }
        Write-Host ("  [{0}] {1,-20} {2}" -f $p.Key, $p.Label, $tag) -ForegroundColor $color
    }
    Write-Host ""
    Write-Host "Maintenance:" -ForegroundColor White
    Write-Host "  [S] Scheduler & Doctor Check"
    Write-Host "  [L] Enable Large Pages (Admin)"
    Write-Host "  [X] Stop Running Engine"
    Write-Host "  [Q] Quit"
    Write-Host ""
}

function Invoke-NotStrata {
    param([string[]]$CmdArgs)
    if (-not (Test-Path $NotStrataCmd)) {
        throw "notstrata.cmd not found at $NotStrataCmd"
    }
    & $NotStrataCmd @CmdArgs
    return $LASTEXITCODE
}

function Wait-ForEnter {
    param([string]$Message = "Press Enter to return to the menu")
    Write-Host ""
    [void](Read-Host $Message)
}

function Invoke-ModelLaunch {
    param(
        [hashtable]$Preset,
        $Report
    )
    $cfgPath = Join-Path $env:NOTENSOR_STATE_DIR $Preset.Config
    if (-not (Test-Path $cfgPath)) {
        Write-Host ("[warn] Missing config: {0}" -f $cfgPath) -ForegroundColor Yellow
        Write-Host "Generate configs with: .\notstrata.cmd emit-configs -Models D:\models" -ForegroundColor Yellow
        Wait-ForEnter
        return
    }
    $launchArgs = @($Preset.Mode, "-ListenHost", $ListenHost, "-Port", "$Port")
    $lpVal = Get-LargePagesValue -Report $Report
    if ($lpVal -eq "present_disabled") {
        $ans = Read-Host "SeLockMemoryPrivilege is present but unelevated. Relaunch elevated (-Admin) for 2 MiB large pages? [Y/n]"
        if (-not $ans -or $ans -match "^[Yy]") {
            $launchArgs += "-Admin"
        }
    } elseif ($lpVal -eq "absent") {
        Write-Host "[hint] 2 MiB large pages are not granted yet; choose [L] Enable Large Pages (Admin) for best CPU-miss speed." -ForegroundColor Yellow
    }
    Write-Host ("Launching {0} via notstrata.cmd {1}..." -f $Preset.Label, ($launchArgs -join " ")) -ForegroundColor Cyan
    $rc = Invoke-NotStrata -CmdArgs $launchArgs
    if ($rc -ne 0) {
        Write-Host ("[error] {0} exited with code {1}." -f $Preset.Label, $rc) -ForegroundColor Red
        Wait-ForEnter
    }
}

$PyExe = Find-StrataPython
if ($StatusOnly) {
    $report = Get-SchedulerStatus -PyExe $PyExe
    Show-MenuHeader -Report $report
    exit 0
}

while ($true) {
    Clear-Host
    $report = Get-SchedulerStatus -PyExe $PyExe
    Show-MenuHeader -Report $report
    $choice = (Read-Host "Select an option").Trim().ToUpperInvariant()

    if ($choice -eq "Q") {
        Write-Host "Exiting NoTensorStrata launcher." -ForegroundColor DarkGray
        exit 0
    }
    if ($choice -eq "S") {
        if ($PyExe) {
            & $PyExe -m strata_control.windows_scheduler
            & $PyExe -m strata_control.windows_wddm_doctor
        } else {
            Write-Host "[warn] Python not found; cannot run windows_scheduler." -ForegroundColor Yellow
        }
        Write-Host ""
        $modelsRoot = ""
        if ($env:NOTENSOR_MODELS) {
            $modelsRoot = ($env:NOTENSOR_MODELS -split ";" | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1)
        }
        if (-not $modelsRoot) {
            $modelsRoot = (Read-Host "Models root for doctor check (Enter to skip model-file checks)").Trim()
        }
        if ($modelsRoot) {
            [void](Invoke-NotStrata -CmdArgs @("doctor", "--models", $modelsRoot, "--windows-scheduler"))
        } else {
            Write-Host "Skipped doctor --models check (set NOTENSOR_MODELS to run automatically)." -ForegroundColor DarkGray
        }
        Wait-ForEnter
        continue
    }
    if ($choice -eq "L") {
        $rc = Invoke-NotStrata -CmdArgs @("enable-large-pages")
        if ($rc -ne 0) {
            Write-Host ("[warn] enable-large-pages exited with code {0}." -f $rc) -ForegroundColor Yellow
        }
        Wait-ForEnter
        continue
    }
    if ($choice -eq "X") {
        [void](Invoke-NotStrata -CmdArgs @("stop"))
        Wait-ForEnter
        continue
    }

    $selected = $Presets | Where-Object { $_.Key -eq $choice } | Select-Object -First 1
    if ($selected) {
        Invoke-ModelLaunch -Preset $selected -Report $report
        continue
    }
    Write-Host ("Unknown option '{0}'. Choose 0-9, S, L, X, or Q." -f $choice) -ForegroundColor Yellow
    Wait-ForEnter
}
