# notstrata.ps1 - Unified Windows launcher matching Linux `notstrata <mode>`.
# Invoke via .\notstrata.cmd <command> (bypasses ExecutionPolicy and prefers pwsh 7+).
param(
    [Parameter(Position = 0)]
    [string]$Mode = "help",
    [string]$ListenHost = "127.0.0.1",
    [Alias("p")][int]$Port = 23420,
    [string[]]$Models = @(),
    [string]$Config = "",
    [Alias("Elevate")][switch]$Admin,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
$TerminalDir = Join-Path $RepoRoot "terminal"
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

function Activate-StrataPython {
    $venv = Join-Path $env:NOTENSOR_STATE_DIR ".venv"
    $legacyVenv = "C:\notensor-windows\.venv"
    if (Test-Path "$venv\Scripts\Activate.ps1") {
        . "$venv\Scripts\Activate.ps1"
    } elseif (Test-Path (Join-Path $TerminalDir ".venv\Scripts\Activate.ps1")) {
        . (Join-Path $TerminalDir ".venv\Scripts\Activate.ps1")
    } elseif (Test-Path "$legacyVenv\Scripts\Activate.ps1") {
        Write-Warning "Using legacy venv at $legacyVenv (deprecated; move/recreate under $env:NOTENSOR_STATE_DIR\.venv - see docs/guides/UPDATE.md)"
        . "$legacyVenv\Scripts\Activate.ps1"
    }
    $env:PYTHONPATH = if ($env:PYTHONPATH) { "$TerminalDir;$env:PYTHONPATH" } else { $TerminalDir }
    $py = Get-Command python -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -and $_.Source -notlike "*\Microsoft\WindowsApps\*" } |
        Select-Object -First 1
    if (-not $py) { throw "Python 3.10+ not found (activate venv or install Python)" }
    return $py.Source
}

function Ensure-TheRockPath {
    param([string]$PyExe)
    if ($env:NOTENSOR_THEROCK_ROOT -and (Test-Path $env:NOTENSOR_THEROCK_ROOT)) {
        $root = (Resolve-Path $env:NOTENSOR_THEROCK_ROOT).Path
    } else {
        $root = ""
        try {
            $raw = & $PyExe -m strata_control.therock --repo-root $RepoRoot --json 2>$null
            if ($LASTEXITCODE -eq 0 -and $raw) {
                $obj = $raw | ConvertFrom-Json
                if ($obj.stack -and $obj.stack.root) { $root = $obj.stack.root }
            }
        } catch {}
    }
    if ($root) {
        $env:ROCM_HOME = $root
        $env:HIP_PATH = $root
        $env:PATH = "$(Join-Path $root 'bin');$env:PATH"
    }
}

$m = $Mode.ToLowerInvariant()
switch ($m) {
    { $_ -in @("help", "-h", "--help") } {
        @"
NoTensorStrata Windows Launcher (notstrata.cmd / notstrata.ps1)

Serve models (default http://127.0.0.1:23420/v1):
  .\notstrata.cmd q40                 Qwen4-35B-A3B (256K, DFlash2, nvfp4 KV, 2048 MiB reserve)
  .\notstrata.cmd q40-512k            Qwen4-35B-A3B (512K)
  .\notstrata.cmd q40-1m              Qwen4-35B-A3B (1M, KV streaming)
  .\notstrata.cmd glimmer15           Muse-Glimmer-1.5-30B (32K, BF16 MMVF + windows-glimmer.txt)
  .\notstrata.cmd glimmer15-128k      Muse-Glimmer-1.5-30B (128K)
  .\notstrata.cmd nemochonk           NemoChonk-Nano-95B-A7B (128K, STRATA_NEMOCHONK_RDNA2_HHS=1 + windows-nemochonk.txt)
  .\notstrata.cmd nemochonk-512k      NemoChonk-Nano-95B-A7B (512K)
  .\notstrata.cmd nemochonk-1m        NemoChonk-Nano-95B-A7B (1M)
  .\notstrata.cmd ink                 Inkling-2-Mini (64K, windows-inkling.txt)
  .\notstrata.cmd q38 | q38fn         Qwen3.8-Flash-Next (140K, windows.txt + vision)

Tools:
  .\notstrata.cmd emit-configs -Models D:\models[,E:\models]   Generate optimal *-windows.json for all found models
  .\notstrata.cmd pack [-Models D:\models]                      Build qwen38fn-iq1s pack from Flash-Next shard 1
  .\notstrata.cmd setup [args]                                  Run setup.ps1
  .\notstrata.cmd doctor [family]                               Run silicon & config pre-flight checks
  .\notstrata.cmd install-prebuilt [-ArtifactDir DIR]           Install verified prebuilt engines + runtime (no build)
  .\notstrata.cmd package-artifacts [-Tag VER] [-OutDir DIR]    Package deduplicated Windows prebuilt release zip
  .\notstrata.cmd enable-large-pages | paging                   Grant SeLockMemoryPrivilege (2 MiB pages) via UAC
  .\notstrata.cmd <model> -Admin                                Relaunch elevated so Windows grants 2 MiB large pages
  .\notstrata.cmd stop                                          Stop running strata*.exe / serve.server processes
"@ | Write-Host
        exit 0
    }
    "setup" {
        & (Join-Path $RepoRoot "setup.ps1") @ExtraArgs
        exit $LASTEXITCODE
    }
    "doctor" {
        $py = Activate-StrataPython
        $docArgs = @()
        if ($Models.Count -gt 1) { Write-Warning "doctor_cli checks one --models path at a time; using $($Models[0])" }
        if ($Models.Count -gt 0) { $docArgs += @("--models", $Models[0]) }
        if ($ExtraArgs) { $docArgs += $ExtraArgs }
        & $py -m strata_control.doctor_cli @docArgs
        exit $LASTEXITCODE
    }
    "pack" {
        $py = Activate-StrataPython
        $mRoots = @()
        if ($Models.Count -gt 0) { $mRoots = $Models }
        elseif ($env:NOTENSOR_MODELS) { $mRoots = $env:NOTENSOR_MODELS -split ";" | Where-Object { $_ } }
        if ($mRoots.Count -eq 0) { throw "Pass -Models <dir1> [dir2 ...] or set NOTENSOR_MODELS" }
        $shard = $null
        foreach ($mr in $mRoots) {
            $cand = Get-ChildItem -Path (Join-Path $mr "qwen3.8-flash-next") -Filter "Qwen3.8-Flash-Next-*-00001-of-*.gguf" -ErrorAction SilentlyContinue |
                Where-Object { $_.Length -gt 0 } | Select-Object -First 1
            if ($cand) { $shard = $cand.FullName; break }
        }
        if (-not $shard) { throw "Could not find non-empty Qwen3.8-Flash-Next-*-00001-of-*.gguf under: $($mRoots -join ', ')" }
        $outPack = Join-Path $env:NOTENSOR_STATE_DIR "pack\qwen38fn-iq1s"
        New-Item -ItemType Directory -Force -Path (Split-Path $outPack) | Out-Null
        $ggufPy = Join-Path $TerminalDir "flash_next_windows_build\_deps\strata_llamacpp-src\gguf-py"
        if (Test-Path $ggufPy) { $env:STRATA_GGUF_PY = $ggufPy }
        Write-Host "notstrata pack: $shard -> $outPack" -ForegroundColor Cyan
        & $py (Join-Path $TerminalDir "tools\iq_pack.py") --gguf $shard --out $outPack --compat-bf16 @ExtraArgs
        exit $LASTEXITCODE
    }
    "emit-configs" {
        $py = Activate-StrataPython
        $mArgs = @()
        if ($Models.Count -gt 0) { $mArgs = $Models }
        elseif ($env:NOTENSOR_MODELS) { $mArgs = $env:NOTENSOR_MODELS -split ";" | Where-Object { $_ } }
        if ($mArgs.Count -eq 0) { throw "Pass -Models <dir1> [dir2 ...] or set NOTENSOR_MODELS" }
        & $py -m strata_control.windows_configs --models @mArgs --out-dir $env:NOTENSOR_STATE_DIR @ExtraArgs
        exit $LASTEXITCODE
    }
    { $_ -in @("enable-large-pages", "paging") } {
        $lpScript = Join-Path $TerminalDir "tools\windows\enable-large-pages.ps1"
        $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
        $shExe = if ($pwshCmd) { $pwshCmd.Source } else { "powershell" }
        & $shExe -NoProfile -ExecutionPolicy Bypass -File $lpScript @ExtraArgs
        exit $LASTEXITCODE
    }
    "install-prebuilt" {
        $instScript = Join-Path $TerminalDir "tools\windows\install-prebuilt.ps1"
        $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
        $shExe = if ($pwshCmd) { $pwshCmd.Source } else { "powershell" }
        & $shExe -NoProfile -ExecutionPolicy Bypass -File $instScript -RepoRoot $RepoRoot @ExtraArgs
        exit $LASTEXITCODE
    }
    "package-artifacts" {
        $pkgScript = Join-Path $TerminalDir "tools\windows\package-artifacts.ps1"
        $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
        $shExe = if ($pwshCmd) { $pwshCmd.Source } else { "powershell" }
        & $shExe -NoProfile -ExecutionPolicy Bypass -File $pkgScript -RepoRoot $RepoRoot @ExtraArgs
        exit $LASTEXITCODE
    }
    "stop" {
        Get-Process strata* -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match "^python" -and $_.CommandLine -match "serve\.server" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Write-Host "notstrata: stopped running strata / serve.server processes." -ForegroundColor Green
        exit 0
    }
    default {
        if ($m -eq "q38fn") { $m = "q38" }
        $valid = @(
            "q40", "q40-512k", "q40-1m",
            "glimmer15", "glimmer15-128k",
            "nemochonk", "nemochonk-512k", "nemochonk-1m",
            "ink", "q38"
        )
        if ($m -notin $valid) {
            throw "Unknown mode '$Mode'. Run '.\notstrata.cmd help' for valid commands."
        }
        $py = Activate-StrataPython
        Ensure-TheRockPath -PyExe $py
        $cfgPath = if ($Config) {
            $Config
        } else {
            $cand = Join-Path $env:NOTENSOR_STATE_DIR "$m-windows.json"
            $legacy = "C:\notensor-windows\$m-windows.json"
            if ((-not (Test-Path $cand)) -and (Test-Path $legacy)) {
                Write-Warning "Using legacy config $legacy (deprecated; migrate to $env:NOTENSOR_STATE_DIR - see docs/guides/UPDATE.md)"
                $legacy
            } else {
                $cand
            }
        }
        if (-not (Test-Path $cfgPath)) {
            throw "Config not found: $cfgPath. Generate configs with: .\notstrata.cmd emit-configs -Models <models-dir>"
        }
        $id = [System.Security.Principal.WindowsIdentity]::GetCurrent()
        $isAdmin = (New-Object System.Security.Principal.WindowsPrincipal($id)).IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
        if ($Admin -and -not $isAdmin) {
            Write-Host "notstrata: [uac] Relaunching '$Mode' elevated for 2 MiB Windows Large Pages..." -ForegroundColor Cyan
            $pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
            $shExe = if ($pwshCmd) { $pwshCmd.Source } else { "powershell" }
            $reArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", $Mode, "-ListenHost", $ListenHost, "-Port", "$Port")
            if ($Config) { $reArgs += @("-Config", "`"$Config`"") }
            if ($ExtraArgs) { $reArgs += $ExtraArgs }
            $proc = Start-Process -FilePath $shExe -ArgumentList $reArgs -Verb RunAs -Wait -PassThru
            exit $proc.ExitCode
        }
        try {
            $privOut = (& whoami /priv 2>$null) -join "`n"
            if ($privOut -notmatch "SeLockMemoryPrivilege") {
                Write-Host "notstrata: [warn] SeLockMemoryPrivilege not held in this shell (large pages error 1314) - run '.\notstrata.cmd enable-large-pages' once, then '.\notstrata.cmd $Mode -Admin'" -ForegroundColor Yellow
            }
        } catch {}
        $cfgObj = Get-Content $cfgPath -Raw | ConvertFrom-Json
        if ($cfgObj.env) {
            foreach ($prop in $cfgObj.env.PSObject.Properties) {
                $existing = [Environment]::GetEnvironmentVariable($prop.Name, "Process")
                if ([string]::IsNullOrEmpty($existing)) {
                    [Environment]::SetEnvironmentVariable($prop.Name, [string]$prop.Value, "Process")
                }
            }
        }
        New-Item -ItemType Directory -Force -Path (Join-Path $env:NOTENSOR_STATE_DIR "logs") | Out-Null
        New-Item -ItemType Directory -Force -Path (Join-Path $env:NOTENSOR_STATE_DIR "tmp") | Out-Null
        Write-Host "notstrata: launching $m ($cfgPath) on http://${ListenHost}:${Port}/v1" -ForegroundColor Cyan
        Push-Location $TerminalDir
        try {
            & $py -m serve.server --engine strata --config $cfgPath --host $ListenHost --port $Port @ExtraArgs
            exit $LASTEXITCODE
        } finally {
            Pop-Location
        }
    }
}
