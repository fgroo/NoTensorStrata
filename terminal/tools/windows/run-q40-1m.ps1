# The work dir (venv, logs, your posture JSON) comes from NOTENSOR_STATE_DIR (legacy NOTENSOR_WIN honored); this repo is found from THIS
# script's own location ($PSScriptRoot), so the clone can sit anywhere. Repo convention: docs/guides/WINDOWS.md.
param(
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 23420,
    [string]$Config,   # default: <NOTENSOR_STATE_DIR>\q40-1m-windows.json, resolved after the work dir below
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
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
if (-not $Config) {
    $cand = Join-Path $env:NOTENSOR_STATE_DIR "q40-1m-windows.json"
    $legacy = "C:\notensor-windows\q40-1m-windows.json"
    $Config = if ((-not (Test-Path $cand)) -and (Test-Path $legacy)) { $legacy } else { $cand }
}
if (-not (Test-Path $Config)) {
    throw "Serve config not found: $Config. Generate optimal Windows configs with: .\setup.cmd -NoBuild -Models <models-dir>"
}
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path   # <clone>\terminal

# Activate TheRock Python venv (if present; explicit NOTENSOR_THEROCK_ROOT / ROCM_HOME also works)
$venv = if (Test-Path "${env:NOTENSOR_STATE_DIR}\.venv") { "${env:NOTENSOR_STATE_DIR}\.venv" } elseif (Test-Path "C:\notensor-windows\.venv") { "C:\notensor-windows\.venv" } else { "${env:NOTENSOR_STATE_DIR}\.venv" }
if (Test-Path "$venv\Scripts\Activate.ps1") { . "$venv\Scripts\Activate.ps1" }

$repoRoot = (Resolve-Path (Join-Path $terminalDir "..")).Path
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$terminalDir;$env:PYTHONPATH" } else { $terminalDir }
$hostGpus = $null
try {
    $hostRaw = & python -m strata_control.therock --host-gpus
    if ($LASTEXITCODE -eq 0 -and $hostRaw) { $hostGpus = $hostRaw | ConvertFrom-Json }
} catch {}
$detectedArch = if ($hostGpus -and @($hostGpus).Count -gt 0) { (@($hostGpus)[0]).arch } else { "gfx1030" }
$stackJson = $null
try {
    $stackRaw = & python -m strata_control.therock --repo-root $repoRoot --arch $detectedArch --audit --json
    if ($LASTEXITCODE -eq 0 -and $stackRaw) { $stackJson = $stackRaw | ConvertFrom-Json }
} catch {}
if ($env:NOTENSOR_THEROCK_ROOT -and (Test-Path $env:NOTENSOR_THEROCK_ROOT)) {
    $rocmRoot = (Resolve-Path $env:NOTENSOR_THEROCK_ROOT).Path
    $rocmBin = Join-Path $rocmRoot "bin"
} elseif ($stackJson -and $stackJson.stack -and $stackJson.stack.root) {
    $rocmRoot = $stackJson.stack.root
    $rocmBin = if ($stackJson.stack.bin_dir) { $stackJson.stack.bin_dir } else { Join-Path $rocmRoot "bin" }
} else {
    $rocmRoot = if ($env:ROCM_HOME) { $env:ROCM_HOME } else { "$venv\Lib\site-packages\_rocm_sdk_devel" }
    $rocmBin = Join-Path $rocmRoot "bin"
}
$env:ROCM_HOME = $rocmRoot
$env:HIP_PATH = $rocmRoot
$wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
$env:PATH = "$rocmBin;$wingetLinks;" + $env:PATH

# Check whether SeLockMemoryPrivilege (2 MB large pages) is active in this shell token
try {
    $privOut = (& whoami /priv 2>$null) -join "`n"
    if ($privOut -notmatch "SeLockMemoryPrivilege") {
        Write-Host "run-q40-1m: [warn] SeLockMemoryPrivilege not held in this shell (large pages error 1314) - run as Administrator after enable-large-pages.ps1 for full CPU-miss speed" -ForegroundColor Yellow
    }
} catch {}

# Full adopted Windows RDNA2 posture (Linux parity + Windows WDDM deltas: SH_STREAM=0, VERIFY_ASYNC_LAUNCH=0, PAL_SDMA=1)
Write-Host "run-q40-1m: host AMD GPU arch: $detectedArch"
$env:GPU_PINNED_MIN_XFER_SIZE = "1048576"
$env:STRATA_L3_LOOKAHEAD = "0"
$env:STRATA_B6_MMVQ_ROWS = "1"
$env:STRATA_PREFILL_EQUAL = "0"
$env:STRATA_HIP_PROMPT_F16 = "1"
$env:STRATA_SH_STREAM = "0"
$env:STRATA_VERIFY_ASYNC_LAUNCH = "0"
$env:GPU_ENABLE_PAL_SDMA = "1"
$env:STRATA_SPEC_PCUM = "1"
$env:STRATA_SPEC_PCUM_S1 = "0.20"
$env:STRATA_LOOKUP_CAP_T = "3"
$env:STRATA_EXPDEC = "1"
$env:STRATA_EXPDEC_R = "2"
$env:STRATA_EXPDEC_MINB = "2"
$env:STRATA_EXPDEC_MINB_KQ = "2"
$env:STRATA_EXPDEC_GSW_KQ = "1"
$env:STRATA_EXPDEC_DOWN = "1"
$env:STRATA_EXPDEC_DR = "4"
$env:STRATA_EXPDEC_DRB = "0"
$env:STRATA_W32_FDOT2 = "1"
$env:STRATA_RDNA_KQ_GFX1030 = "1"
$env:STRATA_MULTI_BLOCK_ARGMAX = "1"
$env:STRATA_ARGMAX_ROWS = "1"
$env:STRATA_QFUSE = "1"
$env:STRATA_PLE_BATCH = "1"
$env:STRATA_ROUTE_RESIDENT = "1.25"
$env:STRATA_ROUTE_RESIDENT_RANKS = "6-9"
$env:STRATA_MTP_MIN_P = "0"
$env:STRATA_WDDM_BUDGET = "0"
if (-not $env:STRATA_ROCBLAS_TUNING) {
    if ($stackJson -and $stackJson.rocblas_tuning) {
        $env:STRATA_ROCBLAS_TUNING = $stackJson.rocblas_tuning
    } else {
        $env:STRATA_ROCBLAS_TUNING = Join-Path $terminalDir "tools\hip"
    }
}

New-Item -ItemType Directory -Force -Path "${env:NOTENSOR_STATE_DIR}\logs" | Out-Null

Push-Location $terminalDir
try {
    & python -m serve.server --engine strata --config $Config --host $ListenHost --port $Port @ExtraArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
