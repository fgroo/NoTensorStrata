# The work dir (venv, logs, your posture JSON) comes from NOTENSOR_WIN; this repo is found from THIS
# script's own location ($PSScriptRoot), so the clone can sit anywhere. Repo convention: docs/WINDOWS.md.
param(
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 8080,
    [string]$Config,   # default: <NOTENSOR_WIN>\q40-windows.json, resolved after the work dir below
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
if (-not $env:NOTENSOR_WIN) { $env:NOTENSOR_WIN = "C:\notensor-windows" }
if (-not $Config) { $Config = Join-Path $env:NOTENSOR_WIN "q40-windows.json" }
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path   # <clone>\terminal

# Activate TheRock Python venv (if present; explicit NOTENSOR_THEROCK_ROOT / ROCM_HOME also works)
$venv = "${env:NOTENSOR_WIN}\.venv"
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
if ($stackJson -and $stackJson.stack -and $stackJson.stack.root) {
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

# q40 + TheRock runtime environment; the card's arch is resolved, not asserted (an RX 6800M / 6700S logs gfx1031 / gfx1032 here)
Write-Host "run-q40: host AMD GPU arch: $detectedArch"
$env:GPU_PINNED_MIN_XFER_SIZE = "1048576"
$env:STRATA_L3_LOOKAHEAD = "0"
$env:STRATA_B6_MMVQ_ROWS = "1"
$env:STRATA_PREFILL_EQUAL = "0"
$env:STRATA_HIP_PROMPT_F16 = "1"
$env:STRATA_SH_STREAM = "0"
$env:STRATA_VERIFY_ASYNC_LAUNCH = "1"
$env:GPU_ENABLE_PAL_SDMA = "1"
$env:STRATA_SPEC_PCUM = "1"
$env:STRATA_SPEC_PCUM_S1 = "0.20"
$env:STRATA_LOOKUP_CAP_T = "3"
$env:STRATA_EXPDEC = "1"
$env:STRATA_EXPDEC_R = "2"
$env:STRATA_EXPDEC_MINB = "4"
$env:STRATA_EXPDEC_DOWN = "1"
$env:STRATA_EXPDEC_DR = "4"
$env:STRATA_EXPDEC_DRB = "0"
if (-not $env:STRATA_ROCBLAS_TUNING) {
    if ($stackJson -and $stackJson.rocblas_tuning) {
        $env:STRATA_ROCBLAS_TUNING = $stackJson.rocblas_tuning
    } else {
        $env:STRATA_ROCBLAS_TUNING = Join-Path $terminalDir "tools\hip"
    }
}

New-Item -ItemType Directory -Force -Path "${env:NOTENSOR_WIN}\logs" | Out-Null

Push-Location $terminalDir
try {
    & python -m serve.server --engine strata --config $Config --host $ListenHost --port $Port @ExtraArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
