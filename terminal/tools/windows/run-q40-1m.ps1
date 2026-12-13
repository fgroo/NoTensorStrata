# The work dir (venv, logs, your posture JSON) comes from NOTENSOR_WIN; this repo is found from THIS
# script's own location ($PSScriptRoot), so the clone can sit anywhere. Repo convention: docs/WINDOWS.md.
param(
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 8080,
    [string]$Config,   # default: <NOTENSOR_WIN>\q40-1m-windows.json, resolved after the work dir below
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
if (-not $env:NOTENSOR_WIN) { $env:NOTENSOR_WIN = "C:\notensor-windows" }
if (-not $Config) { $Config = Join-Path $env:NOTENSOR_WIN "q40-1m-windows.json" }
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path   # <clone>\terminal

# Activate TheRock Python venv
$venv = "${env:NOTENSOR_WIN}\.venv"
. "$venv\Scripts\Activate.ps1"

$rocmDevel = "$venv\Lib\site-packages\_rocm_sdk_devel"
$env:ROCM_HOME = $rocmDevel
$env:HIP_PATH = $rocmDevel
$wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
$env:PATH = "$rocmDevel\bin;$wingetLinks;" + $env:PATH

# q40 1M RX 6800 (gfx1030) + TheRock runtime environment (Phase 2 tuned parity)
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
# The tuning table is valid for ONE rocBLAS build (this one: TheRock's 5.10.0.bbbcf44c3). A newer
# nightly moves the version string - the engine then refuses the table and runs rocBLAS defaults
# (a log line, not an error); re-tune per docs/WINDOWS.md §5 and drop the new table next to this one.
$tuning = Join-Path $terminalDir "tools\hip\gfx1030-rocblas-5.10.0.bbbcf44c3-q4lite.txt"
if (Test-Path $tuning) { $env:STRATA_ROCBLAS_TUNING = $tuning }

New-Item -ItemType Directory -Force -Path "${env:NOTENSOR_WIN}\logs" | Out-Null

Push-Location $terminalDir
try {
    & python -m serve.server --engine strata --config $Config --host $ListenHost --port $Port @ExtraArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
