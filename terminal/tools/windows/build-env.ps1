if (-not $env:NOTENSOR_WIN) { $env:NOTENSOR_WIN = "C:\notensor-windows" }   # the Windows work dir (repo convention: docs/WINDOWS.md)
$env:PATH = $env:PATH.Replace('"', '')
# vcvars_env.cmd ships next to this script (terminal\tools\windows\); a copy in the work dir wins if one was made
$vcvars = Join-Path $env:NOTENSOR_WIN "vcvars_env.cmd"
if (-not (Test-Path $vcvars)) { $vcvars = Join-Path $PSScriptRoot "vcvars_env.cmd" }
$envLines = & cmd.exe /c "$vcvars"
if ($LASTEXITCODE -ne 0) {
    throw "vcvars_env.cmd failed with exit code $LASTEXITCODE"
}
foreach ($line in $envLines) {
    if ($line -match "^([^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
    }
}
$env:PATH = $env:PATH.Replace('"', '')
& "${env:NOTENSOR_WIN}\.venv\Scripts\Activate.ps1"
$env:ROCM_HOME = (& rocm-sdk path --root).Trim()
$env:HIP_PATH = $env:ROCM_HOME
$rocmBin = (& rocm-sdk path --bin).Trim()
$llvmBin = Join-Path $env:ROCM_HOME "lib\llvm\bin"
$env:PATH = "$rocmBin;$llvmBin;$env:PATH"
