# build-env.ps1 - initialize MSVC, Python venv, and TheRock ROCm/HIP environment on Windows.
param(
    [switch]$Quiet,
    [switch]$CheckOnly
)

$env:PATH = $env:PATH.Replace('"', '')
$terminalDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$repoRoot = (Resolve-Path (Join-Path $terminalDir "..")).Path
if (-not $env:NOTENSOR_STATE_DIR) {
    if ($env:NOTENSOR_WIN) {
        $env:NOTENSOR_STATE_DIR = $env:NOTENSOR_WIN
    } elseif (Test-Path (Join-Path $repoRoot "docs\dev-log")) {
        $env:NOTENSOR_STATE_DIR = Join-Path $HOME ".notensor-dev"
    } else {
        $env:NOTENSOR_STATE_DIR = Join-Path $HOME ".notensor"
    }
}
if (-not $env:NOTENSOR_WIN) { $env:NOTENSOR_WIN = $env:NOTENSOR_STATE_DIR }

function Write-Preflight {
    param([string]$Message, [string]$Color = "Gray")
    if (-not $Quiet) { Write-Host $Message -ForegroundColor $Color }
}

function Find-VsCxxVcvars {
    if ($env:NOTENSOR_VCVARS -and (Test-Path $env:NOTENSOR_VCVARS)) { return $env:NOTENSOR_VCVARS }
    $vswhereCandidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"),
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio\Installer\vswhere.exe")
    ) | Where-Object { $_ -and (Test-Path $_) }
    foreach ($vswhere in $vswhereCandidates) {
        $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($inst) {
            $cand = Join-Path ($inst | Select-Object -First 1) "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { return $cand }
        }
    }
    foreach ($pf in @(${env:ProgramFiles(x86)}, $env:ProgramFiles)) {
        if (-not $pf) { continue }
        foreach ($yr in @("18", "2022")) {
            foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise")) {
                $cand = Join-Path $pf "Microsoft Visual Studio\$yr\$ed\VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $cand) { return $cand }
            }
        }
    }
    return $null
}

function Get-DetectedAmdArch {
    try {
        $gpuRaw = & $script:strataPy -m strata_control.therock --repo-root $repoRoot --host-gpus 2>$null
        if ($LASTEXITCODE -eq 0 -and $gpuRaw) {
            $m = [regex]::Match(($gpuRaw -join " "), "gfx\d{3,4}")
            if ($m.Success) { return $m.Value }
        }
    } catch {}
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
    return "gfx1030"
}

# 1. Pre-flight check: Windows LongPathsEnabled & repo path length
try {
    $lp = (Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -ErrorAction SilentlyContinue).LongPathsEnabled
    if ($lp -ne 1) {
        Write-Preflight "  [warn] Windows LongPathsEnabled is not 1 (CMake/Ninja/TheRock may hit MAX_PATH)." "Yellow"
        Write-Preflight "         Enable (Admin PowerShell): Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1" "Yellow"
    }
} catch {}
if ($repoRoot.Length -gt 80) {
    Write-Preflight "  [warn] Repo path is $($repoRoot.Length) chars (>80); consider moving clone closer to C:\ (e.g. C:\ns)." "Yellow"
}

# 2. Pre-flight check: required CLI tools
$toolHints = @(
    @{ Name = "cmake";  Hint = "winget install --id Kitware.CMake -e" },
    @{ Name = "ninja";  Hint = "winget install --id Ninja-build.Ninja -e" },
    @{ Name = "git";    Hint = "winget install --id Git.Git -e" }
)
$missingTools = @()
foreach ($t in $toolHints) {
    if (-not (Get-Command $t.Name -ErrorAction SilentlyContinue)) {
        $missingTools += $t
        Write-Preflight "  [warn] $($t.Name) not found on PATH. Install: $($t.Hint)" "Yellow"
    }
}

# 3. Auto-discover Python venv ($env:NOTENSOR_STATE_DIR\.venv, terminal\.venv, terminal\python, legacy C:\notensor-windows\.venv)
$venvCandidates = @(
    (Join-Path $env:NOTENSOR_STATE_DIR ".venv"),
    (Join-Path $terminalDir ".venv"),
    (Join-Path $terminalDir "python"),
    "C:\notensor-windows\.venv"
)
$script:strataPy = $null
foreach ($vc in $venvCandidates) {
    $activate = Join-Path $vc "Scripts\Activate.ps1"
    $pyExe = Join-Path $vc "Scripts\python.exe"
    $bundledPy = Join-Path $vc "python.exe"
    if (Test-Path $pyExe) {
        if (Test-Path $activate) { & $activate }
        $script:strataPy = $pyExe
        $env:STRATA_PYTHON = $pyExe
        break
    } elseif (Test-Path $bundledPy) {
        $script:strataPy = $bundledPy
        $env:STRATA_PYTHON = $bundledPy
        $env:PATH = "$vc;$env:PATH"
        break
    }
}
if (-not $script:strataPy) {
    $sysPy = Get-Command python -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -and $_.Source -notlike "*\\Microsoft\\WindowsApps\\*" } |
        Select-Object -First 1
    if ($sysPy) {
        $script:strataPy = $sysPy.Source
    } else {
        throw "Python 3.10+ not found. Install: winget install --id Python.Python.3.12 -e  (or run .\setup.cmd)"
    }
}

# 4. Initialize MSVC x64 environment via vcvars_env.cmd (auto-discovers via vswhere.exe)
$vcvars = Join-Path $PSScriptRoot "vcvars_env.cmd"
if (-not (Test-Path $vcvars)) { $vcvars = Join-Path $env:NOTENSOR_STATE_DIR "vcvars_env.cmd" }
if (-not (Test-Path $vcvars)) {
    throw "vcvars_env.cmd not found at $vcvars"
}
$foundVs = Find-VsCxxVcvars
if (-not $foundVs) {
    throw ("Visual Studio C++ Build Tools not found. Install with:`n" +
           "  winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override `"--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`"`n" +
           "Or set `$env:NOTENSOR_VCVARS to your vcvars64.bat path.")
}
$envLines = & cmd.exe /c "`"$vcvars`""
if ($LASTEXITCODE -ne 0) {
    throw "vcvars_env.cmd failed with exit code $LASTEXITCODE"
}
foreach ($line in $envLines) {
    if ($line -match "^([^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
    }
}
$env:PATH = $env:PATH.Replace('"', '')

# 5. Locate TheRock / ROCm stack via strata_control.therock, falling back to rocm-sdk
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$terminalDir;$env:PYTHONPATH" } else { $terminalDir }
$stackJson = $null
try {
    $stackRaw = & $script:strataPy -m strata_control.therock --repo-root $repoRoot --json 2>$null
    if ($LASTEXITCODE -eq 0 -and $stackRaw) { $stackJson = $stackRaw | ConvertFrom-Json }
} catch {}

if ($env:NOTENSOR_THEROCK_ROOT -and (Test-Path $env:NOTENSOR_THEROCK_ROOT)) {
    $env:ROCM_HOME = (Resolve-Path $env:NOTENSOR_THEROCK_ROOT).Path
    $env:HIP_PATH = $env:ROCM_HOME
    $rocmBin = Join-Path $env:ROCM_HOME "bin"
    $llvmBin = Join-Path $env:ROCM_HOME "lib\llvm\bin"
} elseif ($stackJson -and $stackJson.stack -and $stackJson.stack.root) {
    $env:ROCM_HOME = $stackJson.stack.root
    $env:HIP_PATH = $env:ROCM_HOME
    $rocmBin = if ($stackJson.stack.bin_dir) { $stackJson.stack.bin_dir } else { Join-Path $env:ROCM_HOME "bin" }
    $llvmBin = if ($stackJson.stack.llvm_bin) { $stackJson.stack.llvm_bin } else { Join-Path $env:ROCM_HOME "lib\llvm\bin" }
} elseif (Get-Command rocm-sdk -ErrorAction SilentlyContinue) {
    $env:ROCM_HOME = (& rocm-sdk path --root).Trim()
    $env:HIP_PATH = $env:ROCM_HOME
    $rocmBin = (& rocm-sdk path --bin).Trim()
    $llvmBin = Join-Path $env:ROCM_HOME "lib\llvm\bin"
} else {
    $detArch = Get-DetectedAmdArch
    throw ("No pinned TheRock / ROCm stack found (checked strata_control.therock and legacy rocm-sdk; detected arch: $detArch).`n" +
           "Provide pinned TheRock 10.4.0-strata-rdna12-7202007ee (see therock.lock.json):`n" +
           "  .\setup.cmd -PrebuiltZip strata-windows-rdna12-prebuilt-20270101-5120e99ed.zip`n" +
           "Or set NOTENSOR_THEROCK_ROOT (or build from source via strata_control.therock_source_build + terminal\tools\hip\therock-patches\).`n" +
           "Run .\setup.cmd -Check for full diagnostics (see docs/guides/WINDOWS.md).")
}
$env:PATH = "$rocmBin;$llvmBin;$env:PATH"
Write-Preflight "  [ok] env ready: ROCM_HOME=$env:ROCM_HOME | python=$script:strataPy" "DarkGreen"
if ($CheckOnly) { return }
