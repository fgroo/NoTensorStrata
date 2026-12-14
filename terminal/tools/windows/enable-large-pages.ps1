# Grant SeLockMemoryPrivilege (2 MiB Large Pages) on Windows via secedit without
# requiring the Server (lanmanserver) service or external PolicyPlus/ntrights tools.
# Adapted from Kickskii/Strata-gfx1031-fork (bin/enable_large_pages.ps1).
param(
    [string]$TargetSid = "",
    [switch]$DryRun,
    [string]$LogFile = ""
)

$ErrorActionPreference = "Stop"

function Write-Log([string]$msg) {
    Write-Host $msg
    if ($LogFile) {
        try {
            $dir = Split-Path -Parent $LogFile
            if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
            Add-Content -LiteralPath $LogFile -Value $msg -Encoding UTF8
        } catch {}
    }
}

if ($LogFile -and (Test-Path $LogFile)) {
    Remove-Item -LiteralPath $LogFile -Force -ErrorAction SilentlyContinue
}

if (-not $TargetSid) {
    $TargetSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
}
if (-not $TargetSid) {
    Write-Log "[error] Could not resolve target user SID."
    exit 1
}
if ($TargetSid -notmatch '^S-1-[0-9-]+$') {
    Write-Log "[error] Invalid SID format: $TargetSid"
    exit 1
}

$privOut = & whoami.exe /priv 2>$null
if ($privOut -match 'SeLockMemoryPrivilege') {
    Write-Log "[ok] SeLockMemoryPrivilege is already active in your current logon token."
    Write-Log "     2 MiB Windows Large Pages are ready for Strata."
    exit 0
}

$id = [System.Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object System.Security.Principal.WindowsPrincipal($id)
$isAdmin = $principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)

if (-not $isAdmin -and -not $DryRun) {
    Write-Log "[uac] Not elevated; re-launching with Administrator UAC prompt for $TargetSid..."
    $psExe = Join-Path $env:WINDIR "System32\WindowsPowerShell\v1.0\powershell.exe"
    $argList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-TargetSid", "`"$TargetSid`"")
    if ($LogFile) { $argList += @("-LogFile", "`"$LogFile`"") }
    $p = Start-Process -FilePath $psExe -ArgumentList $argList -Verb RunAs -Wait -PassThru
    exit $p.ExitCode
}

$sidToken = "*$TargetSid"
$uid = [Guid]::NewGuid().ToString("N")
$cfg = Join-Path $env:TEMP ("strata_lp_" + $uid + ".cfg")
$inf = Join-Path $env:TEMP ("strata_lp_" + $uid + ".inf")
$sdb = Join-Path $env:TEMP ("strata_lp_" + $uid + ".sdb")
$log = Join-Path $env:TEMP ("strata_lp_" + $uid + ".log")

try {
    & secedit.exe /export /cfg $cfg /areas USER_RIGHTS | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cfg)) {
        throw "secedit /export failed (exit $LASTEXITCODE)"
    }

    $lines = Get-Content -LiteralPath $cfg -Encoding Unicode
    $out = New-Object System.Collections.Generic.List[string]
    $found = $false
    $already = $false
    $inPriv = $false

    foreach ($line in $lines) {
        if ($line -match '^\[Privilege Rights\]\s*$') {
            $inPriv = $true
            $out.Add($line)
            continue
        }
        if ($inPriv -and $line -match '^\[') {
            if (-not $found) {
                $out.Add("SeLockMemoryPrivilege = $sidToken")
                $found = $true
            }
            $inPriv = $false
        }
        if ($line -match '^\s*SeLockMemoryPrivilege\s*=\s*(.*)$') {
            $found = $true
            $cur = $Matches[1].Trim()
            $parts = @($cur -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' })
            if ($parts -contains $sidToken) {
                $already = $true
                $out.Add($line)
            } else {
                $parts += $sidToken
                $out.Add("SeLockMemoryPrivilege = " + ($parts -join ','))
            }
            continue
        }
        $out.Add($line)
    }

    if (-not $found) {
        if (-not $inPriv) { $out.Add("[Privilege Rights]") }
        $out.Add("SeLockMemoryPrivilege = $sidToken")
    }

    [System.IO.File]::WriteAllLines($inf, $out, [System.Text.Encoding]::Unicode)

    if ($DryRun) {
        $matchLine = ($out | Where-Object { $_ -match 'SeLockMemoryPrivilege' } | Select-Object -First 1)
        Write-Log "[dry-run] secedit export & INF merge succeeded ($matchLine); system policy unchanged."
        exit 0
    }

    if (-not $already) {
        & secedit.exe /configure /db $sdb /cfg $inf /areas USER_RIGHTS /log $log /quiet | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "secedit /configure failed (exit $LASTEXITCODE)"
        }
        Write-Log "[ok] SeLockMemoryPrivilege granted to $sidToken in local security policy."
        Write-Log "[action] Sign out and sign back in (or reboot) to activate 2 MiB Large Pages in your Windows token."
    } else {
        Write-Log "[ok] SeLockMemoryPrivilege is already present in local security policy for $sidToken."
        Write-Log "[action] Sign out and sign back in (or reboot) so your active Windows token picks it up."
    }
    exit 0
} catch {
    Write-Log ("[error] " + $_.Exception.Message)
    exit 1
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $cfg, $inf, $sdb, $log
}

