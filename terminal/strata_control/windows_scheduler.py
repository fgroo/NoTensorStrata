"""Cross-platform, read-only Windows scheduler and OS-hygiene auditor.

All live probes are accessed through injectable callbacks so every branch is
deterministically unit-testable on Linux.  This module never mutates the
Windows registry, power plan, security policy, or pagefile settings.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import sys
from typing import Any, Callable

# Well-known Windows power scheme GUIDs (lowercase).
POWER_PLAN_HIGH_PERF = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
POWER_PLAN_ULTIMATE_PERF = "e9a42b02-d5df-448d-aa00-03f14749eb61"
POWER_PLAN_BALANCED = "381b4222-f694-41f0-9685-ff5bb260df2e"
POWER_PLAN_POWER_SAVER = "a1841308-3541-4fab-bc81-f71556f20b4a"

_KNOWN_POWER_PLANS: dict[str, tuple[str, str]] = {
    POWER_PLAN_HIGH_PERF: ("High performance", "ok"),
    POWER_PLAN_ULTIMATE_PERF: ("Ultimate Performance", "ok"),
    POWER_PLAN_BALANCED: ("Balanced", "warn"),
    POWER_PLAN_POWER_SAVER: ("Power saver", "warn"),
}

_GUID_RE = re.compile(r"\b([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b")
_PLAN_NAME_RE = re.compile(r"\(([^)]+)\)")
_GIB = float(1024 ** 3)
_HIGH_RAM_THRESHOLD_BYTES = 64 * (1024 ** 3)
_SKIPPED_SUMMARY = "non-windows host (skipped live probes)"

RegGetter = Callable[[str, str, str], Any]
TextGetter = Callable[[], str | None]
MemoryGetter = Callable[[], dict[str, int | float] | None]


def _make_check(
    check_id: str,
    status: str,
    value: Any,
    summary: str,
    fix: str | None = None,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "status": status,
        "value": value,
        "summary": summary,
        "fix": fix,
    }


def _as_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return int(text, 0)
        except ValueError:
            return None
    return None


def _default_reg_get(hive: str, subkey: str, value_name: str) -> Any:
    if sys.platform != "win32":
        return None
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return None
    hive_map = {
        "HKLM": winreg.HKEY_LOCAL_MACHINE,
        "HKCU": winreg.HKEY_CURRENT_USER,
    }
    root = hive_map.get(hive.upper())
    if root is None:
        return None
    try:
        with winreg.OpenKey(root, subkey, 0, winreg.KEY_READ) as key:
            val, _kind = winreg.QueryValueEx(key, value_name)
            return val
    except OSError:
        return None


def _default_powercfg_get() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        return subprocess.check_output(
            ["powercfg", "/getactivescheme"],
            text=True,
            errors="replace",
            timeout=5,
        )
    except Exception:
        return None


def _default_whoami_priv_get() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        return subprocess.check_output(
            ["whoami", "/priv"],
            text=True,
            errors="replace",
            timeout=5,
        )
    except Exception:
        return None


def _default_memory_get() -> dict[str, int] | None:
    if sys.platform != "win32":
        return None
    try:
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return None
        return {
            "ram_total_bytes": int(stat.ullTotalPhys),
            "commit_limit_bytes": int(stat.ullTotalPageFile),
        }
    except Exception:
        return None


def _check_hags(reg_get: RegGetter) -> dict[str, Any]:
    raw = reg_get("HKLM", r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers", "HwSchMode")
    parsed = _as_int(raw)
    advisory_fix = (
        "A/B measure before changing: Settings -> System -> Display -> Graphics -> "
        "Hardware-accelerated GPU scheduling (reboot required)"
    )
    if parsed == 2:
        return _make_check(
            "hags",
            "info",
            "enabled",
            "HAGS enabled (HwSchMode=2); run an A/B benchmark on AMD Adrenalin before flipping",
            advisory_fix,
        )
    if parsed == 1:
        return _make_check(
            "hags",
            "info",
            "disabled",
            "HAGS disabled (HwSchMode=1); run an A/B benchmark on AMD Adrenalin before flipping",
            advisory_fix,
        )
    if raw is None:
        return _make_check(
            "hags",
            "info",
            "default",
            "HAGS unset (driver/Windows default); run an A/B benchmark on AMD Adrenalin before flipping",
            advisory_fix,
        )
    return _make_check(
        "hags",
        "info",
        str(raw),
        f"HAGS has non-standard HwSchMode={raw!r}; verify setting and A/B benchmark on AMD Adrenalin",
        advisory_fix,
    )


def _check_power_plan(powercfg_get: TextGetter) -> dict[str, Any]:
    raw = powercfg_get()
    if not raw or not raw.strip():
        return _make_check(
            "power_plan",
            "info",
            "unknown",
            "powercfg /getactivescheme returned no output",
            "Check active scheme manually with: powercfg /getactivescheme",
        )
    guid_match = _GUID_RE.search(raw)
    name_match = _PLAN_NAME_RE.search(raw)
    name = name_match.group(1).strip() if name_match else ""
    if not guid_match:
        return _make_check(
            "power_plan",
            "info",
            "unparseable",
            f"Could not parse power plan GUID from: {raw.strip()[:80]}",
            "Check active scheme manually with: powercfg /getactivescheme",
        )
    guid = guid_match.group(1).lower()
    known = _KNOWN_POWER_PLANS.get(guid)
    if known is not None:
        label, status = known
        display = f"{label} ({guid})"
        if status == "ok":
            return _make_check(
                "power_plan",
                "ok",
                display,
                f"Active power plan is {label}",
                None,
            )
        return _make_check(
            "power_plan",
            "warn",
            display,
            f"Active power plan is {label}; CPU frequency ramping may add latency/jitter",
            f"powercfg /setactive {POWER_PLAN_HIGH_PERF}",
        )
    display = f"{name} ({guid})" if name else guid
    return _make_check(
        "power_plan",
        "info",
        display,
        f"Custom power plan active: {display}",
        f"If throughput jitters, test High Performance: powercfg /setactive {POWER_PLAN_HIGH_PERF}",
    )


def _check_long_paths(reg_get: RegGetter) -> dict[str, Any]:
    raw = reg_get("HKLM", r"SYSTEM\CurrentControlSet\Control\FileSystem", "LongPathsEnabled")
    parsed = _as_int(raw)
    fix = (
        "Admin PowerShell: Set-ItemProperty "
        "'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem' -Name LongPathsEnabled -Value 1"
    )
    if parsed == 1:
        return _make_check(
            "long_paths",
            "ok",
            1,
            "Windows LongPathsEnabled is enabled (1)",
            None,
        )
    val: Any = 0 if parsed == 0 else ("unset" if raw is None else raw)
    return _make_check(
        "long_paths",
        "warn",
        val,
        f"LongPathsEnabled is {val}; CMake/Ninja/TheRock paths may hit MAX_PATH",
        fix,
    )


def _check_large_pages(whoami_priv_get: TextGetter) -> dict[str, Any]:
    raw = whoami_priv_get()
    if raw is None or not raw.strip():
        return _make_check(
            "large_pages",
            "info",
            "unknown",
            "whoami /priv returned no output; SeLockMemoryPrivilege state unknown",
            None,
        )
    for line in raw.splitlines():
        if re.match(r"^\s*SeLockMemoryPrivilege\b", line, flags=re.IGNORECASE):
            if re.search(r"\b(?:Enabled|Aktiviert|Habilitado|Activ\u00e9|Abilitato)\b", line, flags=re.IGNORECASE):
                return _make_check(
                    "large_pages",
                    "ok",
                    "enabled",
                    "SeLockMemoryPrivilege is enabled in this shell (2 MiB large pages ready)",
                    None,
                )
            if re.search(r"\b(?:Disabled|Deaktiviert|Deshabilitado|D\u00e9sactiv\u00e9|Disabilitato)\b", line, flags=re.IGNORECASE):
                return _make_check(
                    "large_pages",
                    "info",
                    "present_disabled",
                    "SeLockMemoryPrivilege is present but disabled (unelevated shell)",
                    r"Run elevated via -Admin (e.g. .\notstrata.cmd q40 -Admin)",
                )
            return _make_check(
                "large_pages",
                "info",
                "present_unknown_state",
                f"SeLockMemoryPrivilege is present with unrecognized state: {line.strip()}",
                r"Run elevated via -Admin (e.g. .\notstrata.cmd q40 -Admin)",
            )
    return _make_check(
        "large_pages",
        "warn",
        "absent",
        "SeLockMemoryPrivilege is absent (2 MiB large pages unavailable; VirtualAlloc error 1314)",
        r".\setup.cmd -EnableLargePages",
    )


def _check_game_dvr(reg_get: RegGetter) -> dict[str, Any]:
    dvr_raw = reg_get("HKCU", r"System\GameConfigStore", "GameDVR_Enabled")
    cap_raw = reg_get("HKCU", r"SOFTWARE\Microsoft\Windows\CurrentVersion\GameDVR", "AppCaptureEnabled")
    dvr = _as_int(dvr_raw)
    cap = _as_int(cap_raw)
    val = {
        "GameDVR_Enabled": dvr if dvr is not None else dvr_raw,
        "AppCaptureEnabled": cap if cap is not None else cap_raw,
    }
    fix = (
        "Disable Game Bar background capture if overlay/preemption jitter occurs: "
        "Settings -> Gaming -> Captures"
    )
    if dvr == 1 or cap == 1:
        enabled_keys = []
        if dvr == 1:
            enabled_keys.append("GameDVR_Enabled=1")
        if cap == 1:
            enabled_keys.append("AppCaptureEnabled=1")
        return _make_check(
            "game_dvr",
            "warn",
            val,
            f"Game DVR/capture enabled ({', '.join(enabled_keys)}); may add overlay/preemption jitter",
            fix,
        )
    if dvr == 0 and cap == 0:
        return _make_check(
            "game_dvr",
            "ok",
            val,
            "Game DVR and AppCapture are disabled (0/0)",
            None,
        )
    return _make_check(
        "game_dvr",
        "info",
        val,
        "Game DVR/capture registry keys are partially unset (Windows default may enable overlay capture)",
        fix,
    )


def _check_commit_headroom(memory_get: MemoryGetter) -> dict[str, Any]:
    info = memory_get()
    if not isinstance(info, dict):
        return _make_check(
            "commit_headroom",
            "info",
            "unknown",
            "Physical RAM and Windows commit limit unavailable",
            None,
        )
    ram_bytes = _as_int(info.get("ram_total_bytes"))
    commit_bytes = _as_int(info.get("commit_limit_bytes"))
    if not ram_bytes or ram_bytes <= 0 or commit_bytes is None or commit_bytes <= 0:
        return _make_check(
            "commit_headroom",
            "info",
            "unknown",
            "Physical RAM or commit limit could not be parsed",
            None,
        )
    ram_gib = round(ram_bytes / _GIB, 1)
    commit_gib = round(commit_bytes / _GIB, 1)
    ratio = round(commit_bytes / ram_bytes, 2)
    value = {
        "ram_total_gib": ram_gib,
        "commit_limit_gib": commit_gib,
        "ratio": ratio,
    }
    if ram_bytes < _HIGH_RAM_THRESHOLD_BYTES and (commit_bytes * 4) < (ram_bytes * 5):
        target_gib = round((ram_bytes * 1.25) / _GIB, 1)
        return _make_check(
            "commit_headroom",
            "warn",
            value,
            (
                f"Commit limit {commit_gib:.1f} GiB is {ratio:.2f}x RAM ({ram_gib:.1f} GiB); "
                f"recommend >= {target_gib:.1f} GiB (1.25x) for MoE/offload headroom"
            ),
            "Increase Windows pagefile (System Properties -> Advanced -> Performance Settings -> Virtual memory)",
        )
    if ram_bytes >= _HIGH_RAM_THRESHOLD_BYTES and commit_bytes < ram_bytes:
        return _make_check(
            "commit_headroom",
            "warn",
            value,
            f"Commit limit {commit_gib:.1f} GiB is below physical RAM ({ram_gib:.1f} GiB)",
            "Enable system-managed pagefile for safe MoE/offload commit headroom",
        )
    return _make_check(
        "commit_headroom",
        "ok",
        value,
        f"Commit limit {commit_gib:.1f} GiB ({ratio:.2f}x of {ram_gib:.1f} GiB RAM)",
        None,
    )


def audit_windows_scheduler(
    *,
    reg_get: RegGetter | None = None,
    powercfg_get: TextGetter | None = None,
    whoami_priv_get: TextGetter | None = None,
    memory_get: MemoryGetter | None = None,
    is_windows: bool | None = None,
) -> dict[str, Any]:
    """Audit Windows scheduler, privilege, path, overlay, and commit hygiene.

    When ``is_windows`` evaluates to ``False``, live probes are skipped and a
    clean ``skipped=True`` payload is returned.
    """
    active_win = (sys.platform == "win32") if is_windows is None else bool(is_windows)
    if not active_win:
        return {
            "platform": sys.platform,
            "is_windows": False,
            "skipped": True,
            "summary": _SKIPPED_SUMMARY,
            "checks": [],
            "counts": {"ok": 0, "warn": 0, "info": 0},
        }

    rg = _default_reg_get if reg_get is None else reg_get
    pg = _default_powercfg_get if powercfg_get is None else powercfg_get
    wg = _default_whoami_priv_get if whoami_priv_get is None else whoami_priv_get
    mg = _default_memory_get if memory_get is None else memory_get

    checks = [
        _check_hags(rg),
        _check_power_plan(pg),
        _check_long_paths(rg),
        _check_large_pages(wg),
        _check_game_dvr(rg),
        _check_commit_headroom(mg),
    ]
    counts = {"ok": 0, "warn": 0, "info": 0}
    for item in checks:
        st = item["status"]
        if st in counts:
            counts[st] += 1
    return {
        "platform": sys.platform,
        "is_windows": True,
        "skipped": False,
        "summary": f"{counts['ok']} ok, {counts['warn']} warn, {counts['info']} info",
        "checks": checks,
        "counts": counts,
    }


def format_windows_scheduler_lines(report: dict[str, Any]) -> list[str]:
    """Format an audit report as indented lines suitable for ``doctor_cli``."""
    lines = ["windows scheduler:"]
    if report.get("skipped"):
        lines.append(f"  [info] {report.get('summary') or _SKIPPED_SUMMARY}")
        return lines
    for item in report.get("checks", []):
        status = item.get("status", "info")
        cid = item.get("id", "unknown")
        summary = item.get("summary", "")
        lines.append(f"  [{status}] {cid}: {summary}")
        fix = item.get("fix")
        if fix and status in ("warn", "info"):
            lines.append(f"         fix: {fix}")
    if report.get("summary"):
        lines.append(f"  summary: {report['summary']}")
    return lines


def format_windows_scheduler_report(report: dict[str, Any]) -> str:
    """Format an audit report as a standalone human-readable text block."""
    if report.get("skipped"):
        return str(report.get("summary") or _SKIPPED_SUMMARY)
    return "\n".join(format_windows_scheduler_lines(report))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only Windows scheduler & OS-hygiene auditor")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    report = audit_windows_scheduler()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_windows_scheduler_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
