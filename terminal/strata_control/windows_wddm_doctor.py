"""Read-only Windows WDDM and error-719 diagnostics for `notstrata doctor`.

Purely observational: never edits the registry, configs, logs, or processes.
All OS probes accept injectable callables so unit tests run identically on Linux.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable

from strata_control import model_state, windows_scheduler

RegGetter = Callable[[str, str, str], Any]
PathFinder = Callable[[], list[str]]

_LOG_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "error_719",
        re.compile(r"error\s+719|unspecified launch failure|hipErrorLaunchFailure", re.I),
        "Poisoned HIP context / WDDM TDR: keep STRATA_SH_STREAM=0 and STRATA_VERIFY_ASYNC_LAUNCH=0, verify System-managed pagefile, check for shadowing amdhip64_7.dll, try STRATA_WDDM_BUDGET=0 vs 1, reboot if the driver is stuck.",
    ),
    (
        "bsod_0x119",
        re.compile(r"0x119|VIDEO_SCHEDULER_INTERNAL_ERROR", re.I),
        "VIDEO_SCHEDULER_INTERNAL_ERROR: set STRATA_VERIFY_ASYNC_LAUNCH=0 on Windows RDNA1/2.",
    ),
    (
        "wddm_pin_crash",
        re.compile(r"0xc0000005", re.I),
        "Access violation (0xC0000005): with fragmented expert profiles + --batch >= 2, cap STRATA_ARENA_PIN_GIB<=8.",
    ),
    (
        "table_unavailable",
        re.compile(r"rocBLAS HHS table unavailable", re.I),
        "rocBLAS V2 table did not load: for Inkling/Glimmer pass STRATA_INK_ROCBLAS_TUNING / STRATA_GLIMMER_ROCBLAS_TUNING (file or dir); STRATA_ROCBLAS_TUNING is directory-only for Inkling.",
    ),
    (
        "large_pages_1314",
        re.compile(r"error\s+1314|SeLockMemoryPrivilege", re.I),
        "Missing 2 MiB Large Pages privilege: run `notstrata enable-large-pages` (Admin) and sign out/in.",
    ),
)


def _check(check_id: str, status: str, summary: str, fix: str | None = None) -> dict[str, Any]:
    return {"id": check_id, "status": status, "summary": summary, "fix": fix}


def _default_amdhip_candidates() -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for part in (os.environ.get("PATH") or "").split(os.pathsep):
        p = part.strip().strip('"')
        if not p:
            continue
        cand = Path(p) / "amdhip64_7.dll"
        try:
            if cand.is_file():
                key = str(cand).lower()
                if key not in seen:
                    seen.add(key)
                    found.append(str(cand))
        except OSError:
            continue
    return found


def _iter_saved_configs(state_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    out: list[tuple[Path, dict[str, Any]]] = []
    for base in (state_dir, state_dir / "configs"):
        if not base.is_dir():
            continue
        try:
            entries = sorted(base.glob("*.json"))
        except OSError:
            continue
        for p in entries[:40]:
            name = p.name.lower()
            if "setup" in name or "lock" in name or "catalog" in name:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and (
                isinstance(data.get("env"), dict) or isinstance(data.get("identity"), dict) or isinstance(data.get("context"), dict)
            ):
                out.append((p, data))
    return out


def _read_config_vram_reserve(cfg: dict[str, Any]) -> int | None:
    ctx = cfg.get("context")
    if isinstance(ctx, dict) and isinstance(ctx.get("vram_reserve_mib"), int):
        return int(ctx["vram_reserve_mib"])
    args = cfg.get("args")
    if isinstance(args, list):
        for i, a in enumerate(args[:-1]):
            if a == "--vram-reserve-mib":
                try:
                    return int(args[i + 1])
                except (TypeError, ValueError):
                    return None
    return None


def _read_config_batch(cfg: dict[str, Any]) -> int:
    ao = cfg.get("arch_options")
    if isinstance(ao, dict) and isinstance(ao.get("parallel"), int):
        return int(ao["parallel"])
    args = cfg.get("args")
    if isinstance(args, list):
        for i, a in enumerate(args[:-1]):
            if a in ("--batch", "--parallel", "--slots"):
                try:
                    return int(args[i + 1])
                except (TypeError, ValueError):
                    return 1
    return 1


def _check_tdr(reg_get: RegGetter) -> dict[str, Any]:
    sub = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
    tdr = windows_scheduler._as_int(reg_get("HKLM", sub, "TdrDelay"))
    ddi = windows_scheduler._as_int(reg_get("HKLM", sub, "TdrDdiDelay"))
    if tdr is None and ddi is None:
        return _check(
            "wddm_tdr",
            "ok",
            "WDDM TDR timers at Windows defaults (TdrDelay=2s); keep prefill chunks safe (<=6144 auto) to avoid error 719",
        )
    if (tdr is not None and tdr < 2) or (ddi is not None and ddi < 5):
        return _check(
            "wddm_tdr",
            "warn",
            f"Aggressive WDDM TDR timeout (TdrDelay={tdr}, TdrDdiDelay={ddi}) increases error 719 risk",
            "Restore default TdrDelay (>=2s) / TdrDdiDelay (>=5s) or raise to 8-10s if experiencing long-prefill TDRs",
        )
    return _check("wddm_tdr", "ok", f"WDDM TDR timers configured (TdrDelay={tdr}, TdrDdiDelay={ddi})")


def _check_amdhip_shadows(path_finder: PathFinder) -> dict[str, Any]:
    hits = path_finder()
    if len(hits) <= 1:
        detail = hits[0] if hits else "none on PATH (hermetic side-by-side DLLs used)"
        return _check("wddm_amdhip_dll", "ok", f"amdhip64_7.dll PATH check clean: {detail}")
    return _check(
        "wddm_amdhip_dll",
        "warn",
        f"Multiple amdhip64_7.dll entries on PATH ({len(hits)}): {', '.join(hits[:4])}",
        "Remove system/stale ROCm bin dirs from PATH so hermetic side-by-side TheRock DLLs are never shadowed (prevents error 719)",
    )


def _check_tuning_env(env: dict[str, str], label: str, *, is_inkling: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    shared = env.get("STRATA_ROCBLAS_TUNING") or env.get("STRATA_GEMM_ROCBLAS_TUNING") or ""
    ink_var = env.get("STRATA_INK_ROCBLAS_TUNING") or env.get("STRATA_INK_ROCBLAS") or ""
    if shared and not ink_var and is_inkling:
        p = Path(shared)
        if p.suffix.lower() == ".txt" or (p.exists() and p.is_file()):
            out.append(_check(
                "wddm_tuning_env",
                "warn",
                f"{label}: shared rocBLAS var points to a file ({shared}) with no STRATA_INK_ROCBLAS_TUNING",
                "Inkling treats STRATA_ROCBLAS_TUNING as directory-only; pass STRATA_INK_ROCBLAS_TUNING=<file> or STRATA_ROCBLAS_TUNING=<dir>",
            ))
    return out


def _check_configs(
    configs: list[tuple[Path, dict[str, Any]]],
    env: dict[str, str],
    commit_limit_gb: float | None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    sources: list[tuple[str, dict[str, str], dict[str, Any]]] = [("env", env, {})]
    for path, cfg in configs:
        cenv = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()} if isinstance(cfg.get("env"), dict) else {}
        sources.append((path.name, cenv, cfg))

    for label, senv, cfg in sources:
        if senv.get("STRATA_SH_STREAM") == "1":
            checks.append(_check(
                "wddm_sh_stream",
                "warn",
                f"{label}: STRATA_SH_STREAM=1 risks WDDM stream-sync error 719 on Windows RDNA1/2",
                "Keep STRATA_SH_STREAM=0 on Windows",
            ))
        if senv.get("STRATA_VERIFY_ASYNC_LAUNCH") == "1":
            checks.append(_check(
                "wddm_verify_async",
                "warn",
                f"{label}: STRATA_VERIFY_ASYNC_LAUNCH=1 risks 0x119 BSOD and decode loss on Windows RDNA1/2",
                "Set STRATA_VERIFY_ASYNC_LAUNCH=0",
            ))
        pin_raw = senv.get("STRATA_ARENA_PIN_GIB")
        if pin_raw:
            try:
                pin_gib = float(pin_raw)
            except ValueError:
                pin_gib = 0.0
            batch = _read_config_batch(cfg)
            if pin_gib > 8.0 and batch >= 2:
                checks.append(_check(
                    "wddm_pin_cap",
                    "warn",
                    f"{label}: STRATA_ARENA_PIN_GIB={pin_raw} with batch={batch} can hit WDDM's ~9 GiB ceiling (0xC0000005)",
                    "Cap STRATA_ARENA_PIN_GIB=8 when running fragmented expert profiles with --batch >= 2",
                ))
        if senv.get("STRATA_WDDM_BUDGET") == "1":
            res_mib = _read_config_vram_reserve(cfg)
            if res_mib is not None and res_mib >= 2048:
                checks.append(_check(
                    "wddm_double_reserve",
                    "warn",
                    f"{label}: STRATA_WDDM_BUDGET=1 paired with --vram-reserve-mib {res_mib} may double-reserve ~800 MiB VRAM",
                    "Prefer STRATA_WDDM_BUDGET=0 with --vram-reserve-mib 2048 on >=12 GiB discrete desktop GPUs",
                ))
        if cfg:
            res_mib = _read_config_vram_reserve(cfg)
            if res_mib is not None and res_mib < 1280:
                checks.append(_check(
                    "wddm_vram_reserve",
                    "warn",
                    f"{label}: --vram-reserve-mib {res_mib} is below 1280 MiB floor (risks WDDM shared-RAM thrashing)",
                    "Use --vram-reserve-mib 2048 on 16 GiB desktop GPUs",
                ))
            ident = cfg.get("identity") if isinstance(cfg.get("identity"), dict) else {}
            fam = str(ident.get("family") or "").lower()
            is_ink = fam == "inkling2mini" or "inkling" in label.lower()
            checks.extend(_check_tuning_env(senv, label, is_inkling=is_ink))

            paths = cfg.get("paths") if isinstance(cfg.get("paths"), dict) else {}
            model_p = str(paths.get("model") or "").lower()
            if (fam == "glimmer15" or "glimmer" in label.lower()) and "fq4-hybrid" in model_p:
                checks.append(_check(
                    "wddm_glimmer_fq4",
                    "warn",
                    f"{label}: Glimmer FQ4-hybrid (~13.9 GiB) can spill to WDDM shared RAM at 4K+ on 16 GiB desktop GPUs",
                    "Prefer IQ2_XXS (~9.98 GiB) on <=16 GiB Windows desktops or close GPU-heavy apps",
                ))
        auto_max = senv.get("STRATA_PREFILL_AUTO_MAX")
        auto_src = f"STRATA_PREFILL_AUTO_MAX={auto_max}" if auto_max else ""
        if not auto_max:
            arch_opts = cfg.get("arch_options") if isinstance(cfg.get("arch_options"), dict) else {}
            pf_val = str(arch_opts.get("prefill") or "").strip().lower()
            if pf_val.startswith("auto:"):
                auto_max = pf_val.split(":", 1)[1].strip()
                auto_src = f"arch_options.prefill={pf_val}"
        if auto_max and commit_limit_gb is not None and commit_limit_gb < 72.0:
            try:
                if int(auto_max) >= 8192:
                    checks.append(_check(
                        "wddm_prefill_chunk",
                        "warn",
                        f"{label}: {auto_src} with {commit_limit_gb:.1f} GiB commit limit",
                        "Enable System-managed pagefile or keep Windows HIP auto chunk cap at 6144",
                    ))
            except ValueError:
                pass
    env_shared = (env.get("STRATA_ROCBLAS_TUNING") or env.get("STRATA_GEMM_ROCBLAS_TUNING") or "").lower()
    if (not configs) or ("inkling" in env_shared):
        checks.extend(_check_tuning_env(env, "env", is_inkling=True))
    return checks


def _check_recent_logs(log_dir: Path) -> list[dict[str, Any]]:
    if not log_dir.is_dir():
        return []
    try:
        files = sorted(log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:5]
    except OSError:
        return []
    hits: dict[str, tuple[str, str]] = {}
    for p in files:
        try:
            with p.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 262_144))
                text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        for key, rx, fix in _LOG_PATTERNS:
            if key not in hits and rx.search(text):
                hits[key] = (p.name, fix)
    out: list[dict[str, Any]] = []
    for key, (fname, fix) in hits.items():
        out.append(_check(f"wddm_log_{key}", "warn", f"Recent log {fname} matched {key}", fix))
    return out


def audit_windows_wddm(
    *,
    reg_get: RegGetter | None = None,
    path_finder: PathFinder | None = None,
    state_dir: Path | None = None,
    env: dict[str, str] | None = None,
    memory_get: windows_scheduler.MemoryGetter | None = None,
) -> dict[str, Any]:
    """Run read-only Windows WDDM and error-719 hygiene checks."""
    rg = reg_get or windows_scheduler._default_reg_get
    pf = path_finder or _default_amdhip_candidates
    sd = state_dir or model_state.state_dir()
    ev = dict(os.environ if env is None else env)
    mem = (memory_get or windows_scheduler._default_memory_get)()
    raw_commit = (mem.get("commit_limit_bytes") or mem.get("commit_limit")) if isinstance(mem, dict) else None
    commit_gb = (raw_commit / (1024 ** 3)) if raw_commit else None

    checks = [_check_tdr(rg), _check_amdhip_shadows(pf)]
    configs = _iter_saved_configs(sd)
    checks.extend(_check_configs(configs, ev, commit_gb))
    checks.extend(_check_recent_logs(sd / "logs"))
    if not any(c["status"] == "warn" for c in checks):
        checks.append(_check("wddm_summary", "ok", "No WDDM/error-719 hazards detected in env, saved configs, or recent logs"))
    return {"checks": checks, "state_dir": str(sd)}


def format_windows_wddm_lines(report: dict[str, Any]) -> list[str]:
    lines = ["windows wddm / error-719:"]
    for c in report.get("checks", []):
        tag = "[ok]" if c["status"] == "ok" else "[warn]"
        lines.append(f"  {tag} {c['summary']}")
        if c.get("fix"):
            lines.append(f"         fix: {c['fix']}")
    return lines
