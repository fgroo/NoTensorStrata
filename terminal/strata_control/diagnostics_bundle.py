#!/usr/bin/env python3
"""strata_control/diagnostics_bundle.py - one-shot diagnostics bundle for remote setup verification.

Collects, in one JSON (+ a same-content .txt beside it) file you can send back for support:
  1. the doctor's per-model readiness report (paths, integrity, live probe, next-actions)
  2. the engine component: active.json, BUILD.json, the exe path, and COMPILE-TIME kernel markers
     (STRATA_USE_HIP / STRATA_HIP_GFX906 / STRATA_GFX1012_PORTABLE_DOT / STRATA_WMMA_GFX11 /
      STRATA_GPU_METAL / STRATA_GEOMETRY / VIDEO_PAIR1 / native_video) probed in the binary — which instruction
     paths were built in
  3. the model's config.json (quant format, drafter, block size, tap layers)
  4. the ROCm/HIP stack (guarded; on Windows the HIP_PATH/ROCM_PATH env is echoed - the version
      probe itself reads the Linux libamdhip64.so)
  5. kernel-activation lines from a serve log when handed one (--serve-log): the startup
     `INFO context=... kv=... expert_slots=... spec=... engine=...` banner and any
     kernel/wave/dp4a/sdot lines — proof of what ACTIVATED at runtime
Cross-platform (Windows/Linux): every OS-specific read is guarded.

This file is a release copy of the dev tree's terminal/strata_control/diagnostics_bundle.py
(dev-only doc references live there); in a cut it ships under that same path.
Run (Windows or Linux):
  python diagnostics_bundle.py --models <models-root> [--model q40] [--repo-root <strata-root>]
                               [--serve-log <serve.log>] [--out <file.json>]
Send back the printed bundle path (a .json plus a .txt summary beside it).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # doctor.py imports the package as strata_control.*

BINARY_MARKERS = [
    "STRATA_USE_HIP", "STRATA_HIP_GFX906", "STRATA_GFX1012_PORTABLE_DOT",
    "STRATA_WMMA_GFX11", "STRATA_GPU_METAL", "STRATA_GEOMETRY",
    "VIDEO_PAIR1", "native_video",
]
KERNEL_LOG_PATTERNS = re.compile(
    r"INFO context=|kernel|wave|dp4a|sdot|v_dot|rocm|hip|backend|expert_layout|prefill_|gpu", re.IGNORECASE)


def _binary_has(path: Path, needle: bytes, chunk: int = 1 << 20) -> bool:
    tail = b""
    try:
        with path.open("rb") as fh:
            while True:
                block = fh.read(chunk)
                if not block:
                    return False
                if needle in tail + block:
                    return True
                tail = block[-len(needle):]
    except OSError:
        return False


def host_block() -> dict:
    d = {
        "os": platform.system(), "os_release": platform.release(),
        "machine": platform.machine(), "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }
    try:
        d["cpu_model"] = (Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
                          .splitlines() and [l.split(":")[1].strip() for l in
                          Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines()
                          if l.startswith("model name")][0])
    except Exception:
        d["cpu_model"] = platform.processor() or "unknown"
    return d


def engine_block(doctor_json: dict, exe_override: Path | None = None) -> dict:
    out: dict = {}
    exe: str | None = str(exe_override) if exe_override else None
    if not exe:
        try:
            from engine_component import components_dir
            eng_dir = components_dir() / "engine"
            if eng_dir.is_dir():
                try:
                    from engine_component import _version_key
                    versions = sorted((d for d in eng_dir.iterdir() if d.is_dir()),
                                      key=lambda d: _version_key(d.name))
                except ImportError:
                    versions = sorted((d for d in eng_dir.iterdir() if d.is_dir()), key=lambda d: d.name)
                if versions:
                    out["engine_component_dir"] = str(versions[-1])
                    for name in ("strata", "strata.exe"):
                        cand = versions[-1] / name
                        if cand.is_file():
                            exe = str(cand)
                            break
        except Exception as e:
            out["engine_component_error"] = str(e)
    for key in ("engine", "engine_exe", "engine_path", "active_engine_dir", "build"):
        if isinstance(doctor_json.get(key), (str, dict)):
            out[key] = doctor_json[key]
    # last resort: walk any doctor string that looks like an exe path — the explicit
    # --engine-exe override and the components-dir discovery above win over this
    if exe is None:
        def walk(v):
            nonlocal exe
            if isinstance(v, str) and v.lower().endswith((".exe",)) and exe is None:
                exe = v
            elif isinstance(v, str) and (v.endswith("/strata") or v.endswith("\\strata") or v.endswith("/strata.exe")) and exe is None:
                exe = v
            elif isinstance(v, dict):
                for vv in v.values(): walk(vv)
            elif isinstance(v, list):
                for vv in v: walk(vv)
        walk(doctor_json)
    if exe and Path(exe).is_file():
        out["engine_exe"] = exe
        p = Path(exe)
        try:
            with p.open("rb") as fh:
                fh.read(64)
            out["binary_markers"] = {m: _binary_has(p, m.encode()) for m in BINARY_MARKERS}
        except OSError as e:
            out["binary_markers"] = {"error": f"exe not readable: {e}"}
        build = p.parent / "BUILD.json"
        if build.is_file():
            try:
                out["BUILD.json"] = json.loads(build.read_text(encoding="utf-8-sig"))
            except Exception as e:
                out["BUILD.json"] = {"error": str(e)}
    elif exe:
        out["engine_exe"] = exe
        out["binary_markers"] = {"error": "exe not found on disk"}
    return out


def _scan_model_configs(models_root: Path, max_depth: int = 3, cap: int = 16) -> list[Path]:
    """config.json files in the models root, descending dirs up to max_depth deep (dot-dirs skipped; a bounded
    stat-level walk - no deep I/O on a slow models drive)."""
    found: list[Path] = []
    if not models_root.is_dir():
        return found
    stack: list[tuple[Path, int]] = [(models_root, 0)]
    while stack and len(found) < cap:
        d, depth = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for e in entries:
            if len(found) >= cap:
                break
            if e.name.startswith("."):
                continue
            try:
                if e.is_file() and e.name == "config.json":
                    found.append(e)
                elif e.is_dir() and depth < max_depth:
                    stack.append((e, depth + 1))
            except OSError:
                continue
    return found


def model_config_block(doctor_json: dict, models_root: Path, model: str | None) -> dict:
    out: dict = {}
    cands: list[Path] = []
    if model:
        for mid in (model,):
            cands.append(models_root / f"{mid}.config.json")
            cands.append(models_root / mid / "config.json")
        # the real tree nests configs deeper than the conventional spots - union the sweep in
        cands.extend(_scan_model_configs(models_root))
    else:
        # omit for all: every config.json within three levels of the models root (the real
        # tree nests them, e.g. qwen4-35b-a3b/<variant>/config.json); when the root has none,
        # fall back to the supported profiles' conventional spots (the sweep run_doctor does)
        cands.extend(_scan_model_configs(models_root))
        if not any(c.is_file() for c in cands):
            try:
                from model_state import SUPPORTED_MODELS
                mids = list(SUPPORTED_MODELS)
            except Exception:
                mids = ["q40"]
            for mid in mids:
                cands.append(models_root / f"{mid}.config.json")
                cands.append(models_root / mid / "config.json")
    cands.append(models_root / "config.json")
    for v in doctor_json.values():
        if isinstance(v, str) and v.endswith("config.json"):
            cands.append(Path(v))
    for c in cands:
        if c.is_file():
            try:
                cfg = json.loads(c.read_text(encoding="utf-8-sig"))
                keep = {k: cfg[k] for k in (
                    "model_type", "num_hidden_layers", "hidden_size", "n_expert", "n_expert_used",
                    "num_expert", "num_expert_used", "quant", "quant_format", "file_format",
                    "block_size", "mask_token_id", "target_layer_ids", "num_target_layers",
                    "draft_vocab_size", "specforge_artifact") if k in cfg}
                out[str(c)] = keep
            except Exception as e:
                out[str(c)] = {"error": str(e)}
    return out


def rocm_block() -> dict:
    out: dict = {}
    try:
        from strata_control.rocm_check import _detect_amdhip_version, rocm_candidate_prefixes
        prefixes = rocm_candidate_prefixes(None)
        out["candidate_prefixes"] = [str(p) for p in prefixes]
        ver, major, minor = _detect_amdhip_version(prefixes)
        out["libamdhip64_path"] = ver
        out["hip_major"] = major
        out["hip_minor"] = minor
    except Exception as e:
        out["error"] = str(e)
    out["env_hip"] = {k: os.environ[k] for k in ("HIP_PATH", "ROCM_PATH", "HIPSDK_TARGETS") if k in os.environ}
    return out


def serve_log_block(serve_log: Path | None) -> dict:
    if not serve_log or not serve_log.is_file():
        return {"note": "no --serve-log given; start the serve once with the log file and re-run for runtime kernel evidence"}
    try:
        lines = serve_log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return {"path": str(serve_log), "error": str(e)}
    keep = [raw.strip()[:400] for raw in lines if KERNEL_LOG_PATTERNS.search(raw)]
    return {"path": str(serve_log), "matched_lines": keep[:200], "matched_total": len(keep)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect a shareable strata diagnostics bundle (paths + kernels + live probe)")
    ap.add_argument("--models", required=True, type=Path)
    ap.add_argument("--model", default=None, help="Model profile to check (q40, q38, ink); omit for all")
    ap.add_argument("--repo-root", default=None, type=Path)
    ap.add_argument("--serve-log", default=None, type=Path, help="A serve log/stdout capture to mine for kernel-activation lines")
    ap.add_argument("--config", default=None, type=Path, help="Optional launcher run-config path: enables per-model path/integrity checks")
    ap.add_argument("--engine-exe", default=None, type=Path, help="Optional explicit engine binary path (else auto-discovered from the components dir)")
    ap.add_argument("--out", default=None, type=Path, help="Bundle JSON path (default strata-diagnostics-<utc>.json)")
    args = ap.parse_args()

    # GPU-SAFE BY CONSTRUCTION: live stays False everywhere — the bundle never starts, probes or
    # touches the engine/serve/GPU. The doctor runs in base mode (no config) or per-model mode
    # (--config), both file-level only. The serve-log block READS a log file the person provides.
    from doctor import inspect
    from doctor_cli import run_doctor
    terminal_dir = HERE
    repo_root = args.repo_root or terminal_dir.parent
    cfg_path = Path(args.config).expanduser() if args.config else None
    doctor_json = inspect(cfg_path, profile_id=args.model, live=False)
    doctor_json = doctor_json if isinstance(doctor_json, dict) else {"inspect": doctor_json}
    doctor_report, doctor_rc = run_doctor(
        models_root=args.models.expanduser(), terminal_dir=terminal_dir,
        repo_root=repo_root, model=args.model)

    bundle = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": host_block(),
        "doctor_report_text": doctor_report,
        "doctor_report_rc": doctor_rc,
        "doctor": doctor_json,
        "engine": engine_block(doctor_json, args.engine_exe.expanduser() if args.engine_exe else None),
        "model_config": model_config_block(doctor_json, args.models.expanduser(), args.model),
        "rocm": rocm_block(),
        "serve_log": serve_log_block(args.serve_log.expanduser() if args.serve_log else None),
    }

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path(f"strata-diagnostics-{stamp}.json")
    payload = json.dumps(bundle, indent=1, default=str)
    try:
        out.write_text(payload, encoding="utf-8")
    except OSError as e:
        print(f"error: cannot write {out}: {e}", file=sys.stderr)
        return 1
    txt = out.with_suffix(".txt")
    try:
        txt.write_text(payload, encoding="utf-8")
    except OSError as e:
        print(f"note: the .txt copy failed: {e}", file=sys.stderr)
    print(f"bundle written: {out}\n.txt copy:       {txt}")
    print("send both files back (they contain no weights, only paths/build/log evidence)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
