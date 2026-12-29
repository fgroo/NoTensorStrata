"""NoTensorStrata UI catalog loader, state persistence, and tool runners.

Reads `runtime/ui_catalog.json` as the single shared catalog for both the
stdlib web UI and the Windows WinForms launcher (single-source-of-truth rule).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from strata_control import model_state

_HEX_16_RE = re.compile(r"^[0-9a-f]{16}$")


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_ui_catalog(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or resolve_repo_root()
    cat_path = root / "runtime" / "ui_catalog.json"
    return json.loads(cat_path.read_text(encoding="utf-8"))


_CATALOG = load_ui_catalog()
PRESET_META: dict[str, dict[str, Any]] = dict(_CATALOG["presets"])
PRESET_MODES: tuple[str, ...] = tuple(PRESET_META.keys())
MODEL_META: dict[str, dict[str, Any]] = {
    m["id"]: {**m, "mascot_file": m.get("mascot_file", f"{m['id']}.png")}
    for m in _CATALOG["models"]
}
SUPPORTED_MODELS: tuple[str, ...] = tuple(MODEL_META.keys())


def preset_env(model: str, preset: str) -> dict[str, str]:
    meta = PRESET_META.get(preset, PRESET_META["balanced"])
    out = dict(meta.get("env") or {})
    out.update((meta.get("by_model") or {}).get(model, {}))
    return out


def resolve_state_dir(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("NOTENSOR_STATE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".notensor"


def _canonical_model(model: str) -> str:
    norm = model.strip().lower()
    if hasattr(model_state, "_ALIASES"):
        return model_state._ALIASES.get(norm, norm)
    return norm


_HW_CACHE: dict[str, Any] = {}


def _detect_fallback_hw() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if "cpu" in _HW_CACHE and "gpus" in _HW_CACHE:
        return _HW_CACHE["cpu"], _HW_CACHE["gpus"]
    cpu_out = {"cpu": "Unknown CPU", "cores": os.cpu_count() or 1, "ram_total_gib": 0.0, "ram_avail_gib": 0.0}
    gpus_out: list[dict[str, Any]] = []
    try:
        from strata_control import q4_setup
        c = q4_setup.detect_cpu()
        m = q4_setup.detect_memory()
        g = q4_setup.detect_gpu()
        cpu_out = {
            "cpu": str(getattr(c, "model_name", "") or getattr(c, "model", "") or "CPU"),
            "cores": int(getattr(c, "logical_cores", 0) or (os.cpu_count() or 1)),
            "ram_total_gib": round(float(getattr(m, "ram_total_gib", 0.0) or 0.0), 1),
            "ram_avail_gib": round(float(getattr(m, "ram_avail_gib", 0.0) or 0.0), 1),
        }
        vram_mib = int(getattr(g, "vram_total_mib", 0) or 0)
        gname = str(getattr(g, "name", "") or "AMD GPU")
        arch = str(getattr(g, "arch", "") or "")
        if arch and arch not in gname:
            gname = f"{gname} ({arch})"
        gpus_out = [{
            "card": "gpu0",
            "name": gname,
            "arch": arch or None,
            "vram_total_gib": round(vram_mib / 1024.0, 2) if vram_mib > 0 else None,
            "vram_used_gib": None,
            "temp_c": None,
            "util_pct": None,
        }]
    except Exception:
        pass
    _HW_CACHE["cpu"] = cpu_out
    _HW_CACHE["gpus"] = gpus_out
    return cpu_out, gpus_out


def _read_cpu_info() -> dict[str, Any]:
    model = "Unknown CPU"
    cores = os.cpu_count() or 1
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        model = parts[1].strip()
                        break
        except OSError:
            pass
    mem_total_gib = 0.0
    mem_avail_gib = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_gib = round(int(line.split()[1]) / (1024 * 1024), 1)
                elif line.startswith("MemAvailable:"):
                    mem_avail_gib = round(int(line.split()[1]) / (1024 * 1024), 1)
        except (OSError, ValueError, IndexError):
            pass
    if model == "Unknown CPU" and mem_total_gib == 0.0:
        fb_cpu, _ = _detect_fallback_hw()
        return fb_cpu
    return {
        "cpu": model,
        "cores": cores,
        "ram_total_gib": mem_total_gib,
        "ram_avail_gib": mem_avail_gib,
    }


def _read_gpu_info() -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    drm = Path("/sys/class/drm")
    if drm.is_dir():
        for card in sorted(drm.glob("card[0-9]*")):
            dev = card / "device"
            if not (dev / "vendor").is_file():
                continue
            try:
                vendor = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if vendor != "0x1002":
                continue
            name = "AMD GPU"
            product = dev / "product_name"
            if product.is_file():
                try:
                    t = product.read_text(encoding="utf-8").strip()
                    if t:
                        name = t
                except OSError:
                    pass
            elif (dev / "device").is_file():
                try:
                    did = (dev / "device").read_text(encoding="utf-8").strip().lower()
                    if did == "0x73bf":
                        name = "AMD Radeon RX 6800 / 6800 XT (gfx1030)"
                    elif did == "0x73df":
                        name = "AMD Radeon RX 6700/6800M (gfx1031)"
                    elif did == "0x73ff":
                        name = "AMD Radeon RX 6600 (gfx1032)"
                except OSError:
                    pass
            vram_total = None
            vram_used = None
            try:
                vt = dev / "mem_info_vram_total"
                vu = dev / "mem_info_vram_used"
                if vt.is_file():
                    vram_total = int(vt.read_text(encoding="utf-8").strip())
                if vu.is_file():
                    vram_used = int(vu.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                pass
            temp_c = None
            busy = None
            for hm in (dev / "hwmon").glob("hwmon*"):
                t_file = hm / "temp1_input"
                if t_file.is_file():
                    try:
                        temp_c = round(int(t_file.read_text(encoding="utf-8").strip()) / 1000.0, 1)
                        break
                    except (OSError, ValueError):
                        pass
            b_file = dev / "gpu_busy_percent"
            if b_file.is_file():
                try:
                    busy = int(b_file.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    pass
            gpus.append(
                {
                    "card": card.name,
                    "name": name,
                    "vram_total_gib": round(vram_total / (1024**3), 2) if vram_total is not None else None,
                    "vram_used_gib": round(vram_used / (1024**3), 2) if vram_used is not None else None,
                    "temp_c": temp_c,
                    "util_pct": busy,
                }
            )
    if not gpus:
        _, fb_gpus = _detect_fallback_hw()
        return fb_gpus
    return gpus


def _read_therock_status(repo_root: Path, state_dir: Path) -> dict[str, Any]:
    candidates = [
        repo_root / "therock",
        repo_root.parent.parent.parent / "therock",
        state_dir / "therock",
    ]
    for var in ("STRATA_THEROCK_ROOT", "NOTENSOR_THEROCK_ROOT"):
        env_root = os.environ.get(var, "").strip()
        if env_root:
            candidates.insert(0, Path(env_root).expanduser())
    therock_root = next((c for c in candidates if (c / "current").exists()), None)
    if therock_root is None:
        return {
            "found": False,
            "current": None,
            "tables": [],
            "tuning_active": False,
            "warning": f"No hermetic therock/current runtime detected; run {'.\\setup.cmd -Check' if os.name == 'nt' else './setup.sh --check'}.",
        }
    cur = therock_root / "current"
    target = os.path.realpath(cur)
    tables_root = therock_root / "tables"
    tables_current: str | None = None
    active_tables: list[str] = []
    cur_tbl = tables_root / "current"
    if cur_tbl.exists():
        resolved_tbl = Path(os.path.realpath(cur_tbl))
        if resolved_tbl.is_dir() and any(p.suffix == ".txt" for p in resolved_tbl.iterdir() if p.is_file()):
            tables_current = resolved_tbl.name
    if tables_root.is_dir():
        for entry in sorted(tables_root.iterdir()):
            if entry.is_dir() and _HEX_16_RE.match(entry.name):
                has_txt = any(p.suffix == ".txt" for p in entry.iterdir() if p.is_file())
                if has_txt:
                    active_tables.append(entry.name)
    env_tune = (
        os.environ.get("STRATA_ROCBLAS_TUNING", "").strip()
        or os.environ.get("STRATA_GEMM_ROCBLAS_TUNING", "").strip()
    )
    tuned = bool(active_tables or (env_tune and Path(env_tune).exists()))
    warning = (
        None
        if tuned
        else "UNTUNED: no rocBLAS tuning table found under therock/tables/<sha16> or STRATA_ROCBLAS_TUNING."
    )
    return {
        "found": True,
        "root": str(therock_root),
        "current": Path(target).name,
        "current_path": target,
        "tables_current": tables_current,
        "tables": active_tables,
        "tuning_env": env_tune or None,
        "tuning_active": tuned,
        "warning": warning,
    }




def _resolve_q40_family_dir(state_dir: Path, setup_cfg: dict[str, Any] | None) -> Path | None:
    from strata_control.manifests import q40 as q40_manifest
    pack_dir_raw = str((setup_cfg or {}).get("pack_dir") or "").strip()
    if pack_dir_raw:
        pp = Path(pack_dir_raw)
        if pp.parent.name == "strata":
            return pp.parent.parent
    for env_k in ("MODELS_ROOT", "NOTENSOR_MODELS"):
        val = os.environ.get(env_k, "").strip()
        if val:
            return Path(val).expanduser() / q40_manifest.QWEN4_MANIFEST.family_dir_name
    cfg = state_dir / "models-dir"
    if cfg.is_file():
        try:
            root = cfg.read_text(encoding="utf-8").strip()
            if root:
                return Path(root).expanduser() / q40_manifest.QWEN4_MANIFEST.family_dir_name
        except OSError:
            pass
    return None


def _q40_quant_choices(state_dir: Path, setup_cfg: dict[str, Any] | None) -> tuple[list[dict[str, Any]], str, str]:
    from strata_control.manifests import q40 as q40_manifest
    fam = _resolve_q40_family_dir(state_dir, setup_cfg)
    choices: list[dict[str, Any]] = []
    for q in q40_manifest.QWEN4_QUANTS.values():
        installed = False
        if fam is not None and q.trunk_rel:
            pdir = fam / q.pack_subdir
            tpath = fam / q.trunk_rel
            installed = (
                (pdir / "native_experts.txt").is_file()
                and (pdir / "tokenizer").is_dir()
                and tpath.is_file()
            )
        choices.append({
            "tag": q.tag,
            "label": q.display_name,
            "status": q.status,
            "experts_gib": q.experts_gib,
            "installed": installed,
        })
    saved_quant = str((setup_cfg or {}).get("quant_tag") or "").strip().lower()
    return choices, q40_manifest.QWEN4_MANIFEST.default_quant, saved_quant


def _read_draft_enabled(setup_cfg: dict[str, Any] | None) -> bool:
    if not setup_cfg:
        return True
    if "drafter" in setup_cfg:
        val = setup_cfg.get("drafter")
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() not in ("", "none", "off", "false", "0")
    return bool(setup_cfg.get("draft_on", True))

def _read_models_status(repo_root: Path, state_dir: Path) -> list[dict[str, Any]]:
    profiles_dir = state_dir / "profiles"
    items: list[dict[str, Any]] = []
    for key in SUPPORTED_MODELS:
        meta = MODEL_META[key]
        eng_cands: list[Path] = []
        if os.name == "nt" and meta.get("win_engine_rel"):
            eng_cands.append(repo_root / meta["win_engine_rel"])
        for rel_key in ("engine_rel", "alt_rel"):
            rel = meta.get(rel_key)
            if rel:
                cand = repo_root / rel
                eng_cands.append(cand)
                if os.name == "nt" and cand.suffix.lower() != ".exe":
                    eng_cands.append(cand.with_suffix(".exe"))
        eng_path = next((p for p in eng_cands if p.is_file()), None)
        setup_path = state_dir / f"{key}-setup.json"
        setup_cfg: dict[str, Any] | None = None
        if setup_path.is_file():
            try:
                raw = json.loads(setup_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    setup_cfg = raw
            except (OSError, json.JSONDecodeError):
                setup_cfg = None
        learned_profile = profiles_dir / f"{key}.learned.bin"
        if not learned_profile.is_file():
            learned_profile = profiles_dir / f"{key}.bin"
        mascot_file = repo_root / "docs" / "media" / "mascots" / f"{key}.png"
        q_choices, q_default, q_saved = _q40_quant_choices(state_dir, setup_cfg) if key == "q40" else ([], "", "")
        items.append(
            {
                "id": key,
                "name": meta["name"],
                "short": meta["short"],
                "vendor": meta["vendor"],
                "accent": meta["accent"],
                "engine": meta["engine"],
                "engine_present": eng_path is not None,
                "engine_path": str(eng_path) if eng_path else None,
                "notes": meta["notes"],
                "default_kv": meta["default_kv"],
                "default_ctx": meta["default_ctx"],
                "kv_choices": meta["kv_choices"],
                "vram": meta["vram"],
                "speed_hint": meta["speed_hint"],
                "mascot_caption": meta["mascot_caption"],
                "mascot_url": f"/api/mascot/{key}.png",
                "mascot_present": mascot_file.is_file(),
                "setup_present": setup_cfg is not None,
                "setup_path": str(setup_path),
                "schema_version": (setup_cfg.get("schema_version") or setup_cfg.get("schema")) if setup_cfg else None,
                "saved_preset": (setup_cfg or {}).get("ui_preset", "balanced"),
                "saved_ctx": (setup_cfg or {}).get("context", (setup_cfg or {}).get("max_context", meta["default_ctx"])),
                "saved_kv": (setup_cfg or {}).get("kv_format", (setup_cfg or {}).get("kv", meta["default_kv"])),
                "saved_draft": _read_draft_enabled(setup_cfg),
                "saved_drafter": (setup_cfg or {}).get("drafter") if (setup_cfg or {}).get("drafter") in ("auto", "dflash2", "mtp", "dspark", "none") else ("auto" if key in ("q40", "q38", "inkling2mini") else ("on" if _read_draft_enabled(setup_cfg) else "off")),
                "saved_drafter_path": str((setup_cfg or {}).get("draft_model") or (setup_cfg or {}).get("qwen4_mtp") or ""),
                "saved_drafter_builtin": bool((setup_cfg or {}).get("drafter_builtin", True)),
                "saved_reserve_mib": int((setup_cfg or {}).get("reserve_mib", meta.get("default_reserve_mib", 2048))),
                "saved_kv_resident": int((setup_cfg or {}).get("kv_resident", meta.get("default_kv_resident", 32768 if key in ("q40", "q38") else 0))),
                "saved_port": int((setup_cfg or {}).get("port", 23420)),
                "uses_engram": bool(meta.get("uses_engram", False)),
                "engram_label": meta.get("engram_label", "Not used"),
                "layout_format": meta.get("layout_format", ""),
                "relayout_tool": meta.get("relayout_tool", ""),
                "example_files": meta.get("example_files", ""),
                "pills": list(meta.get("pills") or []),
                "saved_engram_enabled": bool(setup_cfg.get("engram_enabled", meta.get("uses_engram", False))) if (setup_cfg and meta.get("uses_engram", False)) else bool(meta.get("uses_engram", False)),
                "quant_choices": q_choices,
                "default_quant": q_default,
                "saved_quant": q_saved,
                "learned_profile": str(learned_profile) if learned_profile.is_file() else None,
            }
        )
    return items


def save_model_preset(state_dir: Path, payload: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    raw_model = str(payload.get("model") or "").strip()
    canonical = _canonical_model(raw_model)
    if canonical not in SUPPORTED_MODELS:
        return False, f"Unsupported model '{raw_model}'", {}
    preset = str(payload.get("preset") or "balanced").strip().lower()
    if preset not in PRESET_MODES:
        return False, f"Unsupported preset '{preset}'", {}
    meta = MODEL_META[canonical]
    kv = str(payload.get("kv") or meta["default_kv"]).strip().lower()
    if kv not in meta["kv_choices"]:
        kv = meta["default_kv"]
    try:
        ctx = max(1024, min(int(payload.get("max_context") or meta["default_ctx"]), 1048576))
    except (TypeError, ValueError):
        ctx = meta["default_ctx"]
    try:
        port = max(1024, min(int(payload.get("port") or 23420), 65535))
    except (TypeError, ValueError):
        port = 23420
    draft_on = bool(payload.get("draft_on", True))
    raw_drafter = payload.get("drafter")
    hermetic_strict = bool(payload.get("hermetic_strict", True))
    state_dir.mkdir(parents=True, exist_ok=True)
    setup_path = state_dir / f"{canonical}-setup.json"
    existing: dict[str, Any] = {}
    if setup_path.is_file():
        try:
            loaded = json.loads(setup_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    if canonical in ("q40", "q38", "inkling2mini"):
        prev_drafter = existing.get("drafter")
        _md = str(meta.get("default_drafter") or ("dflash2" if canonical == "q40" else "mtp")).strip().lower()
        default_drafter = "auto" if (canonical == "inkling2mini" and _md in ("on", "auto", "dflash2")) else (_md if _md in ("auto", "dflash2", "mtp", "dspark") else "mtp")
        if isinstance(raw_drafter, str) and raw_drafter.strip().lower() in ("auto", "dflash2", "mtp", "dspark", "none"):
            drafter_val: Any = raw_drafter.strip().lower()
        else:
            drafter_val = (
                prev_drafter if (draft_on and prev_drafter in ("auto", "dflash2", "mtp", "dspark"))
                else (default_drafter if draft_on else "none")
            )
    else:
        if isinstance(raw_drafter, str) and raw_drafter.strip().lower() in ("off", "none", "false", "0"):
            drafter_val = False
        else:
            drafter_val = bool(draft_on)
    _def_res = int(meta.get("default_reserve_mib", 2048))
    _def_kvr = int(meta.get("default_kv_resident", 32768 if canonical in ("q40", "q38") else 0))
    try:
        reserve_mib = max(256, min(int(payload.get("reserve_mib") or existing.get("reserve_mib") or _def_res), 16384))
    except (TypeError, ValueError):
        reserve_mib = int(existing.get("reserve_mib") or _def_res)
    try:
        raw_kvr = payload.get("kv_resident")
        kv_resident = max(0, min(int(existing.get("kv_resident") or _def_kvr) if raw_kvr is None else int(raw_kvr), 1048576))
    except (TypeError, ValueError):
        kv_resident = int(existing.get("kv_resident") or _def_kvr)
    existing.update(
        {
            "schema_version": 2,
            "model": canonical,
            "ui_preset": preset,
            "kv_format": kv,
            "context": ctx,
            "reserve_mib": reserve_mib,
            "drafter": drafter_val,
            "drafter_builtin": bool(payload.get("drafter_builtin", True)),
            "engram_enabled": bool(payload.get("engram_enabled", True)) if meta.get("uses_engram", False) else False,
            "vision": existing.get("vision", "off"),
            "port": port,
            "hermetic_strict": hermetic_strict,
            "profile_dir": str(state_dir / "profiles"),
        }
    )
    if kv_resident > 0:
        existing["kv_resident"] = kv_resident
    raw_qtag = payload.get("quant_tag")
    if raw_qtag is not None and str(raw_qtag).strip() != "":
        qtag = str(raw_qtag).strip().lower()
        if canonical != "q40":
            return False, f"Quant switching is only supported for q40 (got '{canonical}')", {}
        from strata_control.manifests import q40 as q40_manifest
        if qtag not in q40_manifest.QWEN4_QUANTS:
            return False, f"Unknown Qwen4 quant '{qtag}'. Choices: {', '.join(q40_manifest.QWEN4_QUANTS)}", {}
        fam = _resolve_q40_family_dir(state_dir, existing)
        existing["quant_tag"] = qtag
        qspec = q40_manifest.QWEN4_QUANTS[qtag]
        pdir = (fam / qspec.pack_subdir) if fam is not None else None
        tpath = (fam / qspec.trunk_rel) if (fam is not None and qspec.trunk_rel) else None
        if pdir is not None and tpath is not None and (pdir / "native_experts.txt").is_file() and (pdir / "tokenizer").is_dir() and tpath.is_file():
            existing["pack_dir"] = str(pdir)
            existing["trunk_gguf"] = str(tpath)
        else:
            existing.pop("pack_dir", None)
            existing.pop("trunk_gguf", None)
    dp_raw = str(payload.get("drafter_path") or "").strip()
    if dp_raw:
        existing["draft_model"] = dp_raw
    elif "drafter_path" in payload:
        existing.pop("draft_model", None)
    tmp = setup_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    tmp.replace(setup_path)
    return True, f"Saved {canonical} ({preset}) to {setup_path}", existing




def _read_update_notice(state_dir: Path) -> dict[str, Any] | None:
    try:
        from strata_control import update_status
        st = update_status.read_live_status(state_dir)
        if not st:
            return None
        return {
            "state": st.get("state"),
            "detail": st.get("detail") or "",
            "old_sha": st.get("old_sha") or "",
            "new_sha": st.get("new_sha") or "",
            "active": bool(st.get("active", False)),
        }
    except Exception:
        return None


def compute_profile_preview(repo_root: Path, model: str, kv: str | None = None, preset: str = "balanced") -> dict[str, Any]:
    canonical = _canonical_model(model)
    if canonical not in SUPPORTED_MODELS:
        return {"ok": False, "error": f"Unsupported model '{model}'"}
    preset_norm = (preset or "balanced").strip().lower()
    if preset_norm not in PRESET_MODES:
        preset_norm = "balanced"
    hip_dir = repo_root / "terminal" / "tools" / "hip"
    try:
        from strata_control import model_profiles, q4_setup
        gpu = q4_setup.detect_gpu()
        cpu = q4_setup.detect_cpu()
        mem = q4_setup.detect_memory()
        eff_kv = kv or model_profiles.recommend_kv_format(canonical, gpu)
        env = model_profiles.recommend_family_env(
            canonical, cpu=cpu, gpu=gpu, mem=mem,
            tools_hip_dir=hip_dir if hip_dir.is_dir() else None,
            kv_format=eff_kv,
        )
        overrides = preset_env(canonical, preset_norm)
        merged = dict(env)
        merged.update(overrides)
        return {
            "ok": True,
            "model": canonical,
            "preset": preset_norm,
            "gpu_arch": str(getattr(gpu, "arch", "") or "unknown"),
            "gpu_family": str(getattr(gpu, "family", "") or "other"),
            "vram_total_mib": int(getattr(gpu, "vram_total_mib", 0) or 0),
            "kv_format": eff_kv,
            "vram_reserve_mib": model_profiles.recommend_vram_reserve_mib(gpu),
            "pcie_frac": model_profiles.recommend_q40_pcie_frac(gpu) if canonical in ("q40", "q38") else None,
            "env": dict(sorted(merged.items())),
            "preset_overrides": overrides,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _run_module(repo_root: Path, state_dir: Path, mod: str, args: list[str], timeout: int = 30) -> dict[str, Any]:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["NOTENSOR_STATE_DIR"] = str(state_dir)
    term_dir = str(repo_root / "terminal")
    env["PYTHONPATH"] = term_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", mod, *args]
    try:
        r = subprocess.run(cmd, cwd=str(repo_root), env=env, text=True, capture_output=True, timeout=timeout)
        return {
            "ok": r.returncode == 0,
            "returncode": r.returncode,
            "cmd": " ".join(cmd),
            "output": (r.stdout + ("\n" + r.stderr if r.stderr else "")).strip(),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -1, "cmd": " ".join(cmd), "output": f"Timed out after {timeout}s"}
    except OSError as exc:
        return {"ok": False, "returncode": -1, "cmd": " ".join(cmd), "output": str(exc)}


def _default_models_dir(state_dir: Path, repo_root: Path) -> Path:
    env = os.environ.get("NOTENSOR_MODELS", "").strip()
    if env:
        return Path(env).expanduser()
    mf = state_dir / "models-dir"
    if mf.is_file():
        try:
            v = mf.read_text(encoding="utf-8").strip()
            if v:
                return Path(v).expanduser()
        except OSError:
            pass
    return repo_root / "models"


def run_heal(repo_root: Path, state_dir: Path, port: int = 23420) -> dict[str, Any]:
    """Run `notstrata heal -p <port>` to cleanly stop engines, sweep orphans, and free the port."""
    if os.name == "nt":
        return {
            "ok": False,
            "returncode": 1,
            "stdout": "",
            "stderr": "Heal runs via `notstrata heal` on Linux; on Windows use Stop or notstrata.ps1 stop.",
        }
    cli = repo_root / "terminal" / "bin" / "notstrata"
    if not cli.is_file():
        return {"ok": False, "returncode": 1, "stdout": "", "stderr": f"Missing {cli}"}
    env = os.environ.copy()
    env["NOTENSOR_STATE_DIR"] = str(state_dir)
    try:
        proc = subprocess.run(
            ["bash", str(cli), "heal", "-p", str(int(port))],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": 124,
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": "heal timed out after 180s",
        }
    except OSError as exc:
        return {"ok": False, "returncode": 1, "stdout": "", "stderr": str(exc)}


def run_doctor(repo_root: Path, state_dir: Path, model: str | None = None) -> dict[str, Any]:
    mdir = _default_models_dir(state_dir, repo_root)
    args = ["--models", str(mdir), "--repo-root", str(repo_root)]
    if model:
        c = _canonical_model(model)
        if c in SUPPORTED_MODELS:
            args += ["--model", c]
    if os.name == "nt":
        args.append("--windows-scheduler")
    return _run_module(repo_root, state_dir, "strata_control.doctor_cli", args, timeout=30)


def run_migrate(repo_root: Path, state_dir: Path, apply: bool = False) -> dict[str, Any]:
    args = ["--state-dir", str(state_dir), "--apply" if apply else "--check"]
    return _run_module(repo_root, state_dir, "strata_control.config_migrate", args, timeout=20)


def run_tune_plan(repo_root: Path, state_dir: Path, model: str) -> dict[str, Any]:
    c = _canonical_model(model)
    mode = "qwen4" if c == "q40" else ("qwen38fn" if c == "q38" else c)
    args = ["--plan", "--mode", mode, "--cache-dir", str(state_dir / "autotune")]
    res = _run_module(repo_root, state_dir, "strata_control.autotune_flags", args, timeout=25)
    try:
        from strata_control import autotune_flags
        recs = autotune_flags.load_saved_records(state_dir / "autotune")
        res["saved_count"] = len(recs)
    except Exception:
        res["saved_count"] = 0
    return res


def run_diagnostics(repo_root: Path, state_dir: Path, model: str | None = None) -> dict[str, Any]:
    mdir = _default_models_dir(state_dir, repo_root)
    log_dir = state_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = log_dir / f"strata-diagnostics-{ts}.json"
    args = ["--models", str(mdir), "--repo-root", str(repo_root), "--out", str(out)]
    if model:
        c = _canonical_model(model)
        if c in SUPPORTED_MODELS:
            args += ["--model", c]
    res = _run_module(repo_root, state_dir, "strata_control.diagnostics_bundle", args, timeout=45)
    res["bundle_path"] = str(out)
    return res


def _load_saved_expert_profile(state_dir: Path | None, model: str = "") -> dict[str, Any] | None:
    if state_dir is None:
        return None
    pdir = state_dir / "profiles"
    if not pdir.is_dir():
        return None
    cands: list[Path] = []
    if model:
        key = _canonical_model(model) or model
        cands.extend([pdir / f"{key}.learned.bin", pdir / f"{key}.bin"])
    cands.extend(sorted(pdir.glob("*.learned.bin"), key=lambda p: p.stat().st_mtime, reverse=True))
    seen: set[Path] = set()
    for cand in cands:
        if cand in seen or not cand.is_file():
            continue
        seen.add(cand)
        try:
            st = cand.stat()
            if st.st_size > 24 + 4 * (1 << 20):
                continue
            from serve import expert_heat as _eh
            parsed = _eh.parse(cand.read_bytes())
            if parsed is not None:
                return {"online": False, "source": "profile", "profile_path": str(cand), "data": {"saved_at": st.st_mtime, **parsed}}
        except Exception:
            continue
    return None


def _proxy_expert_heat(port: int, state_dir: Path | None = None, model: str = "") -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/api/expert-heat", timeout=2.0) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        if isinstance(data, dict) and data.get("rank"):
            return {"online": True, "source": "live", "data": data}
        saved = _load_saved_expert_profile(state_dir, model)
        if saved is not None:
            return {**saved, "online": True}
        return {"online": True, "source": "live", "data": data}
    except Exception as exc:
        saved = _load_saved_expert_profile(state_dir, model)
        if saved is not None:
            return saved
        return {"online": False, "source": "none", "error": str(exc)}

def build_status(repo_root: Path, state_dir: Path, proc_mgr: ProcessManager, serve_port: int) -> dict[str, Any]:
    return {
        "brand": "NoTensorStrata",
        "repo": "fgroo/NoTensorStrata",
        "state_dir": str(state_dir),
        "serve_port": serve_port,
        "presets": {k: {"label": v["label"], "desc": v["desc"]} for k, v in PRESET_META.items()},
        "host": _read_cpu_info(),
        "gpus": _read_gpu_info(),
        "therock": _read_therock_status(repo_root, state_dir),
        "update": _read_update_notice(state_dir),
        "models": _read_models_status(repo_root, state_dir),
        "process": proc_mgr.status(),
    }


def _fetch_metrics(serve_port: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{int(serve_port)}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                return {"online": True, **data}
    except (OSError, ValueError, urllib.error.URLError):
        pass
    return {"online": False}


