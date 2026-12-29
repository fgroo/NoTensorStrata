"""Idempotent, backup-safe config migration for NoTensorStrata setup state and serve configs.

Rewrites concrete stale/retired fields (e.g. old ``5.8.0`` ``STRATA_ROCBLAS_TUNING`` paths,
cross-tree table pointers, retired ``NOTENSOR_ROCM_FALLBACK``, stale ``elastic_mib < 1344``,
stale ``/opt/rocm/lib`` in ``lib_dirs``, ignored Inkling ``vram_elastic``, Windows RDNA2
``STRATA_SH_STREAM=1``) and stamps ``schema_version: 2`` on setup state files.

Intentional user overrides (e.g. explicit ``kv_format: "fp16"``, ``kv_resident: 0``, or
``reserve_mib < 2048``) are never silently overwritten during normal migration; they surface
as recommendations unless ``--apply-recommended`` is explicitly passed. An ``int8`` KV choice
is advisory only: it is never rewritten at all, ``--apply-recommended`` included.

CLI:
    notstrata migrate --check               # dry-run; exit 0 if clean, 1 if changes pending
    notstrata migrate --apply               # write timestamped .bak + atomic replace
    notstrata migrate --apply-recommended   # also promote old fp16 / kv_resident=0 to defaults
    notstrata migrate --json                # machine-readable report
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from strata_control import atomic, model_state, therock, vision_reader

SCHEMA_VERSION = 2
DEFAULT_KV_RESIDENT = 32_768
HIP_ELASTIC_MIB = vision_reader.HIP_ELASTIC_MIB  # 1344 MiB measured on RX 6800

_STALE_ROCBLAS_MARKERS = (
    "rocblas-5.2.0",
    "rocblas-5.4.0",
    "rocblas-5.6.0",
    "rocblas-5.8.0",
    "rocblas-7.2.4",
)
_RETIRED_ENV_KEYS = ("NOTENSOR_ROCM_FALLBACK",)
_SYSTEM_ROCM_LIB_DIRS = {"/opt/rocm/lib", "/opt/rocm/lib64"}


@dataclass
class Change:
    field: str
    old: Any
    new: Any
    reason: str
    kind: str = "migrate"  # "migrate" | "recommended"


@dataclass
class FileReport:
    path: str
    kind: str  # "setup-q40" | "setup-q38" | "setup-ink" | "setup-glimmer15" | "setup-nemochonk" | "serve"
    changes: list[Change] = field(default_factory=list)
    recommendations: list[Change] = field(default_factory=list)
    applied: bool = False
    backup_path: str | None = None
    error: str | None = None


def _is_stale_rocblas_path(raw: str, tools_hip_dir: Path) -> tuple[bool, str]:
    text = (raw or "").strip()
    if not text:
        return False, ""
    low = text.lower()
    for marker in _STALE_ROCBLAS_MARKERS:
        if marker in low:
            return True, f"retired rocBLAS table ({marker})"
    p = Path(text)
    # Cross-tree pointer: points inside some other checkout's terminal/tools/hip/
    norm_s = text.replace("\\", "/")
    if "/terminal/tools/hip/" in norm_s or norm_s.rstrip("/").endswith("/terminal/tools/hip"):
        try:
            p.resolve().relative_to(tools_hip_dir.resolve())
        except ValueError:
            return True, "points to another checkout's terminal/tools/hip/"
    if p.is_absolute() and not p.exists():
        return True, "configured tuning path does not exist"
    return False, ""


def _resolve_current_tuning(
    tools_hip_dir: Path,
    arch: str,
    geometry: str,
    *,
    rocblas_version: str | None,
    os_tag: str,
) -> str | None:
    if not tools_hip_dir.is_dir():
        return None
    path, _mode = therock.resolve_rocblas_tuning(
        tools_hip_dir,
        arch or "gfx1030",
        geometry=geometry,
        rocblas_version=rocblas_version,
        os_tag=os_tag,
    )
    return path


def _arg_value(args: list[Any], flag: str) -> str | None:
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            return str(args[i + 1])
    return None


def _set_arg(args: list[Any], flag: str, value: str) -> list[Any]:
    out: list[Any] = []
    i = 0
    replaced = False
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) else 1
            if not replaced:
                out.extend([flag, value])
                replaced = True
            continue
        out.append(args[i])
        i += 1
    if not replaced:
        out.extend([flag, value])
    return out


def _detect_file_kind(path: Path, data: dict[str, Any]) -> str:
    name = path.name.lower()
    if name.startswith(("q40-setup", "q4-setup")):
        return "setup-q40"
    if name.startswith("q38-setup"):
        return "setup-q38"
    if name.startswith(("inkling2mini-setup", "ink-setup")):
        return "setup-ink"
    if name.startswith("glimmer15-setup"):
        return "setup-glimmer15"
    if name.startswith("nemochonk-setup"):
        return "setup-nemochonk"
    if "args" in data and isinstance(data.get("args"), list):
        return "serve"
    model = str(data.get("model") or "").lower()
    if model in ("q40", "q4"):
        return "setup-q40"
    if model == "q38":
        return "setup-q38"
    if model in ("inkling2mini", "ink"):
        return "setup-ink"
    if model in model_state.ENGINE_FAMILIES:
        return f"setup-{model}"
    return "unknown"


def _detect_serve_geometry(data: dict[str, Any]) -> str:
    exe = str(data.get("exe") or "").lower()
    mname = str(data.get("model_name") or "").lower()
    if any(k in exe or k in mname for k in ("flash-next", "qwen38", "ud31", "inkling")):
        return "flash_next"
    return "q4_lite"


def _is_qwen4_serve(data: dict[str, Any]) -> bool:
    exe = str(data.get("exe") or "").lower()
    mname = str(data.get("model_name") or "").lower()
    return ("qwen4" in exe or "q4_lite" in exe or "q4lite" in exe or "qwen4" in mname) and "inkling" not in mname


def _is_inkling_serve(data: dict[str, Any]) -> bool:
    mname = str(data.get("model_name") or "").lower()
    exe = str(data.get("exe") or "").lower()
    return "inkling" in mname or "inkling" in exe


def _migrate_env(
    env_in: dict[str, Any],
    *,
    tools_hip_dir: Path,
    arch: str,
    family: str,
    geometry: str,
    rocblas_version: str | None,
    os_tag: str,
    changes: list[Change],
    prefix: str = "env",
) -> dict[str, Any]:
    env = dict(env_in)
    for k in _RETIRED_ENV_KEYS:
        if k in env:
            old = env.pop(k)
            changes.append(Change(f"{prefix}.{k}", old, None, "retired fallback env var removed"))

    if env.get("HSA_OVERRIDE_GFX_VERSION") == "10.3.0" and arch in ("gfx1031", "gfx1032"):
        old = env.pop("HSA_OVERRIDE_GFX_VERSION")
        changes.append(
            Change(
                f"{prefix}.HSA_OVERRIDE_GFX_VERSION",
                old,
                None,
                f"6-arch TheRock builds target {arch} natively; override retired",
            )
        )

    raw_tbl = env.get("STRATA_ROCBLAS_TUNING")
    if isinstance(raw_tbl, str):
        stale, reason = _is_stale_rocblas_path(raw_tbl, tools_hip_dir)
        if stale:
            new_tbl = _resolve_current_tuning(
                tools_hip_dir,
                arch,
                geometry,
                rocblas_version=rocblas_version,
                os_tag=os_tag,
            )
            if new_tbl and new_tbl != raw_tbl:
                env["STRATA_ROCBLAS_TUNING"] = new_tbl
                changes.append(Change(f"{prefix}.STRATA_ROCBLAS_TUNING", raw_tbl, new_tbl, reason))

    if os_tag == "windows" and family == "rdna2" and str(env.get("STRATA_SH_STREAM", "")) == "1":
        env["STRATA_SH_STREAM"] = "0"
        changes.append(
            Change(
                f"{prefix}.STRATA_SH_STREAM",
                "1",
                "0",
                "Windows discrete RDNA2 defaults to STRATA_SH_STREAM=0 (+47% Qwen4 TG, avoids 333 MiB graph bloat)",
            )
        )

    if os_tag == "windows" and family in ("rdna1", "rdna2") and str(env.get("STRATA_VERIFY_ASYNC_LAUNCH", "")) == "1":
        env["STRATA_VERIFY_ASYNC_LAUNCH"] = "0"
        changes.append(
            Change(
                f"{prefix}.STRATA_VERIFY_ASYNC_LAUNCH",
                "1",
                "0",
                "Windows RDNA1/2 keeps STRATA_VERIFY_ASYNC_LAUNCH=0 (prevents 0x119 BSOD; Kickskii/Strata-gfx1031-fork, MIT)",
            )
        )

    # Adopted Qwen4 EXPDEC posture (benches/expdec-minb-ab-20261220, benches/expdec-gsw-20261220)
    if geometry == "q4_lite":
        if str(env.get("STRATA_EXPDEC_MINB", "")) == "4":
            env["STRATA_EXPDEC_MINB"] = "2"
            changes.append(
                Change(
                    f"{prefix}.STRATA_EXPDEC_MINB",
                    "4",
                    "2",
                    "Qwen4 adopted posture: MINB 4 -> 2 (fixes Q4_K T=1 loss; bitwise identical on IQ mix)",
                )
            )
        if str(env.get("STRATA_EXPDEC", "")) == "1" and str(env.get("STRATA_EXPDEC_GSW_KQ", "")) in ("", "0"):
            old_gsw = env.get("STRATA_EXPDEC_GSW_KQ")
            env["STRATA_EXPDEC_GSW_KQ"] = "1"
            changes.append(
                Change(
                    f"{prefix}.STRATA_EXPDEC_GSW_KQ",
                    old_gsw,
                    "1",
                    "Qwen4 adopted posture: STRATA_EXPDEC_GSW_KQ=1 fuses K-quant gate/up when STRATA_EXPDEC=1",
                )
            )
    return env


def canonicalize_env_to_strata(doc: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return a deep copy of ``doc`` with legacy STRATA_*/NCX_* env keys mapped to STRATA_*.

    Preserves OS/allowlisted keys and all non-``env`` fields. Never mutates ``doc``.
    """
    out = json.loads(json.dumps(doc))
    raw_env = out.get("env")
    if not isinstance(raw_env, dict):
        return out, []
    try:
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from runtime.config_gen.aliases import normalize_env_with_notices
    except ImportError:
        return out, []
    canon_env, notices = normalize_env_with_notices(raw_env)
    out["env"] = canon_env
    return out, notices


def plan_file_migration(
    path: Path,
    *,
    tools_hip_dir: Path,
    rocblas_version: str | None = None,
    os_tag: str | None = None,
    apply_recommended: bool = False,
    canonical_flags: bool = False,
) -> tuple[FileReport, dict[str, Any] | None]:
    """Compute migration diff for a single JSON file without writing to disk."""
    eff_os = (os_tag or ("windows" if os.name == "nt" else "linux")).strip().lower()
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
        data = json.loads(raw_text)
    except (OSError, ValueError) as exc:
        return FileReport(path=str(path), kind="unknown", error=str(exc)), None
    if not isinstance(data, dict):
        return FileReport(path=str(path), kind="unknown", error="top-level JSON value is not an object"), None

    kind = _detect_file_kind(path, data)
    report = FileReport(path=str(path), kind=kind)
    if kind == "unknown":
        return report, None

    out = json.loads(json.dumps(data))  # deep copy
    hw = out.get("hardware") if isinstance(out.get("hardware"), dict) else {}
    arch = str(hw.get("gpu_arch") or "gfx1030").split(":", 1)[0]
    family = str(hw.get("gpu_family") or ("rdna2" if arch.startswith("gfx103") else ""))
    is_uma = family in ("rdna35_apu",) or arch in ("gfx1035", "gfx1103", "gfx1150", "gfx1151")

    if kind == "setup-q40":
        prev_ver = int(out.get("schema_version") or 0)
        if prev_ver < SCHEMA_VERSION:
            out["schema_version"] = SCHEMA_VERSION
            report.changes.append(Change("schema_version", prev_ver or None, SCHEMA_VERSION, "upgrade setup schema to v2"))

        rec_kv = "fp8" if family == "rdna4" else "nvfp4"
        cur_kv = out.get("kv_format")
        if not cur_kv:
            out["kv_format"] = rec_kv
            report.changes.append(Change("kv_format", cur_kv, rec_kv, "default recommended KV cache format"))
        elif cur_kv == "fp16" and rec_kv == "nvfp4":
            c = Change("kv_format", "fp16", "nvfp4", "recommended: nvfp4 is faster on decode and cuts host KV RAM ~3.5x", kind="recommended")
            if apply_recommended:
                out["kv_format"] = "nvfp4"
                report.changes.append(c)
            else:
                report.recommendations.append(c)
        elif cur_kv == "int8" and rec_kv == "nvfp4":
            # Advisory ONLY: the person's stored int8 choice is never rewritten, not even with --apply-recommended.
            report.recommendations.append(
                Change("kv_format", "int8", "nvfp4",
                       "advisory: int8 works, but nvfp4 measured fastest on every decode row (08.12. four-KV comparison) "
                       "and cuts host KV RAM further - switch by hand if you want it; this migration never rewrites int8",
                       kind="recommended")
            )

        ctx = int(out.get("context") or 262_144)
        cur_kvr = out.get("kv_resident")
        if cur_kvr is None and not is_uma and ctx > DEFAULT_KV_RESIDENT:
            out["kv_resident"] = DEFAULT_KV_RESIDENT
            report.changes.append(Change("kv_resident", None, DEFAULT_KV_RESIDENT, "default RAM KV streaming window for discrete GPU"))
        elif cur_kvr == 0 and not is_uma and ctx > DEFAULT_KV_RESIDENT:
            c = Change("kv_resident", 0, DEFAULT_KV_RESIDENT, "recommended: keeps more experts resident in VRAM on discrete GPUs", kind="recommended")
            if apply_recommended:
                out["kv_resident"] = DEFAULT_KV_RESIDENT
                report.changes.append(c)
            else:
                report.recommendations.append(c)

        if "vision" not in out:
            out["vision"] = "gpu"
            report.changes.append(Change("vision", None, "gpu", "vision defaults to elastic GPU tower (with CPU fallback)"))
        elif out.get("vision") in ("off", "cpu"):
            report.recommendations.append(
                Change("vision", out.get("vision"), "gpu", "recommended: elastic GPU vision unloads when idle (1,344 MiB pad)", kind="recommended")
            )

        res_mib = out.get("reserve_mib")
        if isinstance(res_mib, int) and res_mib < 2048:
            report.recommendations.append(
                Change("reserve_mib", res_mib, 2048, "note: desktop GPUs recommend >= 2048 MiB VRAM reserve (headless servers may keep lower)", kind="recommended")
            )
        # The total-cap rule's thin-margin advisory (27.12.): elastic GPU vision's pad counts inside the reserve,
        # so a reserve under pad + shed floor leaves the compositor's margin thin. Advisory only, never rewritten.
        if out.get("vision") == "gpu":
            res2 = out.get("reserve_mib")
            if isinstance(res2, int) and HIP_ELASTIC_MIB + 1200 > res2:
                report.recommendations.append(
                    Change("reserve_mib", res2, f">= {HIP_ELASTIC_MIB + 1200}",
                           f"advisory: elastic GPU vision's pad ({HIP_ELASTIC_MIB} MiB) plus the shed floor (1200 MiB) "
                           f"is above the {res2} MiB reserve - only {res2 - HIP_ELASTIC_MIB} MiB of it stays free, a thin "
                           "compositor safety margin (raise the reserve, or lower vision.elastic_mib / shed_free_mib)",
                           kind="recommended")
                )

        if isinstance(out.get("env"), dict):
            out["env"] = _migrate_env(
                out["env"],
                tools_hip_dir=tools_hip_dir,
                arch=arch,
                family=family,
                geometry="q4_lite",
                rocblas_version=rocblas_version,
                os_tag=eff_os,
                changes=report.changes,
            )

    elif kind == "setup-q38":
        prev_ver = int(out.get("schema_version") or 0)
        if prev_ver < SCHEMA_VERSION:
            out["schema_version"] = SCHEMA_VERSION
            report.changes.append(Change("schema_version", prev_ver or None, SCHEMA_VERSION, "upgrade setup schema to v2"))
        if "vision" not in out:
            out["vision"] = "gpu"
            report.changes.append(Change("vision", None, "gpu", "vision defaults to elastic GPU tower (with CPU fallback)"))
        if isinstance(out.get("env"), dict):
            out["env"] = _migrate_env(
                out["env"],
                tools_hip_dir=tools_hip_dir,
                arch=arch,
                family=family,
                geometry="flash_next",
                rocblas_version=rocblas_version,
                os_tag=eff_os,
                changes=report.changes,
            )

    elif kind == "setup-ink":
        prev_ver = int(out.get("schema_version") or 0)
        if prev_ver < SCHEMA_VERSION:
            out["schema_version"] = SCHEMA_VERSION
            report.changes.append(Change("schema_version", prev_ver or None, SCHEMA_VERSION, "upgrade setup schema to v2"))
        if isinstance(out.get("env"), dict):
            out["env"] = _migrate_env(
                out["env"],
                tools_hip_dir=tools_hip_dir,
                arch=arch,
                family=family,
                geometry="flash_next",
                rocblas_version=rocblas_version,
                os_tag=eff_os,
                changes=report.changes,
            )

    elif kind in ("setup-glimmer15", "setup-nemochonk"):
        # the engine families' setup: only the schema stamp - their env is their own (STRATA_GLIMMER_ROCBLAS_TUNING is not
        # the Qwen engines' STRATA_ROCBLAS_TUNING, and NCX_KV_TYPE is deliberately never written)
        prev_ver = int(out.get("schema_version") or 0)
        if prev_ver < SCHEMA_VERSION:
            out["schema_version"] = SCHEMA_VERSION
            report.changes.append(Change("schema_version", prev_ver or None, SCHEMA_VERSION, "upgrade setup schema to v2"))

    elif kind == "serve":
        geom = _detect_serve_geometry(out)
        lib_dirs = out.get("lib_dirs")
        if isinstance(lib_dirs, list):
            new_dirs = [d for d in lib_dirs if str(d).rstrip("/") not in _SYSTEM_ROCM_LIB_DIRS]
            if new_dirs != lib_dirs:
                out["lib_dirs"] = new_dirs
                report.changes.append(
                    Change("lib_dirs", lib_dirs, new_dirs, "hermetic DT_RPATH builds do not need /opt/rocm/lib in lib_dirs")
                )

        if _is_inkling_serve(out) and out.get("vram_elastic") is True:
            out.pop("vram_elastic", None)
            report.changes.append(Change("vram_elastic", True, None, "unused by Inkling engine"))

        vis = out.get("vision")
        if isinstance(vis, dict) and vis.get("elastic") and isinstance(vis.get("elastic_mib"), int):
            if 0 < vis["elastic_mib"] < HIP_ELASTIC_MIB:
                old_mib = vis["elastic_mib"]
                vis["elastic_mib"] = HIP_ELASTIC_MIB
                report.changes.append(
                    Change(
                        "vision.elastic_mib",
                        old_mib,
                        HIP_ELASTIC_MIB,
                        f"bumped to measured HIP pad ({HIP_ELASTIC_MIB} MiB; +1,244 MiB observed on RX 6800)",
                    )
                )

        if isinstance(out.get("env"), dict):
            fam_key = str(out.get("family") or "").strip().lower()
            if fam_key not in model_state.ENGINE_FAMILIES:
                out["env"] = _migrate_env(
                    out["env"],
                    tools_hip_dir=tools_hip_dir,
                    arch=arch,
                    family=family,
                    geometry=geom,
                    rocblas_version=rocblas_version,
                    os_tag=eff_os,
                    changes=report.changes,
                )
            elif fam_key == "nemochonk":
                # Keep NCX_KV_TYPE untouched; refresh stale STRATA_ROCBLAS_TUNING and arm RDNA2 HHS.
                nenv = out["env"]
                if (
                    family == "rdna2"
                    and "STRATA_NEMOCHONK_RDNA2_HHS" not in nenv
                    and "NCX_RDNA2_HHS" not in nenv
                ):
                    nenv["STRATA_NEMOCHONK_RDNA2_HHS"] = "1"
                    report.changes.append(
                        Change(
                            "env.STRATA_NEMOCHONK_RDNA2_HHS",
                            None,
                            "1",
                            "enable RDNA2 rocBLAS HHS table lookup on NemoChonk",
                        )
                    )
                out["env"] = _migrate_env(
                    nenv,
                    tools_hip_dir=tools_hip_dir,
                    arch=arch,
                    family=family,
                    geometry="nemochonk",
                    rocblas_version=rocblas_version,
                    os_tag=eff_os,
                    changes=report.changes,
                )

        if isinstance(vis, dict) and vis.get("elastic") and vis.get("gpu"):
            # The vision pad counts inside --vram-reserve-mib (the total-cap rule): a cap under pad + shed floor
            # leaves the compositor's safety margin thin. Advisory only - the person's stored choice stays.
            pad = vis.get("elastic_mib")
            if not isinstance(pad, int) or isinstance(pad, bool) or pad <= 0:
                pad = HIP_ELASTIC_MIB
            shed = 1200
            raw_shed = vis.get("shed_free_mib")
            if raw_shed not in (None, ""):
                try:
                    shed = max(0, int(raw_shed))
                except (TypeError, ValueError):
                    pass
            raw_reserve = _arg_value(list(out.get("args") or []), "--vram-reserve-mib")
            try:
                reserve = int(raw_reserve) if raw_reserve is not None else None
            except (TypeError, ValueError):
                reserve = None
            if reserve is not None and pad + shed > reserve:
                report.recommendations.append(
                    Change("--vram-reserve-mib", reserve, f">= {pad + shed}",
                           f"advisory: the vision pad ({pad} MiB) plus the shed floor ({shed} MiB) is above the "
                           f"{reserve} MiB cap - only {reserve - pad} MiB of it stays free, a thin compositor "
                           "safety margin (raise the reserve, or lower vision.elastic_mib / vision.shed_free_mib)",
                           kind="recommended")
                )

        args = list(out.get("args") or [])
        if _is_qwen4_serve(out):
            kv_val = _arg_value(args, "--kv")
            if kv_val is None or kv_val == "fp16":
                c = Change("args.--kv", kv_val, "nvfp4", "recommended: nvfp4 KV cache is faster on decode and cuts host KV RAM ~3.5x", kind="recommended")
                if apply_recommended:
                    args = _set_arg(args, "--kv", "nvfp4")
                    out["args"] = args
                    report.changes.append(c)
                else:
                    report.recommendations.append(c)
            elif kv_val == "int8":
                # Advisory ONLY: the config's stored --kv int8 is never rewritten, not even with --apply-recommended.
                report.recommendations.append(
                    Change("args.--kv", "int8", "nvfp4",
                           "advisory: int8 works, but nvfp4 measured fastest on every decode row (08.12. four-KV comparison) "
                           "and cuts host KV RAM further - switch by hand if you want it; this migration never rewrites int8",
                           kind="recommended")
                )

            kvr_val = _arg_value(args, "--kv-resident")
            max_ctx = int(_arg_value(args, "--max-context") or 262_144)
            if kvr_val is None and max_ctx > DEFAULT_KV_RESIDENT:
                c = Change(
                    "args.--kv-resident",
                    None,
                    str(DEFAULT_KV_RESIDENT),
                    f"recommended: RAM KV streaming window ({DEFAULT_KV_RESIDENT} cells) keeps more experts resident in VRAM",
                    kind="recommended",
                )
                if apply_recommended:
                    args = _set_arg(args, "--kv-resident", str(DEFAULT_KV_RESIDENT))
                    out["args"] = args
                    report.changes.append(c)
                else:
                    report.recommendations.append(c)

            if not out.get("vision"):
                report.recommendations.append(
                    Change("vision", None, {"elastic": True, "elastic_mib": HIP_ELASTIC_MIB}, "recommended: vision on by default with elastic HIP tower", kind="recommended")
                )

    if canonical_flags and isinstance(out.get("env"), dict):
        prev_env = dict(out["env"])
        canon_doc, notices = canonicalize_env_to_strata(out)
        new_env = canon_doc.get("env") if isinstance(canon_doc.get("env"), dict) else prev_env
        if new_env != prev_env:
            out["env"] = new_env
            for note in notices:
                if " -> " in note:
                    old_k, new_k = note.split(" -> ", 1)
                    report.changes.append(Change(f"env.{old_k}", prev_env.get(old_k), new_env.get(new_k), f"canonicalize legacy flag to {new_k}"))
                else:
                    report.changes.append(Change("env", None, None, note))

    return report, (out if report.changes else None)


def _backup_file(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bak = path.with_name(f"{path.name}.bak-migrate-{stamp}")
    counter = 1
    while bak.exists():
        bak = path.with_name(f"{path.name}.bak-migrate-{stamp}-{counter}")
        counter += 1
    shutil.copy2(path, bak)
    return bak


def discover_config_files(state_dir: Path) -> list[Path]:
    """Return candidate setup state and serve JSON files (excluding backups)."""
    found: list[Path] = []
    if not state_dir.is_dir():
        return found
    for pattern in ("q40-setup*.json", "q4-setup.json", "q38-setup.json", "inkling2mini-setup.json", "ink-setup.json",
                    "glimmer15-setup.json", "nemochonk-setup.json"):
        for p in sorted(state_dir.glob(pattern)):
            if p.is_file() and ".bak" not in p.name:
                found.append(p)
    runs = state_dir / "runs"
    if runs.is_dir():
        for p in sorted(runs.glob("*.json")):
            if p.is_file() and ".bak" not in p.name:
                found.append(p)
    # Deduplicate preserving order
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def migrate_paths(
    paths: list[Path],
    *,
    tools_hip_dir: Path,
    apply: bool = False,
    apply_recommended: bool = False,
    rocblas_version: str | None = None,
    os_tag: str | None = None,
    canonical_flags: bool = False,
) -> list[FileReport]:
    if rocblas_version is None:
        stack = therock.discover_therock()
        # Only pin a specific rocBLAS version when an active hermetic TheRock dist is present;
        # otherwise point STRATA_ROCBLAS_TUNING at tools/hip so the engine auto-matches at runtime
        # instead of rewriting a stale 5.8.0 path to another 5.8.0 path.
        rocblas_version = stack.rocblas_version if (stack and stack.kind != "system-rocm") else None
    resolved_hip_dir = tools_hip_dir.resolve()
    reports: list[FileReport] = []
    for p in paths:
        rep, updated = plan_file_migration(
            p,
            tools_hip_dir=resolved_hip_dir,
            rocblas_version=rocblas_version,
            os_tag=os_tag,
            apply_recommended=apply_recommended,
            canonical_flags=canonical_flags,
        )
        if apply and updated is not None and rep.error is None:
            rep.backup_path = str(_backup_file(p))
            atomic.write_text(p, json.dumps(updated, indent=2) + "\n")
            rep.applied = True
        reports.append(rep)
    return reports


def scan_state_dir(
    state_dir: Path | None = None,
    *,
    tools_hip_dir: Path | None = None,
    apply: bool = False,
    apply_recommended: bool = False,
    canonical_flags: bool = False,
) -> list[FileReport]:
    sdir = state_dir if state_dir is not None else model_state.state_dir()
    tdir = tools_hip_dir if tools_hip_dir is not None else Path(__file__).resolve().parents[1] / "tools" / "hip"
    return migrate_paths(
        discover_config_files(sdir),
        tools_hip_dir=tdir,
        apply=apply,
        apply_recommended=apply_recommended,
        canonical_flags=canonical_flags,
    )


def format_reports_human(reports: list[FileReport]) -> str:
    if not reports:
        return "config migration: no config files found (nothing to migrate)"
    lines: list[str] = []
    pending = 0
    recs = 0
    for r in reports:
        if r.error:
            lines.append(f"  [warn] {r.path}: unreadable ({r.error})")
            continue
        if r.changes:
            pending += len(r.changes)
            tag = "[migrated]" if r.applied else "[pending]"
            lines.append(f"  {tag} {r.path} ({r.kind})")
            if r.backup_path:
                lines.append(f"      backup: {r.backup_path}")
            for c in r.changes:
                lines.append(f"      - {c.field}: {c.old!r} -> {c.new!r}  ({c.reason})")
        for rec in r.recommendations:
            recs += 1
            lines.append(f"  [recommend] {r.path}: {rec.field} {rec.old!r} -> {rec.new!r}  ({rec.reason})")
    if not lines:
        return f"config migration: all {len(reports)} config file(s) up to date (schema v{SCHEMA_VERSION})"
    if pending == 0:
        lines.insert(0, f"config migration: all {len(reports)} config file(s) up to date ({recs} recommendation(s)):")
    return "\n".join(lines)


def archive_stale_autotune_profiles(
    state_dir: Path,
    *,
    current_rocblas_hash: str = "",
    current_engine_sha: str = "",
    apply: bool = False,
) -> list[Change]:
    """Non-destructively move mismatched autotune/*.json profiles to autotune/archive/."""
    want_rb = current_rocblas_hash.strip().lower()
    want_sha = current_engine_sha.strip().lower()
    if not want_rb and not want_sha:
        return []
    at_dir = Path(state_dir) / "autotune"
    if not at_dir.is_dir():
        return []
    archive_dir = at_dir / "archive"
    changes: list[Change] = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    for path in sorted(at_dir.glob("*.json")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        fp = data.get("fingerprint") if isinstance(data.get("fingerprint"), dict) else {}
        sw = fp.get("software") if isinstance(fp.get("software"), dict) else {}

        prof_rb = str(
            sw.get("rocblas_hash")
            or sw.get("rocblas_sha256")
            or data.get("rocblas_hash")
            or data.get("rocblas_sha256")
            or ""
        ).strip().lower()
        prof_sha = str(
            sw.get("engine_sha")
            or sw.get("git_sha")
            or data.get("engine_sha")
            or data.get("git_sha")
            or ""
        ).strip().lower()

        reasons: list[str] = []
        if want_rb and prof_rb and not (prof_rb.startswith(want_rb) or want_rb.startswith(prof_rb)):
            reasons.append(f"rocBLAS hash mismatch ({prof_rb[:12]} != {want_rb[:12]})")
        if want_sha and prof_sha and not (prof_sha.startswith(want_sha) or want_sha.startswith(prof_sha)):
            reasons.append(f"engine SHA mismatch ({prof_sha[:12]} != {want_sha[:12]})")
        if not reasons:
            continue

        dest = archive_dir / path.name
        if dest.exists():
            dest = archive_dir / f"{path.stem}.{stamp}{path.suffix}"
            n = 1
            while dest.exists():
                dest = archive_dir / f"{path.stem}.{stamp}.{n}{path.suffix}"
                n += 1
        changes.append(Change(str(path), str(path), str(dest), "; ".join(reasons)))
        if apply:
            archive_dir.mkdir(parents=True, exist_ok=True)
            path.replace(dest)
    return changes


def check_stale_shims(repo_root: Path) -> list[str]:
    """Return warning lines for dead or cross-tree wrappers in ~/.local/bin."""
    warnings: list[str] = []
    local_bin = Path.home() / ".local" / "bin"
    expected_root = str(repo_root.resolve())
    for name in ("notstrata", "notstratadev"):
        shim = local_bin / name
        if not shim.is_file():
            continue
        try:
            text = shim.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        target = None
        for line in text.splitlines():
            if line.strip().startswith("exec "):
                parts = line.strip().split('"')
                if len(parts) >= 2:
                    target = parts[1]
                break
        if not target:
            continue
        tpath = Path(target)
        if not tpath.exists():
            warnings.append(f"shim {shim} points to a missing path: {target}")
        elif name == "notstratadev" and not target.startswith(expected_root):
            warnings.append(f"shim {shim} points to another tree: {target} (this tree: {expected_root})")
    return warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="notstrata migrate", description="Backup-safe config migration for NoTensorStrata")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Dry-run only (default); exit 1 if migrations are pending")
    mode.add_argument("--apply", action="store_true", help="Apply migrations with timestamped .bak backups")
    ap.add_argument("--apply-recommended", action="store_true", help="Also promote old fp16 / kv_resident=0 choices to nvfp4 / 32768")
    ap.add_argument("--state-dir", type=Path, default=None, help="Override state directory (default: $NOTENSOR_STATE_DIR or ~/.notensor)")
    ap.add_argument("--file", type=Path, action="append", default=[], help="Migrate specific JSON file(s) instead of scanning state dir")
    ap.add_argument("--tools-hip-dir", type=Path, default=None, help="Override terminal/tools/hip directory")
    ap.add_argument("--archive-stale-autotune", action="store_true", help="Move stale autotune/*.json profiles to autotune/archive/")
    ap.add_argument("--current-rocblas-hash", default="", help="Expected rocBLAS hash for --archive-stale-autotune")
    ap.add_argument("--current-engine-sha", default="", help="Expected engine git SHA for --archive-stale-autotune")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--canonical-flags", dest="canonical_flags", action="store_true", help="Opt-in: canonicalize legacy STRATA_*/NCX_* env keys to STRATA_*")
    ap.add_argument("--quiet-ok", action="store_true", help="Print nothing when everything is up to date")
    args = ap.parse_args(argv)

    tdir = (args.tools_hip_dir or Path(__file__).resolve().parents[1] / "tools" / "hip").expanduser().resolve()
    do_apply = bool(args.apply or args.apply_recommended)
    if args.file:
        reports = migrate_paths(
            [p.expanduser() for p in args.file],
            tools_hip_dir=tdir,
            apply=do_apply,
            apply_recommended=bool(args.apply_recommended),
            canonical_flags=bool(args.canonical_flags),
        )
    else:
        reports = scan_state_dir(
            args.state_dir.expanduser() if args.state_dir else None,
            tools_hip_dir=tdir,
            apply=do_apply,
            apply_recommended=bool(args.apply_recommended),
            canonical_flags=bool(args.canonical_flags),
        )

    archived: list[Change] = []
    if args.archive_stale_autotune:
        eff_state = (args.state_dir or model_state.state_dir()).expanduser()
        archived = archive_stale_autotune_profiles(
            eff_state,
            current_rocblas_hash=args.current_rocblas_hash,
            current_engine_sha=args.current_engine_sha,
            apply=do_apply,
        )

    pending = sum(len(r.changes) for r in reports if not r.applied) + (0 if do_apply else len(archived))
    if args.json:
        print(json.dumps({
            "schema_version": SCHEMA_VERSION,
            "applied": do_apply,
            "pending": pending,
            "files": [asdict(r) for r in reports],
            "archived_autotune": [asdict(c) for c in archived],
        }, indent=2))
    else:
        if args.quiet_ok and pending == 0 and not archived and not any(r.applied or r.error or r.recommendations for r in reports):
            pass
        else:
            print(format_reports_human(reports))
            for ch in archived:
                verb = "archived" if do_apply else "would archive"
                print(f"  {verb}: {ch.old} -> {ch.new} ({ch.reason})")
    if do_apply:
        return 1 if any(r.error for r in reports) else 0
    return 1 if pending > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
