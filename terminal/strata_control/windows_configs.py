"""Generate optimal runnable Windows serve JSONs for all 5 Strata model families.

Uses `strata_control.model_profiles` as the single source of truth for hardware-
and OS-adaptive env tuning, official model-card sampling and thinking defaults,
VRAM reserve, and NemoChonk CPU expert counts. Zero hardcoded paths or GPU-model
assumptions; safely skips broken/0-byte Linux symlinks (`WinError 448`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

from . import model_profiles, q4_setup, therock


def _is_valid_file(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _is_valid_dir(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_dir()
    except OSError:
        return False


def _backup_if_diff(target: Path, new_text: str) -> Path | None:
    if not target.is_file():
        return None
    try:
        if target.read_text(encoding="utf-8", errors="replace") == new_text:
            return None
    except OSError:
        return None
    ts = time.strftime("%Y%m%d-%H%M%S")
    bak = target.with_name(f"{target.name}.bak-setup-{ts}")
    shutil.copy2(target, bak)
    return bak


def _write_json(out_dir: Path, name: str, obj: dict[str, Any]) -> tuple[str, str | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(obj, indent=2) + "\n"
    target = out_dir / name
    bak = _backup_if_diff(target, body)
    target.write_text(body, encoding="utf-8")
    return str(target), (str(bak) if bak is not None else None)


def _find_first(roots: Sequence[Path], rel_candidates: Sequence[str]) -> Path | None:
    for rel in rel_candidates:
        for r in roots:
            p = r / rel.replace("\\", "/")
            if _is_valid_file(p):
                return p
    return None


def _dedup_roots(raw_roots: Sequence[str | Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for item in raw_roots:
        for part in str(item).split(";"):
            part = part.strip()
            if not part:
                continue
            p = Path(part)
            key = str(p).lower().rstrip("\\/")
            if key not in seen and _is_valid_dir(p):
                seen.add(key)
                out.append(p)
    return out


def generate_all_windows_configs(
    *,
    models_roots: Sequence[str | Path],
    repo_root: Path,
    out_dir: Path | None = None,
    families: Sequence[str] = ("all",),
) -> dict[str, Any]:
    roots = _dedup_roots(models_roots)
    if not roots:
        raise FileNotFoundError(f"No readable model root directories found in: {list(models_roots)}")

    env_dir = os.environ.get("NOTENSOR_STATE_DIR") or os.environ.get("NOTENSOR_WIN")
    default_out = Path(env_dir) if env_dir else ((Path.home() / ".notensor") if os.name == "nt" else (Path(repo_root) / "logs" / "windows-configs"))
    target_dir = Path(out_dir) if out_dir else default_out
    term_dir = Path(repo_root) / "terminal"
    explicit_tr = os.environ.get("NOTENSOR_THEROCK_ROOT") or None
    hip_dir = model_profiles.resolve_active_tuning_dir(Path(repo_root), explicit_tr)

    cpu = q4_setup.detect_cpu()
    mem = q4_setup.detect_memory()
    gpu = q4_setup.detect_gpu()
    stack = therock.discover_therock(explicit_root=explicit_tr, repo_root=repo_root)
    rb_ver = (stack.rocblas_version if stack else None) or gpu.rocblas_version
    backend = gpu.backend if gpu.backend in ("hip", "cuda") else "hip"
    reserve_mib = model_profiles.recommend_vram_reserve_mib(gpu, os_tag="windows")
    cpu_experts = model_profiles.recommend_cpu_experts(cpu)

    lib_dirs: list[str] = []
    if stack and stack.bin_dir:
        lib_dirs.append(str(stack.bin_dir))
    elif os.environ.get("NOTENSOR_THEROCK_ROOT"):
        lib_dirs.append(str(Path(os.environ["NOTENSOR_THEROCK_ROOT"]) / "bin"))

    want = {f.strip().lower() for f in families if f.strip()}
    do_all = not want or "all" in want
    written: list[str] = []
    backups: list[str] = []
    skipped: dict[str, str] = {}
    warnings: list[str] = []
    q38_pack_ready: bool | None = None
    q38_mtp_ready: bool | None = None

    def _record(path_s: str, bak_s: str | None) -> None:
        written.append(path_s)
        if bak_s:
            backups.append(bak_s)

    # 1. Qwen4-35B-A3B (q40, q40-512k, q40-1m)
    if do_all or any(k in want for k in ("q40", "q40-512k", "q40-1m")):
        q4_root = None
        for r in roots:
            try:
                quants, _ = q4_setup.scan_q4_assets(r)
                if any(_is_valid_file(q.trunk_gguf) for q in quants):
                    q4_root = r
                    break
            except OSError:
                continue
        if q4_root is not None:
            res = q4_setup.generate_windows_serve_configs(
                models_root=q4_root, repo_root=repo_root, out_dir=target_dir, reserve_mib=reserve_mib,
            )
            written.extend(res["written"])
            backups.extend(res["backups"])
        else:
            skipped["q40"] = "no valid non-empty pack-*/trunk40-*.gguf found"

    # 2. Muse-Glimmer-1.5-30B (glimmer15, glimmer15-128k)
    if do_all or any(k in want for k in ("glimmer", "glimmer15", "glimmer15-128k")):
        gl_exe = term_dir / "glimmer_windows_build" / "strata-glimmer15.exe"
        if not _is_valid_file(gl_exe):
            gl_compat = term_dir / "glimmer_windows_build" / "strata-glimmer.exe"
            if _is_valid_file(gl_compat):
                gl_exe = gl_compat
        gl_target = _find_first(roots, (
            r"muse-glimmer15-int4\fq4-hybrid\target-hybrid.fq4.json",
            r"muse-glimmer15\Muse-Glimmer-1.5-30B-IQ2_XXS.gguf",
            r"muse-glimmer15\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf",
            r"muse-glimmer15\Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf",
        ))
        gl_draft = None
        if gl_target is not None:
            if gl_target.name.endswith(".fq4.json"):
                gl_draft = _find_first(roots, (
                    r"muse-glimmer15-int4\fq4\drafter.fq4.json",
                    r"muse-glimmer15\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
                ))
            else:
                gl_draft = _find_first(roots, (
                    r"muse-glimmer15\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
                    r"muse-glimmer15\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                ))
        gl_mmproj = _find_first(roots, (
            r"muse-glimmer15\mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        ))
        if _is_valid_file(gl_exe) and gl_target is not None:
            if gl_target.name.endswith(".fq4.json") and int(getattr(gpu, "vram_total_mib", 0) or 0) in range(1, 17408):
                warnings.append(
                    "glimmer15 selected FQ4-hybrid (~13.9 GiB VRAM) on a <=16 GiB Windows GPU: "
                    "at 4K+ context desktop WDDM overhead can cause shared-RAM thrashing; "
                    "prefer IQ2_XXS (~10.0 GiB) or close GPU apps for long prompts."
                )
            gl_kv = model_profiles.recommend_kv_format("glimmer15", gpu) or "q4_0"
            gl_env = model_profiles.recommend_family_env(
                "glimmer15", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=gl_kv,
            )
            gl_st = model_profiles.model_sampling_and_thinking("glimmer15")
            for fname, variant, mname, cap, lname in (
                ("glimmer15-windows.json", "32k", "muse-glimmer-1.5-30b-fq4", "32768", "strata-glimmer15-serve.log"),
                ("glimmer15-128k-windows.json", "128k", "muse-glimmer-1.5-30b-fq4-128k", "131072", "strata-glimmer15-128k-serve.log"),
            ):
                obj = {
                    "schema_version": 2,
                    "identity": {
                        "family": "glimmer15",
                        "architecture": "dense_swa_full_nope",
                        "variant": variant,
                        "model_name": mname,
                        "description": f"Muse Glimmer 1.5 30B dense hybrid SWA (RoPE) + full attention (NoPE), Windows {variant.upper()} context preset",
                        "exe": str(gl_exe),
                        "cwd": str(gl_exe.parent),
                        "tokenizer": str(Path(repo_root) / "models/glimmer15/tokenizer"),
                        "log": str(target_dir / "logs" / lname),
                        "backend": backend,
                        "port": 23420,
                        "lib_dirs": lib_dirs,
                    },
                    "paths": {
                        "model": str(gl_target),
                        "pack": None,
                        "ple_gguf": None,
                        "expert_profile": None,
                    },
                    "context": {
                        "max_tokens": int(cap),
                        "kv_format": gl_kv,
                        "kv_resident_tokens": None,
                        "elastic": True,
                        "kv_init_tokens": 4096,
                        "vram_reserve_mib": None,
                        "prompt_cache": None,
                    },
                    "arch_options": {
                        "kind": "dense_swa_full_nope",
                    },
                    "draft": (
                        {
                            "mode": "glimmer_draft",
                            "enabled": True,
                            "model": str(gl_draft),
                            "tap": None,
                            "fallback": None,
                            "vocab": None,
                            "spec_len": None,
                            "spec_min_p": None,
                            "confidence": None,
                            "temp": None,
                            "survival_thresh": None,
                            "auto_solo": None,
                        }
                        if gl_draft is not None
                        else None
                    ),
                    "media": {
                        "vision_mode": "in_process_cpu" if gl_mmproj is not None else "off",
                        "mmproj": str(gl_mmproj) if gl_mmproj is not None else None,
                        "pack": None,
                        "exe": None,
                        "cpu_exe": None,
                        "elastic": None,
                        "elastic_mib": None,
                        "elastic_idle_s": None,
                        "max_tokens": None,
                        "threads": None,
                        "video": None,
                    },
                    "serve": q4_setup._build_serve_v2_block(gl_st),
                    "env": dict(gl_env),
                }
                q4_setup._validate_serve_v2_or_raise(obj, fname)
                _record(*_write_json(target_dir, fname, obj))
        else:
            skipped["glimmer15"] = "missing strata-glimmer.exe or valid model file"

    # 3. NemoChonk-Nano-95B-A7B (nemochonk, nemochonk-512k, nemochonk-1m)
    if do_all or any(k in want for k in ("nemochonk", "nemochonk-512k", "nemochonk-1m")):
        nc_exe = term_dir / "nemochonk_windows_build" / "strata-nemochonk.exe"
        nc_pack = _find_first(roots, (
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Ultra-trunk-MX.strata",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Ultra.strata",
            r"nemochonk-nano\iq3xxs\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf",
        ))
        nc_dmtp = _find_first(roots, (r"nemochonk-nano\NemoChonk-Nano-95B-A7B-DMTP5.strata",))
        nc_vis = _find_first(roots, (r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Vision.strata",))
        if _is_valid_file(nc_exe) and nc_pack is not None:
            nc_kv = model_profiles.recommend_kv_format("nemochonk", gpu) or "q8_0"
            nc_env = model_profiles.recommend_family_env(
                "nemochonk", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=nc_kv,
            )
            nc_st = model_profiles.model_sampling_and_thinking("nemochonk")
            nc_env_v2 = {
                k: v for k, v in nc_env.items() if k not in ("STRATA_NEMOCHONK_KV_TYPE", "NCX_KV_TYPE")
            }
            for fname, variant, mname, ctx, lname in (
                ("nemochonk-windows.json", "128k", "nemochonk-nano-95b-a7b-ultra", "131072", "strata-nemochonk-serve.log"),
                ("nemochonk-512k-windows.json", "512k", "nemochonk-nano-95b-a7b-ultra-512k", "524288", "strata-nemochonk-512k-serve.log"),
                ("nemochonk-1m-windows.json", "1m", "nemochonk-nano-95b-a7b-ultra-1m", "1048576", "strata-nemochonk-1m-serve.log"),
            ):
                nc_is_gguf = nc_pack.suffix.lower() == ".gguf"
                use_dmtp5 = nc_dmtp is not None and not nc_is_gguf
                # NOTE: serve_schema.py emits `--spec` only when `draft.enabled` is True, so no-DMTP5 uses mode="none", enabled=True, spec_len=0.
                draft_obj = (
                    {
                        "mode": "dmtp5",
                        "enabled": True,
                        "model": str(nc_dmtp),
                        "tap": None,
                        "fallback": None,
                        "vocab": None,
                        "spec_len": 1,
                        "spec_min_p": None,
                        "confidence": None,
                        "temp": None,
                        "survival_thresh": None,
                        "auto_solo": None,
                    }
                    if use_dmtp5
                    else {
                        "mode": "none",
                        "enabled": True,
                        "model": None,
                        "tap": None,
                        "fallback": None,
                        "vocab": None,
                        "spec_len": 0,
                        "spec_min_p": None,
                        "confidence": None,
                        "temp": None,
                        "survival_thresh": None,
                        "auto_solo": None,
                    }
                )
                obj = {
                    "schema_version": 2,
                    "identity": {
                        "family": "nemochonk",
                        "architecture": "moe_dsa_mxfp4",
                        "variant": variant,
                        "model_name": mname,
                        "description": f"NemoChonk Nano 95B-A7B MoE (DSA + MXFP4), Windows {variant.upper()} context preset",
                        "exe": str(nc_exe),
                        "cwd": str(nc_exe.parent),
                        "tokenizer": str(Path(repo_root) / "models/nemochonk/tokenizer"),
                        "log": str(target_dir / "logs" / lname),
                        "backend": backend,
                        "port": 23420,
                        "lib_dirs": lib_dirs,
                    },
                    "paths": {
                        "model": str(nc_pack),
                        "pack": None,
                        "ple_gguf": None,
                        "expert_profile": None,
                    },
                    "context": {
                        "max_tokens": int(ctx),
                        "kv_format": nc_kv,
                        "kv_resident_tokens": None,
                        "elastic": None,
                        "kv_init_tokens": None,
                        "vram_reserve_mib": reserve_mib,
                        "prompt_cache": None,
                    },
                    "arch_options": {
                        "kind": "moe_dsa_mxfp4",
                        "cpu_experts": int(cpu_experts),
                    },
                    "draft": draft_obj,
                    "media": {
                        "vision_mode": "in_process_cpu" if nc_vis is not None else "off",
                        "mmproj": None,
                        "pack": str(nc_vis) if nc_vis is not None else None,
                        "exe": None,
                        "cpu_exe": None,
                        "elastic": None,
                        "elastic_mib": None,
                        "elastic_idle_s": None,
                        "max_tokens": None,
                        "threads": None,
                        "video": None,
                    },
                    "serve": q4_setup._build_serve_v2_block(nc_st),
                    "env": nc_env_v2,
                }
                q4_setup._validate_serve_v2_or_raise(obj, fname)
                _record(*_write_json(target_dir, fname, obj))
        else:
            skipped["nemochonk"] = "missing strata-nemochonk.exe or NemoChonk model (.strata / GSQ-RCO .gguf)"

    # 4. Inkling-2-Mini (ink)
    if do_all or "inkling2mini" in want or "ink" in want:
        ink_exe = _find_first((term_dir / "flash_next_windows_build" / "src",), (
            r"inkling2mini\strata-inkling2mini.exe",
            r"inkling2\strata-inkling2mini.exe",
            r"inkling2\strata-inkling.exe",
        )) or (term_dir / "flash_next_windows_build" / "src" / "inkling2mini" / "strata-inkling2mini.exe")
        ink_gguf = _find_first(roots, (
            r"inkling-2-mini\inkling-2-Mini-UD-IQ1_S.gguf",
            r"inkling-2-mini\Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf",
            r"inkling-2-mini\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            r"inkling-2-mini\Inkling-2-Mini-UD-Q2_K_XL.gguf",
        ))
        if ink_gguf is None:
            for r in roots:
                d = r / "inkling-2-mini"
                if _is_valid_dir(d):
                    for g in sorted(d.glob("*.gguf")):
                        if _is_valid_file(g):
                            ink_gguf = g
                            break
                if ink_gguf is not None:
                    break
        if _is_valid_file(ink_exe) and ink_gguf is not None:
            ink_env = model_profiles.recommend_family_env(
                "inkling2mini", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver,
            )
            ink_st = model_profiles.model_sampling_and_thinking("inkling2mini")
            obj = {
                "schema_version": 2,
                "identity": {
                    "family": "inkling2mini",
                    "architecture": "moe_looped_swa_fp4",
                    "variant": "upstream",
                    "model_name": "inkling-2-mini",
                    "description": "Inkling-2-Mini looped MoE (SWA + FP4), Windows upstream native engine preset",
                    "exe": str(ink_exe),
                    "cwd": str(ink_exe.parent),
                    "tokenizer": str(Path(repo_root) / "models/inkling2mini/tokenizer"),
                    "log": str(target_dir / "logs" / "strata-inkling-2-mini-serve.log"),
                    "backend": backend,
                    "port": 23420,
                    "lib_dirs": lib_dirs,
                },
                "paths": {
                    "model": str(ink_gguf),
                    "pack": None,
                    "ple_gguf": None,
                    "expert_profile": None,
                },
                "context": {
                    "max_tokens": 65536,
                    "kv_format": None,
                    "kv_resident_tokens": None,
                    "elastic": None,
                    "kv_init_tokens": None,
                    "vram_reserve_mib": reserve_mib,
                    "prompt_cache": None,
                },
                "arch_options": {
                    "kind": "moe_looped_swa_fp4",
                    "engine_variant": "upstream_native",
                    "chunk": (
                        1024
                        if (
                            str(getattr(gpu, "family", "") or "").lower() == "rdna2"
                            and not bool(getattr(gpu, "is_uma", False))
                            and int(getattr(gpu, "vram_total_mib", 0) or 0) >= 15_360
                        )
                        else None
                    ),
                    "parallel": int(ink_st.get("parallel", 1)),
                    "loop": {
                        "enabled": True,
                        "layer_range": [6, 17],
                        "passes": 3,
                        "changeable": False,
                        "passes_min": 3,
                        "passes_max": 3,
                        "adapter": None,
                    },
                },
                "draft": (
                    {
                        "mode": "auto",
                        "enabled": True,
                        "model": None,
                        "tap": None,
                        "fallback": None,
                        "vocab": None,
                        "spec_len": None,
                        "spec_min_p": None,
                        "confidence": None,
                        "temp": None,
                        "survival_thresh": None,
                        "auto_solo": None,
                    }
                    if ink_st.get("drafting") == "auto"
                    else None
                ),
                "media": {
                    "vision_mode": "off",
                    "mmproj": None,
                    "pack": None,
                    "exe": None,
                    "cpu_exe": None,
                    "elastic": None,
                    "elastic_mib": None,
                    "elastic_idle_s": None,
                    "max_tokens": None,
                    "threads": None,
                    "video": None,
                },
                "serve": q4_setup._build_serve_v2_block(ink_st),
                "env": dict(ink_env),
            }
            q4_setup._validate_serve_v2_or_raise(obj, "ink-windows.json")
            _record(*_write_json(target_dir, "ink-windows.json", obj))
        else:
            skipped["inkling2mini"] = "missing strata-inkling2mini.exe or valid inkling-2-mini GGUF"

    # 5. Qwen3.8-Flash-Next (q38)
    if do_all or any(k in want for k in ("q38", "q38fn")):
        q38_exe = term_dir / "flash_next_windows_build" / "strata-qwen38fn.exe"
        if not _is_valid_file(q38_exe):
            q38_compat = term_dir / "flash_next_windows_build" / "strata.exe"
            if _is_valid_file(q38_compat):
                q38_exe = q38_compat
        q38_shard = _find_first(roots, (
            r"qwen3.8-flash-next\Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf",
        ))
        q38_pack_ready = False
        q38_mtp_ready = False
        if _is_valid_file(q38_exe) and q38_shard is not None:
            q38_pack = None
            for cand in (
                *(r / "pack" / "qwen38fn-iq1s" for r in roots),
                target_dir / "pack" / "qwen38fn-iq1s",
            ):
                if _is_valid_dir(cand):
                    q38_pack = cand
                    q38_pack_ready = True
                    break
            if q38_pack is None:
                q38_pack = target_dir / "pack" / "qwen38fn-iq1s"
            q38_mtp = None
            for cand in (
                *(r / "pack" / "qwen38fn-mtp-q2_0" for r in roots),
                target_dir / "pack" / "qwen38fn-mtp-q2_0",
            ):
                if _is_valid_file(cand / "dense.txt"):
                    q38_mtp = cand
                    q38_mtp_ready = True
                    break
            q38_kv = model_profiles.recommend_kv_format("q38", gpu) or "fp16"
            q38_env = model_profiles.recommend_family_env(
                "q38", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=q38_kv,
            )
            q38_st = model_profiles.model_sampling_and_thinking("q38")
            prof_q38 = None
            for p_cand in (
                term_dir / "data" / "expert-profile.bin",
            ):
                if _is_valid_file(p_cand):
                    prof_q38 = p_cand
                    break
            dvoc_q38 = term_dir / "data" / "draft_vocab_latin.bin"
            q38_mmproj = _find_first(roots, (
                r"qwen3.8-flash-next\mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf",
            ))
            vis_exe = term_dir / "vision_hip_windows_build" / "bin" / "strata-vision-hip.exe"
            use_q38_vis = q38_mmproj is not None and _is_valid_file(vis_exe)
            q38_draft = (
                {
                    "mode": "mtp",
                    "enabled": True,
                    "model": str(q38_mtp),
                    "tap": None,
                    "fallback": None,
                    "vocab": str(dvoc_q38) if _is_valid_file(dvoc_q38) else None,
                    "spec_len": 6,
                    "spec_min_p": 0.4,
                    "confidence": None,
                    "temp": None,
                    "survival_thresh": None,
                    "auto_solo": None,
                }
                if q38_mtp is not None
                else {
                    "mode": "none",
                    "enabled": True,
                    "model": None,
                    "tap": None,
                    "fallback": None,
                    "vocab": None,
                    "spec_len": 6,
                    "spec_min_p": 0.4,
                    "confidence": None,
                    "temp": None,
                    "survival_thresh": None,
                    "auto_solo": None,
                }
            )
            q38_media = (
                {
                    "vision_mode": "external_gpu",
                    "mmproj": str(q38_mmproj),
                    "pack": None,
                    "exe": str(vis_exe),
                    "cpu_exe": None,
                    "elastic": True,
                    "elastic_mib": 1024,
                    "elastic_idle_s": 180,
                    "max_tokens": 300,
                    "threads": "auto",
                    "video": {
                        "enabled": True,
                        "mode": "auto",
                        "fps": 2.0,
                        "long_edge": 768,
                        "max_frames": 24,
                        "max_pairs": 64,
                        "tokens_per_pair": 256,
                    },
                }
                if use_q38_vis
                else {
                    "vision_mode": "off",
                    "mmproj": None,
                    "pack": None,
                    "exe": None,
                    "cpu_exe": None,
                    "elastic": None,
                    "elastic_mib": None,
                    "elastic_idle_s": None,
                    "max_tokens": None,
                    "threads": None,
                    "video": None,
                }
            )
            obj = {
                "schema_version": 2,
                "identity": {
                    "family": "qwen38fn",
                    "architecture": "moe_ple_gdn_qsa",
                    "variant": "256k",
                    "model_name": "qwen3.8-flash-next",
                    "description": "Qwen3.8 Flash-Next MoE (PLE + GDN + QSA), Windows 256K context preset",
                    "exe": str(q38_exe),
                    "cwd": str(q38_exe.parent),
                    "tokenizer": str(Path(repo_root) / "models/qwen38fn/tokenizer"),
                    "log": str(target_dir / "logs" / "strata-q38fn-serve.log"),
                    "backend": backend,
                    "port": 23420,
                    "lib_dirs": lib_dirs,
                },
                "paths": {
                    "model": str(q38_shard),
                    "pack": str(q38_pack),
                    "ple_gguf": None,
                    "expert_profile": str(prof_q38) if prof_q38 is not None else None,
                },
                "context": {
                    "max_tokens": 262144,
                    "kv_format": q38_kv,
                    "kv_resident_tokens": 32768 if q38_kv == "nvfp4" else None,
                    "elastic": None,
                    "kv_init_tokens": None,
                    "vram_reserve_mib": reserve_mib,
                    "prompt_cache": {
                        "every_tokens": None,
                        "tail": True,
                        "conversation_min_tokens": 1024,
                        "conversation_slots": None,
                        "conversation_mib": 6144,
                        "conversation_spill_persist": True,
                    },
                },
                "arch_options": {
                    "kind": "moe_ple_gdn_qsa",
                    "ple_io": "mmap",
                    "expert_cache": "auto",
                    "expert_cache_per_layer": False,
                    "prefill": (
                        "auto:8192"
                        if (
                            str(getattr(gpu, "family", "") or "").lower() == "rdna2"
                            and not bool(getattr(gpu, "is_uma", False))
                            and int(getattr(gpu, "vram_total_mib", 0) or 0) >= 15_360
                            and float(getattr(mem, "ram_total_gib", 0.0) or 0.0) >= 56.0
                        )
                        else "auto"
                    ),
                    "pcie_frac": 0.3,  # RX 6800 q38_sweep (DH=1): -1.61 ms/w @ 6.2K (60.6->63.0, 19K 66.5->71.8); q40 stays 0
                    "loop": None,
                },
                "draft": q38_draft,
                "media": q38_media,
                "serve": q4_setup._build_serve_v2_block(q38_st),
                "env": dict(q38_env),
            }
            q4_setup._validate_serve_v2_or_raise(obj, "q38-windows.json")
            _record(*_write_json(target_dir, "q38-windows.json", obj))
        else:
            skipped["q38"] = "missing flash_next_windows_build/strata-qwen38fn.exe or Qwen3.8-Flash-Next shard"

    return {
        "written": written,
        "backups": backups,
        "skipped": skipped,
        "warnings": warnings,
        "q38_pack_ready": q38_pack_ready,
        "q38_mtp_ready": q38_mtp_ready,
        "rocblas_version": rb_ver,
        "gpu_arch": gpu.arch,
        "gpu_family": gpu.family,
        "reserve_mib": reserve_mib,
        "cpu_experts": cpu_experts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate optimal runnable Windows serve configs for all 5 Strata families")
    ap.add_argument("--models", nargs="+", default=None, help="One or more model root directories")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default NOTENSOR_STATE_DIR, legacy NOTENSOR_WIN)")
    ap.add_argument("--family", nargs="+", default=["all"], help="Families to emit (all, q40, glimmer15, nemochonk, ink, q38)")
    args = ap.parse_args(argv)

    roots = args.models or ([os.environ["NOTENSOR_MODELS"]] if os.environ.get("NOTENSOR_MODELS") else [])
    if not roots:
        ap.error("pass --models <dir> [dir2 ...] or set NOTENSOR_MODELS")
    res = generate_all_windows_configs(
        models_roots=roots,
        repo_root=Path(__file__).resolve().parents[2],
        out_dir=args.out_dir,
        families=args.family,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
