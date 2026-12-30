"""Shared hardware- and OS-adaptive model profile advisor for Strata.

Single source of truth for:
  - Official model-card sampling and reasoning/thinking defaults per model family
  - Hardware-adaptive environment tuning flags (never bleeding RDNA2 flags onto
    RDNA3/RDNA4/CUDA, Linux glibc MALLOC_* onto Windows, or Windows WDDM flags onto Linux)
  - Dynamic VRAM reserve, CPU expert thread count, and default KV format heuristics
  - Standardized hardware summary metadata for saved setup state files

Zero hardcoded operator paths or GPU-model assumptions.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from . import model_state, therock


_CANONICAL_SAMPLING_AND_THINKING: dict[str, dict[str, Any]] = {
    "q40": {
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "sampling_off": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        },
        "reasoning_effort": "high",
        "reasoning_effort_map": {
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh",
            "none": None,
            "off": None,
        },
        "reasoning_budget_tokens": 262144,
        "no_think_switch": True,
        "effort_position": "end",
        "reasoning_loop_recovery": "recover",
        "reasoning_close_retry": True,
        "content_loop_recovery": "stop",
        "fit_max_tokens": True,
        "answer_room": True,
    },
    "q38": {
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
        "sampling_off": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        },
        "reasoning_loop_recovery": "recover",
        "reasoning_close_retry": True,
        "content_loop_recovery": "stop",
        "fit_max_tokens": True,
        "answer_room": True,
    },
    # Muse Glimmer 1.5: engine rejects presence_penalty/frequency_penalty/repetition_penalty with HTTP 400.
    "glimmer15": {
        "sampling": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
        },
        "reasoning_effort": "xhigh",
        "reasoning_effort_map": {
            "none": None,
            "off": None,
            "minimal": None,
            "disabled": None,
            "false": None,
            "0": None,
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh",
            "maximum": "xhigh",
        },
    },
    # NemoChonk-Nano-95B-A7B: engine rejects penalties with HTTP 400 (model card: never use repetition_penalty).
    "nemochonk": {
        "sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
        },
        "reasoning_effort": "high",
        "reasoning_effort_map": {
            "none": None,
            "off": None,
            "minimal": "low",
            "disabled": None,
            "false": None,
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "max",
            "max": "max",
            "maximum": "max",
        },
    },
    "inkling2mini": {
        "sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.0,
            "presence_penalty": 0.0,
        },
        "reasoning_effort": 0.2,
        "think_end": "<|content_text|>",
        "drafting": "auto",
        "parallel": 1,
    },
}


def _norm_os_tag(os_tag: str | None = None) -> str:
    if os_tag:
        raw = os_tag.strip().lower()
        if raw in ("nt", "win", "win32", "windows"):
            return "windows"
        return "linux" if raw in ("posix", "linux") else raw
    return "windows" if os.name == "nt" else "linux"


def model_sampling_and_thinking(family: str) -> dict[str, Any]:
    """Return a deep copy of official model-card sampling and thinking settings for `family`."""
    norm = model_state.normalize_model(family)
    if norm not in _CANONICAL_SAMPLING_AND_THINKING:
        raise ValueError(f"Unsupported model family for sampling/thinking profile: {family!r}")
    return copy.deepcopy(_CANONICAL_SAMPLING_AND_THINKING[norm])


def recommend_vram_reserve_mib(gpu: Any, *, os_tag: str | None = None) -> int:
    """Return a safe VRAM reserve (MiB) tailored to discrete vs UMA and total VRAM."""
    _ = _norm_os_tag(os_tag)
    if getattr(gpu, "is_uma", False):
        return 1024
    vram_mib = int(getattr(gpu, "vram_total_mib", 0) or 0)
    if vram_mib == 0 or vram_mib >= 12_288:
        return 2048
    return 1024


def recommend_cpu_experts(cpu: Any) -> int:
    """Return NemoChonk `--cpu-experts` scaled to host logical CPU threads."""
    cores = max(2, int(getattr(cpu, "logical_cores", 0) or 8))
    if cores >= 16:
        return 12
    if cores >= 8:
        return max(4, cores - 4)
    return max(2, cores // 2)


def recommend_kv_format(family: str, gpu: Any) -> str | None:
    """Return the optimal KV cache format for `family` on `gpu`."""
    norm = model_state.normalize_model(family)
    if norm == "q40":
        return "fp8" if getattr(gpu, "supports_fp8_kv", False) else "nvfp4"
    if norm == "q38":
        if str(getattr(gpu, "family", "") or "").lower() == "rdna2" and not bool(getattr(gpu, "is_uma", False)):
            return "nvfp4"
        return "fp16"
    if norm == "glimmer15":
        is_uma = bool(getattr(gpu, "is_uma", False))
        vram_mib = int(getattr(gpu, "vram_total_mib", 0) or 0)
        return "q8_0" if (not is_uma and vram_mib >= 24_576) else "q4_0"
    if norm == "nemochonk":
        return "q8_0"
    return None


def _is_rdna1_or_2(gpu: Any) -> bool:
    fam = str(getattr(gpu, "family", "") or "").lower()
    arch = str(getattr(gpu, "arch", "") or "").split(":", 1)[0].strip().lower()
    return fam == "rdna2" or arch.startswith("gfx101")


def recommend_q40_pcie_frac(gpu: Any) -> float:
    """Return default --pcie-frac for Qwen4 (q40).
    Discrete 16+ GiB RDNA2 uses 0.0 paired with STRATA_VERIFY_DEVICE_HITS=1
    (RX 6800 interleaved A/B: +6.4..+9.3% decode, bit-exact, ~0% PP diff)."""
    fam = str(getattr(gpu, "family", "") or "").lower()
    is_uma = bool(getattr(gpu, "is_uma", False))
    vram_mib = int(getattr(gpu, "vram_total_mib", 0) or 0)
    if fam == "rdna2" and not is_uma and vram_mib >= 15_360:
        return 0.0
    return 0.3


def _resolve_tuning_path(
    *,
    gpu: Any,
    eff_os: str,
    tools_hip_dir: Path | None,
    geometry: str | None,
    rocblas_version: str | None,
) -> str | None:
    if str(getattr(gpu, "backend", "") or "").lower() != "hip":
        return None
    if tools_hip_dir is None or not Path(tools_hip_dir).is_dir():
        return None
    rb_ver = rocblas_version or getattr(gpu, "rocblas_version", None)
    arch = str(getattr(gpu, "arch", "") or "").split(":", 1)[0].strip().lower() or "gfx1030"
    tbl, mode = therock.resolve_rocblas_tuning(
        Path(tools_hip_dir),
        arch,
        geometry=geometry,
        rocblas_version=rb_ver,
        os_tag=eff_os,
    )
    if not tbl:
        return None
    if mode == "exact":
        return tbl
    fam = str(getattr(gpu, "family", "") or "").lower()
    if fam in ("rdna2", "cdna"):
        return tbl
    return None


def resolve_active_tuning_dir(repo_root: Path, explicit_therock_root: str | None = None) -> Path:
    """Prefer the active TheRock sha16 V2 table dir, falling back to terminal/tools/hip."""
    from . import tune_hermetic
    root = Path(repo_root)
    try:
        ident = tune_hermetic.active_rocblas_identity(
            explicit_root=explicit_therock_root or None,
            repo_root=root,
        )
        if ident.tables_dir.is_dir() and any(p.suffix == ".txt" for p in ident.tables_dir.iterdir() if p.is_file()):
            return ident.tables_dir
    except Exception:
        pass
    cur = root / "therock" / "tables" / "current"
    if cur.is_dir() and any(p.suffix == ".txt" for p in cur.iterdir() if p.is_file()):
        return cur
    return root / "terminal" / "tools" / "hip"


def _windows_wddm_budget_off(gpu: Any, eff_os: str) -> bool:
    if eff_os != "windows":
        return False
    if str(getattr(gpu, "backend", "") or "").lower() != "hip":
        return False
    if getattr(gpu, "is_uma", False):
        return False
    vram_mib = int(getattr(gpu, "vram_total_mib", 0) or 0)
    return vram_mib == 0 or vram_mib >= 12_288


def recommend_family_env(
    family: str,
    *,
    cpu: Any,
    gpu: Any,
    mem: Any,
    os_tag: str | None = None,
    tools_hip_dir: Path | None = None,
    rocblas_version: str | None = None,
    kv_format: str | None = None,
) -> dict[str, str]:
    """Compute hardware- and OS-adaptive environment variables for `family`."""
    _ = (cpu, mem)
    norm = model_state.normalize_model(family)
    eff_os = _norm_os_tag(os_tag)
    backend = str(getattr(gpu, "backend", "") or "").lower()
    gpu_family = str(getattr(gpu, "family", "") or "").lower()
    is_hip = backend == "hip"
    env: dict[str, str] = {}

    if norm == "q40":
        env.update({
            "GPU_PINNED_MIN_XFER_SIZE": "1048576",
            "STRATA_L3_LOOKAHEAD": "0",
            "STRATA_B6_MMVQ_ROWS": "1",
            "STRATA_PREFILL_EQUAL": "0",
        })
        if eff_os == "linux":
            env.update({
                "MALLOC_MMAP_THRESHOLD_": "268435456",
                "MALLOC_TRIM_THRESHOLD_": "4294967296",
                "MALLOC_TOP_PAD_": "268435456",
            })
        if gpu_family == "rdna2":
            sh_stream = "1" if eff_os == "linux" else "0"
            env.update({
                "STRATA_HIP_PROMPT_F16": "1",
                "STRATA_SH_STREAM": sh_stream,
                "STRATA_SPEC_PCUM": "1",
                "STRATA_SPEC_PCUM_S1": "0.20",
                "STRATA_LOOKUP_CAP_T": "3",
                "STRATA_EXPDEC": "1",
                "STRATA_EXPDEC_R": "2",
                "STRATA_EXPDEC_MINB": "2",
                "STRATA_EXPDEC_MINB_KQ": "2",
                "STRATA_EXPDEC_GSW_KQ": "1",
                "STRATA_EXPDEC_DOWN": "1",
                "STRATA_EXPDEC_DR": "4",
                "STRATA_EXPDEC_DRB": "0",
                "STRATA_W32_FDOT2": "1",
                "STRATA_RDNA_KQ_GFX1030": "1",
                "STRATA_MULTI_BLOCK_ARGMAX": "1",
                "STRATA_ARGMAX_ROWS": "1",
                "STRATA_QFUSE": "1",
                "STRATA_PLE_BATCH": "1",
                "STRATA_ROUTE_RESIDENT": "1.25",
                "STRATA_ROUTE_RESIDENT_RANKS": "6-9",
                "STRATA_MTP_MIN_P": "0",
            })
            if not bool(getattr(gpu, "is_uma", False)) and int(getattr(gpu, "vram_total_mib", 0) or 0) >= 15_360:
                env["STRATA_VERIFY_DEVICE_HITS"] = "1"
        elif gpu_family in ("rdna3", "rdna35_apu", "rdna4"):
            env["STRATA_DFLASH_WMMA"] = "1"
            if gpu_family == "rdna4":
                env["STRATA_SH_STREAM"] = "0"
        if eff_os == "windows" and is_hip:
            # STRATA_VERIFY_ASYNC_LAUNCH=1 caused 0x119 BSODs on RX 6800M (gfx1031) WDDM
            # (Kickskii/Strata-gfx1031-fork, MIT); keep it off on RDNA1/2.
            env.update({
                "STRATA_VERIFY_ASYNC_LAUNCH": "0" if gpu_family in ("rdna1", "rdna2") else "1",
                "GPU_ENABLE_PAL_SDMA": "1",
            })
            if _windows_wddm_budget_off(gpu, eff_os):
                env["STRATA_WDDM_BUDGET"] = "0"
        tbl = _resolve_tuning_path(
            gpu=gpu, eff_os=eff_os, tools_hip_dir=tools_hip_dir,
            geometry="q4_lite", rocblas_version=rocblas_version,
        )
        if tbl:
            env["STRATA_ROCBLAS_TUNING"] = tbl
        return env

    if norm == "q38":
        env.update({
            "GPU_PINNED_MIN_XFER_SIZE": "1048576",
            "STRATA_L3_LOOKAHEAD": "0",
            "STRATA_SPEC_PCUM": "1",
            "STRATA_LOOKUP_CAP_T": "3",
            "STRATA_B6_MMVQ_ROWS": "1",
            "STRATA_PREFILL_EQUAL": "0",
        })
        if eff_os == "linux":
            env.update({
                "MALLOC_MMAP_THRESHOLD_": "268435456",
                "MALLOC_TRIM_THRESHOLD_": "4294967296",
                "MALLOC_TOP_PAD_": "268435456",
            })
        if gpu_family == "rdna2":
            env.update({
                "STRATA_HIP_PROMPT_F16": "1",
                "STRATA_SH_STREAM": "1" if eff_os == "linux" else "0",
                "STRATA_SPEC_PCUM_S1": "0.20",
                "STRATA_EXPDEC": "1",
                "STRATA_EXPDEC_R": "2",
                "STRATA_EXPDEC_MINB": "2",
                "STRATA_EXPDEC_MINB_KQ": "2",
                "STRATA_EXPDEC_GSW_KQ": "1",
                "STRATA_EXPDEC_DOWN": "1",
                "STRATA_EXPDEC_DR": "4",
                "STRATA_EXPDEC_DRB": "0",
                "STRATA_W32_FDOT2": "1",
                "STRATA_RDNA_KQ_GFX1030": "1",
                "STRATA_MULTI_BLOCK_ARGMAX": "1",
                "STRATA_ARGMAX_ROWS": "1",
                "STRATA_QFUSE": "1",
                "STRATA_PLE_BATCH": "1",
            })
            if not bool(getattr(gpu, "is_uma", False)) and int(getattr(gpu, "vram_total_mib", 0) or 0) >= 15_360:
                env["STRATA_VERIFY_DEVICE_HITS"] = "1"
        elif gpu_family == "rdna4":
            env["STRATA_SH_STREAM"] = "0"
        if eff_os == "windows" and is_hip:
            # STRATA_VERIFY_ASYNC_LAUNCH=1 caused 0x119 BSODs on RX 6800M (gfx1031) WDDM
            # (Kickskii/Strata-gfx1031-fork, MIT); keep it off on RDNA1/2.
            env.update({
                "STRATA_VERIFY_ASYNC_LAUNCH": "0" if gpu_family in ("rdna1", "rdna2") else "1",
                "GPU_ENABLE_PAL_SDMA": "1",
            })
            if _windows_wddm_budget_off(gpu, eff_os):
                env["STRATA_WDDM_BUDGET"] = "0"
        tbl = _resolve_tuning_path(
            gpu=gpu, eff_os=eff_os, tools_hip_dir=tools_hip_dir,
            geometry=None, rocblas_version=rocblas_version,
        )
        if tbl:
            env["STRATA_ROCBLAS_TUNING"] = tbl
        return env

    if norm == "glimmer15":
        if is_hip and _is_rdna1_or_2(gpu):
            env["STRATA_GLIMMER_BF16_MMVF"] = "1"
        if eff_os == "windows" and is_hip:
            env["GPU_ENABLE_PAL_SDMA"] = "1"
            if _windows_wddm_budget_off(gpu, eff_os):
                env["STRATA_WDDM_BUDGET"] = "0"
        elif eff_os == "linux" and is_hip:
            env["HSA_ENABLE_SDMA"] = "1"
        tbl = _resolve_tuning_path(
            gpu=gpu, eff_os=eff_os, tools_hip_dir=tools_hip_dir,
            geometry="glimmer", rocblas_version=rocblas_version,
        )
        if tbl:
            env["STRATA_GLIMMER_ROCBLAS_TUNING"] = tbl
        for bad in model_state.ENGINE_FAMILIES["glimmer15"].get("never_env", ()):
            env.pop(bad, None)
        return env

    if norm == "nemochonk":
        env.update({
            "STRATA_NEMOCHONK_KV_TYPE": kv_format or recommend_kv_format("nemochonk", gpu) or "q8_0",
            "STRATA_NEMOCHONK_SPEC_MTP": "1",
            "STRATA_NEMOCHONK_SPEC_MTP_GATE": "0.0",
            "STRATA_NEMOCHONK_MTP_HOT_EXPERTS": "256",
            "STRATA_NEMOCHONK_MTP_ROUTER_MODE": "1",
            "STRATA_NEMOCHONK_MTP_DEPTH": "5",
            "STRATA_NEMOCHONK_DRAFT_CUTOFF": "0.20",
            "STRATA_NEMOCHONK_SPEC_CPU_MISS": "1",
            "STRATA_NEMOCHONK_CPU_INT8": "0",
            "STRATA_NEMOCHONK_EXPERT_INT8_MODE": "2",
            "STRATA_NEMOCHONK_CPU_MAX_PINNED": "6",
            "STRATA_NEMOCHONK_PROMO_BUDGET": "2",
            "STRATA_NEMOCHONK_ADMIT_MARGIN": "1.15",
        })
        if is_hip:
            env.update({
                "STRATA_NEMOCHONK_HIP_LDS_TOKEN_BATCH": "1",
                "STRATA_NEMOCHONK_HIP_LDS_ROWS_PER_WARP": "2",
                "STRATA_NEMOCHONK_HIP_DEDUP": "1",
                "STRATA_NEMOCHONK_GGUF_Q8": "1",
                "STRATA_NEMOCHONK_GGUF_SDOT4": "1",
                "STRATA_NEMOCHONK_GGUF_CPU_AVX2": "1",
            })
            if eff_os == "windows":
                env["GPU_ENABLE_PAL_SDMA"] = "1"
                if _windows_wddm_budget_off(gpu, eff_os):
                    env["STRATA_WDDM_BUDGET"] = "0"
            elif eff_os == "linux":
                env["HSA_ENABLE_SDMA"] = "1"
            if gpu_family == "rdna2":
                env["STRATA_NEMOCHONK_RDNA2_HHS"] = "1"
                arch = str(getattr(gpu, "arch", "") or "").split(":", 1)[0].strip().lower()
                if arch == "gfx1030":
                    env["STRATA_NEMOCHONK_R2_SDOT4"] = "3"
            tbl = _resolve_tuning_path(
                gpu=gpu, eff_os=eff_os, tools_hip_dir=tools_hip_dir,
                geometry="nemochonk", rocblas_version=rocblas_version,
            )
            if tbl:
                env["STRATA_ROCBLAS_TUNING"] = tbl
        return env

    if norm == "inkling2mini":
        if is_hip:
            if eff_os == "windows":
                env["GPU_ENABLE_PAL_SDMA"] = "1"
                if _windows_wddm_budget_off(gpu, eff_os):
                    env["STRATA_WDDM_BUDGET"] = "0"
            elif eff_os == "linux":
                env["HSA_ENABLE_SDMA"] = "1"
            tbl = _resolve_tuning_path(
                gpu=gpu, eff_os=eff_os, tools_hip_dir=tools_hip_dir,
                geometry="inkling", rocblas_version=rocblas_version,
            )
            if tbl:
                env["STRATA_INK_ROCBLAS_TUNING"] = tbl
        return env

    raise ValueError(f"Unsupported model family for env tuning: {family!r}")


def hardware_summary(cpu: Any, mem: Any, gpu: Any, *, os_tag: str | None = None) -> dict[str, Any]:
    """Return a normalized hardware metadata block for saved setup state files."""
    return {
        "os": _norm_os_tag(os_tag),
        "cpu_model": getattr(cpu, "model_name", "") or getattr(cpu, "model", ""),
        "cpu_logical_cores": int(getattr(cpu, "logical_cores", 0) or 0),
        "cpu_isa": getattr(cpu, "isa_class", "other"),
        "gpu_backend": getattr(gpu, "backend", "other"),
        "gpu_arch": getattr(gpu, "arch", "unknown"),
        "gpu_family": getattr(gpu, "family", "other"),
        "gpu_name": getattr(gpu, "name", ""),
        "vram_total_mib": int(getattr(gpu, "vram_total_mib", 0) or 0),
        "is_uma": bool(getattr(gpu, "is_uma", False)),
        "ram_total_gib": float(getattr(mem, "ram_total_gib", 0.0) or 0.0),
    }


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    from . import q4_setup

    ap = argparse.ArgumentParser(description="Emit recommended family env & defaults as JSON")
    ap.add_argument("--family", required=True, help="Canonical model family (q40, q38, glimmer15, nemochonk, ink)")
    ap.add_argument("--kv", default=None, help="Explicit KV format override")
    ap.add_argument("--os", dest="os_tag", default=None, help="Target OS tag (linux or windows)")
    ap.add_argument("--tools-hip-dir", default=None, help="Optional rocBLAS tuning tables directory")
    args = ap.parse_args(argv)

    norm = model_state.normalize_model(args.family)
    gpu = q4_setup.detect_gpu()
    cpu = q4_setup.detect_cpu()
    mem = q4_setup.detect_memory()
    eff_os = _norm_os_tag(args.os_tag)
    hip_dir = Path(args.tools_hip_dir) if args.tools_hip_dir else None
    kv = args.kv or recommend_kv_format(norm, gpu)
    env = recommend_family_env(
        norm, cpu=cpu, gpu=gpu, mem=mem, os_tag=eff_os, tools_hip_dir=hip_dir, kv_format=kv,
    )
    out = {
        "family": norm,
        "os": eff_os,
        "gpu_arch": str(getattr(gpu, "arch", "") or "unknown"),
        "gpu_family": str(getattr(gpu, "family", "") or "other"),
        "vram_total_mib": int(getattr(gpu, "vram_total_mib", 0) or 0),
        "is_uma": bool(getattr(gpu, "is_uma", False)),
        "kv_format": kv,
        "vram_reserve_mib": recommend_vram_reserve_mib(gpu, os_tag=eff_os),
        "pcie_frac": recommend_q40_pcie_frac(gpu) if norm in ("q40", "q38") else None,
        "env": dict(sorted(env.items())),
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
