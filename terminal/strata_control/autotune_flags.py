"""Rule-guided, adaptive autotuner for NoTensorStrata across OS, hardware, and model-quant shifts.

Design:
- Keys cached tuning profiles by a structured fingerprint (hardware, OS/driver/TheRock/rocBLAS hash,
  model geometry & quant signature).
- When a component changes slightly (driver bump, CU count/GPU SKU swap, WDDM display budget shift,
  quant tweak), inherits the nearest prior profile (`similarity_score`) and runs a fast delta
  re-validation instead of tuning blind from scratch.
- Hard safety rules prevent known-broken flags (e.g. `STRATA_HC_PERSIST_FORCE=1` under Clang 24,
  `STRATA_VRAM_ELASTIC_HIP=1` while display is active, dropping below free-VRAM floor, or accepting
  a flag that breaks greedy quality / repetition invariants or regresses prefill beyond budget).
- Noise-resistant decision rule uses median + MAD across repeated runs so transient WDDM/OS spikes
  do not corrupt tuning decisions.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from strata_control import tuning_fingerprint as tf


def default_cache_dir() -> Path:
    """Return the autotune cache directory, honoring ``NOTENSOR_STATE_DIR``."""
    env = os.environ.get("NOTENSOR_STATE_DIR")
    if env:
        return Path(env).expanduser() / "autotune"
    return Path.home() / ".notensor" / "autotune"


DEFAULT_CACHE_DIR = Path.home() / ".notensor" / "autotune"
DEFAULT_GPU_LOCK_PATH: Path | None = None
DEFAULT_LEADERBOARD_PATH = Path(__file__).resolve().parents[1] / "data" / "tune_leaderboard.json"
_TUNE_PHASES: tuple[str, ...] = ("DETECT", "PLAN", "BASELINE", "TRIALS", "SUMMARY", "CONTRIBUTE")
_SECRET_VAL_RE = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{12,}|hf_[A-Za-z0-9]{12,}|Bearer\s+\S+)", re.IGNORECASE)
_ABS_PATH_RE = re.compile(r'(?:[A-Za-z]:[\\/][^\s"\',;]+|/(?:home|mnt|Users|root|tmp|var|opt|etc|usr|srv|media|data)(?:/[^\s"\',;]*)*)')
_ENV_KEY_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_BAK_SUFFIX_RE = re.compile(r"\.bak-autotune-[A-Za-z0-9_-]+$")
_MODE_ALIASES: dict[str, frozenset[str]] = {
    "qwen4": frozenset({"qwen4", "q4_lite", "q4lite"}),
    "q4_lite": frozenset({"qwen4", "q4_lite", "q4lite"}),
    "q4lite": frozenset({"qwen4", "q4_lite", "q4lite"}),
    "qwen38fn": frozenset({"qwen38fn", "flash_next", "flash-next"}),
    "flash_next": frozenset({"qwen38fn", "flash_next", "flash-next"}),
    "flash-next": frozenset({"qwen38fn", "flash_next", "flash-next"}),
    "inkling2": frozenset({"inkling2", "inkling"}),
    "inkling": frozenset({"inkling2", "inkling"}),
    "glimmer15": frozenset({"glimmer15", "glimmer"}),
    "glimmer": frozenset({"glimmer15", "glimmer"}),
    "nemochonk": frozenset({"nemochonk", "ncx"}),
    "ncx": frozenset({"nemochonk", "ncx"}),
}


@dataclasses.dataclass(frozen=True)
class Candidate:
    name: str
    env: dict[str, str]
    priority: int
    domain: str  # "decode" | "prefill" | "memory"
    rationale: str


@dataclasses.dataclass
class SafetyPolicy:
    min_free_vram_mib: int = 1536
    elastic_mib: int = 0
    min_decode_gain_pct: float = 1.5
    min_warmup_gain_pct: float = 2.0
    max_prefill_regression_pct: float = 3.0
    clang_version: str = ""
    display_active: bool = True
    require_output_hash_match: bool = False

    @property
    def effective_vram_floor_mib(self) -> int:
        if self.elastic_mib > 0:
            return max(self.min_free_vram_mib, self.elastic_mib + 256)
        return self.min_free_vram_mib


def evaluate_hard_blocks(fingerprint: Mapping[str, Any], policy: SafetyPolicy) -> dict[str, str]:
    """Return {env_var: reason} for switches permanently disallowed under the active policy/hardware."""
    blocked: dict[str, str] = {}
    sw = fingerprint.get("software", {})
    hw = fingerprint.get("hardware", {})
    os_tag = str(hw.get("os") or "").lower()
    compiler = (policy.clang_version or str(sw.get("compiler_id") or "")).lower()
    if "clang 24" in compiler or "clang-24" in compiler or compiler == "24":
        blocked["STRATA_HC_PERSIST_FORCE"] = (
            "Clang 24 inflates persist_kernel VGPRs (83 -> 152 at T=6), breaking barrier residency"
        )
    if policy.display_active or hw.get("display_active", True):
        blocked["STRATA_VRAM_ELASTIC_HIP"] = (
            "VMM elastic churn is blocked while a display is active (display hang risk)"
        )
    # Convicted switches (AGENTS.md convicted list / measured silicon failures)
    blocked["STRATA_FUSE_WAIT"] = (
        "Convicted flag (AGENTS.md): regresses decode/stability; never re-enable without a scored run"
    )
    blocked["STRATA_DOORBELL_STORE"] = (
        "Convicted flag (AGENTS.md): regresses decode/stability; never re-enable without a scored run"
    )
    blocked["STRATA_RDNA2_SDOT8_FQ4"] = (
        "Convicted RDNA1/2 microkernel: lossy/outlier accuracy degradation (12.4%/39.1% outliers in Q4_256)"
    )
    if os_tag == "windows":
        blocked["STRATA_SH_STREAM"] = (
            "Windows discrete RDNA2: STRATA_SH_STREAM=1 causes -47% TG and +333 MiB graph bloat; enforce 0"
        )
    return blocked


def _blocked_value_reason(
    key: str,
    value: Any,
    blocked: Mapping[str, str],
    fingerprint: Mapping[str, Any],
) -> str | None:
    """Return block reason for (key, value), allowing safe enforced values (e.g. SH_STREAM=0 on Windows)."""
    reason = blocked.get(key)
    if not reason:
        return None
    os_tag = str(fingerprint.get("hardware", {}).get("os") or "").lower()
    if key == "STRATA_SH_STREAM" and os_tag == "windows":
        # Windows enforces STRATA_SH_STREAM=0; allow "0" and block "1" (or any other value).
        if isinstance(value, str) and value.strip() == "0":
            return None
    return reason


def build_tuning_plan(
    fingerprint: Mapping[str, Any],
    *,
    prior_record: Mapping[str, Any] | None = None,
    prior_score: float = 0.0,
    prior_reasons: Sequence[str] = (),
    policy: SafetyPolicy | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Produce an ordered, rule-filtered adaptive candidate queue for the current machine + quant."""
    pol = policy or SafetyPolicy(display_active=bool(fingerprint.get("hardware", {}).get("display_active", True)))
    hw = fingerprint.get("hardware", {})
    mq = fingerprint.get("model_quant", {})
    os_tag = str(hw.get("os") or "linux").lower()
    arch_fam = str(hw.get("arch_family") or "unknown").lower()
    model_fam = str(mq.get("model_family") or "").lower()
    has_ple = bool(mq.get("has_ple", False))
    vram_usable = int(hw.get("vram_usable_bucket_mib") or 0)

    blocked = evaluate_hard_blocks(fingerprint, pol)
    raw_candidates: list[Candidate] = []

    # 1. OS / scheduler / VRAM-budget rules
    if os_tag == "windows":
        raw_candidates.append(
            Candidate(
                name="sh_stream_off",
                env={"STRATA_SH_STREAM": "0"},
                priority=100,
                domain="decode",
                rationale="Windows WDDM can incur heavy multi-stream graph bloat and sync overhead with SH_STREAM=1",
            )
        )
        # Only try bypassing WDDM cap when card is large enough to stay safely above floor.
        if vram_usable == 0 or vram_usable >= 12288:
            raw_candidates.append(
                Candidate(
                    name="wddm_budget_off",
                    env={"STRATA_WDDM_BUDGET": "0"},
                    priority=85,
                    domain="memory",
                    rationale="Reclaims conservative WDDM reserve when post-capture VRAM stays above safety floor",
                )
            )
    else:
        raw_candidates.append(
            Candidate(
                name="sh_stream_off",
                env={"STRATA_SH_STREAM": "0"},
                priority=90,
                domain="decode",
                rationale="Verify whether disabling the shared-expert side stream improves decode on this ROCm stack",
            )
        )

    # 2. Model / quant-family rules
    if has_ple or model_fam == "qwen4":
        raw_candidates.append(
            Candidate(
                name="ple_batch_on",
                env={"STRATA_PLE_BATCH": "1"},
                priority=82,
                domain="decode",
                rationale="Batches verify-window PLE K/V projections on PLE models (Qwen 4)",
            )
        )
    if model_fam == "inkling2" or str(mq.get("quant_family") or "") in ("q2", "q4"):
        raw_candidates.append(
            Candidate(
                name="nvfp4_lean_tail",
                env={"STRATA_HIP_NVFP4_LEAN": "1", "STRATA_HIP_NVFP4_TAIL": "1"},
                priority=78,
                domain="prefill",
                rationale="VOP3-DP4A NVFP4 prefill kernels for Inkling / RDNA2",
            )
        )
    if model_fam in ("glimmer15", "glimmer") and arch_fam in ("rdna1", "rdna2"):
        raw_candidates.append(
            Candidate(
                name="glimmer_bf16_mmvf_on",
                env={"STRATA_GLIMMER_BF16_MMVF": "1"},
                priority=79,
                domain="decode",
                rationale="BF16 MMVF decode path for Glimmer 1.5 on RDNA1/2",
            )
        )

    # 3. General arch-family decode / overlap candidates
    if arch_fam in ("rdna1", "rdna2"):
        raw_candidates.extend(
            [
                Candidate(
                    "expdec_minb_2",
                    {"STRATA_EXPDEC_MINB": "2"},
                    72,
                    "decode",
                    "Lower EXPDEC launch_bounds min-blocks (4 -> 2) for RDNA1/2 register pressure",
                ),
                Candidate(
                    "expdec_gsw_kq_on",
                    {"STRATA_EXPDEC_GSW_KQ": "1"},
                    71,
                    "decode",
                    "Fused gate/up + SwiGLU kernel for K-quant experts on RDNA1/2",
                ),
            ]
        )
    if arch_fam in ("rdna1", "rdna2", "rdna3", "rdna4", "unknown"):
        raw_candidates.extend(
            [
                Candidate("qfuse_on", {"STRATA_QFUSE": "1"}, 74, "decode", "Producer-side q8_1 writes"),
                Candidate("expdec_on", {"STRATA_EXPDEC": "1"}, 73, "decode", "Fused expert decode kernel"),
                Candidate("adapt_overlap_on", {"STRATA_ADAPT_OVERLAP": "1"}, 65, "decode", "Adaptive CPU/GPU overlap"),
                Candidate("lfuse_on", {"STRATA_LFUSE": "1"}, 60, "decode", "Fewer launches around shared expert / KV append"),
                Candidate("tsum_on", {"STRATA_TSUM": "1"}, 55, "decode", "Transposed warp butterfly reductions"),
                Candidate(
                    "attn_lc_m2_on",
                    {"STRATA_ATTN_LANECELL": "1", "STRATA_ATTN_MERGE_V2": "1"},
                    52,
                    "decode",
                    "Lane-cell decode attention + merge v2",
                ),
                Candidate("q8_packed_on", {"STRATA_Q8_PACKED": "1"}, 45, "decode", "Packed Q8_0 decode layout"),
                Candidate(
                    "gr_ord_on",
                    {"STRATA_GR_Q32_G": "2", "STRATA_GR_Q8_PFS": "1"},
                    42,
                    "decode",
                    "Load-ordering hints for Q8/Q32 hyper-connection reads",
                ),
                Candidate("mmq_direct_on", {"STRATA_MMQ_DIRECT": "1"}, 30, "prefill", "Pointer-table direct MMQ (guarded against PF loss)"),
            ]
        )

    # 4. Inherit winning flags from nearest prior profile as first delta validation step
    inherited_env: dict[str, str] = {}
    if prior_record and isinstance(prior_record.get("winning_env"), Mapping):
        for k, v in prior_record["winning_env"].items():
            if isinstance(k, str) and isinstance(v, str) and _blocked_value_reason(k, v, blocked, fingerprint) is None:
                inherited_env[k] = v
        if inherited_env:
            raw_candidates.insert(
                0,
                Candidate(
                    name="inherit_prior",
                    env=dict(inherited_env),
                    priority=120,
                    domain="decode",
                    rationale=f"Re-validate nearest prior (score={prior_score:.1f}, {', '.join(prior_reasons)})",
                ),
            )

    # Filter hard-blocked env vars (value-aware) and keep order deterministic by (-priority, name)
    accepted: list[dict[str, Any]] = []
    skipped_blocked: list[dict[str, Any]] = []
    for c in sorted(raw_candidates, key=lambda x: (-x.priority, x.name)):
        hit = {
            k: reason
            for k, v in c.env.items()
            if (reason := _blocked_value_reason(k, v, blocked, fingerprint)) is not None
        }
        if hit:
            skipped_blocked.append({"name": c.name, "env": c.env, "blocked": hit})
            continue
        accepted.append(dataclasses.asdict(c))

    # Also flag any hard-blocked entries already present in base_env (value-aware)
    base_violations = {
        k: reason
        for k, v in (base_env or {}).items()
        if (reason := _blocked_value_reason(k, v, blocked, fingerprint)) is not None
    }

    return {
        "fingerprint": dict(fingerprint),
        "policy": dataclasses.asdict(pol) | {"effective_vram_floor_mib": pol.effective_vram_floor_mib},
        "prior": {
            "matched": prior_record is not None,
            "score": prior_score,
            "reasons": list(prior_reasons),
            "prior_fingerprint_id": (prior_record or {}).get("fingerprint", {}).get("fingerprint_id", ""),
            "inherited_env": inherited_env,
        },
        "blocked_flags": blocked,
        "base_env_violations": base_violations,
        "candidates": accepted,
        "skipped_candidates": skipped_blocked,
    }


def robust_median_mad(values: Sequence[float]) -> tuple[float, float]:
    """Return (median, MAD) so single OS/WDDM outlier spikes never dominate."""
    xs = [float(v) for v in values]
    if not xs:
        return 0.0, 0.0
    med = float(statistics.median(xs))
    if len(xs) == 1:
        return med, 0.0
    mad = float(statistics.median(abs(x - med) for x in xs))
    return med, mad


def evaluate_trial(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    policy: SafetyPolicy,
) -> tuple[bool, str, dict[str, float]]:
    """Decide whether to accept a candidate trial based on safety, quality, and noise-resistant gain.

    Expected metrics dict keys (lists of floats or single float):
      - quality_ok (bool)
      - free_vram_mib (float)
      - decode_tps (list[float] | float)
      - prefill_tps (list[float] | float)
      - warmup_ms (float, optional)
    """
    if not candidate.get("quality_ok", False):
        return False, "quality probe failed", {}

    free_vram = float(candidate.get("free_vram_mib", -1))
    if free_vram >= 0 and free_vram < policy.effective_vram_floor_mib:
        return (
            False,
            f"free VRAM {free_vram:.0f} MiB below floor {policy.effective_vram_floor_mib} MiB",
            {"free_vram_mib": free_vram},
        )

    def _as_list(val: Any) -> list[float]:
        if val is None:
            return []
        if isinstance(val, (int, float)):
            return [float(val)]
        return [float(x) for x in val]

    b_tg, _ = robust_median_mad(_as_list(baseline.get("decode_tps")))
    c_tg, c_tg_mad = robust_median_mad(_as_list(candidate.get("decode_tps")))
    b_pf, _ = robust_median_mad(_as_list(baseline.get("prefill_tps")))
    c_pf, c_pf_mad = robust_median_mad(_as_list(candidate.get("prefill_tps")))
    b_wu = float(baseline.get("warmup_ms") or 0.0)
    c_wu = float(candidate.get("warmup_ms") or 0.0)

    tg_gain = ((c_tg - b_tg) / b_tg * 100.0) if b_tg > 0 else 0.0
    pf_gain = ((c_pf - b_pf) / b_pf * 100.0) if b_pf > 0 else 0.0
    wu_gain = ((b_wu - c_wu) / b_wu * 100.0) if (b_wu > 0 and c_wu > 0) else 0.0

    deltas = {
        "decode_tps_med": round(c_tg, 2),
        "decode_tps_mad": round(c_tg_mad, 2),
        "decode_gain_pct": round(tg_gain, 2),
        "prefill_tps_med": round(c_pf, 2),
        "prefill_tps_mad": round(c_pf_mad, 2),
        "prefill_gain_pct": round(pf_gain, 2),
        "warmup_gain_pct": round(wu_gain, 2),
    }

    b_hash = str(baseline.get("output_sha256_16") or "")
    c_hash = str(candidate.get("output_sha256_16") or "")
    if b_hash and c_hash:
        hash_ok = b_hash == c_hash
        deltas["output_hash_match"] = 1.0 if hash_ok else 0.0
        if policy.require_output_hash_match and not hash_ok:
            return False, f"greedy output hash mismatch ({b_hash} != {c_hash})", deltas

    if b_pf > 0 and pf_gain < -policy.max_prefill_regression_pct:
        return False, f"prefill regressed {pf_gain:.2f}% (limit -{policy.max_prefill_regression_pct:.2f}%)", deltas

    if tg_gain >= policy.min_decode_gain_pct:
        return True, f"decode improved +{tg_gain:.2f}% (prefill {pf_gain:+.2f}%)", deltas
    if wu_gain >= policy.min_warmup_gain_pct and tg_gain >= -0.5:
        return True, f"window warm-up improved +{wu_gain:.2f}% (decode {tg_gain:+.2f}%)", deltas
    if pf_gain >= policy.min_decode_gain_pct and tg_gain >= -0.5:
        return True, f"prefill improved +{pf_gain:.2f}% (decode {tg_gain:+.2f}%)", deltas
    return False, f"no significant gain (decode {tg_gain:+.2f}%, prefill {pf_gain:+.2f}%, warmup {wu_gain:+.2f}%)", deltas


def load_saved_records(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    cache_dir = default_cache_dir() if cache_dir is None else Path(cache_dir)
    if not cache_dir.is_dir():
        return []
    recs: list[dict[str, Any]] = []
    for p in sorted(cache_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and "fingerprint" in data:
                recs.append(data)
        except Exception:
            continue
    return recs


def save_record_atomic(record: Mapping[str, Any], cache_dir: Path | None = None) -> Path:
    cache_dir = default_cache_dir() if cache_dir is None else Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp_id = str(record["fingerprint"]["fingerprint_id"])
    dst = cache_dir / f"{fp_id}.json"
    fd, tmp_name = tempfile.mkstemp(dir=str(cache_dir), prefix=f".{fp_id}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return dst


def diff_records(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two saved autotune profiles to surface hardware/OS/quant/flag regressions immediately."""
    env_a = dict(a.get("winning_env") or {})
    env_b = dict(b.get("winning_env") or {})
    env_diff = {
        k: {"a": env_a.get(k), "b": env_b.get(k)}
        for k in sorted(set(env_a) | set(env_b))
        if env_a.get(k) != env_b.get(k)
    }
    ma = dict(a.get("best_metrics") or {})
    mb = dict(b.get("best_metrics") or {})
    metric_diff: dict[str, Any] = {}
    for k in ("decode_tps", "prefill_tps", "warmup_ms"):
        va = ma.get(k)
        vb = mb.get(k)
        if va is None or vb is None:
            continue
        fa = robust_median_mad(va)[0] if isinstance(va, list) else float(va)
        fb = robust_median_mad(vb)[0] if isinstance(vb, list) else float(vb)
        pct = ((fb - fa) / fa * 100.0) if fa > 0 else 0.0
        metric_diff[k] = {"a": round(fa, 2), "b": round(fb, 2), "delta_pct": round(pct, 2)}
    return {
        "a_id": a.get("fingerprint", {}).get("fingerprint_id", ""),
        "b_id": b.get("fingerprint", {}).get("fingerprint_id", ""),
        "env_diff": env_diff,
        "metric_diff": metric_diff,
    }


def _sanitize_winning_env(
    env: Mapping[Any, Any],
    *,
    fingerprint: Mapping[str, Any] | None = None,
    policy: SafetyPolicy | None = None,
) -> dict[str, str]:
    """Validate env keys/values and strip any hard-blocked entries."""
    blocked: dict[str, str] = {}
    eff_fp: Mapping[str, Any] = fingerprint or {}
    if fingerprint is not None or policy is not None:
        pol = policy or SafetyPolicy(display_active=bool(eff_fp.get("hardware", {}).get("display_active", True)))
        blocked = evaluate_hard_blocks(eff_fp, pol)
    clean: dict[str, str] = {}
    for k, v in env.items():
        if not isinstance(k, str) or not _ENV_KEY_RE.match(k):
            continue
        if not isinstance(v, str) or "\r" in v or "\n" in v or "\x00" in v:
            continue
        if blocked and _blocked_value_reason(k, v, blocked, eff_fp) is not None:
            continue
        clean[k] = v
    return dict(sorted(clean.items()))


def _mode_tokens(mode: str) -> frozenset[str]:
    m = mode.strip().lower()
    if not m:
        return frozenset()
    return _MODE_ALIASES.get(m, frozenset({m}))


def _record_matches_mode(record: Mapping[str, Any], mode_toks: frozenset[str]) -> bool:
    if not mode_toks:
        return True
    mq = record.get("fingerprint", {}).get("model_quant", {})
    fields = (
        str(record.get("mode") or "").strip().lower(),
        str(mq.get("model_family") or "").strip().lower(),
        str(mq.get("geometry") or "").strip().lower(),
    )
    return any(f in mode_toks for f in fields if f)


def resolve_winning_env(
    cache_dir: Path,
    *,
    mode: str = "",
    fingerprint: Mapping[str, Any] | None = None,
    policy: SafetyPolicy | None = None,
) -> dict[str, str]:
    """Load saved autotune records, select the best match, and return hard-block-filtered env pairs."""
    recs = load_saved_records(Path(cache_dir))
    if not recs:
        return {}
    mode_toks = _mode_tokens(mode)
    pool = [r for r in recs if _record_matches_mode(r, mode_toks)] if mode_toks else recs
    if not pool:
        return {}

    selected: Mapping[str, Any] | None
    if fingerprint is not None:
        selected, _, _ = tf.find_nearest_prior(fingerprint, pool)
        if selected is None:
            return {}
    else:
        selected = max(
            enumerate(pool),
            key=lambda pair: (str(pair[1].get("timestamp") or ""), pair[0]),
        )[1]

    raw_env = selected.get("winning_env")
    if not isinstance(raw_env, Mapping):
        return {}
    eff_fp = fingerprint if fingerprint is not None else (
        selected.get("fingerprint") if isinstance(selected.get("fingerprint"), Mapping) else {}
    )
    pol = policy or SafetyPolicy(display_active=bool(eff_fp.get("hardware", {}).get("display_active", True)))
    return _sanitize_winning_env(raw_env, fingerprint=eff_fp, policy=pol)


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def apply_winning_env_to_config(
    config_path: Path,
    env_overlay: Mapping[str, str],
    *,
    fingerprint: Mapping[str, Any] | None = None,
    policy: SafetyPolicy | None = None,
) -> Path:
    """Atomically merge validated winning env vars into config JSON, saving a timestamped backup first."""
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config file not found: {cfg_path}")
    raw_bytes = cfg_path.read_bytes()
    cfg = json.loads(raw_bytes.decode("utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"config JSON must be an object: {cfg_path}")
    clean = _sanitize_winning_env(env_overlay, fingerprint=fingerprint, policy=policy)

    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    backup_path = cfg_path.with_name(f"{cfg_path.name}.bak-autotune-{ts}")
    seq = 1
    while backup_path.exists():
        backup_path = cfg_path.with_name(f"{cfg_path.name}.bak-autotune-{ts}-{seq}")
        seq += 1
    _atomic_write_bytes(backup_path, raw_bytes)

    env_map = cfg.get("env")
    if not isinstance(env_map, dict):
        env_map = {}
    env_map.update(clean)
    cfg["env"] = env_map
    _atomic_write_bytes(cfg_path, (json.dumps(cfg, indent=2) + "\n").encode("utf-8"))
    return backup_path


def rollback_config_backup(backup_path: Path, target_path: Path | None = None) -> Path:
    """Atomically restore a config file from a `.bak-autotune-<ts>` backup."""
    bak = Path(backup_path)
    if not bak.is_file():
        raise FileNotFoundError(f"backup file not found: {bak}")
    if target_path is None:
        m = _BAK_SUFFIX_RE.search(bak.name)
        if not m:
            raise ValueError(f"cannot infer target config path from backup name: {bak.name}")
        target = bak.with_name(bak.name[: m.start()])
    else:
        target = Path(target_path)
    _atomic_write_bytes(target, bak.read_bytes())
    return target


def _resolve_scratch_dir(cache_dir: Path) -> Path:
    """Return non-/tmp scratch dir (STRATA_AUTOTUNE_SCRATCH or cache_dir/scratch), creating it."""
    raw = os.environ.get("STRATA_AUTOTUNE_SCRATCH", "").strip()
    base = Path(raw) if raw else (cache_dir / "scratch")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _find_active_serve_processes() -> list[tuple[int, str]]:
    """Return [(pid, cmdline)] for active serve.server or strata --serve processes on Linux/POSIX."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    my_pid = os.getpid()
    found: list[tuple[int, str]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        if re.search(r"serve(?:\.server|/server\.py)\b", cmd) or re.search(r"\bstrata\S*.*--serve\b", cmd):
            found.append((pid, cmd[:200]))
    return found


def check_gpu_busy(
    gpu_lock_path: Path | None = None,
    *,
    cache_dir: Path | None = None,
    check_processes: bool = True,
) -> list[str]:
    """Return human-readable reasons the GPU is busy (GPU-LOCK or active serve process)."""
    reasons: list[str] = []
    lock_env = os.environ.get("STRATA_GPU_LOCK", "").strip()
    lock_path = (
        gpu_lock_path
        if gpu_lock_path is not None
        else (Path(lock_env) if lock_env else (cache_dir / "GPU-LOCK" if cache_dir is not None else DEFAULT_GPU_LOCK_PATH))
    )
    if lock_path is not None and lock_path.exists():
        snippet = ""
        try:
            snippet = lock_path.read_text(encoding="utf-8", errors="replace").strip().replace("\n", " ")[:160]
        except OSError:
            snippet = ""
        detail = f": {snippet}" if snippet else ""
        reasons.append(f"GPU lock active at {lock_path}{detail}")
    if check_processes:
        for pid, cmd in _find_active_serve_processes():
            reasons.append(f"active serve process PID {pid}: {cmd}")
    return reasons


class _TuneLock:
    """Best-effort exclusive `.tune.lock` inside cache_dir (fcntl.flock on POSIX, non-fatal on Windows)."""

    def __init__(self, cache_dir: Path) -> None:
        self.lock_path = Path(cache_dir) / ".tune.lock"
        self._fh: Any = None

    def __enter__(self) -> "_TuneLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        if fcntl is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                fh.close()
                raise RuntimeError(f"another autotune run holds {self.lock_path}") from exc
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"{os.getpid()}\n")
            fh.flush()
        except OSError:
            pass
        self._fh = fh
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fh is None:
            return
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            self._fh.close()
            self._fh = None


def _interleaved_pair_order(pair_idx: int) -> tuple[str, str]:
    """Alternate AB/BA ordering across pairs to cancel drift and F16 boot variance."""
    return ("baseline", "candidate") if (pair_idx % 2 == 0) else ("candidate", "baseline")


def _extract_metric_median(metrics: Mapping[str, Any], key: str) -> float:
    val = metrics.get(key)
    if val is None:
        return 0.0
    if isinstance(val, (list, tuple)):
        return robust_median_mad([float(x) for x in val])[0] if val else 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def load_leaderboard(path: Path | str | None = None) -> dict[str, Any]:
    """Load the community autotune leaderboard JSON (returns empty schema if missing/invalid)."""
    lb_path = Path(path) if path else DEFAULT_LEADERBOARD_PATH
    if not lb_path.is_file():
        return {"schema_version": 1, "entries": []}
    try:
        data = json.loads(lb_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {"schema_version": 1, "entries": []}
    if not isinstance(data, dict):
        return {"schema_version": 1, "entries": []}
    entries = data.get("entries")
    if not isinstance(entries, list):
        entries = []
    return {
        "schema_version": int(data.get("schema_version") or 1),
        "description": str(data.get("description") or ""),
        "entries": [dict(e) for e in entries if isinstance(e, Mapping)],
    }


def leaderboard_bucket(fingerprint: Mapping[str, Any]) -> str:
    """Canonical bucket key: '{gpu_arch}|{os}|{model_family}|{quant_family}'."""
    hw = fingerprint.get("hardware", {}) if isinstance(fingerprint.get("hardware"), Mapping) else {}
    mq = fingerprint.get("model_quant", {}) if isinstance(fingerprint.get("model_quant"), Mapping) else {}
    gpu_arch = str(hw.get("gpu_arch") or "unknown").split(":", 1)[0].strip().lower() or "unknown"
    os_tag = str(hw.get("os") or "unknown").strip().lower() or "unknown"
    model_family = str(mq.get("model_family") or "unknown").strip().lower() or "unknown"
    quant_family = str(mq.get("quant_family") or "unknown").strip().lower() or "unknown"
    return f"{gpu_arch}|{os_tag}|{model_family}|{quant_family}"


def _bucket_leader(bucket: str, leaderboard: Mapping[str, Any]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_key = (-1.0, -1.0)
    for entry in leaderboard.get("entries") or ():
        if not isinstance(entry, Mapping):
            continue
        eb = str(entry.get("bucket") or "").strip().lower()
        if not eb and isinstance(entry.get("fingerprint"), Mapping):
            eb = leaderboard_bucket(entry["fingerprint"])
        if eb != bucket:
            continue
        key = (float(entry.get("decode_tps") or 0.0), float(entry.get("prefill_tps") or 0.0))
        if key > best_key:
            best_key = key
            best = dict(entry)
    return best


def check_high_score(
    record: Mapping[str, Any],
    leaderboard: Mapping[str, Any],
    *,
    policy: SafetyPolicy | None = None,
) -> dict[str, Any]:
    """Compare a tuning record against the leaderboard bucket leader with strict quality & safety gates."""
    fp = record.get("fingerprint") if isinstance(record.get("fingerprint"), Mapping) else {}
    bucket = leaderboard_bucket(fp)
    best_metrics = record.get("best_metrics") if isinstance(record.get("best_metrics"), Mapping) else {}
    decode_tps = round(_extract_metric_median(best_metrics, "decode_tps"), 2)
    prefill_tps = round(_extract_metric_median(best_metrics, "prefill_tps"), 2)

    pol = policy or SafetyPolicy(display_active=bool(fp.get("hardware", {}).get("display_active", True)))
    blocked = evaluate_hard_blocks(fp, pol)
    win_env = record.get("winning_env") if isinstance(record.get("winning_env"), Mapping) else {}
    env_violations = [
        k for k, v in win_env.items()
        if isinstance(k, str) and _blocked_value_reason(k, v, blocked, fp) is not None
    ]

    qualified = True
    disqualify_reason = ""
    if "quality_ok" in best_metrics and not bool(best_metrics["quality_ok"]):
        qualified = False
        disqualify_reason = "quality gate failed (quality_ok=False)"
    elif env_violations:
        qualified = False
        disqualify_reason = "hard-blocked env violation: " + ", ".join(sorted(env_violations))
    elif decode_tps <= 0.0:
        qualified = False
        disqualify_reason = "no positive decode throughput recorded"

    leader = _bucket_leader(bucket, leaderboard)
    if leader is None:
        return {
            "is_new_record": qualified,
            "is_first_in_bucket": True,
            "qualified": qualified,
            "disqualify_reason": disqualify_reason,
            "bucket": bucket,
            "decode_tps": decode_tps,
            "prefill_tps": prefill_tps,
            "prev_decode_tps": 0.0,
            "prev_prefill_tps": 0.0,
            "decode_delta_pct": 0.0,
            "prefill_delta_pct": 0.0,
            "prev_contributor": "",
        }

    prev_tg = round(float(leader.get("decode_tps") or 0.0), 2)
    prev_pf = round(float(leader.get("prefill_tps") or 0.0), 2)
    prev_contrib = str(leader.get("contributor") or leader.get("source") or "")
    tg_delta = round(((decode_tps - prev_tg) / prev_tg * 100.0), 2) if prev_tg > 0 else 0.0
    pf_delta = round(((prefill_tps - prev_pf) / prev_pf * 100.0), 2) if prev_pf > 0 else 0.0
    beats = (decode_tps > prev_tg) or (decode_tps == prev_tg and prefill_tps > prev_pf)
    return {
        "is_new_record": bool(qualified and beats),
        "is_first_in_bucket": False,
        "qualified": qualified,
        "disqualify_reason": disqualify_reason,
        "bucket": bucket,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "prev_decode_tps": prev_tg,
        "prev_prefill_tps": prev_pf,
        "decode_delta_pct": tg_delta,
        "prefill_delta_pct": pf_delta,
        "prev_contributor": prev_contrib,
    }


def _sanitize_contribution_text(text: str) -> str:
    """Redact absolute paths, API keys, and the local hostname from shareable text."""
    out = str(text or "")
    out = _ABS_PATH_RE.sub("<redacted-path>", out)
    out = _SECRET_VAL_RE.sub("<redacted-secret>", out)
    try:
        host = socket.gethostname()
        if host and len(host) >= 3:
            out = re.sub(re.escape(host), "<redacted-host>", out, flags=re.IGNORECASE)
    except OSError:
        pass
    out = out.replace("\r", " ").replace("\n", " ").replace("\x00", "")
    return out.strip()


def _sanitize_contribution_env(
    env: Mapping[Any, Any],
    fingerprint: Mapping[str, Any],
    policy: SafetyPolicy | None = None,
) -> dict[str, str]:
    """Keep only hard-block-filtered STRATA_* env keys with path-free, secret-free string values."""
    pol = policy or SafetyPolicy(display_active=bool(fingerprint.get("hardware", {}).get("display_active", True)))
    base_clean = _sanitize_winning_env(env, fingerprint=fingerprint, policy=pol)
    safe: dict[str, str] = {}
    local_host = ""
    try:
        local_host = socket.gethostname().lower()
    except OSError:
        local_host = ""
    for k, v in base_clean.items():
        if not k.startswith("STRATA_"):
            continue
        if _ABS_PATH_RE.search(v) or _SECRET_VAL_RE.search(v):
            continue
        if "/" in v or "\\" in v:
            continue
        if local_host and len(local_host) >= 3 and local_host in v.lower():
            continue
        safe[k] = v
    return dict(sorted(safe.items()))


def build_contribution_entry(
    record: Mapping[str, Any],
    highscore: Mapping[str, Any],
    *,
    contributor: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Create a privacy-sanitized leaderboard contribution entry (no paths, hostnames, secrets, or non-STRATA env)."""
    fp = record.get("fingerprint") if isinstance(record.get("fingerprint"), Mapping) else {}
    hw = fp.get("hardware") if isinstance(fp.get("hardware"), Mapping) else {}
    sw = fp.get("software") if isinstance(fp.get("software"), Mapping) else {}
    mq = fp.get("model_quant") if isinstance(fp.get("model_quant"), Mapping) else {}
    bm = record.get("best_metrics") if isinstance(record.get("best_metrics"), Mapping) else {}
    pol = SafetyPolicy(display_active=bool(hw.get("display_active", True)))

    safe_handle = _sanitize_contribution_text(contributor)[:64] or "anonymous"
    safe_notes = _sanitize_contribution_text(notes)[:400]
    safe_env = _sanitize_contribution_env(
        record.get("winning_env") if isinstance(record.get("winning_env"), Mapping) else {},
        fp,
        pol,
    )
    bucket = str(highscore.get("bucket") or leaderboard_bucket(fp))
    return {
        "schema_version": 1,
        "bucket": bucket,
        "fingerprint_id": str(fp.get("fingerprint_id") or ""),
        "timestamp": str(record.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
        "source": "community-contribution",
        "contributor": safe_handle,
        "qualified": bool(highscore.get("qualified", False)),
        "is_new_record": bool(highscore.get("is_new_record", False)),
        "is_first_in_bucket": bool(highscore.get("is_first_in_bucket", False)),
        "decode_tps": round(float(highscore.get("decode_tps") or _extract_metric_median(bm, "decode_tps")), 2),
        "prefill_tps": round(float(highscore.get("prefill_tps") or _extract_metric_median(bm, "prefill_tps")), 2),
        "prev_decode_tps": round(float(highscore.get("prev_decode_tps") or 0.0), 2),
        "prev_prefill_tps": round(float(highscore.get("prev_prefill_tps") or 0.0), 2),
        "decode_delta_pct": round(float(highscore.get("decode_delta_pct") or 0.0), 2),
        "prefill_delta_pct": round(float(highscore.get("prefill_delta_pct") or 0.0), 2),
        "output_sha256_16": str(bm.get("output_sha256_16") or ""),
        "fingerprint": {
            "hardware": {
                "os": str(hw.get("os") or ""),
                "gpu_arch": str(hw.get("gpu_arch") or ""),
                "arch_family": str(hw.get("arch_family") or ""),
                "gpu_name": _sanitize_contribution_text(str(hw.get("gpu_name") or ""))[:80],
                "cu_count": int(hw.get("cu_count") or 0),
                "vram_total_mib": int(hw.get("vram_total_mib") or 0),
                "vram_usable_bucket_mib": int(hw.get("vram_usable_bucket_mib") or 0),
                "display_active": bool(hw.get("display_active", True)),
                "ram_bucket_gib": int(hw.get("ram_bucket_gib") or 0),
            },
            "software": {
                "rocm_version": _sanitize_contribution_text(str(sw.get("rocm_version") or ""))[:64],
                "rocblas_version": _sanitize_contribution_text(str(sw.get("rocblas_version") or ""))[:64],
                "rocblas_lib_hash": str(sw.get("rocblas_lib_hash") or "unknown")[:32],
                "tensile_hash": str(sw.get("tensile_hash") or "unknown")[:32],
                "engine_sha": str(sw.get("engine_sha") or "")[:32],
                "compiler_id": _sanitize_contribution_text(str(sw.get("compiler_id") or ""))[:64],
            },
            "model_quant": {
                "model_family": str(mq.get("model_family") or ""),
                "geometry": str(mq.get("geometry") or ""),
                "quant_family": str(mq.get("quant_family") or ""),
                "kv_format": str(mq.get("kv_format") or ""),
                "drafter": str(mq.get("drafter") or ""),
                "has_ple": bool(mq.get("has_ple", False)),
                "max_context_bucket": int(mq.get("max_context_bucket") or 0),
            },
        },
        "winning_env": safe_env,
        "notes": safe_notes,
    }


def export_contribution_bundle(
    record: Mapping[str, Any],
    highscore: Mapping[str, Any],
    out_dir: Path | str,
    *,
    contributor: str = "",
    notes: str = "",
) -> tuple[Path, Path]:
    """Atomically write sanitized contribution JSON and copy-ready Markdown PR/Issue bundle."""
    entry = build_contribution_entry(record, highscore, contributor=contributor, notes=notes)
    safe_bucket = re.sub(r"[^a-z0-9]+", "-", entry["bucket"].lower()).strip("-") or "unknown"
    safe_fp = re.sub(r"[^a-z0-9]+", "", entry["fingerprint_id"].lower())[:16] or "nofp"
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / f"contribution-{safe_bucket}-{safe_fp}.json"
    md_path = target_dir / f"contribution-{safe_bucket}-{safe_fp}.md"

    _atomic_write_bytes(json_path, (json.dumps(entry, indent=2) + "\n").encode("utf-8"))

    env_lines = "\n".join(f"  {k}={v}" for k, v in entry["winning_env"].items()) or "  (defaults)"
    hw = entry["fingerprint"]["hardware"]
    sw = entry["fingerprint"]["software"]
    delta_str = (
        "first entry in bucket"
        if entry["is_first_in_bucket"]
        else f"{entry['decode_delta_pct']:+.2f}% decode vs {entry['prev_decode_tps']:.2f} tok/s"
    )
    md_lines = [
        f"# Leaderboard Contribution: `{entry['bucket']}`",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Bucket | `{entry['bucket']}` |",
        f"| Contributor | `{entry['contributor']}` |",
        f"| Decode (median) | `{entry['decode_tps']:.2f} tok/s` ({delta_str}) |",
        f"| Prefill (median) | `{entry['prefill_tps']:.2f} tok/s` |",
        f"| GPU | `{hw['gpu_name'] or hw['gpu_arch']}` (`{hw['gpu_arch']}`, {hw['cu_count']} CU, {hw['vram_total_mib']} MiB) |",
        f"| OS | `{hw['os']}` |",
        f"| Engine SHA | `{sw['engine_sha'] or 'unknown'}` |",
        f"| rocBLAS | `{sw['rocblas_version'] or 'unknown'}` (`{sw['rocblas_lib_hash']}`) |",
        f"| Output Hash | `{entry['output_sha256_16'] or 'n/a'}` |",
        f"| Qualified | `{entry['qualified']}` |",
        "",
        "## Winning `STRATA_*` Env",
        "",
        "```text",
        env_lines,
        "```",
        "",
        "## JSON Entry",
        "",
        "```json",
        json.dumps(entry, indent=2),
        "```",
        "",
        "## How to Share / Submit",
        "",
        "1. Review the sanitized files above to confirm no local details remain.",
        "2. Open a GitHub Pull Request or Issue pasting this Markdown (or appending the JSON entry to `terminal/data/tune_leaderboard.json`).",
        "3. This tool never pushes commits or makes network calls automatically.",
        "",
    ]
    _atomic_write_bytes(md_path, "\n".join(md_lines).encode("utf-8"))
    return json_path, md_path


def render_tune_progress_ascii(
    phase: str,
    step: int,
    total: int,
    label: str,
    *,
    detail: str = "",
    best_tg: float = 0.0,
    best_pf: float = 0.0,
    record_tg: float = 0.0,
    elapsed_s: float = 0.0,
) -> str:
    """Render a pure-ASCII live progress frame with phase stepper, bar, action line, and best vs record."""
    phase_u = phase.strip().upper()
    stepper = " -> ".join(f"[{ph}]" if ph == phase_u else ph for ph in _TUNE_PHASES)
    width = 20
    eff_total = max(1, int(total))
    eff_step = max(0, min(int(step), eff_total))
    filled = int(round((eff_step / eff_total) * width))
    pct = int(round((eff_step / eff_total) * 100.0))
    bar = "[" + ("#" * filled) + ("-" * (width - filled)) + "]"
    action = f"> {label}" + (f" | {detail}" if detail else "")
    stats: list[str] = []
    if best_tg > 0:
        stats.append(f"best_tg={best_tg:.2f} t/s")
    if best_pf > 0:
        stats.append(f"best_pf={best_pf:.1f} t/s")
    if record_tg > 0:
        stats.append(f"record={record_tg:.2f} t/s")
    if elapsed_s > 0:
        stats.append(f"elapsed={elapsed_s:.1f}s")
    lines = [stepper, f"{bar} {pct:3d}% ({eff_step}/{eff_total})", action]
    if stats:
        lines.append("  " + "  ".join(stats))
    return "\n".join(lines)


def render_highscore_ascii(highscore: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    """Render a pure-ASCII celebration banner for a new qualified high score."""
    bucket = str(highscore.get("bucket") or "unknown")
    tg = float(highscore.get("decode_tps") or 0.0)
    pf = float(highscore.get("prefill_tps") or 0.0)
    prev_tg = float(highscore.get("prev_decode_tps") or 0.0)
    prev_pf = float(highscore.get("prev_prefill_tps") or 0.0)
    tg_d = float(highscore.get("decode_delta_pct") or 0.0)
    pf_d = float(highscore.get("prefill_delta_pct") or 0.0)
    prev_by = str(highscore.get("prev_contributor") or "")
    first = bool(highscore.get("is_first_in_bucket", False))
    win_env = record.get("winning_env") if isinstance(record.get("winning_env"), Mapping) else {}
    env_str = ", ".join(f"{k}={v}" for k, v in sorted(win_env.items())) or "(defaults)"
    if first:
        tg_note = "(first entry in bucket!)"
        pf_note = "(first entry in bucket!)"
    else:
        tg_note = f"(prev {prev_tg:.2f}, {tg_d:+.2f}%)"
        pf_note = f"(prev {prev_pf:.2f}, {pf_d:+.2f}%)"
    sep = "=" * 68
    lines = [
        sep,
        " * * *   N E W   H I G H   S C O R E   R E C O R D !   * * *",
        sep,
        f"  Bucket  : {bucket}",
        f"  Decode  : {tg:.2f} tok/s  {tg_note}",
        f"  Prefill : {pf:.2f} tok/s  {pf_note}",
    ]
    if prev_by and not first:
        lines.append(f"  Prev By : {prev_by}")
    lines.append(f"  Env     : {env_str}")
    lines.append(sep)
    return "\n".join(lines)


def render_leaderboard_ascii(leaderboard: Mapping[str, Any]) -> str:
    """Render a crisp pure-ASCII table of leaderboard entries."""
    raw_entries = [e for e in (leaderboard.get("entries") or ()) if isinstance(e, Mapping)]
    if not raw_entries:
        return "No leaderboard entries recorded."
    rows: list[tuple[str, str, str, str, str, str]] = []
    sorted_entries = sorted(
        raw_entries,
        key=lambda e: (
            str(e.get("bucket") or ""),
            -float(e.get("decode_tps") or 0.0),
            -float(e.get("prefill_tps") or 0.0),
        ),
    )
    for e in sorted_entries:
        bucket = str(e.get("bucket") or (leaderboard_bucket(e["fingerprint"]) if isinstance(e.get("fingerprint"), Mapping) else "unknown"))
        tg = f"{float(e.get('decode_tps') or 0.0):.2f}"
        pf = f"{float(e.get('prefill_tps') or 0.0):.1f}"
        sw = (e.get("fingerprint") or {}).get("software", {}) if isinstance(e.get("fingerprint"), Mapping) else {}
        eng = str(sw.get("engine_sha") or "-")[:12]
        contrib = str(e.get("contributor") or "-")[:16]
        src = str(e.get("source") or "-")[:18]
        rows.append((bucket, tg, pf, eng, contrib, src))
    headers = ("BUCKET", "DECODE(t/s)", "PREFILL(t/s)", "ENGINE", "CONTRIBUTOR", "SOURCE")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def _fmt(cols: Sequence[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"

    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    out = [border, _fmt(headers), border]
    for r in rows:
        out.append(_fmt(r))
    out.append(border)
    return "\n".join(out)


def _probe_server(
    server_py: Path,
    cfg_path: Path,
    port: int,
    reps: int = 2,
    *,
    log_dir: Path | None = None,
    expected_output_sha256_16: str = "",
) -> dict[str, Any]:
    """Run a self-contained greedy quality + decode + prefill probe against server.py."""
    import re as _re

    def post(url: str, payload: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def wait_ready(url: str, timeout: int = 180) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if json.loads(r.read().decode("utf-8")).get("loaded", True):
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError("server failed to reach ready state")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    log_path = Path(cfg.get("log") or (cfg_path.parent / "autotune_engine.log"))
    if log_path.exists():
        try:
            log_path.unlink()
        except OSError:
            pass
    base_url = f"http://127.0.0.1:{port}"
    child_env = dict(os.environ)
    child_env.setdefault("PYTHONUTF8", "1")
    srv_log_path: Path | None = None
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".log", dir=(str(log_dir) if log_dir else None),
        delete=False, encoding="utf-8",
    ) as srv_lf:
        srv_log_path = Path(srv_lf.name)
        proc = subprocess.Popen(
            [sys.executable, str(server_py), "--engine", "strata", "--config", str(cfg_path),
             "--host", "127.0.0.1", "--port", str(port), "--no-api-key"],
            stdout=srv_lf, stderr=subprocess.STDOUT, env=child_env,
        )
    try:
        wait_ready(base_url)
        q_ok = True
        out_hasher = hashlib.sha256()
        for prompt, expect in (
            ("What is 17 * 23? Reply with just the number.", "391"),
            ("What is the capital of Australia? Reply with just the city name.", "Canberra"),
        ):
            r = post(base_url + "/v1/chat/completions", {
                "model": "strata", "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 64, "temperature": 0.0, "top_p": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            msg = r["choices"][0]["message"]
            txt = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
            out_hasher.update(f"trivia:{prompt}:{txt.strip()}\n".encode("utf-8"))
            if expect.lower() not in txt.lower():
                q_ok = False

        # Warmup
        post(base_url + "/v1/chat/completions", {
            "model": "strata", "messages": [{"role": "user", "content": "Explain binary search briefly."}],
            "max_tokens": 96, "temperature": 0.0, "top_p": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })

        decode_tps: list[float] = []
        prefill_tps: list[float] = []
        for idx in range(max(1, reps)):
            r = post(base_url + "/v1/chat/completions", {
                "model": "strata",
                "messages": [{"role": "user", "content": f"Compare open addressing vs separate chaining for hash tables (run {idx})."}],
                "max_tokens": 192, "temperature": 0.0, "top_p": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            tm = r.get("timings") or {}
            if tm.get("predicted_per_second"):
                decode_tps.append(float(tm["predicted_per_second"]))
            txt = r["choices"][0]["message"].get("content") or ""
            out_hasher.update(f"decode:{idx}:{txt.strip()}\n".encode("utf-8"))
            if len(txt.strip()) < 40 and q_ok:
                # Some reasoning-only responses leave content empty within short max_tokens.
                if not (r["choices"][0]["message"].get("reasoning_content") or "").strip():
                    q_ok = False

        for idx in range(max(1, reps)):
            filler = " ".join(f"item{idx}_{j}:alpha{j%7}" for j in range(450))
            needle = f"PROBE-{1000 + idx}"
            p = f"Log data: {filler[:1800]} MARKER {needle} {filler[1800:]}\nReply with just the MARKER token."
            r = post(base_url + "/v1/chat/completions", {
                "model": "strata", "messages": [{"role": "user", "content": p}],
                "max_tokens": 32, "temperature": 0.0, "top_p": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            tm = r.get("timings") or {}
            if tm.get("prompt_per_second"):
                prefill_tps.append(float(tm["prompt_per_second"]))
            msg = r["choices"][0]["message"]
            txt = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
            out_hasher.update(f"needle:{idx}:{txt.strip()}\n".encode("utf-8"))
            if needle not in txt:
                q_ok = False

        free_vram = -1.0
        warmup_ms = 0.0
        if log_path.is_file():
            ltxt = log_path.read_text(encoding="utf-8", errors="replace")
            m_free = _re.findall(r"(\d+)\s+MiB of VRAM free", ltxt)
            if m_free:
                free_vram = float(m_free[-1])
            m_wu = _re.search(r"window warm-up:.*total\s+(\d+)\s*ms", ltxt)
            if m_wu:
                warmup_ms = float(m_wu.group(1))
        output_sha256_16 = out_hasher.hexdigest()[:16]
        hash_mismatch = bool(expected_output_sha256_16) and (output_sha256_16 != expected_output_sha256_16)
        if hash_mismatch:
            q_ok = False
        return {
            "quality_ok": q_ok,
            "output_sha256_16": output_sha256_16,
            "output_hash_mismatch": hash_mismatch,
            "free_vram_mib": free_vram,
            "warmup_ms": warmup_ms,
            "decode_tps": decode_tps,
            "prefill_tps": prefill_tps,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        if srv_log_path is not None and log_dir is None:
            try:
                srv_log_path.unlink(missing_ok=True)
            except OSError:
                pass


def main(argv: Sequence[str] | None = None, *, input_fn: Callable[[str], str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rule-guided adaptive autotuner for NoTensorStrata.")
    ap.add_argument("--config", default="", help="Model serve JSON config")
    ap.add_argument("--server-py", default="", help="Path to terminal/serve/server.py")
    ap.add_argument("--therock-root", default="", help="Pinned TheRock dist root (defaults to NOTENSOR_THEROCK_ROOT)")
    ap.add_argument("--gpu-arch", default="", help="GPU arch (auto-detected if omitted)")
    ap.add_argument("--gpu-name", default="")
    ap.add_argument("--cu-count", type=int, default=0)
    ap.add_argument("--vram-total-mib", type=int, default=0)
    ap.add_argument("--vram-usable-mib", type=int, default=0)
    ap.add_argument("--driver-version", default="")
    ap.add_argument("--rocm-version", default="")
    ap.add_argument("--rocblas-version", default="")  # 24.12.: empty -> resolved from the stack the ENGINES load (discover_therock, engine-runtime first)
    ap.add_argument("--engine-sha", default="")
    ap.add_argument("--compiler-id", default="")
    ap.add_argument("--geometry", default="")
    ap.add_argument("--elastic-mib", type=int, default=0)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--mode", default="", help="Optional model mode/family filter (e.g. qwen4, glimmer15, nemochonk)")
    ap.add_argument("--plan", action="store_true", help="Print adaptive tuning plan JSON and exit")
    ap.add_argument("--run", action="store_true", help="Execute coordinate-descent probe and persist winning profile")
    ap.add_argument("--interleaved", action="store_true", help="Use interleaved AB/BA baseline/candidate ordering during --run")
    ap.add_argument("--force", action="store_true", help="Bypass GPU-LOCK / active-serve guard during --run")
    ap.add_argument("--export-env", default="", help="Write winning env overlay JSON to this path")
    ap.add_argument("--print-winning-env", action="store_true", help="Print validated KEY=VALUE lines from saved winning profile")
    ap.add_argument("--apply-to-config", default="", metavar="PATH", help="Atomically merge winning env into config JSON with .bak-autotune-<ts> backup")
    ap.add_argument("--rollback", default="", metavar="BACKUP", help="Atomically restore config JSON from a .bak-autotune-<ts> backup")
    ap.add_argument("--history", action="store_true", help="List saved autotune profiles")
    ap.add_argument("--diff", nargs=2, metavar=("ID_A", "ID_B"), help="Diff two saved profile IDs")
    ap.add_argument("--leaderboard", default=str(DEFAULT_LEADERBOARD_PATH), help="Path to tune_leaderboard.json")
    ap.add_argument("--show-leaderboard", action="store_true", help="Print ASCII leaderboard table and exit")
    ap.add_argument("--contribute", action="store_true", help="Export sanitized contribution bundle for latest matching record")
    ap.add_argument("--export-contribution", default="", metavar="DIR", help="Write sanitized contribution bundle to DIR")
    ap.add_argument("--contributor", default="", help="Optional contributor handle for leaderboard bundles")
    ap.add_argument("-i", "--interactive", action="store_true", help="Interactive guided tuning mode with live ASCII progress")
    ap.add_argument("-y", "--yes", action="store_true", help="Run non-interactively without prompting on stdin")
    args = ap.parse_args(argv)
    if not args.rocblas_version:  # 24.12. (lead): tune against the rocBLAS the engines actually load
        try:
            from strata_control import therock as _therock
            _stack = _therock.discover_therock(explicit_root=args.therock_root or None)
            if _stack and _stack.rocblas_version:
                args.rocblas_version = _stack.rocblas_version
        except Exception:  # noqa: BLE001 - the sweep reports the missing version itself
            pass

    cache_dir = Path(args.cache_dir) if args.cache_dir else default_cache_dir()
    if args.history:
        recs = load_saved_records(cache_dir)
        print(json.dumps([{
            "fingerprint_id": r["fingerprint"]["fingerprint_id"],
            "os": r["fingerprint"]["hardware"].get("os"),
            "arch": r["fingerprint"]["hardware"].get("gpu_arch"),
            "model": r["fingerprint"]["model_quant"].get("model_family"),
            "quant": r["fingerprint"]["model_quant"].get("quant_family"),
            "winning_env": r.get("winning_env", {}),
            "best_metrics": r.get("best_metrics", {}),
        } for r in recs], indent=2))
        return 0

    if args.diff:
        by_id = {r["fingerprint"]["fingerprint_id"]: r for r in load_saved_records(cache_dir)}
        a, b = by_id.get(args.diff[0]), by_id.get(args.diff[1])
        if not a or not b:
            print("ERROR: profile ID(s) not found in cache", file=sys.stderr)
            return 2
        print(json.dumps(diff_records(a, b), indent=2))
        return 0

    if args.print_winning_env:
        win_env = resolve_winning_env(cache_dir, mode=args.mode)
        for k in sorted(win_env):
            print(f"{k}={win_env[k]}")
        return 0

    if args.rollback:
        try:
            target = rollback_config_backup(
                Path(args.rollback),
                Path(args.config) if args.config else None,
            )
        except Exception as exc:
            print(f"ERROR: rollback failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"rolled_back": True, "backup": str(Path(args.rollback)), "config": str(target)}, indent=2))
        return 0

    lb_path = Path(args.leaderboard)
    if args.show_leaderboard:
        print(render_leaderboard_ascii(load_leaderboard(lb_path)))
        return 0

    if (args.contribute or args.export_contribution) and not args.run and not args.interactive:
        recs = load_saved_records(cache_dir)
        mode_toks = _mode_tokens(args.mode)
        pool = [r for r in recs if _record_matches_mode(r, mode_toks)] if mode_toks else recs
        if not pool:
            print("ERROR: no matching saved autotune record found to contribute", file=sys.stderr)
            return 2
        selected_rec = max(
            enumerate(pool),
            key=lambda pair: (str(pair[1].get("timestamp") or ""), pair[0]),
        )[1]
        lb = load_leaderboard(lb_path)
        hs = check_high_score(selected_rec, lb)
        out_dir = Path(args.export_contribution) if args.export_contribution else (cache_dir / "contributions")
        jp, mp = export_contribution_bundle(selected_rec, hs, out_dir, contributor=args.contributor)
        print(json.dumps({"json": str(jp), "markdown": str(mp), "highscore": hs}, indent=2))
        return 0

    if args.apply_to_config:
        cfg_path = Path(args.apply_to_config)
        if not cfg_path.is_file():
            print(f"ERROR: config file not found: {cfg_path}", file=sys.stderr)
            return 2
        win_env = resolve_winning_env(cache_dir, mode=args.mode)
        if not win_env:
            print(json.dumps({"applied": False, "config": str(cfg_path), "reason": "no matching winning env"}, indent=2))
            return 0
        try:
            bak_path = apply_winning_env_to_config(cfg_path, win_env)
        except Exception as exc:
            print(f"ERROR: apply-to-config failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"applied": True, "config": str(cfg_path), "backup": str(bak_path), "env": win_env}, indent=2))
        return 0

    cfg: dict[str, Any] = {}
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    tr_raw = args.therock_root or os.environ.get("NOTENSOR_THEROCK_ROOT", "")
    tr_root = Path(tr_raw) if tr_raw else None
    gpu_arch = args.gpu_arch
    gpu_name = args.gpu_name
    if not gpu_arch:
        try:
            from strata_control import therock
            gpus = therock.detect_host_amd_gpus()
            chosen = next((g for g in gpus if g.get("discrete") and g.get("arch")), None)
            if chosen is None:
                chosen = next((g for g in gpus if g.get("arch")), None)
            if chosen is not None:
                gpu_arch = str(chosen.get("arch") or "")
                if not gpu_name:
                    gpu_name = str(chosen.get("name") or "")
        except Exception:
            gpu_arch = ""
    rb_bin = tf.find_rocblas_binary(tr_root)
    ts_dat = tf.find_tensile_lazy(tr_root, gpu_arch)
    mq = tf.normalize_quant_profile(
        model_name=str(cfg.get("model_name") or ""),
        args=cfg.get("args") or (),
        geometry=args.geometry,
    )
    fp = tf.build_fingerprint(
        driver_version=args.driver_version,
        gpu_arch=gpu_arch,
        gpu_name=gpu_name,
        cu_count=args.cu_count,
        vram_total_mib=args.vram_total_mib,
        vram_usable_mib=args.vram_usable_mib,
        cpu_cores=os.cpu_count() or 0,
        rocm_version=args.rocm_version,
        rocblas_version=args.rocblas_version,
        rocblas_lib_hash=tf.file_sha256_16(rb_bin),
        tensile_hash=tf.file_sha256_16(ts_dat),
        engine_sha=args.engine_sha,
        compiler_id=args.compiler_id,
        model_quant=mq,
    )
    saved = load_saved_records(cache_dir)
    prior, score, reasons = tf.find_nearest_prior(fp, saved)
    policy = SafetyPolicy(elastic_mib=args.elastic_mib, clang_version=args.compiler_id)
    plan = build_tuning_plan(
        fp, prior_record=prior, prior_score=score, prior_reasons=reasons,
        policy=policy, base_env=cfg.get("env") or {},
    )

    if not args.run and not args.interactive:
        print(json.dumps(plan, indent=2))
        return 0

    lb = load_leaderboard(lb_path)
    bucket = leaderboard_bucket(fp)
    leader = _bucket_leader(bucket, lb)
    record_tg = float(leader.get("decode_tps") or 0.0) if leader else 0.0
    selected_candidates: list[dict[str, Any]] = list(plan["candidates"])
    can_prompt = (not args.yes) and ((input_fn is not None) or sys.stdin.isatty())
    ask = input_fn if input_fn is not None else input

    if args.interactive:
        print(
            render_tune_progress_ascii(
                "DETECT", 1, 2, f"bucket={bucket}",
                detail=f"arch={fp['hardware'].get('gpu_arch') or 'unknown'} os={fp['hardware'].get('os')}",
                record_tg=record_tg,
            ),
            file=sys.stderr,
        )
        print(
            f"Leaderboard record for {bucket}: "
            + (f"{record_tg:.2f} tok/s (by {leader.get('contributor') or leader.get('source') or 'unknown'})" if leader else "none yet"),
            file=sys.stderr,
        )
        if plan["blocked_flags"]:
            print("Blocked flags: " + ", ".join(sorted(plan["blocked_flags"])), file=sys.stderr)
        print("Candidate queue:", file=sys.stderr)
        for num, cand in enumerate(selected_candidates, start=1):
            env_s = ", ".join(f"{k}={v}" for k, v in cand["env"].items())
            print(f"  [{num}] {cand['name']} ({cand['domain']}): {env_s}", file=sys.stderr)

        if not args.yes and not can_prompt:
            print("non-TTY detected; showing plan only (pass --yes to run non-interactively)", file=sys.stderr)
            print(json.dumps(plan, indent=2))
            return 0
        if can_prompt:
            choice = (ask("Action [1] Run all  [2] Pick candidates  [3] Plan only  [4] Cancel: ") or "1").strip()
            if choice == "3":
                print(json.dumps(plan, indent=2))
                return 0
            if choice == "4":
                print("Cancelled.", file=sys.stderr)
                return 0
            if choice == "2":
                pick_raw = (ask("Select candidate numbers (comma-separated, e.g. 1,3): ") or "").strip()
                picked: list[dict[str, Any]] = []
                for tok in pick_raw.split(","):
                    tok = tok.strip()
                    if tok.isdigit():
                        idx_p = int(tok) - 1
                        if 0 <= idx_p < len(selected_candidates):
                            picked.append(selected_candidates[idx_p])
                if not picked:
                    print("No valid candidates selected; cancelled.", file=sys.stderr)
                    return 0
                selected_candidates = picked

    if not args.config or not args.server_py:
        print("ERROR: --run requires --config and --server-py", file=sys.stderr)
        return 2
    if plan["base_env_violations"]:
        print(
            "ERROR: refusing --run because config env contains hard-blocked flag(s): "
            + json.dumps(plan["base_env_violations"]),
            file=sys.stderr,
        )
        return 2

    busy_reasons = check_gpu_busy(cache_dir=cache_dir)
    if busy_reasons and not args.force:
        print(
            "ERROR: refusing --run because GPU is busy (pass --force to override): "
            + "; ".join(busy_reasons),
            file=sys.stderr,
        )
        return 2
    if busy_reasons and args.force:
        print(
            "WARNING: --force specified; bypassing GPU-busy guard: " + "; ".join(busy_reasons),
            file=sys.stderr,
        )

    srv_py = Path(args.server_py)
    cur_env = dict(cfg.get("env") or {})
    winning_env: dict[str, str] = {}
    trials: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    t_start = time.monotonic()
    total_steps = 1 + len(selected_candidates)

    try:
        tune_lock = _TuneLock(cache_dir)
        tune_lock.__enter__()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        scratch_dir = _resolve_scratch_dir(cache_dir)
        with tempfile.TemporaryDirectory(prefix="strata_autotune_", dir=str(scratch_dir)) as td:
            def run_with_env(tag: str, env_map: dict[str, str]) -> dict[str, Any]:
                t_cfg = dict(cfg)
                t_cfg["env"] = dict(env_map)
                t_cfg["log"] = str(Path(td) / f"{tag}.log")
                cp = Path(td) / f"{tag}.json"
                cp.write_text(json.dumps(t_cfg, indent=2), encoding="utf-8")
                return _probe_server(srv_py, cp, args.port, reps=args.reps, log_dir=Path(td))

            print(
                render_tune_progress_ascii(
                    "BASELINE", 0, total_steps, "Probing baseline configuration",
                    record_tg=record_tg, elapsed_s=time.monotonic() - t_start,
                ),
                file=sys.stderr,
            )
            best_metrics = run_with_env("baseline", cur_env)
            best_tg = _extract_metric_median(best_metrics, "decode_tps")
            best_pf = _extract_metric_median(best_metrics, "prefill_tps")
            print(
                render_tune_progress_ascii(
                    "BASELINE", 1, total_steps, "Baseline complete",
                    detail=f"tg={best_tg:.2f} pf={best_pf:.1f}",
                    best_tg=best_tg, best_pf=best_pf, record_tg=record_tg,
                    elapsed_s=time.monotonic() - t_start,
                ),
                file=sys.stderr,
            )

            for idx, cand in enumerate(selected_candidates):
                trial_env = dict(cur_env)
                trial_env.update(cand["env"])
                order_used: list[str] = ["candidate"]
                base_metrics = best_metrics
                step_num = 1 + idx
                env_desc = ", ".join(f"{k}={v}" for k, v in cand["env"].items())
                print(
                    render_tune_progress_ascii(
                        "TRIALS", step_num, total_steps, f"Testing {cand['name']}",
                        detail=env_desc, best_tg=best_tg, best_pf=best_pf,
                        record_tg=record_tg, elapsed_s=time.monotonic() - t_start,
                    ),
                    file=sys.stderr,
                )
                try:
                    if args.interleaved:
                        pair_order = _interleaved_pair_order(idx)
                        order_used = list(pair_order)
                        pair_res: dict[str, dict[str, Any]] = {}
                        for slot in pair_order:
                            if slot == "baseline":
                                pair_res["baseline"] = run_with_env(f"{cand['name']}_base_{idx}", cur_env)
                            else:
                                pair_res["candidate"] = run_with_env(f"{cand['name']}_cand_{idx}", trial_env)
                        base_metrics = pair_res["baseline"]
                        metrics = pair_res["candidate"]
                    else:
                        metrics = run_with_env(cand["name"], trial_env)
                except Exception as exc:
                    rejected.append({"name": cand["name"], "env": cand["env"], "reason": f"error: {exc}"})
                    print(
                        render_tune_progress_ascii(
                            "TRIALS", step_num + 1, total_steps, f"[REJECT] {cand['name']}",
                            detail=f"error: {exc}", best_tg=best_tg, best_pf=best_pf,
                            record_tg=record_tg, elapsed_s=time.monotonic() - t_start,
                        ),
                        file=sys.stderr,
                    )
                    continue
                ok, reason, deltas = evaluate_trial(base_metrics, metrics, policy)
                b_hash = str(base_metrics.get("output_sha256_16") or "")
                c_hash = str(metrics.get("output_sha256_16") or "")
                entry: dict[str, Any] = {
                    "name": cand["name"],
                    "env": cand["env"],
                    "accepted": ok,
                    "reason": reason,
                    "deltas": deltas,
                    "interleaved": bool(args.interleaved),
                    "order": order_used,
                }
                if b_hash or c_hash:
                    entry["baseline_hash"] = b_hash
                    entry["candidate_hash"] = c_hash
                    entry["output_hash_match"] = bool(b_hash and c_hash and b_hash == c_hash)
                trials.append(entry)
                if ok:
                    cur_env = trial_env
                    winning_env.update(cand["env"])
                    best_metrics = metrics
                    best_tg = _extract_metric_median(best_metrics, "decode_tps")
                    best_pf = _extract_metric_median(best_metrics, "prefill_tps")
                    verdict = f"[ACCEPT] {cand['name']}"
                else:
                    rejected.append({"name": cand["name"], "env": cand["env"], "reason": reason})
                    verdict = f"[REJECT] {cand['name']}"
                print(
                    render_tune_progress_ascii(
                        "TRIALS", step_num + 1, total_steps, verdict,
                        detail=reason, best_tg=best_tg, best_pf=best_pf,
                        record_tg=record_tg, elapsed_s=time.monotonic() - t_start,
                    ),
                    file=sys.stderr,
                )
    finally:
        tune_lock.__exit__(None, None, None)

    record = {
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fingerprint": fp,
        "prior_used": plan["prior"],
        "winning_env": winning_env,
        "best_metrics": best_metrics,
        "trials": trials,
        "rejected": rejected,
    }
    hs = check_high_score(record, lb, policy=policy)
    record["highscore"] = hs
    saved_path = save_record_atomic(record, cache_dir)
    if args.export_env:
        Path(args.export_env).write_text(json.dumps(winning_env, indent=2), encoding="utf-8")

    print(
        render_tune_progress_ascii(
            "SUMMARY", total_steps, total_steps, "Tuning complete",
            detail=f"accepted={sum(1 for t in trials if t['accepted'])}/{len(trials)}",
            best_tg=hs["decode_tps"], best_pf=hs["prefill_tps"], record_tg=record_tg,
            elapsed_s=time.monotonic() - t_start,
        ),
        file=sys.stderr,
    )
    if args.interactive and can_prompt:
        print("=== Summary ===", file=sys.stderr)
        for t in trials:
            tag = "[ACCEPT]" if t["accepted"] else "[REJECT]"
            print(f"  {tag} {t['name']}: {t['reason']}", file=sys.stderr)
        if args.config and winning_env:
            ans_apply = (ask(f"Apply winning_env to {args.config}? [y/N]: ") or "").strip().lower()
            if ans_apply in ("y", "yes"):
                bak_path = apply_winning_env_to_config(Path(args.config), winning_env, fingerprint=fp, policy=policy)
                print(f"Applied winning_env to {args.config} (backup: {bak_path}; rollback: --rollback {bak_path})", file=sys.stderr)

    exported_bundle: dict[str, str] | None = None
    if hs["is_new_record"] and hs["qualified"]:
        print(render_highscore_ascii(hs, record), file=sys.stderr)
        if args.interactive and can_prompt:
            ans_pub = (ask("Export a sanitized contribution bundle to publish/share? [y/N]: ") or "").strip().lower()
            if ans_pub in ("y", "yes"):
                handle = (ask("Contributor handle (optional): ") or "").strip() or args.contributor
                out_dir = Path(args.export_contribution) if args.export_contribution else (cache_dir / "contributions")
                jp, mp = export_contribution_bundle(record, hs, out_dir, contributor=handle)
                exported_bundle = {"json": str(jp), "markdown": str(mp)}
                print(f"Exported contribution bundle:\n  JSON: {jp}\n  MD  : {mp}", file=sys.stderr)

    if exported_bundle is None and (args.contribute or args.export_contribution):
        out_dir = Path(args.export_contribution) if args.export_contribution else (cache_dir / "contributions")
        jp, mp = export_contribution_bundle(record, hs, out_dir, contributor=args.contributor)
        exported_bundle = {"json": str(jp), "markdown": str(mp)}

    summary_out: dict[str, Any] = {
        "saved": str(saved_path),
        "winning_env": winning_env,
        "best_metrics": best_metrics,
        "trials": len(trials),
        "highscore": hs,
    }
    if exported_bundle is not None:
        summary_out["contribution"] = exported_bundle
    print(json.dumps(summary_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
