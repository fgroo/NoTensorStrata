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
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from strata_control import tuning_fingerprint as tf


DEFAULT_CACHE_DIR = Path.home() / ".notensor" / "autotune"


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
    compiler = (policy.clang_version or str(sw.get("compiler_id") or "")).lower()
    if "clang 24" in compiler or "clang-24" in compiler or compiler == "24":
        blocked["STRATA_HC_PERSIST_FORCE"] = (
            "Clang 24 inflates persist_kernel VGPRs (83 -> 152 at T=6), breaking barrier residency"
        )
    if policy.display_active or hw.get("display_active", True):
        blocked["STRATA_VRAM_ELASTIC_HIP"] = (
            "VMM elastic churn is blocked while a display is active (display hang risk)"
        )
    return blocked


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

    # 3. General arch-family decode / overlap candidates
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
            if k not in blocked and isinstance(v, str):
                inherited_env[str(k)] = v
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

    # Filter hard-blocked env vars and keep order deterministic by (-priority, name)
    accepted: list[dict[str, Any]] = []
    skipped_blocked: list[dict[str, Any]] = []
    for c in sorted(raw_candidates, key=lambda x: (-x.priority, x.name)):
        hit = {k: blocked[k] for k in c.env if k in blocked}
        if hit:
            skipped_blocked.append({"name": c.name, "env": c.env, "blocked": hit})
            continue
        accepted.append(dataclasses.asdict(c))

    # Also flag any hard-blocked keys already present in base_env
    base_violations = {k: blocked[k] for k in (base_env or {}) if k in blocked}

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

    if b_pf > 0 and pf_gain < -policy.max_prefill_regression_pct:
        return False, f"prefill regressed {pf_gain:.2f}% (limit -{policy.max_prefill_regression_pct:.2f}%)", deltas

    if tg_gain >= policy.min_decode_gain_pct:
        return True, f"decode improved +{tg_gain:.2f}% (prefill {pf_gain:+.2f}%)", deltas
    if wu_gain >= policy.min_warmup_gain_pct and tg_gain >= -0.5:
        return True, f"window warm-up improved +{wu_gain:.2f}% (decode {tg_gain:+.2f}%)", deltas
    if pf_gain >= policy.min_decode_gain_pct and tg_gain >= -0.5:
        return True, f"prefill improved +{pf_gain:.2f}% (decode {tg_gain:+.2f}%)", deltas
    return False, f"no significant gain (decode {tg_gain:+.2f}%, prefill {pf_gain:+.2f}%, warmup {wu_gain:+.2f}%)", deltas


def load_saved_records(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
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


def save_record_atomic(record: Mapping[str, Any], cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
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


def _probe_server(
    server_py: Path,
    cfg_path: Path,
    port: int,
    reps: int = 2,
    *,
    log_dir: Path | None = None,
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
        return {
            "quality_ok": q_ok,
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


def main(argv: Sequence[str] | None = None) -> int:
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
    ap.add_argument("--rocblas-version", default="")
    ap.add_argument("--engine-sha", default="")
    ap.add_argument("--compiler-id", default="")
    ap.add_argument("--geometry", default="")
    ap.add_argument("--elastic-mib", type=int, default=0)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--plan", action="store_true", help="Print adaptive tuning plan JSON and exit")
    ap.add_argument("--run", action="store_true", help="Execute coordinate-descent probe and persist winning profile")
    ap.add_argument("--export-env", default="", help="Write winning env overlay JSON to this path")
    ap.add_argument("--history", action="store_true", help="List saved autotune profiles")
    ap.add_argument("--diff", nargs=2, metavar=("ID_A", "ID_B"), help="Diff two saved profile IDs")
    args = ap.parse_args(argv)

    cache_dir = Path(args.cache_dir)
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

    if args.plan or not args.run:
        print(json.dumps(plan, indent=2))
        return 0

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

    srv_py = Path(args.server_py)
    cur_env = dict(cfg.get("env") or {})
    winning_env: dict[str, str] = {}
    trials: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="strata_autotune_") as td:
        def run_with_env(tag: str, env_map: dict[str, str]) -> dict[str, Any]:
            t_cfg = dict(cfg)
            t_cfg["env"] = dict(env_map)
            t_cfg["log"] = str(Path(td) / f"{tag}.log")
            cp = Path(td) / f"{tag}.json"
            cp.write_text(json.dumps(t_cfg, indent=2), encoding="utf-8")
            return _probe_server(srv_py, cp, args.port, reps=args.reps, log_dir=Path(td))

        best_metrics = run_with_env("baseline", cur_env)
        for cand in plan["candidates"]:
            trial_env = dict(cur_env)
            trial_env.update(cand["env"])
            try:
                metrics = run_with_env(cand["name"], trial_env)
            except Exception as exc:
                rejected.append({"name": cand["name"], "env": cand["env"], "reason": f"error: {exc}"})
                continue
            ok, reason, deltas = evaluate_trial(best_metrics, metrics, policy)
            entry = {"name": cand["name"], "env": cand["env"], "accepted": ok, "reason": reason, "deltas": deltas}
            trials.append(entry)
            if ok:
                cur_env = trial_env
                winning_env.update(cand["env"])
                best_metrics = metrics
            else:
                rejected.append({"name": cand["name"], "env": cand["env"], "reason": reason})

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
    saved_path = save_record_atomic(record, cache_dir)
    if args.export_env:
        Path(args.export_env).write_text(json.dumps(winning_env, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(saved_path), "winning_env": winning_env, "best_metrics": best_metrics, "trials": len(trials)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
