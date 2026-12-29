"""Live subprocess runner and stdout progress parser for ``tune_rocblas_v2``."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from strata_control import ui_bridge

_META_RE = re.compile(
    r"^meta v2 device_arch=(\S+) rocblas_version=(\S+) os=(\S+) lib=(\S+) mp=(\d+) shapes=(\d+) "
    r"min_gain=([0-9.]+) ci=([0-9.]+) rounds=(\d+) l2_flush_mib=(\d+)"
)
_ROW_RE = re.compile(
    r"^\[(\d+)/(\d+)\] T=(\d+) N=(\d+) K=(\d+) ldy=(\d+) sol=(-?\d+) "
    r"def=([0-9.]+)ms win=([0-9.]+)ms gain=([0-9.]+)x ci=\[([0-9.]+),([0-9.]+)\] "
    r"rf=([0-9.]+)% ([0-9.]+)TF ([0-9.]+)GB/s(.*)$"
)
_REFINE_RE = re.compile(
    r"^\[refine\] T=(\d+) N=(\d+) K=(\d+) ldy=(\d+) sol=(-?\d+) "
    r"gain=([0-9.]+)x ci=\[([0-9.]+),([0-9.]+)\]"
)
_WROTE_RE = re.compile(r"^wrote (\d+) rows \((\d+) tuned, (\d+) custom-kernel candidates\) to (.+)$")


def parse_case_lines(raw: str) -> list[str]:
    """Validate optional custom ``T,N,K,ldy`` lines and return normalized case strings."""
    cases: list[str] = []
    for tok in re.split(r"[\r\n;]+", raw or ""):
        s = tok.strip()
        if not s or s.startswith("#"):
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 4 or not all(p.isdigit() for p in parts):
            raise ValueError(f"Invalid --case '{s}' (expected T,N,K,ldy integers)")
        t, n, k, ldy = (int(p) for p in parts)
        if t <= 0 or n <= 0 or k <= 0 or ldy < n:
            raise ValueError(f"Invalid --case '{s}' (require positive values and ldy >= N)")
        cases.append(f"{t},{n},{k},{ldy}")
    return cases


def build_v2_command(
    tuner_exe: str,
    out_dir: Path,
    lib_sha16: str,
    payload: dict[str, Any],
) -> tuple[list[str], Path]:
    """Build a strictly validated ``tune_rocblas_v2`` command from Web UI parameters."""
    geom = str(payload.get("geometry") or "q4_lite").strip().lower()
    if geom not in ("q4_lite", "flash_next", "custom"):
        raise ValueError(f"Invalid geometry '{geom}'")
    cases = parse_case_lines(str(payload.get("cases") or ""))
    if geom == "custom" and not cases:
        raise ValueError("Custom geometry requires at least one T,N,K,ldy line in --case")

    min_gain = max(1.0, min(float(payload.get("min_gain") or 1.05), 10.0))
    ci = max(0.5, min(float(payload.get("ci") or 0.95), 0.999))
    rounds = max(3, min(int(payload.get("paired_rounds") or 8), 64))
    l2_mib = max(0, min(int(payload.get("l2_flush_mib") if payload.get("l2_flush_mib") is not None else 128), 1024))
    note = str(payload.get("note") or "").strip()[:120]

    tag = f"{geom}-{lib_sha16 or 'local'}"
    tuning_out = out_dir / f"rocblas-v2-{tag}.txt"
    cmd = [tuner_exe]
    if geom != "custom":
        cmd.extend(["--geometry", geom])
    for c in cases:
        cmd.extend(["--case", c])
    cmd.extend([
        "--min-gain", f"{min_gain:.3f}",
        "--ci", f"{ci:.3f}",
        "--paired-rounds", str(rounds),
        "--l2-flush-mib", str(l2_mib),
        "--cache", str(out_dir / f"cache-{tag}.tsv"),
        "--evidence-out", str(out_dir / f"evidence-{tag}.jsonl"),
        "--tuning-out", str(tuning_out),
        "--note", note or f"webui-v2 {tag}",
    ])
    if payload.get("refine_midpoints"):
        cmd.append("--refine-midpoints")
    if payload.get("no_outliers"):
        cmd.append("--no-outliers")
    return cmd, tuning_out


def parse_progress_line(line: str, state: dict[str, Any]) -> None:
    """Update structured progress state from one ``tune_rocblas_v2`` stdout line."""
    s = line.strip()
    m = _META_RE.match(s)
    if m:
        state["meta"] = {
            "arch": m.group(1), "version": m.group(2), "os": m.group(3), "lib": m.group(4),
            "mp": int(m.group(5)), "shapes": int(m.group(6)),
            "min_gain": float(m.group(7)), "ci": float(m.group(8)),
            "rounds": int(m.group(9)), "l2_flush_mib": int(m.group(10)),
        }
        state["total"] = int(m.group(6))
        return
    m = _ROW_RE.match(s)
    if m:
        done, total = int(m.group(1)), int(m.group(2))
        state["done"] = done
        state["total"] = total
        state["pct"] = round(100.0 * done / max(1, total), 1)
        sol_i = int(m.group(7))
        flags_s = m.group(16).strip()
        if sol_i != 0:
            state["tuned_count"] = int(state.get("tuned_count") or 0) + 1
        if "CUSTOM_KERNEL_CAND" in flags_s:
            state["cand_count"] = int(state.get("cand_count") or 0) + 1
        if "cache_hit" not in flags_s:
            if not state.get("measured_since"):
                state["measured_since"] = state.get("started_at") or time.time()
            state["measured_done"] = int(state.get("measured_done") or 0) + 1
        state["last_shape"] = f"T={m.group(3)} N={m.group(4)} K={m.group(5)}"
        state["rows"].append({
            "idx": done, "T": int(m.group(3)), "N": int(m.group(4)), "K": int(m.group(5)),
            "ldy": int(m.group(6)), "sol": sol_i,
            "def_ms": float(m.group(8)), "win_ms": float(m.group(9)),
            "gain": float(m.group(10)), "ci_lo": float(m.group(11)), "ci_hi": float(m.group(12)),
            "rf_pct": float(m.group(13)), "tflops": float(m.group(14)), "gbs": float(m.group(15)),
            "flags": flags_s,
        })
        if len(state["rows"]) > 120:
            state["rows"] = state["rows"][-120:]
        return
    m = _REFINE_RE.match(s)
    if m:
        state["rows"].append({
            "idx": -1, "T": int(m.group(1)), "N": int(m.group(2)), "K": int(m.group(3)),
            "ldy": int(m.group(4)), "sol": int(m.group(5)),
            "def_ms": 0.0, "win_ms": 0.0, "gain": float(m.group(6)),
            "ci_lo": float(m.group(7)), "ci_hi": float(m.group(8)),
            "rf_pct": 0.0, "tflops": 0.0, "gbs": 0.0, "flags": "refine",
        })
        return
    m = _WROTE_RE.match(s)
    if m:
        state["summary"] = f"Wrote {m.group(1)} rows ({m.group(2)} tuned, {m.group(3)} custom-kernel candidates) -> {m.group(4)}"
        state["pct"] = 100.0


class TuneManager:
    """Thread-safe live runner for a single ``tune_rocblas_v2`` sweep."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._state: dict[str, Any] = self._empty_state()

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {
            "running": False, "returncode": None, "done": 0, "total": 0, "pct": 0.0,
            "meta": {}, "rows": [], "lines": [], "summary": "", "error": "",
            "cmd": "", "tuning_out": "", "started_at": 0.0,
            "elapsed_s": 0.0, "eta_s": None, "tuned_count": 0, "cand_count": 0,
            "measured_done": 0, "measured_since": 0.0, "last_shape": "",
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            st = dict(self._state)
            if st["started_at"]:
                now = time.time()
                st["elapsed_s"] = round(max(0.0, now - st["started_at"]), 1) if st["running"] else st["elapsed_s"]
                rem = max(0, int(st["total"]) - int(st["done"]))
                md = int(st.get("measured_done") or 0)
                if st["running"] and rem > 0 and md > 0 and st.get("measured_since"):
                    rate = max(0.1, now - st["measured_since"]) / md
                    st["eta_s"] = round(rem * rate, 1)
                else:
                    st["eta_s"] = 0.0 if (not st["running"] and st["done"]) else None
            st["meta"] = dict(self._state["meta"])
            st["rows"] = list(self._state["rows"])
            st["lines"] = list(self._state["lines"])
            return st

    def start(self, repo_root: Path, state_dir: Path, payload: dict[str, Any]) -> tuple[bool, str]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False, "A tune_rocblas_v2 sweep is already running."
        geom = str(payload.get("geometry") or "q4_lite").strip().lower()
        fam = "q40" if geom == "q4_lite" else ("q38" if geom == "flash_next" else "")
        info = ui_bridge.inspect_rocblas_tuning(repo_root, family=fam)
        tuner_exe = info.get("tuner_exe") or ""
        tuner_ver = info.get("tuner_version") or ""
        if not tuner_exe or tuner_ver != "v2" or not Path(tuner_exe).is_file():
            msg = (
                "Only legacy tune_rocblas v1 found; build tune_rocblas_v2 first."
                if tuner_ver == "v1-legacy"
                else "tune_rocblas_v2 binary not found — build target tune_rocblas_v2 first."
            )
            return False, msg
        lib_sha = info.get("lib_sha16") or ""
        out_dir = Path(info.get("tables_dir") or (state_dir / "tables" / (lib_sha or "pending")))
        try:
            cmd, tuning_out = build_v2_command(tuner_exe, out_dir, lib_sha, payload)
        except (TypeError, ValueError) as exc:
            return False, str(exc)

        out_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.pop("LD_LIBRARY_PATH", None)
        st = self._empty_state()
        st.update({"running": True, "cmd": " ".join(cmd), "tuning_out": str(tuning_out), "started_at": time.time()})
        with self._lock:
            self._state = st
            try:
                proc = subprocess.Popen(
                    cmd, cwd=str(Path(tuner_exe).parent), env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
            except OSError as exc:
                self._state["running"] = False
                self._state["error"] = str(exc)
                return False, str(exc)
            self._proc = proc

        def _pump() -> None:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                with self._lock:
                    self._state["lines"].append(line)
                    if len(self._state["lines"]) > 220:
                        self._state["lines"] = self._state["lines"][-220:]
                    parse_progress_line(line, self._state)
            rc = proc.wait()
            with self._lock:
                if self._state.get("started_at"):
                    self._state["elapsed_s"] = round(max(0.0, time.time() - self._state["started_at"]), 1)
                self._state["running"] = False
                self._state["eta_s"] = 0.0
                self._state["returncode"] = rc
                if rc != 0 and not self._state["error"]:
                    self._state["error"] = f"tune_rocblas_v2 exited with code {rc}"

        threading.Thread(target=_pump, daemon=True).start()
        return True, f"Started tune_rocblas_v2 -> {tuning_out}"

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return False, "No active tune_rocblas_v2 sweep."
            proc.terminate()
        return True, "Termination signal sent to tune_rocblas_v2."
