"""Hermetic TheRock bridge for rocBLAS tuning and multi-objective engine tuning.

Stdlib-only helper connecting ``strata_control.therock`` (pinned runtime discovery),
``tune_rocblas_v2`` (FP32-ref + outlier + L2-flush + paired-bootstrap delta sweeps),
and ``strata_control.tuning`` / ``tpe_search`` (multi-objective scoring with decode guardrails).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from strata_control import therock

_MISS_RE = re.compile(
    r"rocBLAS default kernel; no row for T=(\d+)\s+N=(\d+)\s+K=(\d+)\s+ldy=(\d+)"
)
_V2_HDR_RE = re.compile(
    r"^STRATA_ROCBLAS_TUNING_V2\s+(\S+)\s+(\S+)\s+os=(\S+)\s+lib=(\S+)(?:\s+mp=(\d+))?\s*$"
)
_ROW_RE = re.compile(
    r"^(f16o)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(default|-?\d+)\s*(?:#.*)?$"
)


@dataclass(frozen=True)
class RocblasIdentity:
    """Identity tuple of the active hermetic rocBLAS shared library."""

    root: Path
    os_tag: str
    rocblas_path: Path
    lib_sha16: str
    rocblas_version: str
    tables_dir: Path


@dataclass(frozen=True)
class TableHeader:
    arch: str
    version: str
    os_tag: str
    lib_sha16: str
    mp: int | None = None

    def key(self) -> tuple[str, str, str, str]:
        return (self.arch, self.version, self.os_tag, self.lib_sha16)


@dataclass(frozen=True)
class TableRow:
    dtype: str
    n: int
    k: int
    ldy: int
    t_bucket: int
    solution: str
    raw_line: str

    @property
    def shape_key(self) -> tuple[str, int, int, int]:
        return (self.dtype, self.n, self.k, self.ldy)

    @property
    def full_key(self) -> tuple[str, int, int, int, int]:
        return (self.dtype, self.n, self.k, self.ldy, self.t_bucket)

    @property
    def is_tuned(self) -> bool:
        return self.solution != "default"


def sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _find_rocblas_lib(stack: therock.TheRockStack) -> Path:
    names = ("rocblas.dll",) if os.name == "nt" else ("librocblas.so.5.10", "librocblas.so.5", "librocblas.so")
    for lib_dir in stack.lib_dirs:
        for name in names:
            cand = lib_dir / name
            if cand.is_file():
                return cand
    for name in names:
        cand = stack.root / ("bin" if os.name == "nt" else "lib") / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate rocBLAS library under {stack.root}")


def active_rocblas_identity(
    *,
    explicit_root: str | Path | None = None,
    tables_root: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> RocblasIdentity:
    """Resolve the active hermetic TheRock rocBLAS identity and its sha16 table directory."""
    stack = therock.discover_therock(
        explicit_root=str(explicit_root) if explicit_root else None,
        repo_root=repo_root,
    )
    if stack is None:
        raise RuntimeError("No hermetic TheRock stack found")
    rb_lib = _find_rocblas_lib(stack)
    lib_hash = sha256_16(rb_lib)
    os_tag = "windows" if os.name == "nt" else "linux"
    if tables_root is not None:
        base_tables = Path(tables_root)
    else:
        hub_cur = (Path(repo_root) / "therock" / "current") if repo_root else None
        if hub_cur is not None and hub_cur.exists() and stack.root.resolve() == hub_cur.resolve():
            base_tables = Path(repo_root) / "therock" / "tables"
        else:
            # Hub convention: <hub>/therock/current -> <hub>/therock/tables/<sha16>
            base_tables = stack.root.resolve().parent / "tables"
    return RocblasIdentity(
        root=stack.root,
        os_tag=os_tag,
        rocblas_path=rb_lib,
        lib_sha16=lib_hash,
        rocblas_version=stack.rocblas_version or "unknown",
        tables_dir=base_tables / lib_hash,
    )


def harvest_missing_shapes(log_text: str) -> list[tuple[int, int, int, int]]:
    """Extract sorted unique ``(T, N, K, ldy)`` tuples reported as untuned misses in engine stderr."""
    found: set[tuple[int, int, int, int]] = set()
    for m in _MISS_RE.finditer(log_text):
        t, n, k, ldy = (int(m.group(i)) for i in range(1, 5))
        if t > 0 and n > 0 and k > 0 and ldy >= n:
            found.add((t, n, k, ldy))
    return sorted(found, key=lambda x: (x[1], x[2], x[3], x[0]))


def build_delta_tune_command(
    tuner_bin: str | Path,
    identity: RocblasIdentity,
    shapes: Sequence[tuple[int, int, int, int]],
    *,
    out_dir: str | Path | None = None,
    min_gain: float = 1.02,
    ci: float = 0.95,
    paired_rounds: int = 10,
    l2_flush_mib: int = 128,
    note: str = "",
) -> list[str]:
    """Build a ``tune_rocblas_v2`` command strictly scoped to delta shapes and ``lib_sha16``."""
    if not shapes:
        raise ValueError("shapes must be non-empty")
    dest = Path(out_dir) if out_dir is not None else identity.tables_dir
    cmd = [
        str(tuner_bin),
        "--min-gain", f"{min_gain:.3f}",
        "--ci", f"{ci:.3f}",
        "--paired-rounds", str(int(paired_rounds)),
        "--l2-flush-mib", str(int(l2_flush_mib)),
    ]
    for t, n, k, ldy in shapes:
        cmd.extend(["--case", f"{t},{n},{k},{ldy}"])
    cmd.extend([
        "--cache", str(dest / f"cache-{identity.lib_sha16}.tsv"),
        "--tuning-out", str(dest / f"delta-{identity.lib_sha16}.txt"),
        "--evidence-out", str(dest / f"evidence-{identity.lib_sha16}.jsonl"),
        "--note", note or f"hermetic-delta lib={identity.lib_sha16}",
    ])
    return cmd


def parse_v2_table(text: str) -> tuple[TableHeader, list[str], list[TableRow]]:
    """Parse a strict V2 rocBLAS tuning table into ``(header, comments, rows)``."""
    header: TableHeader | None = None
    comments: list[str] = []
    rows: list[TableRow] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            comments.append(raw)
            continue
        m_hdr = _V2_HDR_RE.match(s)
        if m_hdr:
            if header is not None:
                raise ValueError("duplicate STRATA_ROCBLAS_TUNING_V2 header")
            mp = int(m_hdr.group(5)) if m_hdr.group(5) is not None else None
            header = TableHeader(m_hdr.group(1), m_hdr.group(2), m_hdr.group(3), m_hdr.group(4), mp)
            continue
        m_row = _ROW_RE.match(s)
        if not m_row:
            raise ValueError(f"invalid rocBLAS V2 row: {raw!r}")
        rows.append(TableRow(
            dtype=m_row.group(1),
            n=int(m_row.group(2)),
            k=int(m_row.group(3)),
            ldy=int(m_row.group(4)),
            t_bucket=int(m_row.group(5)),
            solution=m_row.group(6),
            raw_line=raw,
        ))
    if header is None:
        raise ValueError("missing STRATA_ROCBLAS_TUNING_V2 header")
    return header, comments, rows


def prior_seed_solutions(base_text: str, shapes: Iterable[tuple[int, int, int, int]]) -> dict[tuple[int, int, int, int], str]:
    """Suggest a nearest-T tuned solution from ``base_text`` for each ``(T, N, K, ldy)`` shape."""
    _, _, rows = parse_v2_table(base_text)
    by_shape: dict[tuple[str, int, int, int], list[TableRow]] = {}
    for r in rows:
        if r.is_tuned:
            by_shape.setdefault(r.shape_key, []).append(r)
    seeds: dict[tuple[int, int, int, int], str] = {}
    for t, n, k, ldy in shapes:
        cands = by_shape.get(("f16o", n, k, ldy))
        if not cands:
            continue
        best = min(cands, key=lambda r: (abs(r.t_bucket - t), r.t_bucket))
        seeds[(t, n, k, ldy)] = best.solution
    return seeds


def merge_rocblas_tables(
    base_text: str,
    delta_text: str,
    *,
    protect_existing_tuned: bool = True,
    skip_new_tail_defaults: bool = True,
) -> tuple[str, dict[str, int]]:
    """Safely merge a delta V2 table into ``base_text`` without cross-hash mixing or shadowing wins.

    * Refuses mismatched ``(arch, version, os, lib_sha16)`` headers (STRATA-HHS-006).
    * When ``protect_existing_tuned=True``, an explicit ``default`` in ``delta_text`` never overwrites
      a tuned solution in ``base_text``.
    * When ``skip_new_tail_defaults=True``, a new ``default`` row above an existing tuned ``T`` bucket
      for the same shape is omitted so the engine can continue borrowing the nearest tuned bucket.
    """
    b_hdr, b_comments, b_rows = parse_v2_table(base_text)
    d_hdr, _, d_rows = parse_v2_table(delta_text)
    if b_hdr.key() != d_hdr.key():
        raise ValueError(f"V2 header mismatch: base={b_hdr.key()} delta={d_hdr.key()}")

    merged: dict[tuple[str, int, int, int, int], TableRow] = {r.full_key: r for r in b_rows}
    max_tuned_t: dict[tuple[str, int, int, int], int] = {}
    for r in b_rows:
        if r.is_tuned:
            prev = max_tuned_t.get(r.shape_key, 0)
            if r.t_bucket > prev:
                max_tuned_t[r.shape_key] = r.t_bucket

    stats = {"added": 0, "replaced": 0, "kept_tuned": 0, "skipped_tail_default": 0}
    for r in d_rows:
        existing = merged.get(r.full_key)
        if existing is None:
            if skip_new_tail_defaults and not r.is_tuned and r.t_bucket > max_tuned_t.get(r.shape_key, 0) and r.shape_key in max_tuned_t:
                stats["skipped_tail_default"] += 1
                continue
            merged[r.full_key] = r
            stats["added"] += 1
        elif protect_existing_tuned and existing.is_tuned and not r.is_tuned:
            stats["kept_tuned"] += 1
        elif existing.solution != r.solution:
            merged[r.full_key] = r
            stats["replaced"] += 1

    hdr_line = (
        f"STRATA_ROCBLAS_TUNING_V2 {b_hdr.arch} {b_hdr.version} "
        f"os={b_hdr.os_tag} lib={b_hdr.lib_sha16}"
        + (f" mp={b_hdr.mp}" if b_hdr.mp is not None else "")
    )
    ordered = sorted(merged.values(), key=lambda r: (r.dtype, r.n, r.k, r.ldy, r.t_bucket))
    out_lines = list(b_comments) + [hdr_line] + [r.raw_line for r in ordered]
    return "\n".join(out_lines) + "\n", stats


def joint_objective_score(
    prefill_tok_s: float,
    decode_tok_s: float,
    base_prefill_tok_s: float,
    base_decode_tok_s: float,
    *,
    min_decode_ratio: float = 0.90,
    prefill_weight: float = 0.5,
) -> float | None:
    """Compute a bounded geometric-mean speedup across prefill and warm decode.

    Returns ``None`` (rejected) when any metric is non-positive/non-finite or when decode falls below
    ``min_decode_ratio * base_decode_tok_s`` (preventing prefill-only wins that starve decode slots).
    """
    vals = (prefill_tok_s, decode_tok_s, base_prefill_tok_s, base_decode_tok_s)
    if not all(math.isfinite(v) and v > 0.0 for v in vals):
        return None
    if not (0.0 <= prefill_weight <= 1.0):
        raise ValueError("prefill_weight must be in [0, 1]")
    p_ratio = prefill_tok_s / base_prefill_tok_s
    d_ratio = decode_tok_s / base_decode_tok_s
    if d_ratio < min_decode_ratio:
        return None
    return math.exp(prefill_weight * math.log(p_ratio) + (1.0 - prefill_weight) * math.log(d_ratio))
