"""Stdlib-only adaptive search (Halton + TPE + bootstrap CI + Pareto frontier) for `strata_control.tuning`.

Zero external dependencies (no optuna/scipy/numpy required), matching Strata Control's optional-tuner contract.
"""
from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class DimSpec:
    id: str
    values: tuple[Any, ...]
    numeric: bool = False
    log_scale: bool = False


@dataclass
class TrialRecord:
    index: int
    params: dict[str, Any]
    score: float | None
    metrics: dict[str, float] = field(default_factory=dict)
    status: str = "ok"
    source: str = "tpe"


@dataclass
class SearchConfig:
    startup_trials: int = 6
    gamma: float = 0.25
    n_ei_candidates: int = 24
    seed: int = 42
    maximize: bool = True


_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def make_dim_spec(dim_id: str, values: Sequence[Any]) -> DimSpec:
    """Infer whether a dimension's values are numeric (excluding booleans) and log-scaled."""
    vals = tuple(values)
    numeric = bool(vals) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
    log_scale = False
    if numeric and len(vals) >= 3:
        pos = sorted(float(v) for v in vals if float(v) > 0.0)
        if len(pos) == len(vals) and (pos[-1] / pos[0]) >= 20.0:
            log_scale = True
    return DimSpec(id=dim_id, values=vals, numeric=numeric, log_scale=log_scale)


def _halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def _to_unit(dim: DimSpec, val: Any) -> float:
    if not dim.numeric:
        idx = dim.values.index(val)
        return (idx + 0.5) / max(len(dim.values), 1)
    xs = [float(v) for v in dim.values]
    if dim.log_scale and all(x > 0.0 for x in xs):
        xs = [math.log(x) for x in xs]
        v = math.log(float(val))
    else:
        v = float(val)
    lo, hi = min(xs), max(xs)
    return 0.5 if hi <= lo else (v - lo) / (hi - lo)


def _from_unit(dim: DimSpec, u: float) -> Any:
    u = max(0.0, min(0.999999, u))
    if not dim.numeric:
        return dim.values[int(u * len(dim.values))]
    return min(dim.values, key=lambda v: abs(_to_unit(dim, v) - u))


def _norm_pdf(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def _silverman_bw(xs: Sequence[float]) -> float:
    n = len(xs)
    if n <= 1:
        return 0.20
    sd = statistics.pstdev(xs)
    if sd <= 1e-9:
        return 0.15
    return max(0.08, min(0.35, 1.06 * sd * (n ** -0.2)))


def _log_density_dim(dim: DimSpec, val: Any, obs: Sequence[Any], prior_weight: float = 1.0) -> float:
    if not obs:
        return 0.0
    if not dim.numeric:
        k = len(dim.values)
        counts = {v: prior_weight / k for v in dim.values}
        for o in obs:
            counts[o] = counts.get(o, 0.0) + 1.0
        total = sum(counts.values())
        return math.log(max(counts[val] / total, 1e-12))
    us = [_to_unit(dim, o) for o in obs]
    u = _to_unit(dim, val)
    bw = _silverman_bw(us)
    kde = sum(_norm_pdf(u, ui, bw) for ui in us)
    density = (kde + prior_weight * 1.0) / (len(us) + prior_weight)
    return math.log(max(density, 1e-12))


def suggest_tpe(
    dims: Sequence[DimSpec],
    completed: Sequence[TrialRecord],
    seen: set[tuple[tuple[str, Any], ...]],
    rng: random.Random,
    cfg: SearchConfig,
    trial_idx: int,
) -> tuple[dict[str, Any], str]:
    """Return (params, source) where source is 'halton', 'tpe', or 'random'."""
    valid = [t for t in completed if t.status == "ok" and t.score is not None]
    if len(valid) < max(3, cfg.startup_trials):
        for attempt in range(32):
            params: dict[str, Any] = {}
            for d_i, d in enumerate(dims):
                u = (_halton(trial_idx + 1 + attempt * 7, _PRIMES[d_i % len(_PRIMES)]) + rng.random() * 0.01) % 1.0
                params[d.id] = _from_unit(d, u)
            if tuple(sorted(params.items())) not in seen:
                return params, "halton"
        for _ in range(64):
            params = {d.id: rng.choice(d.values) for d in dims}
            if tuple(sorted(params.items())) not in seen:
                return params, "random"
        return {d.id: rng.choice(d.values) for d in dims}, "random"

    ranked = sorted(valid, key=lambda t: float(t.score), reverse=cfg.maximize)
    n_good = max(2, min(len(ranked) - 1, int(math.ceil(len(ranked) * cfg.gamma))))
    good = ranked[:n_good]
    bad = ranked[n_good:]

    best_params: dict[str, Any] | None = None
    best_acq = -float("inf")
    for _ in range(cfg.n_ei_candidates):
        cand: dict[str, Any] = {}
        acq = 0.0
        for d in dims:
            obs_g = [t.params[d.id] for t in good]
            if rng.random() < 0.15:
                v = rng.choice(d.values)
            elif not d.numeric:
                weights = [obs_g.count(val) + 1.0 / len(d.values) for val in d.values]
                v = rng.choices(d.values, weights=weights, k=1)[0]
            else:
                center = _to_unit(d, rng.choice(obs_g))
                bw = _silverman_bw([_to_unit(d, o) for o in obs_g])
                v = _from_unit(d, rng.gauss(center, bw))
            cand[d.id] = v
            acq += _log_density_dim(d, v, obs_g) - _log_density_dim(d, v, [t.params[d.id] for t in bad])
        if tuple(sorted(cand.items())) in seen:
            acq -= 1e6
        if acq > best_acq:
            best_acq = acq
            best_params = cand
    assert best_params is not None
    return best_params, "tpe"


def bootstrap_ci_ratio(
    cand_scores: Sequence[float],
    base_scores: Sequence[float],
    *,
    maximize: bool = True,
    ci_level: float = 0.95,
    resamples: int = 4000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_gain, ci_low, ci_high); >1.0 means candidate beats baseline."""
    if not cand_scores or not base_scores:
        return 1.0, 1.0, 1.0
    rng = random.Random(seed)
    n_c, n_b = len(cand_scores), len(base_scores)
    paired = (n_c == n_b)

    def ratio(cm: float, bm: float) -> float:
        if cm <= 0.0 or bm <= 0.0:
            return 1.0
        return (cm / bm) if maximize else (bm / cm)

    point = ratio(statistics.median(cand_scores), statistics.median(base_scores))
    boots: list[float] = []
    for _ in range(resamples):
        if paired:
            idxs = [rng.randrange(n_c) for _ in range(n_c)]
            cs = [cand_scores[i] for i in idxs]
            bs = [base_scores[i] for i in idxs]
        else:
            cs = [cand_scores[rng.randrange(n_c)] for _ in range(n_c)]
            bs = [base_scores[rng.randrange(n_b)] for _ in range(n_b)]
        boots.append(ratio(statistics.median(cs), statistics.median(bs)))
    boots.sort()
    alpha = 1.0 - ci_level
    lo = boots[int(math.floor((alpha * 0.5) * (len(boots) - 1)))]
    hi = boots[int(math.ceil((1.0 - alpha * 0.5) * (len(boots) - 1)))]
    return point, lo, hi


def pareto_frontier(records: Sequence[TrialRecord], objectives: Sequence[tuple[str, bool]]) -> list[TrialRecord]:
    """Return non-dominated TrialRecords for the given (metric_name, maximize_bool) objectives."""
    cands = [r for r in records if r.status == "ok" and all(k in r.metrics for k, _ in objectives)]

    def dominates(a: TrialRecord, b: TrialRecord) -> bool:
        better = False
        for k, mx in objectives:
            av, bv = a.metrics[k], b.metrics[k]
            if (av < bv) if mx else (av > bv):
                return False
            if (av > bv) if mx else (av < bv):
                better = True
        return better

    return [r for r in cands if not any(dominates(o, r) for o in cands if o is not r)]
