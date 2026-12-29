"""Canonical STRATA_* <-> legacy STRATA_*/NCX_* env flag alias helpers.

Stdlib only. Derives DEFAULT_CANONICAL_TO_LEGACY directly from
runtime/flag_aliases.json (single source of truth) and fails loudly if the
alias registry file is missing or malformed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

LEGACY_PREFIXES = ("NCX_",)
CANONICAL_PREFIX = "STRATA_"

_DEFAULT_ALIASES_PATH = Path(__file__).resolve().parents[1] / "flag_aliases.json"


def _stringify_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _ingest_alias_mapping(raw: Mapping[Any, Any], out: dict[str, str]) -> None:
    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        if isinstance(v, str):
            if k != v and k.startswith(CANONICAL_PREFIX) and (v.startswith(CANONICAL_PREFIX) or v.startswith(LEGACY_PREFIXES)):
                out[k] = v
            elif k != v and v.startswith(CANONICAL_PREFIX) and (k.startswith(CANONICAL_PREFIX) or k.startswith(LEGACY_PREFIXES)):
                out[v] = k
        elif isinstance(v, Mapping):
            canon = v.get("canonical") or v.get("name") or v.get("new")
            legacy = v.get("legacy") or v.get("alias") or v.get("legacy_alias") or v.get("old")
            if not isinstance(canon, str) and k.startswith(CANONICAL_PREFIX):
                canon = k
            if not isinstance(legacy, str) and isinstance(canon, str) and k != canon and (
                k.startswith(LEGACY_PREFIXES) or k.startswith(CANONICAL_PREFIX)
            ):
                legacy = k
            if isinstance(canon, str) and isinstance(legacy, str):
                if canon != legacy and canon.startswith(CANONICAL_PREFIX) and (legacy.startswith(CANONICAL_PREFIX) or legacy.startswith(LEGACY_PREFIXES)):
                    out[canon] = legacy


def load_aliases(path: Path | None = None) -> dict[str, str]:
    """Return canonical STRATA_* -> legacy STRATA_*/NCX_* mapping from flag_aliases.json."""
    alias_path = path if path is not None else _DEFAULT_ALIASES_PATH
    if not alias_path.is_file():
        raise FileNotFoundError(f"flag aliases file not found: {alias_path}")
    try:
        data = json.loads(alias_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"failed to parse flag aliases file {alias_path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"flag aliases file must contain a JSON object: {alias_path}")

    mapping: dict[str, str] = {}
    if isinstance(data.get("canonical_to_legacy"), Mapping):
        _ingest_alias_mapping(data["canonical_to_legacy"], mapping)
    elif isinstance(data.get("legacy_to_canonical"), Mapping):
        _ingest_alias_mapping(data["legacy_to_canonical"], mapping)
    elif isinstance(data.get("aliases"), Mapping):
        _ingest_alias_mapping(data["aliases"], mapping)
    else:
        _ingest_alias_mapping(data, mapping)
    return mapping


DEFAULT_CANONICAL_TO_LEGACY: dict[str, str] = load_aliases(_DEFAULT_ALIASES_PATH)


def _build_reverse_map(canonical_to_legacy: Mapping[str, str]) -> dict[str, str]:
    return {legacy: canon for canon, legacy in canonical_to_legacy.items()}


def expand_canonical_env_for_engine(
    env: Mapping[str, Any],
    *,
    aliases_path: Path | None = None,
) -> dict[str, str]:
    """Return a copy where every canonical STRATA_* key also sets its legacy alias if unset.

    Explicit legacy keys already present in ``env`` are never overwritten.
    """
    out, _ = expand_with_notices(env, aliases_path=aliases_path)
    return out


def expand_with_notices(
    env: Mapping[str, Any],
    *,
    aliases_path: Path | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Expand canonical STRATA_* keys for the engine and emit deprecation notices for legacy-only inputs."""
    c2l = load_aliases(aliases_path)
    l2c = _build_reverse_map(c2l)
    out = {str(k): _stringify_value(v) for k, v in env.items()}
    notices: list[str] = []

    for legacy, canon in sorted(l2c.items()):
        if legacy in out and canon not in out:
            notices.append(f"deprecated env var {legacy}; use {canon} instead")

    for canon, legacy in sorted(c2l.items()):
        if canon in out and legacy not in out:
            out[legacy] = out[canon]

    return out, notices


def normalize_env_with_notices(
    env: Mapping[str, Any],
    *,
    aliases_path: Path | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Convert legacy STRATA_*/NCX_* keys into canonical STRATA_* keys and return rename notices.

    Allowlisted OS/allocator keys (e.g. GPU_PINNED_MIN_XFER_SIZE, MALLOC_*) and
    unrecognized non-alias keys are preserved unchanged. If both canonical and
    legacy keys are present, the canonical STRATA_* value wins.
    """
    c2l = load_aliases(aliases_path)
    l2c = _build_reverse_map(c2l)
    out: dict[str, str] = {}
    notices: list[str] = []

    raw = {str(k): _stringify_value(v) for k, v in env.items()}
    for k in sorted(raw):
        if k in l2c:
            canon = l2c[k]
            if canon in raw:
                notices.append(f"dropped legacy {k} (canonical {canon} already set)")
            else:
                out[canon] = raw[k]
                notices.append(f"{k} -> {canon}")
        else:
            out[k] = raw[k]

    return out, notices


def normalize_env_to_strata(
    env: Mapping[str, Any],
    *,
    aliases_path: Path | None = None,
) -> dict[str, str]:
    """Convert legacy STRATA_*/NCX_* keys into canonical STRATA_* keys."""
    out, _ = normalize_env_with_notices(env, aliases_path=aliases_path)
    return out
