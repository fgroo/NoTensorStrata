"""Pure, deterministic 5-layer config generator for Strata.

Precedence (low -> high):
  1:runtime_defaults < 2:primitive_defaults < 3:model_defaults < 4:user_saved < 5:cli_env_override
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from runtime.config_gen.aliases import LEGACY_PREFIXES, normalize_env_to_strata

LAYER_RUNTIME = "1:runtime_defaults"
LAYER_PRIMITIVE = "2:primitive_defaults"
LAYER_MODEL = "3:model_defaults"
LAYER_USER_SAVED = "4:user_saved"
LAYER_CLI_OVERRIDE = "5:cli_env_override"

_LAB_PREFIX = "STRATA_LAB_"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def _normalize_target(hw_probe: Mapping[str, Any]) -> tuple[str, str]:
    raw_os = str(hw_probe.get("os") or hw_probe.get("os_tag") or "").strip().lower()
    if raw_os in ("win32", "nt"):
        raw_os = "windows"
    elif raw_os == "darwin":
        raw_os = "macos"
    raw_arch = str(hw_probe.get("arch") or hw_probe.get("gpu_arch") or "").strip().lower()
    raw_arch = raw_arch.split(":", 1)[0]
    return raw_os or "unknown", raw_arch or "unknown"


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _extract_layer_env(layer: Mapping[str, Any] | None, target: str) -> dict[str, Any]:
    if not layer:
        return {}
    if isinstance(layer.get("env"), Mapping) or isinstance(layer.get("os_arch"), Mapping):
        merged: dict[str, Any] = {}
        base = layer.get("env")
        if isinstance(base, Mapping):
            merged.update(base)
        os_arch = layer.get("os_arch")
        if isinstance(os_arch, Mapping):
            override = os_arch.get(target)
            if isinstance(override, Mapping):
                merged.update(override)
        return merged
    return dict(layer)


def _load_primitive_defaults(repo_root: Path, target: str) -> dict[str, Any]:
    prim_dir = repo_root / "primitives"
    if not prim_dir.is_dir():
        return {}
    merged: dict[str, Any] = {}
    for p in sorted(prim_dir.glob("*/defaults.json")):
        merged.update(_extract_layer_env(_read_json_dict(p), target))
    return merged


def _load_model_defaults(repo_root: Path, family: str, target: str) -> dict[str, Any]:
    model_path = repo_root / "models" / family / "model.json"
    if not model_path.is_file():
        return {}
    return _extract_layer_env(_read_json_dict(model_path), target)


def _is_emittable_key(key: str, legacy_keys: set[str] | frozenset[str] = frozenset()) -> bool:
    if key.startswith(_LAB_PREFIX):
        return False
    if key.startswith(LEGACY_PREFIXES) or key in legacy_keys:
        return False
    return True


def generate_config(
    family: str,
    hw_probe: Mapping[str, Any],
    user_overrides: Mapping[str, Any] | None = None,
    user_saved: Mapping[str, Any] | None = None,
    primitive_defaults: Mapping[str, Any] | None = None,
    model_defaults: Mapping[str, Any] | None = None,
    *,
    repo_root: Path | None = None,
    runtime_defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a canonical, deterministic config dictionary with 5-layer precedence."""
    root = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
    os_name, arch = _normalize_target(hw_probe)
    target = f"{os_name}/{arch}"

    if runtime_defaults is None:
        rt_doc = _read_json_dict(root / "runtime" / "defaults.json")
    else:
        rt_doc = dict(runtime_defaults)
    layer1 = _extract_layer_env(rt_doc, target)

    if primitive_defaults is None:
        layer2 = _load_primitive_defaults(root, target)
    else:
        layer2 = _extract_layer_env(primitive_defaults, target)

    if model_defaults is None:
        layer3 = _load_model_defaults(root, family, target)
    else:
        layer3 = _extract_layer_env(model_defaults, target)

    layer4 = _extract_layer_env(user_saved, target)
    layer5 = _extract_layer_env(user_overrides, target)

    env: dict[str, str] = {}
    layer_sources: dict[str, str] = {}

    layers: list[tuple[str, Mapping[str, Any]]] = [
        (LAYER_RUNTIME, layer1),
        (LAYER_PRIMITIVE, layer2),
        (LAYER_MODEL, layer3),
        (LAYER_USER_SAVED, layer4),
        (LAYER_CLI_OVERRIDE, layer5),
    ]

    from .aliases import DEFAULT_CANONICAL_TO_LEGACY
    legacy_keys = frozenset(DEFAULT_CANONICAL_TO_LEGACY.values())

    for layer_name, raw in layers:
        if not raw:
            continue
        normalized = normalize_env_to_strata(raw)
        for k in sorted(normalized):
            if not _is_emittable_key(k, legacy_keys):
                continue
            env[k] = normalized[k]
            layer_sources[k] = layer_name

    return {
        "schema_version": 1,
        "family": str(family),
        "target": target,
        "hw_probe": {"os": os_name, "arch": arch},
        "env": {k: env[k] for k in sorted(env)},
        "layer_sources": {k: layer_sources[k] for k in sorted(layer_sources)},
    }


def serialize_config(cfg: Mapping[str, Any]) -> str:
    """Serialize generated config deterministically (byte-identical JSON)."""
    return json.dumps(cfg, sort_keys=True, indent=2) + "\n"


def format_doctor_report(cfg: Mapping[str, Any]) -> str:
    """Format a human-readable doctor summary showing winning layer per env key."""
    env = cfg.get("env") or {}
    sources = cfg.get("layer_sources") or {}
    lines = [
        f"strata config doctor: family={cfg.get('family')} target={cfg.get('target')}",
        f"env keys: {len(env)}",
    ]
    for k in sorted(env):
        lines.append(f"  {k}={env[k]!r}  [{sources.get(k, 'unknown')}]")
    return "\n".join(lines) + "\n"
