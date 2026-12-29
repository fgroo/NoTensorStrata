"""Unified Serve Config Schema v2 validator and compiler.

All serve config templates share the exact same 9 top-level keys (`schema_version`,
`identity`, `paths`, `context`, `arch_options`, `draft`, `media`, `serve`, `env`)
with discriminated `arch_options.kind == identity.architecture` and zero duplicate
fields or env keys.

`compile_v2_to_runtime()` is a pure deterministic projection to the flat runtime
JSON dict consumed by `terminal/serve/server.py`, `terminal/bin/notstrata`, and
existing engine binaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

SERVE_SCHEMA_VERSION = 2

TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "identity",
        "paths",
        "context",
        "arch_options",
        "draft",
        "media",
        "serve",
        "env",
    }
)

IDENTITY_KEYS = frozenset(
    {
        "family",
        "architecture",
        "variant",
        "model_name",
        "description",
        "exe",
        "cwd",
        "tokenizer",
        "log",
        "backend",
        "port",
        "lib_dirs",
    }
)

PATHS_KEYS = frozenset({"model", "pack", "ple_gguf", "expert_profile"})

CONTEXT_KEYS = frozenset(
    {
        "max_tokens",
        "kv_format",
        "kv_resident_tokens",
        "elastic",
        "kv_init_tokens",
        "vram_reserve_mib",
        "prompt_cache",
    }
)

PROMPT_CACHE_KEYS = frozenset(
    {
        "every_tokens",
        "tail",
        "conversation_min_tokens",
        "conversation_slots",
        "conversation_mib",
        "conversation_spill_persist",
    }
)

DRAFT_KEYS = frozenset(
    {
        "mode",
        "enabled",
        "model",
        "tap",
        "fallback",
        "vocab",
        "spec_len",
        "spec_min_p",
        "confidence",
        "temp",
        "survival_thresh",
        "auto_solo",
    }
)

MEDIA_KEYS = frozenset(
    {
        "vision_mode",
        "mmproj",
        "pack",
        "exe",
        "cpu_exe",
        "elastic",
        "elastic_mib",
        "elastic_idle_s",
        "max_tokens",
        "threads",
        "video",
    }
)

VIDEO_KEYS = frozenset(
    {
        "enabled",
        "mode",
        "fps",
        "long_edge",
        "max_frames",
        "max_pairs",
        "tokens_per_pair",
    }
)

SERVE_KEYS = frozenset(
    {
        "sampling",
        "sampling_off",
        "reasoning_effort",
        "reasoning_effort_map",
        "reasoning_budget_tokens",
        "reasoning_loop_recovery",
        "reasoning_close_retry",
        "content_loop_recovery",
        "no_think_switch",
        "think_end",
        "effort_position",
        "fit_max_tokens",
        "answer_room",
    }
)

LOOP_KEYS = frozenset(
    {
        "enabled",
        "layer_range",
        "passes",
        "changeable",
        "passes_min",
        "passes_max",
        "adapter",
    }
)

ARCH_REQUIRED_KEYS: dict[str, frozenset[str]] = {
    "moe_ple_gdn_qsa": frozenset(
        {
            "kind",
            "ple_io",
            "expert_cache",
            "expert_cache_per_layer",
            "prefill",
            "pcie_frac",
            "loop",
        }
    ),
    "dense_swa_full_nope": frozenset({"kind"}),
    "moe_dsa_mxfp4": frozenset({"kind", "cpu_experts"}),
    "moe_looped_swa_fp4": frozenset({"kind", "engine_variant", "chunk", "parallel", "loop"}),
}

VALID_FAMILIES = frozenset({"qwen4", "qwen38fn", "glimmer15", "nemochonk", "inkling2mini"})
VALID_BACKENDS = frozenset({"hip", "cuda", "metal", "sycl", "cpu"})
VALID_PLE_IO = frozenset({"mmap", "direct", "ram"})
VALID_DRAFT_MODES = frozenset({"dflash2", "mtp", "glimmer_draft", "dmtp5", "auto", "none"})
VALID_VISION_MODES = frozenset({"external_gpu", "external_cpu", "in_process_cpu", "in_process", "off"})
VALID_VIDEO_MODES = frozenset({"auto", "native", "frames"})
VALID_EFFORT_POSITIONS = frozenset({"start", "end"})
VALID_INK_ENGINE_VARIANTS = frozenset({"fork_pack", "upstream_native"})

FAMILY_ALLOWED_ARCH: dict[str, str] = {
    "qwen4": "moe_ple_gdn_qsa",
    "qwen38fn": "moe_ple_gdn_qsa",
    "glimmer15": "dense_swa_full_nope",
    "nemochonk": "moe_dsa_mxfp4",
    "inkling2mini": "moe_looped_swa_fp4",
}

# Env keys whose canonical home in schema v2 is a structured field, never `env`.
DUPLICATE_ENV_FORBIDDEN: dict[str, str] = {
    "STRATA_NEMOCHONK_KV_TYPE": "context.kv_format",
    "NCX_KV_TYPE": "context.kv_format",
}


def is_serve_v2(doc: Any) -> bool:
    """Return True when `doc` is a Serve Config Schema v2 mapping."""
    return isinstance(doc, Mapping) and doc.get("schema_version") == SERVE_SCHEMA_VERSION


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and len(v) > 0


def _check_exact_keys(
    obj: Any, expected: frozenset[str], label: str, errors: list[str]
) -> bool:
    if not isinstance(obj, Mapping):
        errors.append(f"{label}: expected JSON object")
        return False
    actual = set(obj.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"{label}: missing required key(s): {', '.join(missing)}")
    if extra:
        errors.append(f"{label}: unknown extra key(s): {', '.join(extra)}")
    return not missing and not extra


def _fmt_num(v: float | int) -> str:
    """Format numeric CLI args cleanly (0.3 -> '0.30' only when float matches repo style? Keep exact repr)."""
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    return str(v)


def _validate_loop(
    loop: Any, *, kind: str, errors: list[str]
) -> None:
    if not _check_exact_keys(loop, LOOP_KEYS, "arch_options.loop", errors):
        return
    assert isinstance(loop, Mapping)
    if not isinstance(loop["enabled"], bool):
        errors.append("arch_options.loop.enabled: expected boolean")
    lr = loop["layer_range"]
    if (
        not isinstance(lr, list)
        or len(lr) != 2
        or not _is_int(lr[0])
        or not _is_int(lr[1])
        or lr[0] < 0
        or lr[1] < lr[0]
    ):
        errors.append(
            f"arch_options.loop.layer_range: expected inclusive [start, end] with 0 <= start <= end, got {lr!r}"
        )
    passes, pmin, pmax = loop["passes"], loop["passes_min"], loop["passes_max"]
    if not _is_int(passes) or passes < 1:
        errors.append(f"arch_options.loop.passes: expected integer >= 1, got {passes!r}")
    if not _is_int(pmin) or pmin < 1:
        errors.append(f"arch_options.loop.passes_min: expected integer >= 1, got {pmin!r}")
    if not _is_int(pmax) or pmax < 1:
        errors.append(f"arch_options.loop.passes_max: expected integer >= 1, got {pmax!r}")
    if not isinstance(loop["changeable"], bool):
        errors.append("arch_options.loop.changeable: expected boolean")
    if _is_int(passes) and _is_int(pmin) and _is_int(pmax):
        if not (pmin <= passes <= pmax):
            errors.append(
                f"arch_options.loop: passes ({passes}) must lie within [{pmin}, {pmax}]"
            )
        if loop["changeable"] is False and (pmin != passes or pmax != passes):
            errors.append(
                "arch_options.loop: changeable=false requires passes_min == passes == passes_max"
            )
    adapter = loop["adapter"]
    if adapter is not None and not _is_nonempty_str(adapter):
        errors.append("arch_options.loop.adapter: expected non-empty string or null")
    if kind == "moe_looped_swa_fp4" and adapter is not None:
        errors.append("arch_options.loop.adapter: must be null for native looped model weights")
    if kind == "moe_ple_gdn_qsa" and loop["enabled"] and not _is_nonempty_str(adapter):
        errors.append("arch_options.loop.adapter: required when enabled=true on moe_ple_gdn_qsa")


def _check_no_dup_cli_flags(args: list[str]) -> list[str]:
    """Check that compiled CLI args contain no duplicate `--flag` options."""
    seen: set[str] = set()
    dups: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if isinstance(tok, str) and tok.startswith("--"):
            if tok in seen:
                dups.append(tok)
            seen.add(tok)
            if i + 1 < len(args) and not (isinstance(args[i + 1], str) and args[i + 1].startswith("--")):
                i += 2
                continue
        i += 1
    return dups


def validate_serve_v2(doc: Any) -> list[str]:
    """Strictly validate a Serve Config Schema v2 document. Returns list of errors (empty = valid)."""
    errors: list[str] = []
    if not isinstance(doc, Mapping):
        return ["root: expected JSON object"]
    if doc.get("schema_version") != SERVE_SCHEMA_VERSION:
        errors.append(f"root.schema_version: expected {SERVE_SCHEMA_VERSION}, got {doc.get('schema_version')!r}")
    _check_exact_keys(doc, TOP_LEVEL_KEYS, "root", errors)

    ident = doc.get("identity")
    arch: str | None = None
    family: str | None = None
    if _check_exact_keys(ident, IDENTITY_KEYS, "identity", errors):
        assert isinstance(ident, Mapping)
        family = ident["family"] if isinstance(ident["family"], str) else None
        arch = ident["architecture"] if isinstance(ident["architecture"], str) else None
        if family not in VALID_FAMILIES:
            errors.append(f"identity.family: invalid value {ident['family']!r}")
        if arch not in ARCH_REQUIRED_KEYS:
            errors.append(f"identity.architecture: invalid value {ident['architecture']!r}")
        elif family in FAMILY_ALLOWED_ARCH and FAMILY_ALLOWED_ARCH[family] != arch:
            errors.append(
                f"identity.architecture: family {family!r} requires "
                f"{FAMILY_ALLOWED_ARCH[family]!r}, got {arch!r}"
            )
        for key in ("variant", "model_name", "description", "exe", "cwd", "tokenizer", "log"):
            if not _is_nonempty_str(ident[key]):
                errors.append(f"identity.{key}: expected non-empty string")
        if ident["backend"] not in VALID_BACKENDS:
            errors.append(f"identity.backend: invalid value {ident['backend']!r}")
        if not _is_int(ident["port"]) or not (1 <= ident["port"] <= 65535):
            errors.append(f"identity.port: expected integer 1..65535, got {ident['port']!r}")
        if not isinstance(ident["lib_dirs"], list) or not all(
            _is_nonempty_str(x) for x in ident["lib_dirs"]
        ):
            errors.append("identity.lib_dirs: expected list of non-empty strings")

    paths = doc.get("paths")
    if _check_exact_keys(paths, PATHS_KEYS, "paths", errors):
        assert isinstance(paths, Mapping)
        if not _is_nonempty_str(paths["model"]):
            errors.append("paths.model: expected non-empty string")
        for key in ("pack", "ple_gguf", "expert_profile"):
            val = paths[key]
            if val is not None and not _is_nonempty_str(val):
                errors.append(f"paths.{key}: expected non-empty string or null")

    ctx = doc.get("context")
    if _check_exact_keys(ctx, CONTEXT_KEYS, "context", errors):
        assert isinstance(ctx, Mapping)
        if not _is_int(ctx["max_tokens"]) or ctx["max_tokens"] < 1:
            errors.append(f"context.max_tokens: expected positive integer, got {ctx['max_tokens']!r}")
        if ctx["kv_format"] is not None and not _is_nonempty_str(ctx["kv_format"]):
            errors.append("context.kv_format: expected non-empty string or null")
        if ctx["kv_resident_tokens"] is not None and (
            not _is_int(ctx["kv_resident_tokens"]) or ctx["kv_resident_tokens"] < 0
        ):
            errors.append("context.kv_resident_tokens: expected non-negative integer or null")
        if ctx["elastic"] is not None and not isinstance(ctx["elastic"], bool):
            errors.append("context.elastic: expected boolean or null")
        if ctx["kv_init_tokens"] is not None and (
            not _is_int(ctx["kv_init_tokens"]) or ctx["kv_init_tokens"] < 256
        ):
            errors.append("context.kv_init_tokens: expected integer >= 256 or null")
        if ctx["vram_reserve_mib"] is not None and (
            not _is_int(ctx["vram_reserve_mib"]) or ctx["vram_reserve_mib"] < 0
        ):
            errors.append("context.vram_reserve_mib: expected non-negative integer or null")
        pc = ctx["prompt_cache"]
        if pc is not None and _check_exact_keys(pc, PROMPT_CACHE_KEYS, "context.prompt_cache", errors):
            for key in ("every_tokens", "conversation_min_tokens", "conversation_slots", "conversation_mib"):
                val = pc[key]
                lo = 1 if key == "every_tokens" else 0
                if val is not None and (not _is_int(val) or val < lo):
                    errors.append(f"context.prompt_cache.{key}: expected integer >= {lo} or null")
            for key in ("tail", "conversation_spill_persist"):
                if not isinstance(pc[key], bool):
                    errors.append(f"context.prompt_cache.{key}: expected boolean")

    ao = doc.get("arch_options")
    if not isinstance(ao, Mapping):
        errors.append("arch_options: expected JSON object")
    else:
        kind = ao.get("kind")
        if kind not in ARCH_REQUIRED_KEYS:
            errors.append(f"arch_options.kind: invalid value {kind!r}")
        else:
            if arch is not None and kind != arch:
                errors.append(
                    f"arch_options.kind: mismatch with identity.architecture ({kind!r} != {arch!r})"
                )
            if _check_exact_keys(ao, ARCH_REQUIRED_KEYS[kind], "arch_options", errors):
                if kind == "moe_ple_gdn_qsa":
                    if ao["ple_io"] is not None and ao["ple_io"] not in VALID_PLE_IO:
                        errors.append(f"arch_options.ple_io: invalid value {ao['ple_io']!r}")
                    ec = ao["expert_cache"]
                    if not (isinstance(ec, str) and ec) and not (_is_int(ec) and ec >= 0):
                        errors.append("arch_options.expert_cache: expected non-empty string or integer >= 0")
                    if not isinstance(ao["expert_cache_per_layer"], bool):
                        errors.append("arch_options.expert_cache_per_layer: expected boolean")
                    pf = ao["prefill"]
                    if not (isinstance(pf, str) and pf) and not (_is_int(pf) and pf >= 1):
                        errors.append("arch_options.prefill: expected non-empty string or integer >= 1")
                    if not _is_num(ao["pcie_frac"]) or not (0.0 <= float(ao["pcie_frac"]) <= 1.0):
                        errors.append("arch_options.pcie_frac: expected number in [0, 1]")
                    if ao["loop"] is not None:
                        _validate_loop(ao["loop"], kind=kind, errors=errors)
                elif kind == "moe_dsa_mxfp4":
                    if not _is_int(ao["cpu_experts"]) or ao["cpu_experts"] < 0:
                        errors.append("arch_options.cpu_experts: expected non-negative integer")
                elif kind == "moe_looped_swa_fp4":
                    if ao["engine_variant"] not in VALID_INK_ENGINE_VARIANTS:
                        errors.append(
                            f"arch_options.engine_variant: invalid value {ao['engine_variant']!r}"
                        )
                    if ao["chunk"] is not None and (not _is_int(ao["chunk"]) or ao["chunk"] < 1):
                        errors.append("arch_options.chunk: expected positive integer or null")
                    if ao["parallel"] is not None and (
                        not _is_int(ao["parallel"]) or not (1 <= ao["parallel"] <= 64)
                    ):
                        errors.append("arch_options.parallel: expected integer 1..64 or null")
                    _validate_loop(ao["loop"], kind=kind, errors=errors)

    draft = doc.get("draft")
    if draft is not None and _check_exact_keys(draft, DRAFT_KEYS, "draft", errors):
        if draft["mode"] not in VALID_DRAFT_MODES:
            errors.append(f"draft.mode: invalid value {draft['mode']!r}")
        if not isinstance(draft["enabled"], bool):
            errors.append("draft.enabled: expected boolean")
        for key in ("model", "tap", "fallback", "vocab"):
            val = draft[key]
            if val is not None and not _is_nonempty_str(val):
                errors.append(f"draft.{key}: expected non-empty string or null")
        if draft["spec_len"] is not None and (not _is_int(draft["spec_len"]) or draft["spec_len"] < 0):
            errors.append("draft.spec_len: expected non-negative integer or null")
        for key in ("spec_min_p", "confidence", "survival_thresh"):
            val = draft[key]
            if val is not None and (not _is_num(val) or not (0.0 <= float(val) <= 1.0)):
                errors.append(f"draft.{key}: expected number in [0, 1] or null")
        if draft["temp"] is not None and (not _is_num(draft["temp"]) or float(draft["temp"]) < 0.0):
            errors.append("draft.temp: expected non-negative number or null")
        if draft["auto_solo"] is not None and not isinstance(draft["auto_solo"], bool):
            errors.append("draft.auto_solo: expected boolean or null")
        if draft["mode"] in ("dflash2", "mtp", "glimmer_draft", "dmtp5") and not _is_nonempty_str(draft["model"]):
            errors.append(f"draft.model: required when draft.mode is {draft['mode']!r}")

    media = doc.get("media")
    if _check_exact_keys(media, MEDIA_KEYS, "media", errors):
        assert isinstance(media, Mapping)
        vm = media["vision_mode"]
        if vm not in VALID_VISION_MODES:
            errors.append(f"media.vision_mode: invalid value {vm!r}")
        for key in ("mmproj", "pack", "exe", "cpu_exe"):
            val = media[key]
            if val is not None and not _is_nonempty_str(val):
                errors.append(f"media.{key}: expected non-empty string or null")
        if media["mmproj"] is not None and media["pack"] is not None:
            errors.append("media: specify at most one of 'mmproj' or 'pack' (no duplicate vision file)")
        if vm in ("external_gpu", "external_cpu") and (not _is_nonempty_str(media["mmproj"]) or not _is_nonempty_str(media["exe"])):
            errors.append(f"media: {vm} requires both 'mmproj' and 'exe'")
        if vm in ("in_process_cpu", "in_process") and not (
            _is_nonempty_str(media["mmproj"]) or _is_nonempty_str(media["pack"])
        ):
            errors.append(f"media: {vm!r} requires 'mmproj' or 'pack'")
        if vm == "off" and (media["mmproj"] is not None or media["pack"] is not None or media["exe"] is not None):
            errors.append("media: vision_mode 'off' must leave mmproj/pack/exe null")
        if media["elastic"] is not None and not isinstance(media["elastic"], bool):
            errors.append("media.elastic: expected boolean or null")
        for key, lo in (("elastic_mib", 0), ("elastic_idle_s", 0), ("max_tokens", 1)):
            val = media[key]
            if val is not None and (not _is_int(val) or val < lo):
                errors.append(f"media.{key}: expected integer >= {lo} or null")
        th = media["threads"]
        if th is not None and not _is_nonempty_str(th) and not (_is_int(th) and th >= 1):
            errors.append("media.threads: expected non-empty string, positive integer, or null")
        vid = media["video"]
        if vid is not None and _check_exact_keys(vid, VIDEO_KEYS, "media.video", errors):
            if not isinstance(vid["enabled"], bool):
                errors.append("media.video.enabled: expected boolean")
            if vid["mode"] not in VALID_VIDEO_MODES:
                errors.append(f"media.video.mode: invalid value {vid['mode']!r}")
            if not _is_num(vid["fps"]) or float(vid["fps"]) <= 0.0:
                errors.append("media.video.fps: expected positive number")
            for key, lo, hi in (
                ("long_edge", 1, None),
                ("max_frames", 1, None),
                ("max_pairs", 1, None),
                ("tokens_per_pair", 8, 1024),
            ):
                val = vid[key]
                if val is not None and (not _is_int(val) or val < lo or (hi is not None and val > hi)):
                    errors.append(f"media.video.{key}: out of bounds {val!r}")

    serve = doc.get("serve")
    if _check_exact_keys(serve, SERVE_KEYS, "serve", errors):
        assert isinstance(serve, Mapping)
        if not isinstance(serve["sampling"], Mapping):
            errors.append("serve.sampling: expected JSON object")
        if serve["sampling_off"] is not None and not isinstance(serve["sampling_off"], Mapping):
            errors.append("serve.sampling_off: expected JSON object or null")
        re_val = serve["reasoning_effort"]
        if re_val is not None and not (isinstance(re_val, str) and re_val) and not _is_num(re_val):
            errors.append("serve.reasoning_effort: expected non-empty string, number, or null")
        rem = serve["reasoning_effort_map"]
        if rem is not None:
            if not isinstance(rem, Mapping) or not all(
                isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in rem.items()
            ):
                errors.append("serve.reasoning_effort_map: expected map of string -> string|null")
        rbt = serve["reasoning_budget_tokens"]
        if rbt is not None and (not _is_int(rbt) or rbt < 0):
            errors.append("serve.reasoning_budget_tokens: expected non-negative integer or null")
        for key in ("reasoning_loop_recovery", "content_loop_recovery", "think_end"):
            if serve[key] is not None and not _is_nonempty_str(serve[key]):
                errors.append(f"serve.{key}: expected non-empty string or null")
        for key in ("reasoning_close_retry", "no_think_switch", "fit_max_tokens", "answer_room"):
            if serve[key] is not None and not isinstance(serve[key], bool):
                errors.append(f"serve.{key}: expected boolean or null")
        ep = serve["effort_position"]
        if ep is not None and ep not in VALID_EFFORT_POSITIONS:
            errors.append(f"serve.effort_position: expected 'start', 'end', or null")

    env = doc.get("env")
    if not isinstance(env, Mapping):
        errors.append("env: expected JSON object")
    else:
        for k, v in sorted(env.items()):
            if not _is_nonempty_str(k):
                errors.append(f"env: invalid key {k!r}")
                continue
            if not isinstance(v, str):
                errors.append(f"env.{k}: expected string value, got {type(v).__name__}")
            if k in DUPLICATE_ENV_FORBIDDEN:
                errors.append(
                    f"env.{k}: duplicates structured field {DUPLICATE_ENV_FORBIDDEN[k]} "
                    "(remove it from env)"
                )
            if k.startswith("NCX_"):
                errors.append(f"env.{k}: forbidden legacy NCX_* prefix in schema v2")

    if not errors:
        compiled = compile_v2_to_runtime(doc)
        dups = _check_no_dup_cli_flags(compiled.get("args") or [])
        if dups:
            errors.append(f"compiled args contain duplicate CLI flag(s): {', '.join(dups)}")

    return errors


def _compile_sampling(obj: Mapping[str, Any]) -> dict[str, Any]:
    return dict(obj)


def _runtime_ctx_flag(family: str, prefer_canonical_cli: bool) -> str:
    if prefer_canonical_cli:
        return "--max-context"
    if family == "glimmer15":
        return "--capacity"
    if family == "nemochonk":
        return "--ctx"
    return "--max-context"


def _fmt_pcie_frac(value: float | int) -> str:
    return f"{float(value):.2f}"


def _build_args(doc: Mapping[str, Any], *, prefer_canonical_cli: bool) -> list[str]:
    ident = doc["identity"]
    paths = doc["paths"]
    ctx = doc["context"]
    ao = doc["arch_options"]
    draft = doc["draft"]
    media = doc["media"]
    family = ident["family"]
    kind = ao["kind"]
    ctx_flag = _runtime_ctx_flag(family, prefer_canonical_cli)

    args: list[str] = []

    if kind == "moe_ple_gdn_qsa":
        # Shared MoE + PLE + GDN + QSA builder (q4_lite / flash_next geometries; zero family branching)
        if paths["pack"]:
            args += ["--pack", paths["pack"]]
        args += ["--native", paths["model"]]
        if paths["ple_gguf"]:
            args += [
                "--native-dense-gguf",
                paths["model"],
                "--ple-gguf",
                paths["ple_gguf"],
            ]
        if ao["ple_io"]:
            args += ["--ple-io", ao["ple_io"]]
        if draft and draft["enabled"] and draft["mode"] == "mtp":
            args += ["--mtp", draft["model"]]
        if draft and draft["enabled"] and draft["mode"] in ("dflash2", "mtp", "none"):
            if draft["spec_len"] is not None:
                args += ["--spec", str(draft["spec_len"])]
            if draft["spec_min_p"] is not None:
                args += ["--spec-min-p", _fmt_num(draft["spec_min_p"])]
        if paths["expert_profile"]:
            args += ["--expert-profile", paths["expert_profile"]]
        args += ["--expert-cache", str(ao["expert_cache"])]
        if ao["expert_cache_per_layer"]:
            args.append("--expert-cache-per-layer")
        if ctx["vram_reserve_mib"] is not None:
            args += ["--vram-reserve-mib", str(ctx["vram_reserve_mib"])]
        args += ["--prefill", str(ao["prefill"])]
        if ctx["kv_format"]:
            args += ["--kv", ctx["kv_format"]]
        args += ["--pcie-frac", _fmt_pcie_frac(ao["pcie_frac"])]
        pc = ctx["prompt_cache"]
        if pc:
            if pc["every_tokens"] is not None:
                args += ["--prompt-cache-every", str(pc["every_tokens"])]
            if pc["tail"]:
                args.append("--prompt-cache-tail")
            if pc["conversation_min_tokens"] is not None:
                args += ["--conversation-cache-min-tokens", str(pc["conversation_min_tokens"])]
        args += [ctx_flag, str(ctx["max_tokens"])]
        if media["vision_mode"] in ("external_gpu", "external_cpu"):
            args.append("--vision")
        if draft and draft["enabled"]:
            if draft["mode"] == "dflash2":
                args += ["--draft", "dflash2", "--draft-model", draft["model"]]
                if draft["tap"]:
                    args += ["--draft-tap", draft["tap"]]
                if draft["fallback"]:
                    args += ["--draft-fallback", draft["fallback"]]
            if draft["vocab"]:
                args += ["--mtp-draft-vocab", draft["vocab"]]
            if draft["mode"] == "dflash2" and draft["confidence"] is not None:
                args += ["--draft-conf", _fmt_num(draft["confidence"])]
        if ctx["kv_resident_tokens"] is not None:
            args += ["--kv-resident", str(ctx["kv_resident_tokens"])]
        if pc:
            if pc["conversation_slots"] is not None:
                args += ["--conversation-cache-slots", str(pc["conversation_slots"])]
            if pc["conversation_mib"] is not None:
                args += ["--conversation-cache-mib", str(pc["conversation_mib"])]
            if pc["conversation_spill_persist"]:
                args.append("--conversation-spill-persist")
        lp = ao["loop"]
        if lp and lp["enabled"] and lp["adapter"]:
            args += ["--loop-adapter", lp["adapter"], "--loop-passes", str(lp["passes"])]

    elif kind == "dense_swa_full_nope":
        # Muse Glimmer 1.5 30B (`strata-glimmer15`) — hybrid SWA (RoPE) + full attention (NoPE)
        args += ["--model", paths["model"]]
        if draft and draft["enabled"] and draft["model"]:
            args += ["--draft", draft["model"]]
        if media["vision_mode"] in ("in_process_cpu", "in_process") and media["mmproj"]:
            args += ["--mmproj", media["mmproj"]]
        if ctx["kv_format"]:
            args += ["--kv", ctx["kv_format"]]
        args += [ctx_flag, str(ctx["max_tokens"])]
        if ctx["elastic"] is not None:
            args += ["--elastic", "1" if ctx["elastic"] else "0"]
        if ctx["kv_init_tokens"] is not None:
            args += ["--kv-init", str(ctx["kv_init_tokens"])]
        if ctx["vram_reserve_mib"] is not None:
            args += ["--vram-reserve-mib", str(ctx["vram_reserve_mib"])]

    elif kind == "moe_dsa_mxfp4":
        # NemoChonk Nano 95B-A7B (`strata-nemochonk`)
        args += ["--model", paths["model"], ctx_flag, str(ctx["max_tokens"])]
        if media["vision_mode"] == "in_process_cpu" and media["pack"]:
            args += ["--vision", media["pack"], "--vision-mode", "cpu"]
        elif media["vision_mode"] == "in_process" and media["pack"]:
            args += ["--vision", media["pack"]]
        if draft and draft["enabled"] and draft["mode"] == "dmtp5" and draft["model"]:
            args += ["--dmtp5", draft["model"]]
        if ctx["vram_reserve_mib"] is not None:
            args += ["--vram-reserve-mib", str(ctx["vram_reserve_mib"])]
        if draft and draft["enabled"] and draft["spec_len"] is not None:
            args += ["--spec", str(draft["spec_len"])]
        args += ["--cpu-experts", str(ao["cpu_experts"])]

    elif kind == "moe_looped_swa_fp4":
        # Inkling-2-Mini (`strata-qwen38fn` fork pack or `strata-inkling2mini` upstream native)
        if paths["pack"]:
            args += ["--pack", paths["pack"]]
        args += ["--native", paths["model"]]
        if ao["chunk"] is not None:
            args += ["--chunk", str(ao["chunk"])]
        args += [ctx_flag, str(ctx["max_tokens"])]
        if ctx["vram_reserve_mib"] is not None:
            args += ["--vram-reserve-mib", str(ctx["vram_reserve_mib"])]

    return args


def compile_v2_to_runtime(
    doc: Mapping[str, Any], *, prefer_canonical_cli: bool = False
) -> dict[str, Any]:
    """Compile a Serve Config Schema v2 document into the flat runtime config dict."""
    ident = doc["identity"]
    ctx = doc["context"]
    ao = doc["arch_options"]
    draft = doc["draft"]
    media = doc["media"]
    serve = doc["serve"]

    family = ident["family"]
    kind = ao["kind"]

    out: dict[str, Any] = {
        "exe": ident["exe"],
        "args": _build_args(doc, prefer_canonical_cli=prefer_canonical_cli),
        "cwd": ident["cwd"],
        "tokenizer": ident["tokenizer"],
        "model_name": ident["model_name"],
        "log": ident["log"],
        "lib_dirs": list(ident["lib_dirs"]),
        "backend": ident["backend"],
        "family": family,
        "port": ident["port"],
    }

    if kind == "dense_swa_full_nope":
        out["arch"] = "glimmer15"
    elif kind == "moe_dsa_mxfp4":
        out["arch"] = "nemochonk"
    elif kind == "moe_looped_swa_fp4" and ao["engine_variant"] == "upstream_native":
        out["arch"] = "inkling2_loop"

    if kind == "moe_looped_swa_fp4":
        if ao["parallel"] is not None:
            out["parallel"] = ao["parallel"]
        if draft and draft["mode"] == "auto" and draft["enabled"]:
            out["drafting"] = "auto"
        elif draft and draft["mode"] == "dflash2":
            df: dict[str, Any] = {
                "enable": bool(draft["enabled"]),
                "dir": draft["model"],
            }
            if draft["temp"] is not None:
                df["temp"] = draft["temp"]
            if draft["survival_thresh"] is not None:
                df["survival_thresh"] = draft["survival_thresh"]
            if draft["auto_solo"] is not None:
                df["auto_solo"] = draft["auto_solo"]
            out["dflash2"] = df

    vid = media["video"]
    if media["vision_mode"] in ("external_gpu", "external_cpu"):
        vis_obj: dict[str, Any] = {}
        if media["exe"] is not None:
            vis_obj["exe"] = media["exe"]
        if media["cpu_exe"] is not None:
            vis_obj["cpu_exe"] = media["cpu_exe"]
        if media["mmproj"] is not None:
            vis_obj["mmproj"] = media["mmproj"]
        vis_obj["model"] = ""
        vis_obj["gpu"] = media["vision_mode"] == "external_gpu"
        if media["elastic"] is not None:
            vis_obj["elastic"] = media["elastic"]
        if media["elastic_mib"] is not None:
            vis_obj["elastic_mib"] = media["elastic_mib"]
        if media["elastic_idle_s"] is not None:
            vis_obj["elastic_idle_s"] = media["elastic_idle_s"]
        if media["max_tokens"] is not None:
            vis_obj["max_tokens"] = media["max_tokens"]
        if media["threads"] is not None:
            vis_obj["threads"] = media["threads"]
        if vid is not None and vid["long_edge"] is not None and vid["max_frames"] is not None:
            fps_val = float(vid["fps"])
            vis_obj["video"] = {
                "fps": int(fps_val) if fps_val.is_integer() else fps_val,
                "long_edge": vid["long_edge"],
                "max_frames": vid["max_frames"],
            }
        out["vision"] = vis_obj

    if vid is not None:
        out["video"] = {
            "enabled": bool(vid["enabled"]),
            "mode": vid["mode"],
            "fps": float(vid["fps"]),
            "max_pairs": vid["max_pairs"],
            "tokens_per_pair": vid["tokens_per_pair"],
        }

    out["sampling"] = _compile_sampling(serve["sampling"])
    for key in (
        "sampling_off",
        "reasoning_effort",
        "reasoning_effort_map",
        "reasoning_budget_tokens",
        "reasoning_loop_recovery",
        "reasoning_close_retry",
        "content_loop_recovery",
        "no_think_switch",
        "think_end",
        "effort_position",
        "fit_max_tokens",
        "answer_room",
    ):
        val = serve[key]
        if val is not None:
            out[key] = dict(val) if isinstance(val, Mapping) else val

    env: dict[str, str] = {str(k): str(v) for k, v in doc["env"].items()}
    if kind == "moe_dsa_mxfp4" and ctx["kv_format"]:
        env["STRATA_NEMOCHONK_KV_TYPE"] = ctx["kv_format"]
    out["env"] = env
    return out


def load_serve_config(
    path: str | Path, *, prefer_canonical_cli: bool = False
) -> dict[str, Any]:
    """Load a serve config JSON file; validate and compile automatically if schema v2."""
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError(f"{p.name} is not a JSON object")
    if is_serve_v2(doc):
        errs = validate_serve_v2(doc)
        if errs:
            raise ValueError(f"{p}: invalid serve config v2: " + "; ".join(errs))
        return compile_v2_to_runtime(doc, prefer_canonical_cli=prefer_canonical_cli)
    return doc
