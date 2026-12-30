"""Isolated per-model setup state helpers (`~/.notensor/<model>-setup.json`)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from strata_control import atomic

SUPPORTED_MODELS = ("q40", "q38", "inkling2mini", "glimmer15", "nemochonk")

_ALIASES = {
    "q4": "q40",
    "q40": "q40",
    "q40mid": "q40",
    "q4_lite": "q40",
    "qwen4": "q40",
    "qwen4-35b-a3b": "q40",
    "q38": "q38",
    "q38fn": "q38",
    "qwen3.8": "q38",
    "qwen38": "q38",
    "flash-next": "q38",
    "qwen4exp": "q38",
    "inkling2mini": "inkling2mini",
    "ink": "inkling2mini",
    "ink-fast": "inkling2mini",
    "inkling": "inkling2mini",
    "inkling2": "inkling2mini",
    "inkling-2-mini": "inkling2mini",
    "glimmer15": "glimmer15",
    "glimmer1.5": "glimmer15",
    "glimmer": "glimmer15",
    "muse-glimmer": "glimmer15",
    "muse-glimmer-1.5": "glimmer15",
    "muse-glimmer15": "glimmer15",
    "nemochonk": "nemochonk",
    "nemochonk-nano": "nemochonk",
    "nemo": "nemochonk",
    "mistral-5-nemochonk": "nemochonk",
}

#: The context token a launcher preset carries after the family's name (`q40-512k`, `nemochonk_1M`, either case; the plain
#: preset has none).  The family is the word before it - the launcher's own spellings, nothing else.  A model variant is spelled
#: the same way (`nemochonk-trunk-mx`, `nemochonk-iq3xxs-mx-prior`: the experimental packs) but is no context - it only names
#: the family's preset here (one setup JSON per family); ENGINE_FAMILIES' `variants` stays the context table alone.
_PRESET_SUFFIX = {
    "q40": r"(256k|512k|1m|1024k|262144|524288|1048576)?",
    "glimmer15": r"(32k|128k|32768|131072)?",              # 512K / 1M are refused: every KV cell stays in VRAM (no RAM streaming)
    "nemochonk": r"(128k|512k|1m|1024k|131072|524288|1048576|trunk-mx|iq3xxs-mx-prior)?",   # the last two: model variants, not context
}

#: Where the two engine families' model files lie by default (the templates' placeholders resolve here unless the setup
#: JSON saved other absolute paths).
# 23.12.2026: env-driven, no operator-absolute default in the tree (gate-v2 §4); the station/launcher
# setup sets NOTENSOR_MODELS (station.env.example carries the reference models root)
# 23.12.: env, else the state file the launcher's resolve_root() reads, else ./models (the launcher's own chain) - never
# "" (the 68f398fea scrub made it empty and a family serve with no env looked for the model at a relative path)
def _default_models_root() -> str:
    env = os.environ.get("NOTENSOR_MODELS")
    if env:
        return env
    state = os.path.join(os.environ.get("NOTENSOR_STATE_DIR", os.path.expanduser("~/.notensor")), "models-dir")
    try:
        if os.path.isfile(state):
            v = open(state, encoding="utf-8").read().strip()
            if v:
                return v
    except OSError:
        pass
    return "models"


DEFAULT_MODELS_ROOT = _default_models_root()

#: The two engine families the launcher serves from their own binary (not the Qwen engines): Muse Glimmer 1.5 (`strata-glimmer`,
#: engine/src/glimmer15) and Mistral 5 NemoChonk-Nano (`strata-nemochonk`, the ncx runtime of engine/src/nemochonk).  Both speak the
#: stdio line protocol, both run their vision encoder in-process (no Qwen-style reader block).  One table for `setup`, `doctor`
#: and the launcher's derivation layer: `paths` is the setup JSON's key -> (the template's placeholder, the engine's flag,
#: the file under the models root); `variants` the config-variant suffix -> context (the plain preset first); `tuning_env` /
#: `tuning_file` a rocBLAS table the launcher adds to the config's env only while the file exists; `never_env` keys the
#: launcher never writes (a known regression).  `kv_env`: the families whose engine takes its KV format from an environment
#: variable instead of a flag (nemochonk: STRATA_NEMOCHONK_KV_TYPE, expanded to legacy NCX_KV_TYPE); `kv_formats` empty: the engine keeps its own default.
ENGINE_FAMILIES: dict[str, dict[str, Any]] = {
    "glimmer15": {
        "label": "Muse Glimmer 1.5 30B (fq4)",
        "engine": "strata-glimmer15",
        "engine_env": "NOTENSOR_GLIMMER_ENGINE",
        "engine_rel": "glimmer/strata-glimmer15",               # under terminal/
        "engine_rel_compat": "glimmer/strata-glimmer",
        "win_engine_rel": "glimmer_windows_build/strata-glimmer15.exe",
        "win_engine_rel_compat": "glimmer_windows_build/strata-glimmer.exe",
        "sibling_rel": None,
        "build_cmd": "notstrata build-glimmer",
        "build_hint": "notstrata build-glimmer (cmake -S ../engine -B glimmer -DSTRATA_BUILD_MUSE_GLIMMER=ON ... from terminal/)",
        "port": 23420,
        "ctx_flag": "--capacity",
        "model_name": "muse-glimmer-1.5-30b-fq4",
        "tokenizer": "models/glimmer15/tokenizer",
        "kv_default": "q4_0",
        "kv_formats": ("fp16", "q8_0", "q5_0", "q4_0"),
        "kv_note": "the engine's own --kv: fp16 | q8_0 | q5_0 | q4_0 (q4_0 is the preset)",
        "drafter_key": "draft",
        "vision_key": "mmproj",
        "vision_flags": ("--mmproj",),
        "vision_mode": "cpu",                                   # the encoder runs on the CPU: 0 VRAM
        "tuning_env": "STRATA_GLIMMER_ROCBLAS_TUNING",
        # 23.12.2026: the terminal/tools/hip/ path - the same table the MANIFEST binds (repo_root-relative, like the
        # q4lite engines' wiring); the old tools/tensile/ copy is identical (same sha256) but was never MANIFEST-bound,
        # so the released glimmer serve would have run without its rocBLAS tuning table.
        "tuning_file": "terminal/tools/hip/gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-glimmer.txt",
        "win_tuning_file": "terminal/tools/hip/gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows-glimmer.txt",
        "never_env": ("STRATA_GLIMMER_FQ4_SDOT8", "STRATA_GLIMMER_FQ4_SDOT8_KOUT"),
        "paths": {
            # 23.12.2026 (PLAN 4t/4u): the hybrid (3.68 bpw mixed) replaces the plain int4 as the default target - the int4
        # decodes 22 % slower with the drafter (23.6 vs 32.9 tok/s at 1.4K) and OOMs at load when the desktop holds VRAM;
        # IQ2_XXS (33.4/29.8 tok/s solo) is faster still but stays out of the default until its quality gate runs.
        "target": ("__GLIMMER_TARGET__", "--model", "muse-glimmer15-int4/fq4-hybrid/target-hybrid.fq4.json"),
            "draft": ("__GLIMMER_DRAFT__", "--draft", "muse-glimmer15-int4/fq4/drafter.fq4.json"),
            "mmproj": ("__GLIMMER_MMPROJ__", "--mmproj", "muse-glimmer15/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        },
        "variants": {"": 32_768, "-128k": 131_072},
    },
    "nemochonk": {
        "label": "Mistral 5 NemoChonk-Nano 95B-A7B (Ultra)",
        "engine": "strata-nemochonk",
        "engine_env": "NOTENSOR_NEMOCHONK_ENGINE",
        "engine_rel": "nemochonk/strata-nemochonk",            # under terminal/
        "win_engine_rel": "nemochonk_windows_build/strata-nemochonk.exe",
        "sibling_rel": None,                                      # the worktree fallback left with the pruned strata-nemochonk-wt (21.12.)
        "build_cmd": "notstrata build-nemochonk",
        "build_hint": "notstrata build-nemochonk (the standalone HIP build of engine/src/nemochonk/hip into terminal/nemochonk)",
        "port": 23420,
        "ctx_flag": "--ctx",
        "model_name": "nemochonk-nano-95b-a7b-ultra",
        "tokenizer": "models/nemochonk/tokenizer",
        # The pack was trained with an FP8 KV cache (tokenizer/params.json: dsa.fp8_kv_cache = true): E4M3 with one power-of-two
        # scale per 128 values, per Mistral's vLLM reference; the experts are the MXFP4-fake-quant part.  The ncx runtime has no
        # FP8 KV: bf16 | q8_0 | q4_0 (nemochonk_main.cu:409-412).  q8_0 keeps the trained width at half of bf16's bytes but is another
        # format (int8, FP16 block scale of 32, no power-of-two scale); q4_0 is below the trained width.  The faithful format
        # (FP8) is not implemented in this engine.
        "kv_default": "q8_0",
        "kv_formats": ("q8_0", "q4_0", "bf16"),
        "kv_env": "STRATA_NEMOCHONK_KV_TYPE",
        "kv_note": "the engine's STRATA_NEMOCHONK_KV_TYPE (legacy NCX_KV_TYPE): q8_0 | q4_0 | bf16 (q8_0 is the preset: the trained width, 8-bit; the trained format itself, FP8, is not implemented)",
        "drafter_key": "dmtp5",
        "vision_key": "vision_pack",                       # the file; "vision" (cpu | off) is the switch - one JSON, two keys
        "vision_flags": ("--vision", "--vision-mode"),
        "vision_mode": "cpu",
        "tuning_env": "STRATA_ROCBLAS_TUNING",
        "tuning_file": "terminal/tools/hip/gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-nemochonk.txt",
        "win_tuning_file": "terminal/tools/hip/gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows-nemochonk.txt",
        "never_env": (),
        "paths": {
            "pack": ("__NEMOCHONK_PACK__", "--model", "nemochonk-nano/NemoChonk-Nano-95B-A7B-Ultra.strata"),
            "dmtp5": ("__NEMOCHONK_DMTP5__", "--dmtp5", "nemochonk-nano/NemoChonk-Nano-95B-A7B-DMTP5.strata"),
            "vision_pack": ("__NEMOCHONK_VISION__", "--vision", "nemochonk-nano/NemoChonk-Nano-95B-A7B-Vision.strata"),
        },
        "variants": {"": 131_072, "-512k": 524_288, "-1m": 1_048_576},
        "budget_flags": (("--ram-gib", "NOTENSOR_NEMOCHONK_RAM_GIB"), ("--vram-gib", "NOTENSOR_NEMOCHONK_VRAM_GIB")),
    },
}


def normalize_model(name: str) -> str:
    """Map launcher/model spelling onto a canonical isolation key (`q40`, `q38`, `ink`, `glimmer15`, `nemochonk`).  The presets
    carry their context as a token after the name (q40-512k, q40_1M, glimmer15-128k, nemochonk-512k - the launcher's spelling,
    either case): the family is the word before it; a model variant (nemochonk-trunk-mx) the same way.  A token the family has
    no preset for (glimmer15-512k) stays unknown here -
    the launcher's own parser refuses it with the reason."""
    key = (name or "").strip().lower()
    for fam, suffix in _PRESET_SUFFIX.items():
        key = re.sub(rf"^{fam}[-_]{suffix}$", fam, key)
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"unknown model {name!r}; expected one of: {', '.join(SUPPORTED_MODELS)}")


def state_dir() -> Path:
    """Directory holding per-model setup files (respects `NOTENSOR_STATE_DIR`; defaults to `~/.notensor` / `%USERPROFILE%\\.notensor`)."""
    override = os.environ.get("NOTENSOR_STATE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".notensor"


def logs_dir() -> Path:
    """Engine & launcher logs under `state_dir()/logs`."""
    return state_dir() / "logs"


def cache_dir() -> Path:
    """Autotune / reusable caches under `state_dir()/cache`."""
    return state_dir() / "cache"


def tmp_dir() -> Path:
    """Ephemeral launcher scratch / derived configs under `state_dir()/tmp` (avoids `/tmp` scatter)."""
    return state_dir() / "tmp"


def prefs_path(model: str) -> Path:
    """Canonical per-model setup state file (`<state_dir>/<model>-setup.json`)."""
    norm = normalize_model(model)
    return state_dir() / f"{norm}-setup.json"


def legacy_q4_prefs_path() -> Path:
    """Legacy pre-Phase-2 Qwen4 preferences path (`<state_dir>/q4-setup.json`)."""
    return state_dir() / "q4-setup.json"


def load_model_prefs(model: str) -> dict[str, Any] | None:
    """Load `model`'s setup state strictly without cross-talk between models."""
    norm = normalize_model(model)
    candidates = [prefs_path(norm)]
    if norm == "q40":
        candidates.append(legacy_q4_prefs_path())
    elif norm == "inkling2mini":
        candidates.append(state_dir() / "ink-setup.json")
    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                return None
    return None


def save_model_prefs(model: str, payload: dict[str, Any], out_path: Path | None = None) -> Path:
    """Persist per-model setup state atomically into `<model>-setup.json`."""
    norm = normalize_model(model)
    dst = Path(out_path) if out_path is not None else prefs_path(norm)
    dst.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["model"] = norm
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    atomic.replace(tmp, dst)
    return dst
