"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the config-default and engine-argument
builders (`apply_vision_defaults` with the on-demand rule, `effort_end_args`, the drafting retry argument builders,
the conversation-cache and draft-costs argument builders).  `serve.server` imports every name back, so the old
spellings keep working.  The names a test patches on `serve.server` (the vision-default switches,
`DRAFT_COSTS_DEFAULT`) and the monolith's own `engine_args` / `hy4_kind` wrapper are read through `_server()` at
call time, so a patch of the old spelling reaches the moved code exactly as it reached the monolith."""
from __future__ import annotations
import hashlib
import os
import re
import sys

from serve import glimmer_kind
from serve import inkling_dialect
from serve import inkling_kind
from serve import nemochonk_kind
from serve.server_parts.engines import (
    draft_costs_dir,
    engine_binary,
    engine_has_text,
    gpu_list,
    parallel_slots,
)
from serve.server_parts.http_api import (
    VISION_ON_DEMAND_BY_DEFAULT,
    VISION_RESERVE_MIB,
    _ON_DEMAND_NOT_WITH,
)
from strata_control import drafting
from strata_control import vision_reader


def _server():
    """`serve.server`, looked up late (the patched names' home; see the module docstring)."""
    import serve.server as server
    return server


#: AMD (HIP): the rule works there (the HIP reader starts on the first picture, +5.4 s on an R9700, and stops when idle) but is OFF by default: with no shrinking
#: expert cache on HIP the room has to stay in the reserve, so the engine gets no more slots (R9700, Qwen UD-Q4_K_XL: 7,959 against 7,943 with the reader on the card).
#: "elastic": true in the vision section asks for it.  Set True if the expert cache can give its room on HIP.
VISION_ON_DEMAND_AMD_BY_DEFAULT = False
#: Owner 11-11: on NVIDIA the on-demand reader holds no room back before the first picture (apply_vision_defaults); the shrinking expert cache
#: makes it.  In the resident RAM mode, where the cache cannot resize, the engine keeps the reader's room in its reserve itself
#: (include/strata/core/reader_room.hpp).
VISION_NO_RESERVE_BY_DEFAULT = True


def vision_on_demand_by_default(cfg: dict) -> bool:
    """True when this config's GPU reader should start on demand without the config saying so: a GPU reader (vision.gpu) of the NVIDIA
    kind (or AMD's, with its CPU reader) on one GPU, no batch slots, no --kv-grow, no helper caches, and nothing in the vision section that says otherwise.  Not Intel or a Mac (not measured there), not a reader pinned to another card (vision.cuda_device)."""
    vis = cfg.get("vision")
    if not VISION_ON_DEMAND_BY_DEFAULT or not isinstance(vis, dict) or vis.get("gpu") is not True or "elastic" in vis:
        return False
    if vis.get("cuda_device") is not None or sys.platform == "darwin":
        return False
    backend = cfg.get("backend")
    if backend not in (None, "cuda", "hip"):
        return False
    args = [str(a) for a in (cfg.get("args") or [])]
    if len(gpu_list(cfg)) > 1 or parallel_slots(cfg) or any(a in args for a in _ON_DEMAND_NOT_WITH):
        return False
    name = re.split(r"[\\/:]", str(vis.get("exe") or ""))[-1].lower()      # a path or a "component:..." reference
    if backend == "hip":       # AMD: the HIP reader, with the CPU reader setup wrote beside it to read when the card has no room
        return _server().VISION_ON_DEMAND_AMD_BY_DEFAULT and name in (vision_reader.GPU_READER, vision_reader.GPU_READER + ".exe") and bool(vis.get("cpu_exe"))
    if vision_reader.shared_memory_nvidia_host():      # a DGX Spark: the reader stays loaded (owner 2026-11-11; vision_reader.shared_memory_nvidia_host)
        return False
    return name in (vision_reader.CPU_READER, vision_reader.CPU_READER + ".exe")


def apply_vision_defaults(cfg: dict) -> dict:
    """cfg with the on-demand reader switched on (vision.elastic) where vision_on_demand_by_default says so; the same dict.
    NVIDIA (owner 11-11, "picture reader loaded on demand with no memory reserve": Ok): no room is held back for the reader before the first
    picture.  The expert cache is started in segments ("vram_elastic": the engine's --vram-elastic) and makes the reader's room when a picture
    arrives, then takes it back after vision.elastic_idle_s; the reserve setup wrote (700 MiB, or none) stays as it is.  Measured on an RTX A6000
    (UD-Q4_K_XL partly streamed): 13,526 expert slots before any picture, as with the processor reader, against 13,077 with the room held back.
    A config that says "vram_elastic" itself, and AMD (no shrinking expert cache on HIP), keep the room in the reserve as before: the reserve
    setup writes for a GPU reader that stays on the card (700 MiB, or none) becomes VISION_RESERVE_MIB; a reserve the person or the app chose
    (any other number) is kept."""
    if not vision_on_demand_by_default(cfg):
        return cfg
    cfg["vision"] = {**cfg["vision"], "elastic": True}
    if _server().VISION_NO_RESERVE_BY_DEFAULT and cfg.get("backend") != "hip" and "vram_elastic" not in cfg:
        cfg["vram_elastic"] = True                     # the cache gives the reader its room when a picture comes; nothing is held back before
        return cfg
    args = list(cfg.get("args") or [])
    if "--vram-reserve-mib" not in args[:-1]:
        args += ["--vram-reserve-mib", str(VISION_RESERVE_MIB)]
    elif args[args.index("--vram-reserve-mib") + 1] == "700":
        args[args.index("--vram-reserve-mib") + 1] = str(VISION_RESERVE_MIB)
    cfg["args"] = args
    return cfg


def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    """#458 (opt-in): the engine arguments for "effort_position": "end" - the id of "system" as --tail-role-token, so
    the engine checkpoints in front of the trailing effort turn - or None when the config leaves it at the top (the
    default) or the engine is too old for it (said once; the prompt stays the default one).  ValueError for a value
    other than "start" / "end"."""
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    try:
        with open(engine_binary(exe, cfg), "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    if inkling_kind.is_inkling_exe(exe):         # #7241: the thinking level of Inkling-2-Mini at the end of the prompt, its own system turn
        role = tok.encode(inkling_dialect.TAIL_ROLE_TEXT, parse_special=True)
        if not known or len(role) != 1:
            print("[strata] effort_position \"end\" for Inkling-2-Mini needs an Inkling engine that keeps a checkpoint in front of the trailing "
                  "level turn (--tail-role-token); this engine has none, so the thinking level stays at the top of the prompt", flush=True)
            return None
        print("[strata] effort_position end: the thinking level of a request that is not the default goes right before the answer, so changing "
              "it keeps the cached conversation (the level then blends with the default one: it is not the same answer as at the top)", flush=True)
        return ["--tail-role-token", str(role[0])]
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print("[strata] effort_position \"end\" needs engine 0.1.39 or newer (--tail-role-token): the reasoning "
              "effort stays at the top of the prompt", flush=True)
        return None
    print("[strata] effort_position end: a request's non-default reasoning effort goes right before the answer, so "
          "changing it keeps the cached conversation", flush=True)
    return ["--tail-role-token", str(role[0])]




def mtp_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    """The arguments to start again with when an Auto start that picked DFlash2 ends before the engine is ready: the same start with the MTP (or no drafter, when
    the MTP layer is not on this computer). None when there is nothing to retry: the person named DFlash2 themselves (that start fails with its reason, as it
    should), the choice was not DFlash2, or the MTP arguments are the same. Builds the arguments without any line or note (engine_args announce=False)."""
    if _server().hy4_kind.is_hy4(cfg) or inkling_kind.is_inkling(cfg) or glimmer_kind.is_glimmer(cfg) or nemochonk_kind.is_nemochonk(cfg):
        return None
    if drafting.normalize(cfg.get("drafting")) != "auto" or "args" not in cfg or drafting.q4_lite_draft_mode(cfg) == "dflash2":
        return None
    try:
        first = _server().engine_args(cfg, exe, announce=False)
        if "--draft" not in first or first[first.index("--draft") + 1:first.index("--draft") + 2] != ["dflash2"]:
            return None
        alt = _server().engine_args({**cfg, "drafting": "mtp"}, exe, announce=False) + list(extra or [])
    except Exception:                                  # noqa: BLE001 - a retry that cannot be worked out is no retry
        return None
    return alt if alt != first + list(extra or []) else None


def nodraft_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    """The arguments to start again with when an Auto start ends before the engine is ready because a card ran out of memory: the same start with no drafter
    (the draft layer and DFlash2's buffers are the biggest optional part on a card that is short), never the MTP in place of DFlash2.  None when the drafting
    was not Auto (the person named a drafter: that start fails with the engine's reason), when the first start has no drafter anyway, or when nothing differs."""
    if _server().hy4_kind.is_hy4(cfg) or inkling_kind.is_inkling(cfg) or glimmer_kind.is_glimmer(cfg) or nemochonk_kind.is_nemochonk(cfg):
        return None
    if drafting.normalize(cfg.get("drafting")) != "auto" or "args" not in cfg or drafting.q4_lite_draft_mode(cfg) == "dflash2":
        return None
    try:
        first = _server().engine_args(cfg, exe, announce=False)
        if "--draft" not in first and "--mtp" not in first:
            return None
        alt = _server().engine_args({**cfg, "drafting": "off"}, exe, announce=False) + list(extra or [])
    except Exception:                                  # noqa: BLE001 - a retry that cannot be worked out is no retry
        return None
    return alt if alt != first + list(extra or []) else None




CONVERSATION_CACHE_MIN_TOKENS_DEFAULT = 1024


def conversation_cache_min_tokens_args(args: list[str], exe: str | None = None) -> list[str]:
    """#6463: when the RAM conversation cache is enabled (`--conversation-cache-mib N`, N > 0) and the user did not set
    `--conversation-cache-min-tokens` (including explicit `0` to park everything), default to 1024 tokens so tiny
    80-190 token side requests (Claude Code titles/summaries/classifications) do not evict a main agent's large parked
    conversation. Only passed when the engine binary supports the flag."""
    if "--conversation-cache-min-tokens" in args or "--conversation-cache-mib" not in args:
        return args
    try:
        idx = args.index("--conversation-cache-mib")
        if idx + 1 >= len(args) or int(args[idx + 1]) <= 0:
            return args
    except (ValueError, IndexError):
        return args
    if not exe or engine_has_text(exe, b"--conversation-cache-min-tokens") is not True:
        return args
    return [*args, "--conversation-cache-min-tokens", str(CONVERSATION_CACHE_MIN_TOKENS_DEFAULT)]


def conversation_cache_budget_args(args: list[str], exe: str | None, announce: bool = True) -> list[str]:
    """#7044: on a PC with a lot of RAM the conversation cache is sized from it, not capped at the engine's 8 GiB: the
    engine's own `--conversation-cache-mib N` (an option it has had since #3493), only for an engine program that has it, only when the start sets none of the cache's options itself, and
    only when N is above 8 GiB (strata_control/conversation_cache_size.py).  STRATA_NO_AUTO_CONVERSATION_CACHE=1 leaves it to the engine."""
    if not exe or engine_has_text(exe, b"--conversation-cache-mib") is not True:
        return args
    from strata_control import conversation_cache_size
    return conversation_cache_size.args_with_budget(args, say=(lambda text: print(f"[strata] {text}", flush=True)) if announce else None)




def draft_costs_args(cfg: dict, args: list[str], exe: str | None = None) -> list[str]:
    """Repeatable output: the engine (0.1.60+ with --draft-costs) fixes its draft window costs to a table it learned once on this computer, so
    the same request gives the same answer on every start; until the table exists it learns it in the background with today's policy.
    "draft_costs": true / false in the config overrides DRAFT_COSTS_DEFAULT.  The file name follows the model and every engine argument, so
    another model or setting gets its own table; the engine itself checks the card, the driver and its own version inside the file and
    learns again when they changed.  An engine that does not know the flag is not given it."""
    explicit = "draft_costs" in cfg
    want = cfg.get("draft_costs", _server().DRAFT_COSTS_DEFAULT)
    if want is not True or "--draft-costs" in args:
        return args
    knows = engine_has_text(exe, b"--draft-costs") if exe else None
    # by default only an engine that is seen to have the option gets it; a config that asks for it by name gets it unless the engine is seen without it
    if knows is False or (not explicit and knows is not True):
        return args
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(cfg.get("model_name") or "model"))[:64]
    digest = hashlib.sha256("\0".join(map(str, args)).encode("utf-8", "replace")).hexdigest()[:12]
    out = args + ["--draft-costs", str(draft_costs_dir() / f"{name}-{digest}.costs")]
    try:
        size = os.path.getsize(exe) if exe else None
    except OSError:
        size = None
    if size:
        out += ["--draft-costs-key", f"engine file {size} bytes"]
    return out


