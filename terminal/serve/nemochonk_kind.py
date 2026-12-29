"""The NemoChonk-Nano-95B-A7B engine as serve sees it: `strata-nemochonk` behind the same `--serve` line protocol as the other engine programs,
with its own short list of arguments.

The program is the fork's ncx runtime (models/nemochonk/runtime/nemochonk_main.cu, `main` :4742-4782 the flags, and `run_serve_ncx` of nemochonk_serve.inc:
the protocol), NOT the PR #10138 engine main (this tree spells it `nemochonk_main.cpp`; it has `--port` HTTP, `--chunk`, `--mtp`).  This module follows what that code really
prints and takes.  The program takes token ids and gives token ids (the chat template, the Tekken v15 tokenizer, the reasoning effort and the
tool-call spelling are all on this side: tools/nemochonk_tokenizer.py, serve/nemochonk_dialect.py, models/nemochonk/tokenizer/), and takes none of the
Flash-Next flags serve adds to a Qwen start (drafter flags, card-fit rules, `--batch`, the expert profile, the saved tuning:
an unknown flag is silently ignored, nemochonk_main.cu:4742-4782 has no `else` branch, so a stray one would never be missed - it is never sent;
`--vram-reserve-mib` IS supported by nemochonk_main.cu:4768 and applied when `--vram-gib` is unset).  So
`engine_args` returns the config's own arguments (the launcher wrote the model, context, vision, drafter and memory flags) and every step that
would rewrite them is skipped by one test, `is_nemochonk(cfg)`: a config of any other engine takes exactly the path it took before.

The protocol (what nemochonk_serve.inc does, checked against its source):
    start    strata-nemochonk --serve --model Ultra.strata --ctx N --vision Vision.strata --vision-mode cpu --dmtp5 DMTP5.strata [--ram-gib F] [--vram-gib F]
             (serve puts `--serve` first; the launcher writes the rest: docs/dev-log/SERVE-KINDS-20261221.md)
    stdout   INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=N chunk=N vram_experts=A/B expert_slots=N experts=N
                  expert_cache_mib=N mtp=0|1 images=0|1 prefix_cache=0|1        (:349-352)
             READY <max_ctx> stop                                                                      (:353)
             per request:  [RESUME n] (:638/:649)  PP <done> <total> <ms> <tok/s> (:678)  (T <id>)... (:742/:753/:773)
                  DONE <made> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_accepted> <mtp_drafted> <reused> <expert_hits> <expert_lookups>
                       <pred_drafted> <pred_accepted>                                                          (:787; 12 fields after DONE)
             finish = stop (the id </s> 2, :745/:757/:776) | length | stopped (a STOP, :689/:747/:772; the other engines say cancel: serve reads both)
             an error ends the request with `ERR <code>` and NO DONE: invalid_max_new :482, empty_prompt :516, bad_token :520, prompt_exceeds_ctx :522,
                  images_not_enabled :535, image_failed <why> :586, image_token_count <n> placeholders vs <m> image tokens :599
    stdin    GEN <max_new> [temperature=T | temp=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] [prefill=1] [image=<path>]... [predict=<ids>] <id,id,...>
             (:479-515)      STOP (:340)      QUIT | EXIT (:475)
             Defaults of the engine (:484-486): greedy (temperature 0), top_p 1.0, min_p 0.005, top_k 0 (= all 512 candidates of ncx_sample :283-309), seed 42.
             An unknown key=value is IGNORED (no error).  `image=` is a PICTURE FILE PATH, percent-decoded (:500 ncx_pct_decode: %XX, so a space is
             %20): the engine reads it with stb_image (:585 ncx_load_image_rgb: the longer side down to 1540 px, each side rounded up to a multiple
             of 28), encodes it with the --vision pack, and the prompt must hold exactly sum(gh*gw) tokens of id 10 for the pictures after the resumed
             prefix (:596-601): serve writes them (serve/nemochonk_images.py).  Without --vision a picture request is `ERR images_not_enabled` (:535).
    ids      <s> 1, </s> 2 (the stop id), [IMG] 10, [IMG_BREAK] 12, [IMG_END] 13, [ARGS] 32, [THINK] 34, [/THINK] 35, [MODEL_SETTINGS] 36/37
             (the model's own tekken.json; config.json: bos 1, eos 2, pad 11, image 10, image_break 12, image_end 13).

The START wait: the expert store fills before READY (a 47 GiB pack read from the disk; nemochonk_main.cu e.load before run_serve_ncx), so the READY
window of this kind is READY_WINDOW_S (1800 s, upstream's figure) when the config names none ("engine_ready_s" wins).
"""
from __future__ import annotations

from pathlib import Path

ARCH = "nemochonk"
EXE_PREFIX = "strata-nemochonk"
REFERENCE = "component:strata-nemochonk"
FAMILY = "nemochonk"                 # the run config's "family" (the launcher's word): recognised before the arch and the program
#: the id that ends a reply: </s> 2 (the engine stops on it itself, :745)
END_TEXTS = ("</s>",)
#: the ids of the picture placeholders (serve/nemochonk_images.py writes them)
IMG_ID, IMG_BREAK_ID, IMG_END_ID = 10, 12, 13
#: the model card's own sampling (generation_config.json: do_sample true, temperature 1.0, top_p 1.0, min_p 0.005), applied by sampling_keys to
#: a request that names none - the engine's own default is GREEDY (temperature 0, nemochonk_serve.inc:484), which the card never asks for
CARD_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
#: the START wait in seconds used when the config names none ("engine_ready_s" wins): the expert store fills before READY (upstream's 1800)
READY_WINDOW_S = 1800.0
#: the model ids a client may ask for (the run config's model_name is the build's: nemochonk-ultra / nemochonk-compact)
MODEL_IDS = ("nemochonk", "nemochonk-ultra", "nemochonk-compact", "nemochonk-nano-95b-a7b", "nemochonk-nano-95b-a7b-ultra", "nemochonk-nano-95b-a7b-compact",
             "nemochonk-nano-95b-a7b-preview")
#: what the engine cannot do for a request, with the reason a client reads (400 before anything is sent).  min_p is NOT here: the card's own
#: sampling uses it.  The penalties: nemochonk_serve.inc:493-502 has no key for them, so a penalty would change nothing - refused, never ignored.
REFUSED = {"logprobs": "logprobs: not supported by the NemoChonk-Nano-95B-A7B engine",
           "logit_bias": "logit_bias: not supported by the NemoChonk-Nano-95B-A7B engine",
           "repetition_penalty": "repetition_penalty: not supported by the NemoChonk-Nano-95B-A7B engine (the model card: never use one, it crushes the structural tokens)",
           "frequency_penalty": "frequency_penalty: not supported by the NemoChonk-Nano-95B-A7B engine",
           "presence_penalty": "presence_penalty: not supported by the NemoChonk-Nano-95B-A7B engine"}
NO_IMAGES_REPLY = ("this NemoChonk-Nano-95B-A7B engine was started without its Vision shard (--vision), so it does not read pictures; "
                   "send the text of the picture, or start it with --vision")
#: the flags of Strata's engine that a Qwen start carries and ncx does not have (dropped when one is found in the args: the launcher's contract
#: writes none, this is the belt over that)
STRATA_ONLY_FLAGS = ("--native", "--draft", "--draft-conf", "--mtp", "--vision-reader", "--vision-elastic-mib", "--max-context", "--batch", "--slots",
                    "--parallel", "--batch-groups", "--layer-split", "--split-skip-if-fits", "--resident-budget-gib",
                    "--pool-workers", "--conversation-cache-slots", "--conversation-cache-min-tokens",
                    "--conversation-cache-budget-mib", "--prompt-cache-spread", "--tail-role-token", "--native-video", "--dflash2-dir")


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with (a Windows path read on Linux, or the other way round)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_nemochonk(cfg: dict | None) -> bool:
    """A run config for the NemoChonk engine: its `family` first (the launcher's word), then its arch, then its program."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("family") or "").strip().lower() == FAMILY:
        return True
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_nemochonk_exe(exe) -> bool:
    """The program alone (StrataEngine knows only the exe at its start)."""
    return _base(exe).startswith(EXE_PREFIX)


def is_nemochonk_model_path(path) -> bool:
    """True when a model path names a NemoChonk model: one of our `.strata` packs (a build, not the DMTP5 / Vision shards), a NemoChonk GGUF
    (not an `mtp-` or `mmproj-` companion), or a folder with `nemochonk` in its name."""
    name = _base(path)
    if "nemochonk" not in name or name.startswith(("mtp-", "mmproj-")):
        return False
    return not any(part in name for part in ("dmtp5", "vision"))


def _flag_value(args: list, flag: str) -> str | None:
    return next((str(args[i + 1]) for i, a in enumerate(args[:-1]) if a == flag), None)


def model_path(cfg: dict) -> Path | None:
    """The `--model` path of a run config (ncx has no --native)."""
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def _drop(args: list, flag: str) -> list:
    """`args` without `flag` and its value (a value is whatever follows that is not a flag)."""
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list:
    """The arguments of a NemoChonk start: the config's own (`--model`, `--ctx`, `--vision`, `--vision-mode`, `--dmtp5`, `--vram-reserve-mib`,
    `--ram-gib`, `--vram-gib`, ... as the launcher wrote them), the options the person set by hand over them, and NOTHING else: no drafter decision,
    no card fit, no saved tuning, no conversation-cache flags.  `--serve` is put first by the caller (a `--serve` in the config is taken out here).
    A Flash-Next flag that slipped into the args is dropped with one line, since ncx would silently ignore it (and `--pool-workers N`, which ncx has no form of)."""
    from strata_control import user_args
    args = [str(a) for a in cfg["args"] if str(a) != "--serve"]
    mine = [str(a) for a in (user_args.capture(cfg) or [])]
    if mine:
        args = [str(a) for a in user_args.merge(args, mine) if str(a) != "--serve"]
    dropped: list[str] = []
    for flag in STRATA_ONLY_FLAGS:
        if flag in args:
            args = _drop(args, flag)
            dropped.append(flag)
    if dropped and announce:
        print(f"[strata] NemoChonk-Nano-95B-A7B: its engine takes none of the Flash-Next flags, so these were left out: {' '.join(dropped)}", flush=True)
    return args


def ready_window(cfg: dict | None) -> float | None:
    """The READY window of a start when the config names none ("engine_ready_s" wins): READY_WINDOW_S (1800 s)."""
    return None if isinstance(cfg, dict) and cfg.get("engine_ready_s") is not None else READY_WINDOW_S


def encode_path(path) -> str:
    """A file path as the protocol's `image=` value: it ends at the next space, so a space is %20 and a percent sign %25 (the engine decodes
    every %XX, nemochonk_serve.inc:311-318 ncx_pct_decode)."""
    return str(path).replace("%", "%25").replace(" ", "%20")


def decode_path(text: str) -> str:
    return str(text).replace("%20", " ").replace("%25", "%")


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """The picture files of one request, in prompt order, for the engine to read itself (stb_image: JPEG / PNG / BMP / GIF, what `normalize`
    writes; serve/hy4_kind.write_images with a folder of its own, so a cancelled request's cleanup never unlinks another kind's file)."""
    import tempfile
    from serve import hy4_kind
    return hy4_kind.write_images(sources, load, normalize, cancel, folder or Path(tempfile.gettempdir()) / "strata-nemochonk-images")


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def sampling_keys(sampling: dict) -> str:
    """The GEN keys of a request, in ncx's words (nemochonk_serve.inc:493-502): temperature, top_p, top_k, min_p, seed and one `image=<path>` per
    picture.  Nothing else is sent (the penalties are refused before this, nemochonk_kind.refuse; every other Flash-Next key would be ignored).
    Where the request, the Chat settings and the config's `sampling` block said nothing, the model card's own values go in (CARD_SAMPLING: the
    engine's default is greedy and its min_p 0.005 is the card's) - an explicit value wins, 0 included: `top_k: 0` is ncx's "all candidates"
    (not Strata's cap of 64), `min_p: 0` is off (not the engine's 0.005), `temperature: 0` is greedy (no key: nemochonk_serve.inc:484-486, :703)."""
    s = sampling or {}
    keys = ""
    t = s.get("temperature")
    if t is None:
        t = CARD_SAMPLING["temperature"]
    if _num(t) and float(t) > 0.0:
        keys += f" temperature={float(t)!r}"
    tp = s.get("top_p")
    if tp is None:
        tp = CARD_SAMPLING["top_p"]
    if _num(tp) and float(tp) < 1.0:
        keys += f" top_p={float(tp)!r}"
    tk = s.get("top_k")
    if tk is not None and isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
        keys += f" top_k={tk}"
    mp = s.get("min_p")
    if mp is None:
        mp = CARD_SAMPLING["min_p"]
    if _num(mp) and 0.0 <= float(mp) <= 1.0:
        keys += f" min_p={float(mp)!r}"
    seed = s.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        keys += f" seed={seed}"
    for p in s.get("strata_nemochonk_images") or []:
        keys += " image=" + encode_path(p)
    return keys


def finish_word(finish: str) -> str:
    """ncx says `stopped` for a STOP (nemochonk_serve.inc:689/:747/:772); serve's word is `cancel`."""
    return "cancel" if finish == "stopped" else finish


def parse_done(fields: list) -> dict:
    """The DONE line's figures in serve's names (StrataEngine._parse_done reads Strata's column order; ncx's is
    `<made> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_accepted> <mtp_drafted> <reused> <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>`)."""
    f = fields
    out = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]),
           "finish": finish_word(f[5])}
    if len(f) >= 9:
        out.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
    if len(f) >= 11:
        out.update(hits=int(f[9]), lookups=int(f[10]))
    if len(f) >= 13:
        out.update(pred_drafted=int(f[11]), pred_accepted=int(f[12]))
    return out


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer.  min_p is supported.
    logprobs and logit_bias are checked wherever this runs; the penalties only at the HTTP edge (a request carries `messages`): the server's
    own reasoning-loop recovery raises a request's presence_penalty for its retry pass, and for this engine that lever does not exist
    (nemochonk_serve.inc:493-502 reads no penalty key) - it is left as it is, never refused mid-reply."""
    if getattr(engine, "nemochonk_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if not isinstance(req, dict):
        return
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])
    if "messages" not in req:
        return
    v = req.get("repetition_penalty")
    if _num(v) and float(v) != 1.0:
        raise ValueError(REFUSED["repetition_penalty"])
    for key in ("frequency_penalty", "presence_penalty"):
        v = req.get(key)
        if _num(v) and float(v) != 0.0:
            raise ValueError(REFUSED[key])


def literal_tags(tokenizer) -> list[str]:
    """The texts of this family's tagged tokens that are not special: none of the kind's own (every tag is a control token of Tekken v15; the
    placeholders are plain text) - the tokenizer's type-4 tokens, as for every family."""
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return [toks[i] for i, ty in enumerate(types) if ty == 4 and i < len(toks)]


def end_ids(tokenizer) -> set[int]:
    """{</s> 2}: the engine stops on it itself (:745/:757/:776) and emits its `T` line first, so serve must take it out of the answer."""
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def default_effort(cfg: dict | None) -> str:
    """The reasoning level of requests that name none, in the words of the template: the config's `reasoning_effort` (low / high / max / none),
    else the family's high."""
    from serve import nemochonk_dialect
    word = (cfg or {}).get("reasoning_effort")
    return nemochonk_dialect.reasoning_level(word if word not in (None, "") else nemochonk_dialect.DEFAULT_REASONING) or "none"


#: a client's reasoning level words -> the template's (low / high / max; serve/nemochonk_dialect.REASONING_ALIASES without its on / true / no):
#: given to serve.frontend.use_effort_map (the mechanism of the config's reasoning_effort_map, which wins when the config has one), so OpenAI's
#: "high" reaches the template as high and not as the Qwen table's xhigh; none / off -> the thinking off.
EFFORT_MAP = {"none": None, "off": None, "minimal": "low", "disabled": None, "false": None, "low": "low", "medium": "high",
              "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}


def ensure_tokenizer(cfg: dict, tpath) -> bool:
    """`serve._ensure_shape_tokenizer` for this kind: the directory serve reads (vocab.json, merges.txt, token_type.json, tokenizer.json,
    chat_template.jinja) made locally, from the pack's own tokenizer folder beside the model (`tokenizer.json` + `chat_template.jinja`, or
    Mistral's `tekken.json` alone), else a copy of the tree's `models/nemochonk/tokenizer/`.  False when none is there (serve's own error follows).
    Zero network calls.  (tools/nemochonk_tokenizer.py does the conversion.)"""
    import shutil
    import sys
    from pathlib import Path
    tpath = Path(tpath)
    if (tpath / "vocab.json").exists():
        return True
    tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        tok_mod = __import__("nemochonk_tokenizer")
    except Exception:  # noqa: BLE001
        return False
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    model_raw = _flag_value([str(a) for a in args], "--model") or _flag_value([str(a) for a in args], "--native")
    model = Path(model_raw) if model_raw else None
    if model is not None and not model.is_absolute():
        model = Path(str(cfg.get("cwd") or ".")) / model
    folders: list[Path] = []
    for base in ([model.parent] if model is not None else []) + [tpath, tpath.parent]:
        for cand in (base, base / "tokenizer"):
            if cand.is_dir() and cand not in folders:
                folders.append(cand)
    made = None
    for base in folders:
        if base != tpath and (base / "tokenizer.json").is_file() and (base / "chat_template.jinja").is_file():
            try:
                tok_mod.convert_files(base / "tokenizer.json", base / "chat_template.jinja", tpath)
                made = f"{base / 'tokenizer.json'}"
                break
            except Exception:  # noqa: BLE001 - a Hugging Face file of another shape: the next source
                continue
        if made is None and (base / "tekken.json").is_file():
            tpl = base / "chat_template.jinja"
            try:
                tok_mod.convert_tekken(base / "tekken.json", tpath, tpl.read_text(encoding="utf-8") if tpl.is_file() else None)
                made = f"{base / 'tekken.json'}"
                break
            except Exception:  # noqa: BLE001
                continue
    if made is None:
        shipped = Path(__file__).resolve().parents[2] / "models/nemochonk/tokenizer"
        if (shipped / "vocab.json").is_file():
            shutil.copytree(shipped, tpath, dirs_exist_ok=True)
            made = str(shipped)
    if made and (tpath / "vocab.json").exists():
        print(f"[strata] generated missing tokenizer from {made} -> {tpath}", flush=True)
        return True
    return False


def _experts(info: dict) -> tuple[int | None, int | None]:
    """`vram_experts=A/B` of the INFO line -> (A, B)."""
    got = str(info.get("vram_experts") or "")
    a, _, b = got.partition("/")
    try:
        return int(a), int(b)
    except ValueError:
        return None, None
