"""Muse Glimmer 1.5 as serve sees it: its own engine program (`strata-glimmer`, component `strata-glimmer`) behind the same `--serve` line
protocol as the other engine programs, with a short list of arguments, pictures read in-process (`--mmproj`), and a Harmony-style chat
dialect (`<|start|>assistant to=RECIPIENT<|message|>...<|eom|>` / `<|eot|>`, tool calls as `<atem:...>` XML) that this module translates.

Source of truth: engine/src/glimmer15/glimmer_main.cpp (the flags :620-662, `run_serve_line_proto` :305-533, `parse_gen` :262-303) and
glimmer_engine.cu (`encode_and_ingest_image` :2012, `sample_from_logits` :413, `SampleOptions` glimmer_engine.hpp:12), the model's own
config under muse-glimmer15-int4/target (config.json: image_token 200092, eos 200001, eot 200008; generation_config.json: temperature 1.0,
top_p 0.95, top_k 64) and the exported tokenizer (models/glimmer15/tokenizer/: vocab 202048, template 17034 bytes).

The protocol (what glimmer_main.cpp does, checked against its source):
    start    strata-glimmer --serve --model target.fq4.json --draft drafter.fq4.json --mmproj Vision.gguf --kv q4_0 --capacity N --elastic 1 --kv-init 4096
             (serve puts `--serve` first; the launcher writes the rest.  `--max-context` is glimmer's alias of `--capacity` (:626), `--draft`
             takes its drafter file (:624), `--kv` the cache type (:628); any OTHER flag is ignored with one stderr line in serve mode
             (:653-665), never a refusal - so serve sends none of Flash-Next's)
    stdout   INFO images=1 vision_reader=cpu      once, only with --mmproj (:307-309); no engine=/arch= facts
             READY <capacity> stop                 (:310)
             per request:  T <id>                  one per token, the end token's line too (:514)
                          DONE <produced> <prompt_n> <prompt_ms> <decode_ms> <stop|length|cancel> 0 0 0     (:527; Strata's 9 columns)
             an error ends the request with `ERR ...` and NO DONE: a GEN it cannot read (:401, :408, :415), no room (:421, :501), no mmproj
                  for a picture (:449), a picture it cannot read (:473, :492)
    stdin    GEN <max_new> [temperature=F] [top_p=F] [top_k=N] [min_p=F] [ignore_eos=1] [cache_prompt=0] [pos0=N] [image=<path>]... [seed=N] <id,id,...>
             (:262-303: the ids are the LAST field, the keys run over the fields before it; an unknown key is ignored, no error)
             PREFILL <pos0> <ids>  ENC_IMG <pos0> <path>  IMG <pos0> <n_tok> <f32_path>  STOP  QUIT
             Defaults of the engine (SampleOptions, glimmer_engine.hpp:12): temperature 0 = GREEDY (:414), top_k 0 = every candidate, top_p 1,
             min_p 0.  `penalty_*`, `logprobs=`, `hold=`, `pin=`, `ckpt=`, `pen_from=` are not read: a penalty would change nothing, so it is
             refused (glimmer_kind.refuse), never silently dropped.
    pictures  `image=<path>` is a PICTURE FILE PATH taken as written - it ends at the next space and NOTHING is decoded (:284, no %20 rule),
             read with stb_image (glimmer_vision.cpp:520) and encoded by the --mmproj on the CPU (INFO vision_reader=cpu).  The chat template
             writes ONE `<|patch|>` (200092) per picture part; the engine replaces each `<|patch|>` in the prompt, in order, with
             `<|image_start|>` (200080) + the picture's embeddings + `<|image_end|>` (200081) (:456-483).  A picture with NO `<|patch|>` in the
             prompt is put in FRONT of the prompt (:485-498); more pictures than placeholders: the rest are not read.  The prompt cache is off
             for a request with pictures (:510).
    ids      <|begin_of_text|> 200000, <|end_of_text|> 200001 (eos), <|eot|> 200008 (the engine's eot_id: it stops on it too, :516),
             <|start|> 200022, <|message|> 200023, <|eom|> 200007 (a message's end, the turn goes on), <|patch|> 200092.
"""
from __future__ import annotations

import re
from pathlib import Path

FAMILY = "glimmer15"                # the run config's "family" (the launcher's word): recognised before the arch and the program
ARCH = "glimmer15"
ARCHES = ("glimmer15", "muse_glimmer", "glimmer")
EXE_PREFIX = "strata-glimmer"
REFERENCE = "component:strata-glimmer"
#: the texts that end a turn besides the tokenizer's eos (<|end_of_text|> 200001, which end_token_ids reads from the tokenizer.json):
#: <|eot|> 200008, the engine's own eot_id (glimmer_model.hpp:41).  <|eom|> 200007 only ends a message: the turn goes on.
END_TEXTS = ("<|eot|>",)
PATCH_ID, IMAGE_START_ID, IMAGE_END_ID = 200092, 200080, 200081
#: the model card's own sampling (generation_config.json: do_sample true, temperature 1.0, top_p 0.95, top_k 64), applied by sampling_keys
#: to a request that names none - the engine's own default is GREEDY (temperature 0), which the card never asks for
CARD_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
#: what the engine cannot do for a request, with the reason a client reads (400 before anything is sent).  parse_gen reads no penalty key
#: (glimmer_main.cpp:277-285) and writes no LP line: both would be a silent difference in the answer.
REFUSED = {"logprobs": "logprobs: not supported by the Muse Glimmer 1.5 engine",
           "logit_bias": "logit_bias: not supported by the Muse Glimmer 1.5 engine",
           "repetition_penalty": "repetition_penalty: not supported by the Muse Glimmer 1.5 engine",
           "frequency_penalty": "frequency_penalty: not supported by the Muse Glimmer 1.5 engine",
           "presence_penalty": "presence_penalty: not supported by the Muse Glimmer 1.5 engine"}
NO_IMAGES_REPLY = ("this Muse Glimmer 1.5 engine was started without its picture reader (--mmproj), so it does not read pictures; "
                   "send the text of the picture, or start it with --mmproj (an engine that reads images says images=1 at its start)")
#: a client's reasoning level words -> the template's (models/glimmer15/tokenizer/chat_template.jinja: low / medium / high / xhigh, each a
#: "Reasoning strength" of 8 / 32 / 256 / 512; the template raises on any other word).  serve.frontend's Qwen table would turn OpenAI's
#: "high" into "xhigh"; this map (serve.frontend.use_effort_map, the same mechanism as the config's reasoning_effort_map) keeps the levels
#: apart.  "none" / "minimal" / "off": the template has no thinking-off switch, so the least reasoning is asked for (low).
EFFORT_MAP = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None, "0": None,
              "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with (a Windows path read on Linux, or the other way round)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_glimmer(cfg: dict | None) -> bool:
    """A run config for the Muse Glimmer 1.5 engine: its `family` first (the launcher's word), then its arch, then its program."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("family") or "").strip().lower() == FAMILY:
        return True
    if str(cfg.get("arch") or "").strip().lower() in ARCHES:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_glimmer_exe(exe) -> bool:
    """The program alone (StrataEngine knows only the exe at its start)."""
    return _base(exe).startswith(EXE_PREFIX)


def is_glimmer_model_path(path) -> bool:
    """True when a model path names a Glimmer model: a `.fq4.json` / `.fq4` file or a folder with `glimmer` in its name (not the drafter,
    the mmproj or a tokenizer file)."""
    name = _base(path)
    if "glimmer" in name and not name.startswith(("drafter", "mmproj", "tokenizer")):
        return True
    return (name.endswith(".fq4.json") or name.endswith(".fq4")) and not name.startswith(("drafter", "draft"))


def _flag_value(args: list, flag: str) -> str | None:
    return next((str(args[i + 1]) for i, a in enumerate(args[:-1]) if a == flag), None)


def model_path(cfg: dict) -> Path | None:
    """The `--model` path of a run config (glimmer has no --native)."""
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list:
    """The arguments of a Glimmer start: the config's own (`--model`, `--draft`, `--mmproj`, `--kv`, `--capacity`, `--elastic`, `--kv-init`,
    ... as the launcher wrote them), the options the person set by hand over them, and NOTHING else: no drafter decision, no card fit, no
    saved tuning, no conversation-cache flags (the engine ignores a flag it does not know with a stderr line, :653-665, and takes
    `--max-context` as its capacity, :626: so none of Flash-Next's is ever sent).  `--serve` is put first by the caller (a `--serve` in the
    config is taken out here)."""
    from strata_control import user_args
    args = [str(a) for a in cfg["args"] if str(a) != "--serve"]
    mine = user_args.capture(cfg)
    if mine:
        args = [str(a) for a in user_args.merge(args, mine) if str(a) != "--serve"]
    return args


def encode_path(path) -> str:
    """A file path as the protocol's `image=` value: glimmer_main.cpp:284 takes the field as written up to the next space and decodes
    nothing, so the path must have no space (serve writes pictures under a space-free folder); a percent sign is fine as it is."""
    p = str(path)
    if " " in p:
        raise ValueError(f"a picture path with a space cannot be sent to this engine ({p!r}): its GEN line splits on spaces and decodes no %20")
    return p


def decode_path(text: str) -> str:
    return str(text)


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """The picture files of one request, in prompt order, for the engine to read itself (stb_image: JPEG / PNG / BMP / GIF, what `normalize`
    writes; serve/hy4_kind.write_images with a folder of its own - a space-free one, see encode_path)."""
    import tempfile
    from serve import hy4_kind
    base = Path(folder) if folder else Path(tempfile.gettempdir()) / "strata-glimmer-images"
    if " " in str(base):
        raise ValueError(f"the picture folder for this engine must have no space in its path ({base})")
    return hy4_kind.write_images(sources, load, normalize, cancel, base)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def sampling_keys(sampling: dict) -> str:
    """The GEN keys of a request, in glimmer's words (glimmer_main.cpp:277-285): temperature, top_p, top_k, min_p, seed and one
    `image=<path>` per picture.  Nothing else is sent (the penalties are refused before this, glimmer_kind.refuse; every other Flash-Next
    key would be ignored).  Where the request, the Chat settings and the config's `sampling` block said nothing, the model card's own
    values go in (CARD_SAMPLING: the engine's default is greedy and its top_k 0 = every candidate, the card says 64) - an explicit value
    wins, 0 included: `top_k: 0` is glimmer's "every candidate" (not Strata's cap of 64), `temperature: 0` is greedy (no key, :414)."""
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
    if tk is None:
        tk = CARD_SAMPLING["top_k"]
    if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
        keys += f" top_k={tk}"
    mp = s.get("min_p")
    if _num(mp) and 0.0 < float(mp) <= 1.0:
        keys += f" min_p={float(mp)!r}"
    seed = s.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        keys += f" seed={seed}"
    for p in s.get("strata_glimmer_images") or []:
        keys += " image=" + encode_path(p)
    return keys


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer.  logprobs and
    logit_bias are checked wherever this runs; the penalties only at the HTTP edge (a request carries `messages`): the server's own
    reasoning-loop recovery raises a request's presence_penalty for its retry pass, and for this engine that lever does not exist - it is
    left as it is, never refused mid-reply (glimmer_main.cpp reads no penalty key: nothing changes)."""
    if getattr(engine, "glimmer_engine", False) is not True:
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
    """The texts of this family's tagged tokens that are not special: none of the kind's own (Harmony's tags are all control tokens, and the
    template breaks `<|` in caller text itself) - the tokenizer's type-4 tokens, as for every family."""
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return [toks[i] for i, ty in enumerate(types) if ty == 4 and i < len(toks)]


def end_ids(tokenizer) -> set[int]:
    """{<|eot|> 200008}: the engine stops on it itself (:516) and emits its `T` line first, so serve must take it out of the answer."""
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def ensure_tokenizer(cfg: dict, tpath) -> bool:
    """`serve._ensure_shape_tokenizer` for this kind: the directory serve reads is a copy of the tree's `models/glimmer15/tokenizer/` (what
    `strata-glimmer --export-tokenizer <model> <dir>` wrote, glimmer_main.cpp:622/:239-243), else what that command writes into it now
    (the engine reads the pack's Section 0: no graphics card, no model load - the same step the Hy4 / Inkling exporters take there).
    False when neither is there (serve's own error follows).  Zero network calls."""
    import os
    import shutil
    import subprocess
    import sys
    tpath = Path(tpath)
    if (tpath / "vocab.json").exists():
        return True
    shipped = Path(__file__).resolve().parents[2] / "models/glimmer15/tokenizer"
    if (shipped / "vocab.json").is_file():
        shutil.copytree(shipped, tpath, dirs_exist_ok=True)
        print(f"[strata] generated missing tokenizer from {shipped} -> {tpath}", flush=True)
        return True
    args = [str(a) for a in (cfg.get("args") if isinstance(cfg.get("args"), list) else [])]
    model = _flag_value(args, "--model") or _flag_value(args, "--native")
    if not model:
        return False
    from strata_control.childenv import quiet_crash_env
    from serve.server_parts.http_api import with_component_engine
    cwd = Path(str(cfg.get("cwd") or "."))
    resolved = with_component_engine(dict(cfg))
    exe_raw = resolved.get("exe")
    exe = Path(exe_raw) if exe_raw else None
    if exe is not None and not exe.is_absolute():
        exe = cwd / exe
    model_path = Path(model) if os.path.isabs(model) else cwd / model
    if exe is None or not exe.is_file() or not model_path.is_file():
        return False
    env = quiet_crash_env(dict(os.environ))
    var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    dirs = [str(exe.resolve().parent)] + [str(d) for d in (resolved.get("lib_dirs") or []) if Path(d).is_dir()]
    env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), "--export-tokenizer", str(model_path), str(tpath)], capture_output=True, text=True,
                              errors="replace", timeout=60, env=env, cwd=str(cwd))
    except (OSError, subprocess.SubprocessError):
        return False
    if done.returncode == 0 and (tpath / "vocab.json").exists():
        print(f"[strata] exported missing tokenizer via {exe.name} -> {tpath}", flush=True)
        return True
    return False


# ---- the chat dialect: Harmony-style channels, Atem tool calls --------------------------------------------------------------------
# What the model writes (the template's own rendering of an assistant turn, chat_template.jinja:254-285):
#     to=self<|message|>REASONING<|eom|><|start|>assistant to=user<|message|>ANSWER<|eot|>
#     to=self<|message|>REASONING<|eom|><|start|>assistant to=TOOL_NAME<|message|><atem:function_calls>\n<atem:invoke name="TOOL_NAME">\n
#         <atem:parameter name="K">V</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>
#     to=commentary<|message|>text before a call<|eom|>  ...
# The generation prompt ends with `<|start|>assistant` (:288-289), so the first segment starts at `to=`.  `<|eom|>` ends a message and the
# turn goes on; `<|eot|>` ends the turn (the engine stops on it: serve's stop_ids take it out before the parser sees it, so the last
# segment's body simply ends with the stream).  Every tag is one control token, so each arrives whole in the detokenized stream.

START, MESSAGE, EOM, EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
HEAD = "<|start|>assistant"
CHANNELS = ("self", "user", "commentary", "analysis", "final")      # Harmony's non-tool recipients; anything else names a tool
MAX_GAP_CHARS = 64          # whitespace after a segment's end before the next <|start|>assistant (more is text)
_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>', re.S)
_CALLS = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", re.S)


def _unescape_attr(s: str) -> str:
    """The template's esc_attr (chat_template.jinja:28-34) the other way round."""
    return (s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))


def _unesc(value: str) -> str:
    """The template's esc (:17-22) the other way round: the control spellings it broke in caller text."""
    return value.replace("< |", "<|").replace("< image>", "<image>").replace("< video>", "<video>")


def _param_value(raw: str) -> object:
    """One `<atem:parameter>` value as the template writes it (:60-75): true / false / null as JSON's, a list or an object as JSON, a
    string as it is (spaces kept: "spaces for string values are not stripped")."""
    v = raw.strip()
    if v == "true":
        return True
    if v == "false":
        return False
    if v == "null":
        return None
    if v[:1] in "[{":
        try:
            return json_loads(v)
        except ValueError:
            pass
    return _unesc(raw)


def json_loads(text: str):
    import json
    return json.loads(text)


def atem_calls(body: str) -> list[tuple[str, dict]]:
    """The calls of a `<atem:function_calls>` body: [(name, arguments)].  [] for a body with no complete invoke."""
    out = []
    for block in _CALLS.findall(body):
        for name, inner in _INVOKE.findall(block):
            args = {}
            for key, raw in _PARAM.findall(inner):
                args[_unescape_attr(key)] = _param_value(raw)
            out.append((_unescape_attr(name), args))
    return out


def call_text(name: str, args: dict) -> str:
    """One whole call in the form OutputParser reads (the arguments as a JSON object, their types kept)."""
    import json
    safe = json.dumps(args, ensure_ascii=False).replace("</", r"\u003c/")
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{safe}</arguments>\n</function>\n</tool_call>"


class GlimmerDialect:
    """Stateful: one per reply.  Turns the model's stream into typed chunks, `("reasoning", text)`, `("content", text)` and `("call", text)`
    (a whole call in serve's form, emitted once its `<atem:function_calls>` block is whole: a half-written call is never run)."""

    def __init__(self):
        self.state = "head"        # head: between messages (expecting `[<|start|>assistant] to=RECIPIENT<|message|>`); body: inside a message
        self.buf = ""
        self.channel = None        # "reasoning" | "content" | "call"
        self.recipient = ""
        self.calls = 0             # the calls emitted from the message being read
        self._closed = False

    @property
    def in_think(self) -> bool:
        return self.state == "body" and self.channel == "reasoning"

    def feed_channels(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while True:
            if not self._step(out, final):
                break
        return [c for c in out if c[1]]

    # ---- between messages
    def _head(self, out: list, final: bool) -> bool:
        """The next header.  Whitespace and stray end tags between messages are not text (a forced call's continuation writes
        `\\n\\n<|eom|><|start|>assistant to=NAME<|message|>`).  Text that is no header at all is a plain answer (the model wrote
        without a recipient): it becomes a content message and is read by the body state."""
        while True:
            self.buf = self.buf.lstrip(" \t\r\n")
            for tag in (EOM, EOT, HEAD):
                if self.buf.startswith(tag):
                    self.buf = self.buf[len(tag):]
                    break
            else:
                break
        if not self.buf:
            return False
        # a partial `<|eom|>` / `<|eot|>` / `<|start|>assistant` / `to=` at the start of the buffer: wait for the rest
        if not final and any(tag.startswith(self.buf) and self.buf != tag for tag in (EOM, EOT, HEAD, "to=")):
            return False
        if self.buf.startswith("to="):
            i = self.buf.find(MESSAGE)
            if i < 0:
                return False                                    # wait for <|message|> (the header is a few characters)
            head, self.buf = self.buf[3:i], self.buf[i + len(MESSAGE):]
            self.recipient = head.strip()
            if self.recipient == "self":
                self.channel = "reasoning"
            elif self.recipient in CHANNELS or not self.recipient:
                self.channel = "content"
            else:
                self.channel = "call"
            self.state, self.calls, self._closed = "body", 0, False
            return True
        if final:
            out.append(("content", self.buf))                  # a header that never completed, or text without a recipient: as written
            self.buf = ""
            return False
        # no header: plain text (the generation prompt's `<|start|>assistant` was dropped above)
        self.state, self.channel, self.recipient, self.calls, self._closed = "body", "content", "", 0, False
        return True

    # ---- inside a message
    def _body(self, out: list, final: bool) -> bool:
        i = _earliest(self.buf, (EOM, EOT, START))
        if i >= 0:
            body, self.buf = self.buf[:i], self.buf[i:]
            for tag in (EOM, EOT, START):
                if self.buf.startswith(tag):
                    self.buf = self.buf[len(tag):]
                    break
            self._closed = True
            self._emit(body, out)
            self.state = "head"
            return True
        if final:
            body, self.buf = self.buf, ""
            self._closed = True
            self._emit(body, out)
            self.state = "head"
            return bool(body)
        if self.channel == "call":
            j = self.buf.find("</atem:function_calls>")
            if j >= 0:
                k = j + len("</atem:function_calls>")
                self._emit(self.buf[:k], out)
                self.buf = self.buf[k:]
                return True
            return False                                            # the call's block is not whole: held
        hold = self._partial(self.buf, (EOM, EOT, START))
        end = len(self.buf) if hold < 0 else hold
        if end:
            body, self.buf = self.buf[:end], self.buf[end:]
            self._emit(body, out)
        return False

    def _emit(self, body: str, out: list) -> None:
        """One message's text (whole, or a piece of a reasoning / content message) in the channel's form."""
        if self.channel == "reasoning":
            out.append(("reasoning", body))
        elif self.channel == "content":
            out.append(("content", body))
        else:
            for name, args in atem_calls(body):
                out.append(("call", call_text(name, args)))
                self.calls += 1
            if not self.calls and self._closed:
                out.append(("content", body))                  # a tool recipient whose message is no call: text, as written

    def _step(self, out: list, final: bool) -> bool:
        return self._head(out, final) if self.state == "head" else self._body(out, final)

    @staticmethod
    def _partial(buf: str, tags) -> int:
        """Where the tail of `buf` starts a proper prefix of one of `tags`; -1 when it does not."""
        j = buf.rfind("<")
        while j >= 0:
            tail = buf[j:]
            if any(t.startswith(tail) and t != tail for t in tags):
                return j
            j = buf.rfind("<", 0, j)
        return -1

    def feed(self, text: str = "", final: bool = False) -> str:
        """The stream as one text for tests (reasoning between <think>..</think>, calls in serve's form)."""
        parts, open_ = [], False
        for kind, chunk in self.feed_channels(text, final=final):
            if kind == "reasoning":
                if not open_:
                    parts.append("<think>")
                    open_ = True
                parts.append(chunk)
            else:
                if open_:
                    parts.append("</think>")
                    open_ = False
                parts.append(chunk)
        if open_:
            parts.append("</think>")
        return "".join(parts)


def _earliest(buf: str, tags):
    best = -1
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best = i
    return best


def translate(text: str) -> str:
    """The whole text at once (tests)."""
    return GlimmerDialect().feed(text, final=True)


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Glimmer's: `<tool_call>\\n<function=NAME>\\n` ->
    `<|eom|><|start|>assistant to=NAME<|message|><atem:function_calls>\\n<atem:invoke name="NAME">\\n` (the engine is stopped
    mid-message and goes on from the prompt: the open message is closed first, the call's message opened - a stray `<|eom|>` between
    messages is skipped by the dialect).  `<tool_call>\\n` alone (tool_choice "required" with several tools): the header only."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    name = m.group(1)
    head = f"{EOM}{HEAD} to={name}{MESSAGE}" if name else f"{EOM}{HEAD} to=commentary{MESSAGE}"
    return head + (f'<atem:function_calls>\n<atem:invoke name="{name}">\n' if name else "")


def make_parser():
    """The GlimmerOutputParser class over the tree's JsonOutputParser (the dialect's chunks become Events: reasoning as reasoning events,
    text through the base parser, a whole call in the form it reads in recovery mode - always on here).  The base parser starts in the
    content state: the model opens its own reasoning channel.  `clean` (where the thinking budget and a forced call may cut) is True only
    BETWEEN messages or inside the reasoning channel with nothing held: never inside a call or a content message."""
    from serve.frontend import Event, JsonOutputParser

    class GlimmerOutputParser(JsonOutputParser):
        def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                     recover: bool = False, declared_only: bool = False, deferred: bool = False, think_end=None):
            super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                             declared_only=declared_only, deferred=deferred)
            self._dialect = GlimmerDialect()
            self.wrap_up = f"{EOM}{HEAD} to=user{MESSAGE}"       # what closes the thinking when its budget is spent: the answer's message
            self.wrap_up_short = self.wrap_up

        @property
        def reasoning_now(self) -> bool:
            return self._dialect.in_think

        @property
        def clean(self) -> bool:
            d = self._dialect
            return super().clean and not d.buf and (d.state == "head" or d.channel == "reasoning")

        def _dispatch(self, chunks: list[tuple[str, str]]) -> list[Event]:
            out: list[Event] = []
            saw = False
            for kind, chunk in chunks:
                if kind == "reasoning":
                    out.append(Event("reasoning", chunk))
                else:
                    saw = True
                    out.extend(super().feed(chunk))
            if not saw:
                out.extend(super().feed(""))                     # always: a held call / tag of the base parser is looked at on every feed
            return out

        def feed(self, delta: str) -> list[Event]:
            return self._dispatch(self._dialect.feed_channels(delta))

        def finish(self, reason: str | None = None) -> list[Event]:
            out = self._dispatch(self._dialect.feed_channels("", final=True))
            return out + super().finish(reason)

    return GlimmerOutputParser


# ---- the chat template: serve.frontend.ChatTemplate of this tree, given the Glimmer path -------------------------------------------------------------------

def is_glimmer_template(source: str | None) -> bool:
    """True for a chat template in Muse Glimmer's spelling (the exported one, or one written like it)."""
    src = str(source or "")
    return "<|message|>" in src and "to=self" in src and "<atem:function_calls>" in src


def template_kwargs(kwargs: dict | None) -> dict:
    """The variables the template reads, from the ones the frontends build: `reasoning_effort` in its own words (low / medium / high / xhigh;
    `enable_thinking: false` - no switch in this template - asks for the least, low; nothing named: the template's own default, xhigh).
    The words the template does not read are dropped."""
    out = dict(kwargs or {})
    level = out.pop("reasoning_effort", None)
    if out.pop("enable_thinking", None) is False:
        level = "low"
    level = str(level).strip().lower() if level not in (None, "") else None
    if level in (None, "xhigh", "max", "maximum"):
        level = "xhigh"
    elif level not in ("low", "medium", "high"):
        level = "low" if level in ("none", "off", "minimal", "disabled", "false", "0") else "high"
    out["reasoning_effort"] = level
    return out


def install_template(template) -> bool:
    """Give a serve.frontend.ChatTemplate whose source is Muse Glimmer's template what it needs from this tree: a `render` that passes the
    level in the template's words (template_kwargs) and keeps the base class's empty-turn rule; the capability hints read in its spelling.
    False when the source is not a Glimmer template (nothing is changed)."""
    source = getattr(template, "source", None)
    if not is_glimmer_template(source):
        return False
    template._is_glimmer = True
    base_render = template.render

    def render(messages, tools=None, add_generation_prompt=True, **kwargs):
        return base_render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **template_kwargs(kwargs))

    template.render = render
    template.caps = _caps(template)
    return True


def _caps(template) -> dict:
    """The capability hints for the Glimmer spelling: `<atem:function_calls>` per call, `<|patch|>` per picture part."""
    user = {"role": "user", "content": "strata_caps_user"}
    tools = [{"name": "strata_caps_call_0", "description": "strata_caps_description", "parameters": {"type": "object", "properties": {}}}]

    def render(messages, t=None, **kw):
        try:
            return template.render(messages, tools=t, **kw)
        except Exception:  # noqa: BLE001 - a hint only: never stop the server for a probe
            return ""

    tool_prompt = render([user], tools)
    call = render([user, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "strata_caps_call_0", "arguments": {"arg": "strata_caps_arg_0"}}}]}], tools)
    two = render([user, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": f"strata_caps_call_{i}", "arguments": {}}} for i in range(2)]}], tools)
    picture = render([{"role": "user", "content": [{"type": "text", "text": "strata_caps_pic"}, {"type": "image", "source": "data:image/png;base64,AA=="}]}])
    return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "<atem:function_calls>")),
            "supports_tool_calls": '<atem:invoke name="strata_caps_call_0">' in call and '<atem:parameter name="arg">strata_caps_arg_0</atem:parameter>' in call,
            "supports_system_role": "<|start|>system<|message|>" in render([{"role": "system", "content": "strata_caps_system"}, user]),
            # the system prompt carries four example blocks of its own: count the calls after the user's turn
            "supports_parallel_tool_calls": two.rsplit("<|start|>user<|message|>", 1)[-1].count('<atem:invoke name="strata_caps_call_') == 2,
            "supports_preserve_reasoning": "strata_caps_reasoning" in render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "strata_caps_reasoning"}, user]),
            "supports_images": "<|patch|>" in picture}
