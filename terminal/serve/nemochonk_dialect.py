"""NemoChonk-Nano-95B-A7B's text spelling (Mistral Tekken v15), translated for serve's OutputParser.

Ported from upstream/main (terminal/serve/nemochonk_dialect.py, its NemochonkOutputParser of serve/frontend.py and its ChatTemplate's nemochonk
path), without the strata_control.nemochonk_family dependency: the effort tables live here (REASONING_ALIASES, DEFAULT_REASONING).  The engine is
the fork's ncx runtime (models/nemochonk/runtime/nemochonk_serve.inc): the ids in and out are the model's own; the chat template, the reasoning
effort and the tool-call spelling are all on this side (tools/nemochonk_tokenizer.py, data/nemochonk-chat_template.jinja).

What the model writes (the ids are the model's own tekken.json: [THINK] 34, [/THINK] 35, [TOOL_CALLS] 9, [ARGS] 32; they are control tokens, so
they decode to their text):

    [THINK]reasoning[/THINK]answer text</s>
    [THINK]reasoning[/THINK][TOOL_CALLS]NAME[ARGS]{"k": "v"}</s>
    [TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]NAME2[ARGS]{...}</s>          (parallel calls: the tag again for each one)

and, as the integration pack's guide also documents (accepted, never written by the template): `[TOOL_CALLS][{"name": NAME, "arguments": {...}}, ...]`.

`NemochonkDialect.feed_channels()` turns the stream into typed chunks, `("reasoning", text)` and `("content", text)`; a whole tool call is a
content chunk in the form OutputParser reads, `<tool_call>\\n<function=NAME>\\n<arguments>{raw JSON}</arguments>\\n</function>\\n</tool_call>`: the
arguments are the model's own JSON object, so every value keeps its type (a string "42" stays a string, nested objects stay objects);
parse_tool_call reads that form in recovery mode, which the NemochonkOutputParser always turns on.  The chunks of one call are held until its
JSON object is whole (a half-written call is never run).

What it does NOT do (each is a bug of the community engine's dialect, PR #10138, found in its review):
  * there is no `[CALLS]` tag (the token does not exist);
  * a literal `<think>` in prose or in an argument is plain text: this module never writes or strips `<think>` (the reasoning is a channel of its own);
  * inside `[THINK]...[/THINK]` a `[TOOL_CALLS]` is reasoning text: it never opens a call and never swallows the `[/THINK]` after it;
  * a malformed or empty `[ARGS]` ends in a call with no arguments (empty) or in the text as written (anything that is not a JSON object): the
    stream goes on, it never waits until the end;
  * the end of the reply (`final=True`) flushes everything held, and the parser always gets that call too (OutputParser.finish() calls feed("")).
"""
from __future__ import annotations

import json
import re

_ARRAY_OPEN = re.compile(r"\[\s*\{")
_ARRAY_WAIT = re.compile(r"\[\s+")
THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
MAX_NAME_CHARS = 256
MAX_ARGS_CHARS = 4 * 1024 * 1024
MAX_GAP_CHARS = 64          # whitespace after [ARGS] / [TOOL_CALLS] before anything else
WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.[/THINK]"
WRAP_UP_SHORT = THINK_END


_NAME_STOPS = (ARGS, CALLS, THINK, THINK_END)


def _partial_at(buf: str, tags) -> int:
    """Where the tail of `buf` starts a proper prefix of one of `tags` (so it must wait for more text); -1 when it does not."""
    start = max(0, len(buf) - max(len(t) for t in tags) + 1)
    j = buf.find("[", start)
    while j >= 0:
        tail = buf[j:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return j
        j = buf.find("[", j + 1)
    return -1


def _earliest(buf: str, tags):
    best, which = -1, None
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best, which = i, t
    return best, which


def _scan_balanced(s: str, open_ch: str, close_ch: str) -> int:
    """`s` starts (after whitespace) with `open_ch`: the index just past its matching `close_ch` (strings and escapes respected), -1 while it is
    not closed yet, -2 when `s` does not start with it."""
    i = 0
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s):
        return -1
    if s[i] != open_ch:
        return -2
    depth, in_str, esc = 0, False, False
    for k in range(i, len(s)):
        c = s[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return k + 1 if c == close_ch else -2
    return -1


def call_text(name: str, args_json: str) -> str:
    """One whole call in the form OutputParser reads (the arguments as the model's own JSON object).
    Escape `</` as `\\u003c/` (valid RFC 8259 JSON string escape) so literal `</tool_call>` / `</arguments>` / `</function>` inside argument
    strings cannot prematurely close the wrapper (PR #10394)."""
    safe = args_json.replace("</", r"\u003c/")
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{safe}</arguments>\n</function>\n</tool_call>"


class NemochonkDialect:
    """Stateful: one per reply."""

    def __init__(self, *, max_args_chars: int = MAX_ARGS_CHARS):
        self.state = "text"          # text | think | name | args | array
        self.buf = ""
        self.name = ""
        self.calls = 0
        self.max_args_chars = max_args_chars
        self._call_text = ""         # what the open call has consumed so far, as written (returned as text when it turns out to be no call)

    # ------------------------------------------------------------------ the stream
    @property
    def in_think(self) -> bool:
        return self.state == "think"

    def feed_channels(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while True:
            if not self._step(out, final):
                break
        if final:
            self._flush(out)
        return [(k, t) for k, t in out if t]

    def feed(self, text: str = "", final: bool = False) -> str:
        """The stream as one text for tests and the Monitor: reasoning between <think>..</think> (a view only; serve uses feed_channels)."""
        parts, open_ = [], False
        for kind, chunk in self.feed_channels(text, final=final):
            if kind == "reasoning" and not open_:
                parts.append("<think>")
                open_ = True
            elif kind != "reasoning" and open_:
                parts.append("</think>")
                open_ = False
            parts.append(chunk)
        if open_ and not self.in_think:
            parts.append("</think>")
        return "".join(parts)

    def _hold_or_pass(self, tags, kind: str, out: list, final: bool) -> bool:
        """No tag in the buffer: pass the text on, except a partial tag at its end; True when something moved (never loops)."""
        hold = -1 if final else _partial_at(self.buf, tags)
        end = len(self.buf) if hold < 0 else hold
        if end:
            out.append((kind, self.buf[:end]))
            self.buf = self.buf[end:]
        return False

    def _step(self, out: list, final: bool) -> bool:
        s = self.state
        if s == "text":
            i, tag = _earliest(self.buf, (THINK, CALLS))
            if tag is None:
                stray = self.buf.find(THINK_END)
                if stray >= 0:                                       # a stray [/THINK] outside a thinking block: dropped
                    if stray:
                        out.append(("content", self.buf[:stray]))
                    self.buf = self.buf[stray + len(THINK_END):]
                    return True
                return self._hold_or_pass((THINK, CALLS, THINK_END), "content", out, final)
            stray = self.buf.find(THINK_END)
            if 0 <= stray < i:
                out.append(("content", self.buf[:stray]))
                self.buf = self.buf[stray + len(THINK_END):]
                return True
            if i:
                out.append(("content", self.buf[:i]))
            self.buf = self.buf[i + len(tag):]
            if tag == THINK:
                self.state = "think"
            else:
                self.state, self.name, self._call_text = "name", "", CALLS
            return True
        if s == "think":
            i = self.buf.find(THINK_END)
            if i < 0:
                return self._hold_or_pass((THINK_END,), "reasoning", out, final)
            if i:
                out.append(("reasoning", self.buf[:i]))
            self.buf = self.buf[i + len(THINK_END):]
            self.state = "text"
            return True
        if s == "name":
            return self._step_name(out, final)
        if s == "args":
            return self._step_args(out, final)
        if s == "array":
            return self._step_array(out, final)
        return False

    # ------------------------------------------------------------------ a call
    def _abort(self, out: list) -> None:
        """What the call consumed so far was no call: it is text as it was written."""
        if self._call_text:
            out.append(("content", self._call_text))
        self._call_text, self.name, self.state = "", "", "text"

    def _step_name(self, out: list, final: bool) -> bool:
        stripped = self.buf.lstrip()
        if not self.name and stripped.startswith("["):                # the array form: [TOOL_CALLS][{"name": ..., "arguments": ...}]
            if _ARRAY_OPEN.match(stripped):
                self.state = "array"
                return True
            if (stripped == "[" or _ARRAY_WAIT.fullmatch(stripped)) and not final:
                return False                                           # could still become either: wait for the next character
        i, tag = _earliest(self.buf, _NAME_STOPS)
        if tag is None:
            if len(self.name) + len(self.buf) > MAX_NAME_CHARS:      # no name: text
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
                return False
            if final:
                self._call_text += self.buf
                self.name += self.buf
                self.buf = ""
                self._abort(out)
                return False
            hold = _partial_at(self.buf, _NAME_STOPS)
            end = len(self.buf) if hold < 0 else hold
            self.name += self.buf[:end]
            self._call_text += self.buf[:end]
            self.buf = self.buf[end:]
            return False
        self.name += self.buf[:i]
        self._call_text += self.buf[:i]
        self.buf = self.buf[i + len(tag):]
        if tag == ARGS:
            if not self.name.strip() or len(self.name) > MAX_NAME_CHARS or any(c in self.name for c in "<>\n"):
                self._call_text += tag
                self._abort(out)
                return True
            self._call_text += tag
            self.state = "args"
            return True
        # another structural tag before [ARGS]: the call never got its arguments, so it is not run; the text stays as it was written, the tag is read again
        self.buf = tag + self.buf
        self._abort(out)
        return True

    def _step_args(self, out: list, final: bool) -> bool:
        end = _scan_balanced(self.buf, "{", "}")
        if end == -2:                                                # not a JSON object
            stripped = self.buf.lstrip()
            nxt, tag = _earliest(stripped, (CALLS, THINK, THINK_END))
            if not final and nxt < 0 and any(t.startswith(stripped) for t in (CALLS, THINK, THINK_END)):
                return False                                         # half of the next tag: wait for the rest
            if not stripped or nxt == 0:                           # [ARGS] followed by nothing or by the next tag: a call with no arguments
                if not stripped and not final and len(self.buf) <= MAX_GAP_CHARS:
                    return False
                self.buf = stripped
                self._emit(out, "{}")
                return True
            self._call_text += self.buf[:len(self.buf) - len(stripped)]
            self.buf = stripped
            self._abort(out)                                         # non-JSON after [ARGS]: it is text; whatever follows goes on as text too
            return True
        if end == -1:
            if not self.buf.strip():
                if final or len(self.buf) > MAX_GAP_CHARS:
                    self.buf = ""
                    self._emit(out, "{}")
                    return True
                return False
            if len(self.buf) > self.max_args_chars:                  # a JSON object that never closes: not a call
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
                return False
            if final:                                                # the reply ended inside the arguments: text, never run
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
            return False
        raw, self.buf = self.buf[:end].strip(), self.buf[end:]
        try:
            ok = isinstance(json.loads(raw), dict)
        except ValueError:
            ok = False
        if not ok:
            self._call_text += raw
            self._abort(out)
            return True
        self._emit(out, raw)
        return True

    def _emit(self, out: list, args_json: str) -> None:
        out.append(("content", call_text(self.name, args_json)))
        self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""

    def _step_array(self, out: list, final: bool) -> bool:
        end = _scan_balanced(self.buf, "[", "]")
        if end == -2 or (end == -1 and final):
            self._call_text += self.buf
            self.buf = ""
            self._abort(out)
            return False
        if end == -1:
            if len(self.buf) > self.max_args_chars:
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
            return False
        raw, self.buf = self.buf[:end].strip(), self.buf[end:]
        try:
            items = json.loads(raw)
        except ValueError:
            items = None
        if not isinstance(items, list) or not items or not all(isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("arguments", {}), (dict, str)) for x in items):
            self._call_text += raw
            self._abort(out)
            return True
        for x in items:
            args = x.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
                if not isinstance(args, dict):
                    out.append(("content", ""))
                    continue
            out.append(("content", call_text(x["name"], json.dumps(args, ensure_ascii=False))))
            self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""
        return True

    def _flush(self, out: list) -> None:
        """The reply ended: what is held goes out as what it is.  An open call has been settled by _step with final=True; text and thinking pass."""
        if self.buf:
            kind = "reasoning" if self.state == "think" else "content"
            out.append((kind, self.buf))
            self.buf = ""
        self.state = "text" if self.state != "think" else "think"


def translate(text: str) -> str:
    """The whole text at once (tests, the Monitor's views)."""
    return NemochonkDialect().feed(text, final=True)


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Nemochonk's: `<tool_call>\\n<function=NAME>\\n` -> `[TOOL_CALLS]NAME[ARGS]`."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALLS + ((m.group(1) + ARGS) if m.group(1) else "")


# ---- reasoning effort and the template's variables ----

#: client reasoning words -> the template's levels (None: no [MODEL_SETTINGS] block).  The fork's own table (strata_control/nemochonk_family.py
#: is the launcher's; this is the same mapping, so the two sides never disagree): low / high / max, medium is high, none leaves the block out.
REASONING_ALIASES = {"none": None, "off": None, "minimal": "low", "disabled": None, "false": None, "low": "low", "medium": "high", "high": "high",
                     "xhigh": "max", "max": "max", "maximum": "max", "true": "high", "on": "high", "no": None}
DEFAULT_REASONING = "high"       # the family's default level for a request that names none (the integration pack's guide)
_OFF = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no"})
_DEFAULT = DEFAULT_REASONING


def reasoning_level(word) -> str | None:
    """A client's reasoning word in the template's (low / high / max), None for none; an unknown word is the default (high)."""
    w = str(word if word is not None else "").strip().lower()
    if w in REASONING_ALIASES:
        return REASONING_ALIASES[w]
    try:
        num = float(w)
        if 0.0 < num < 1.0:
            return "low" if num < 0.4 else "high"
    except (TypeError, ValueError):
        pass
    return None if w in _OFF else DEFAULT_REASONING


def set_default(word) -> None:
    """The run config's reasoning default: low / high / max / none (anything unknown is high)."""
    global _DEFAULT
    w = str(word if word is not None else DEFAULT_REASONING).strip().lower()
    _DEFAULT = w if (w in _OFF or w in REASONING_ALIASES) else DEFAULT_REASONING


def default_effort() -> str:
    return _DEFAULT


def effort_of(kwargs: dict | None) -> str | None:
    """The level a render with these kwargs asks for: "low" / "high" / "max", or None for none (no [MODEL_SETTINGS] block).  `enable_thinking: false`
    is none; `reasoning_effort` / `thinking_mode` name a level; else the config's default."""
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if en is False or (en is not None and not isinstance(en, bool) and str(en).strip().lower() in _OFF):
        return None
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        return reasoning_level(value)
    return None if _DEFAULT in _OFF else _DEFAULT


def wants_thinking(kwargs: dict | None) -> bool:
    return effort_of(kwargs) is not None


#: reasoning "none": the template leaves the [MODEL_SETTINGS] block out (tekken.json: `accepts_none`), and this prefill closes an empty thinking block
#: right after the last turn, so the reply starts on the answer or the call (the integration pack's guide, 04 section 2.2).
NONE_PREFILL = True


def finish_prompt(text: str, messages, kwargs: dict, add_generation_prompt: bool = True) -> str:
    """The rendered prompt, plus the empty thinking block when the reasoning is none and the reply is next (the last message is not an
    assistant's).  A LAST assistant message that makes no tool call is a prefill (the reply goes on from its text): mistral_common writes it
    without `</s>` (`continue_final_message`), so the end token the template put there is taken off."""
    last = messages[-1] if messages and isinstance(messages[-1], dict) else None
    if add_generation_prompt and last is not None and last.get("role") == "assistant" and not last.get("tool_calls") and text.endswith("</s>"):
        return text[:-len("</s>")]
    if (NONE_PREFILL and add_generation_prompt and kwargs.get("reasoning_effort") is None
            and messages and isinstance(messages[-1], dict) and messages[-1].get("role") != "assistant"):
        return text + THINK + THINK_END
    return text


# ---- tools and the response schema, in the form mistral_common's Tekken v15 writes ----

#: the SHA-256 of the pack's own chat_template.jinja (LF text): the template this module knows how to extend.  Another template is used as
#: it is: no tool rewrite, no native json_schema.
PINNED_TEMPLATE_SHA256 = "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"
_SETTINGS_OLD = ("{%- if ns.reasoning_effort is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + ns.reasoning_effort + '\"}[/MODEL_SETTINGS]' -}}\n"
                 "{%- endif -%}")
_SETTINGS_NEW = ("{%- if model_settings is defined and model_settings is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]' + model_settings + '[/MODEL_SETTINGS]' -}}\n"
                 "{%- elif ns.reasoning_effort is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + ns.reasoning_effort + '\"}[/MODEL_SETTINGS]' -}}\n"
                 "{%- endif -%}")
#: what `response_format: {"type": "json_object"}` puts in the settings (mistral_common's own constant)
JSON_OBJECT_SCHEMA = {"anyOf": [{"type": "object"}, {"type": "array"}]}


def pinned_template(source: str) -> str | None:
    """The pack's template with the one block that writes `[MODEL_SETTINGS]` taking a ready `model_settings` text (so a response schema can go
    in), or None when `source` is not the pinned template (then nothing is changed).  With no `model_settings` the template renders exactly as
    before."""
    import hashlib
    text = str(source or "").replace("\r\n", "\n")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != PINNED_TEMPLATE_SHA256 or text.count(_SETTINGS_OLD) != 1:
        return None
    return text.replace(_SETTINGS_OLD, _SETTINGS_NEW)


def is_nemochonk_template(source: str | None) -> bool:
    """True for a chat template in the Tekken v15 spelling (the pack's own, or one written like it)."""
    src = str(source or "")
    return "[TOOL_CALLS]" in src and "[ARGS]" in src and "[INST]" in src


def canonical_tools(tools) -> list | None:
    """Tools in the form mistral_common writes into `[AVAILABLE_TOOLS]`: `{"type": "function", "function": {"name", "description", "parameters"}}` in
    that key order, `description` "" when missing, `strict` and any other key dropped.  serve hands the template the bare function dicts
    (frontend.openai_to_messages unwraps them for the Qwen templates), so this wraps them again; a wrapped tool is taken as it is.  A tool with no
    `parameters` gets an empty object schema (mistral_common refuses it)."""
    if not tools:
        return tools
    out = []
    for t in tools:
        if not isinstance(t, dict):
            out.append(t)
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        params = fn.get("parameters")
        out.append({"type": "function", "function": {"name": fn.get("name", ""), "description": fn.get("description") or "",
                                                     "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}}}})
    return out


_TEXT_TYPES = (None, "text", "input_text")


def _parts_of(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [p if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
    return [{"type": "text", "text": str(content)}]


def _merge_users(run: list[dict]) -> dict:
    """Consecutive user messages are ONE `[INST]..[/INST]` turn in mistral_common's Tekken v15: their texts are joined with a blank line, a message
    with no text adds nothing, and a picture ends the text run (A [IMG] then B is A[IMG]B, not A[IMG]\\n\\nB).  The text blocks of one message
    follow each other as they are."""
    parts, had_text = [], False
    for m in run:
        first_text = True
        for p in _parts_of(m.get("content")):
            if p.get("type") in _TEXT_TYPES:
                text = p.get("text") if isinstance(p.get("text"), str) else str(p.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
            else:
                parts.append(p)
                had_text = False
    return {**run[0], "content": parts}


def _merge_assistants(run: list[dict]) -> dict:
    """Consecutive assistant messages are ONE turn: each message's `[THINK]..[/THINK]` stays in front of its own text (`[THINK]R1[/THINK]A1[THINK]R2[/THINK]A2`),
    a text that follows a text is separated by a blank line, and every tool call of the run is written after all the text, before the one `</s>`."""
    parts, calls, had_text = [], [], False
    for m in run:
        reasoning = m.get("reasoning_content") or m.get("thinking")
        if reasoning:
            parts.append({"type": "thinking", "thinking": str(reasoning)})
            had_text = False
        first_text = True
        for p in _parts_of(m.get("content")):
            if p.get("type") == "thinking":
                parts.append({"type": "thinking", "thinking": str(p.get("thinking") or "")})
                had_text = False
            elif p.get("type") in _TEXT_TYPES:
                text = p.get("text") if isinstance(p.get("text"), str) else str(p.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
        calls.extend(m.get("tool_calls") or [])
    merged = {k: v for k, v in run[0].items() if k not in ("reasoning_content", "thinking", "tool_calls")}
    merged["content"] = parts
    if calls:
        merged["tool_calls"] = calls
    return merged


def merge_turns(messages):
    """The messages as mistral_common's Tekken v15 reads them: a run of consecutive user messages becomes one, a run of consecutive assistant
    messages becomes one (see _merge_users, _merge_assistants).  Tool messages stay one `[TOOL_RESULTS]` each.  The same list object comes
    back when no run is longer than one: the pack template renders it as it always did."""
    if not isinstance(messages, list) or len(messages) < 2:
        return messages
    out, i, changed = [], 0, False
    while i < len(messages):
        m = messages[i]
        role = m.get("role") if isinstance(m, dict) else None
        j = i + 1
        if role in ("user", "assistant"):
            while j < len(messages) and isinstance(messages[j], dict) and messages[j].get("role") == role:
                j += 1
        if j - i > 1:
            out.append((_merge_users if role == "user" else _merge_assistants)(messages[i:j]))
            changed = True
        else:
            out.append(m)
        i = j
    return out if changed else messages


def canonical_arguments(arguments) -> str:
    """The text mistral_common writes after `[ARGS]` for a call kept in the history, whatever form the client sent it in: a JSON string is parsed
    and written again with json.dumps's own separators (", " and ": ") and UTF-8 kept (`{"a":1}` becomes `{"a": 1}`, `\\u00e9` becomes é); a dict
    the same; a string that is not JSON becomes a JSON string of itself (`"not json"`, with the quotes: that is what the model was trained on);
    nothing or an empty string is `{}`.  The model reads these from the history and writes the next call in the form it sees there: compact or
    re-ordered JSON made it invent names (a fork's BFCL run: 26/40 and prefixed tool names with compact JSON, 33/40 and none with this form)."""
    if arguments is None or arguments == "":
        return "{}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    return json.dumps(arguments, ensure_ascii=False)


def canonicalize_calls(messages):
    """The messages with every assistant tool call's `arguments` as canonical_arguments writes it (a string, so the template writes it as it
    is).  The same list comes back when nothing changes."""
    if not isinstance(messages, list):
        return messages
    out, changed = [], False
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if not calls:
            out.append(m)
            continue
        new_calls = []
        for tc in calls:
            if not isinstance(tc, dict):
                new_calls.append(tc)
                continue
            fn = tc["function"] if isinstance(tc.get("function"), dict) else tc
            args = canonical_arguments(fn.get("arguments"))
            if fn.get("arguments") == args:
                new_calls.append(tc)
                continue
            changed = True
            new_calls.append({**tc, "function": {**fn, "arguments": args}} if fn is tc.get("function") else {**tc, "arguments": args})
        out.append({**m, "tool_calls": new_calls} if new_calls != calls else m)
    return out if changed else messages


def prepare_messages(messages):
    """What the pinned template is given: consecutive turns merged (merge_turns), call arguments in mistral_common's form (canonicalize_calls)."""
    return canonicalize_calls(merge_turns(messages))


def settings_json(effort: str | None, json_schema) -> str | None:
    """The text between `[MODEL_SETTINGS]` and `[/MODEL_SETTINGS]` when a response schema is given: top-level keys sorted (`json_schema` before
    `reasoning_effort`), the schema as the client wrote it (its property order is the order the model writes them in), `json.dumps` defaults,
    no ASCII escaping.  None when there is no schema (the template writes its own block)."""
    if json_schema is None:
        return None
    settings = {"json_schema": json_schema}
    if effort is not None:
        settings["reasoning_effort"] = effort
    return json.dumps({k: settings[k] for k in sorted(settings)}, ensure_ascii=False)


def template_kwargs(kwargs: dict | None) -> dict:
    """The variables the pack's template reads, from the ones the frontends build: `reasoning_effort` (low / high / max; None leaves the block
    out) and the two control texts (the template writes `bos_token` and `eos_token`, serve does not define them).  The words the template does
    not read are dropped."""
    out = dict(kwargs or {})
    out["reasoning_effort"] = effort_of(out)
    out.pop("enable_thinking", None)
    out.pop("thinking_mode", None)
    out["bos_token"], out["eos_token"] = "<s>", "</s>"
    return out


# ---- the output parser (upstream keeps it in serve/frontend.py; here so that file stays untouched) -------------------------

class NemochonkOutputParser:
    """The parser for NemoChonk-Nano-95B-A7B: the model writes `[THINK]..[/THINK]` for its reasoning and `[TOOL_CALLS]NAME[ARGS]{json}` for each
    call.  The dialect splits the stream into reasoning and content chunks and writes a whole call as
    `<tool_call><function=NAME><arguments>{json}</arguments></function></tool_call>` (the arguments keep their types; parse_tool_call reads that
    form in recovery mode, which this parser always has on).  The reply starts in the content state: the model opens its own `[THINK]`.

    EVERY feed reaches OutputParser.feed, empty ones too: OutputParser.finish() flushes a held call by feeding "" (#4701), and a subclass that
    skips an empty feed leaves a final call as raw content (the community dialect's bug, PR #10138).

    Built through `make_parser()` on serve.frontend's JsonOutputParser of the running tree (the base class is looked up lazily, so this module
    imports nothing from frontend at import time)."""
    wrap_up = WRAP_UP                     # what closes the thinking when its budget is spent
    wrap_up_short = WRAP_UP_SHORT


def make_parser():
    """The NemochonkOutputParser class over the tree's JsonOutputParser (cached)."""
    global NemochonkOutputParser
    if getattr(NemochonkOutputParser, "_is_built", False):
        return NemochonkOutputParser
    from serve.frontend import Event, JsonOutputParser

    class _Parser(JsonOutputParser):
        _is_built = True

        def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                     recover: bool = False, declared_only: bool = False, deferred: bool = False, think_end=None):
            super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                             declared_only=declared_only, deferred=deferred)
            self._dialect = NemochonkDialect()
            self.wrap_up = WRAP_UP                     # what closes the thinking when its budget is spent
            self.wrap_up_short = WRAP_UP_SHORT

        @property
        def reasoning_now(self) -> bool:
            """The model is inside a `[THINK]` block (the base parser's own state stays "content": the reasoning is a channel here)."""
            return self._dialect.in_think

        @property
        def clean(self) -> bool:
            """A clean point to close the thinking at: nothing held in the base parser and no half tag or half call in the dialect."""
            return super().clean and not self._dialect.buf and self._dialect.state in ("text", "think")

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
                out.extend(super().feed(""))                              # always: a held call / tag of the base parser is looked at on every feed
            return out

        def feed(self, delta: str) -> list[Event]:
            return self._dispatch(self._dialect.feed_channels(delta))

        def finish(self, reason: str | None = None) -> list[Event]:
            out = self._dispatch(self._dialect.feed_channels("", final=True, reason=reason))
            return out + super().finish(reason)

    NemochonkOutputParser = _Parser
    return _Parser


# ---- the chat template: serve.frontend.ChatTemplate of this tree, given the nemochonk path it has itself upstream ------------------

def install_template(template) -> bool:
    """Give a serve.frontend.ChatTemplate whose source is the Tekken v15 template what upstream's ChatTemplate does for it (its `__init__` and
    `render`): the pinned source extended to take a response schema in `[MODEL_SETTINGS]` (`native_json_schema`), a `render` that always passes
    `reasoning_effort` (low / high / max, or None) with `<s>` / `</s>`, merges consecutive turns and canonicalizes the tools and the call
    arguments of the pinned template, and ends with finish_prompt; and the capability hints read in that spelling.  False when the source is
    not a nemochonk template (nothing is changed)."""
    source = getattr(template, "source", None)
    if not is_nemochonk_template(source):
        return False
    patched = pinned_template(source)
    if patched is not None:
        template.template = template.template.environment.from_string(patched)
        template.source = patched
    template.native_json_schema = patched is not None
    template._is_nemochonk = True

    def render(messages, tools=None, add_generation_prompt=True, **kwargs):
        # Do not use completed empty assistant turns as examples for the next reply. Keep the final message. (#843. STRATA_KEEP_EMPTY_TURNS=1
        # renders them as before.)  NemoChonk: a turn of reasoning only is a turn (`[THINK]..[/THINK]</s>`).
        import os
        from serve import frontend as _f
        messages = [m for i, m in enumerate(messages)
                    if i == len(messages) - 1 or os.environ.get("STRATA_KEEP_EMPTY_TURNS") == "1" or not (isinstance(m, dict) and m.get("role") == "assistant"
                                                      and not _f._text_of(m.get("content")).strip()
                                                      and not _f._has_image(m.get("content")) and not m.get("tool_calls")
                                                      and not (m.get("reasoning_content") or m.get("thinking")))]
        schema = (kwargs or {}).get("json_schema")
        kwargs = template_kwargs({k: v for k, v in (kwargs or {}).items() if k != "json_schema"})
        if template.native_json_schema:                          # the pinned template: consecutive turns merged, tools in mistral_common's wrapped form, the response schema in the settings block
            messages = prepare_messages(messages)
            tools = canonical_tools(tools)
            settings = settings_json(kwargs["reasoning_effort"], schema)
            if settings is not None:
                kwargs["model_settings"] = settings
        text = template.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        return finish_prompt(text, messages, kwargs, add_generation_prompt)

    template.render = render
    template.caps = _caps(template)
    return True


def _caps(template) -> dict:
    """The capability hints for the Tekken v15 spelling (upstream's _detect_caps nemochonk branch): `[TOOL_CALLS]NAME[ARGS]{json}` per call,
    `[TOOL_RESULTS]..[/TOOL_RESULTS]` per result, `[AVAILABLE_TOOLS]` for the tools."""
    user = {"role": "user", "content": "strata_caps_user"}
    tools = [{"name": "strata_caps_call_0", "description": "strata_caps_description", "parameters": {"type": "object", "properties": {}}}]
    history = [{"role": "user", "content": "strata_caps_q"}, {"role": "assistant", "content": "strata_caps_reasoning"}, user]

    def render(messages, t=None):
        try:
            return template.render(messages, tools=t)
        except Exception:  # noqa: BLE001 - a hint only: never stop the server for a probe
            return ""

    tool_prompt = render([user], tools)

    def nemochonk_calls(count):
        calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
        messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
        messages += [{"role": "tool", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
        prompt = render(messages, tools)
        return all(f'[TOOL_CALLS]strata_caps_call_{i}[ARGS]{{"arg": "strata_caps_arg_{i}"}}' in prompt
                   and f"[TOOL_RESULTS]strata_caps_result_{i}[/TOOL_RESULTS]" in prompt for i in range(count))
    return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "[AVAILABLE_TOOLS]")),
            "supports_tool_calls": nemochonk_calls(1),
            "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
            "supports_parallel_tool_calls": nemochonk_calls(2),
            "supports_preserve_reasoning": "strata_caps_reasoning" in render(history, tools)}
