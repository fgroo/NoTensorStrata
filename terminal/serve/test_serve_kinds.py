"""serve/test_serve_kinds.py - the two new engine kinds of serve, Muse Glimmer 1.5 (serve/glimmer_kind.py) and NemoChonk-Nano-95B-A7B
(serve/nemochonk_kind.py, nemochonk_dialect.py, nemochonk_images.py, tools/nemochonk_tokenizer.py), and their hooks in serve/server.py.
CPU only: no engine binary, no server.  The end-to-end run against a stand-in engine is serve/test_serve_kinds_e2e.py.

    python -m pytest serve/test_serve_kinds.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]             # terminal/
REPO = ROOT.parent                                     # the repository root: models/glimmer15/tokenizer/, models/nemochonk/tokenizer/
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from runtime.config_gen.serve_schema import load_serve_config  # noqa: E402
import strata_tokenizer as ST  # noqa: E402
from serve import glimmer_kind, nemochonk_dialect, nemochonk_images, nemochonk_kind  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server_parts.core import Detokenizer  # noqa: E402

TEKKEN = Path(os.environ.get("STRATA_TEKKEN_PATH", ""))


def tokenizer(directory: Path):
    """The directory as serve's own loader builds it (the vocab.json branch of serve/server.py)."""
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m for m in (directory / "merges.txt").read_text(encoding="utf-8").split("\n") if m]
    types = json.loads((directory / "token_type.json").read_text())
    cfg = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)


def png(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (200, 100, 50)).save(out, format="PNG")
    return out.getvalue()


class FakeEngine:
    """What refuse() reads of an engine: the kind's flag and its INFO facts."""

    def __init__(self, **flags):
        self.__dict__.update(flags)
        self.info = {}


# ------------------------------------------------------------------------------------------------ recognition, arguments, the READY window

class Recognition(unittest.TestCase):
    def test_glimmer_by_family_then_arch_then_program(self):
        for cfg in ({"family": "glimmer15", "exe": "x"}, {"family": " GLIMMER15 "}, {"arch": "muse_glimmer"}, {"arch": "glimmer15"},
                    {"exe": "component:strata-glimmer"}, {"exe": "/a/b/strata-glimmer-v2"}, {"exe": r"C:\x\STRATA-GLIMMER.exe"}):
            self.assertTrue(glimmer_kind.is_glimmer(cfg), cfg)
        for cfg in ({}, {"family": "nemochonk"}, {"arch": "qwen4exp"}, {"exe": "strata"}, {"exe": "component:strata-engine"}, None):
            self.assertFalse(glimmer_kind.is_glimmer(cfg), cfg)
        self.assertTrue(glimmer_kind.is_glimmer_exe("strata-glimmer"))
        self.assertFalse(glimmer_kind.is_glimmer_exe("strata-nemochonk"))

    def test_nemochonk_by_family_then_arch_then_program(self):
        for cfg in ({"family": "nemochonk"}, {"arch": "nemochonk"}, {"exe": "component:strata-nemochonk"}, {"exe": "/p/strata-nemochonk"},
                    {"exe": "/p/strata-nemochonk.exe"}, {"exe": "/p/Strata-NemoChonk"}):
            self.assertTrue(nemochonk_kind.is_nemochonk(cfg), cfg)
        for cfg in ({}, {"family": "glimmer15"}, {"arch": "hy4flash"}, {"exe": "strata"}, None):
            self.assertFalse(nemochonk_kind.is_nemochonk(cfg), cfg)
        self.assertTrue(nemochonk_kind.is_nemochonk_exe("strata-nemochonk"))
        self.assertFalse(nemochonk_kind.is_nemochonk_exe("strata-glimmer"))

    def test_model_paths(self):
        self.assertTrue(glimmer_kind.is_glimmer_model_path("/m/Muse-Glimmer-1.5/target.fq4.json"))
        self.assertTrue(glimmer_kind.is_glimmer_model_path("target.fq4.json"))
        self.assertFalse(glimmer_kind.is_glimmer_model_path("drafter.fq4.json"))
        self.assertTrue(nemochonk_kind.is_nemochonk_model_path("/m/NemoChonk-Nano-95B-A7B-Ultra.strata"))
        self.assertFalse(nemochonk_kind.is_nemochonk_model_path("/m/NemoChonk-Nano-95B-A7B-DMTP5.strata"))
        self.assertFalse(nemochonk_kind.is_nemochonk_model_path("/m/qwen4.strata"))

    def test_engine_args_are_the_configs_own(self):
        # through serve.server.engine_args: the kind's short-circuit, nothing of Flash-Next's added
        import serve.server as S
        g = {"family": "glimmer15", "args": ["--model", "m.fq4.json", "--draft", "d.json", "--mmproj", "v.gguf", "--kv", "q4_0", "--capacity", "8192",
                                             "--elastic", "1", "--kv-init", "4096"], "drafting": "auto", "backend": "hip", "gpu": [0, 1]}
        self.assertEqual(S.engine_args(g, None, announce=False), g["args"])
        n = {"family": "nemochonk", "args": ["--model", "U.strata", "--ctx", "4096", "--vision", "V.strata", "--vision-mode", "cpu", "--dmtp5", "D.strata"],
             "drafting": "auto", "backend": "hip", "layer_split": "auto"}
        self.assertEqual(S.engine_args(n, None, announce=False), n["args"])
        # a --serve in the config is taken out (the caller puts it first)
        self.assertEqual(glimmer_kind.engine_args({"args": ["--serve", "--model", "m"]}, None, announce=False), ["--model", "m"])
        # the user's own options go over the generated ones, as for every engine
        cfg = {**n, "args": ["--model", "U.strata", "--ctx", "4096"], "user_args": ["--ctx", "8192"]}
        self.assertEqual(nemochonk_kind.engine_args(cfg, None, announce=False)[:4], ["--model", "U.strata", "--ctx", "8192"])
        # the retries and the saved tuning never apply to these kinds
        self.assertIsNone(S.mtp_retry_args({**g, "drafting": "auto"}, None))
        self.assertIsNone(S.nodraft_retry_args({**n, "drafting": "auto"}, None))

    def test_flash_next_flags_are_dropped_for_ncx_with_a_line(self):
        import contextlib
        cfg = {"family": "nemochonk", "args": ["--model", "U.strata", "--pool-workers", "8", "--batch", "2", "--kv-resident", "32768",
                                               "--vision", "V.strata", "--vram-reserve-mib", "2048", "--draft", "dflash2",
                                               "--max-context", "4096", "--ram-gib", "40"]}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args = nemochonk_kind.engine_args(cfg, None, announce=True)
        # --kv-resident N is ncx's own flag (context.kv_resident_tokens -> --kv-resident, serve_schema.py): it passes through untouched
        self.assertEqual(args, ["--model", "U.strata", "--kv-resident", "32768", "--vision", "V.strata", "--vram-reserve-mib", "2048", "--ram-gib", "40"])
        self.assertIn("left out: --draft --max-context --batch --pool-workers", out.getvalue())
        self.assertNotIn("--kv-resident", out.getvalue())
        self.assertNotIn("--vram-reserve-mib", out.getvalue())
        # all three NemoChonk preset templates keep --vram-reserve-mib cleanly with zero dropped-flag warning
        for name in ("strata-nemochonk.json", "strata-nemochonk-512k.json", "strata-nemochonk-1m.json"):
            tpl = load_serve_config(ROOT / "serve" / name)
            tout = io.StringIO()
            with contextlib.redirect_stdout(tout):
                targs = nemochonk_kind.engine_args(tpl, None, announce=True)
            self.assertIn("--vram-reserve-mib", targs, name)
            self.assertEqual(targs[targs.index("--vram-reserve-mib") + 1], "2048", name)
            self.assertEqual(tout.getvalue(), "", name)
        # every shipped preset config declares port 23420; glimmer/nemochonk declare their arch explicitly
        for path in sorted((ROOT / "serve").glob("strata-*.json")):
            tpl = load_serve_config(path)
            self.assertEqual(tpl.get("port"), 23420, path.name)
        for name, arch in (("strata-glimmer15.json", "glimmer15"), ("strata-glimmer15-128k.json", "glimmer15"),
                           ("strata-nemochonk.json", "nemochonk"), ("strata-nemochonk-512k.json", "nemochonk"),
                           ("strata-nemochonk-1m.json", "nemochonk")):
            tpl = load_serve_config(ROOT / "serve" / name)
            self.assertEqual(tpl.get("arch"), arch, name)

    def test_ready_window(self):
        self.assertEqual(nemochonk_kind.ready_window({}), 1800.0)
        self.assertEqual(nemochonk_kind.ready_window(None), 1800.0)
        self.assertIsNone(nemochonk_kind.ready_window({"engine_ready_s": 600}))
        import serve.server as S
        before = S.ENGINE_READY_S
        try:
            S.ENGINE_READY_S = 900.0
            S.apply_ready_timeout({"family": "nemochonk"})
            self.assertEqual(S.ENGINE_READY_S, 1800.0)
            S.ENGINE_READY_S = 900.0
            S.apply_ready_timeout({"family": "glimmer15"})
            self.assertEqual(S.ENGINE_READY_S, 900.0)                   # other engines: nothing changes
            S.apply_ready_timeout({"arch": "qwen4exp"})
            self.assertEqual(S.ENGINE_READY_S, 900.0)
            S.ENGINE_READY_S = 3600.0                                   # a larger window of the person's stays
            S.apply_ready_timeout({"family": "nemochonk"})
            self.assertEqual(S.ENGINE_READY_S, 3600.0)
            S.ENGINE_READY_S = 900.0
            S.apply_ready_timeout({"family": "nemochonk", "engine_ready_s": 2400})
            self.assertEqual(S.ENGINE_READY_S, 2400.0)                  # the config's own number wins
        finally:
            S.ENGINE_READY_S = before


# ------------------------------------------------------------------------------------------------ the GEN keys, the refusals, the end ids

class GenKeys(unittest.TestCase):
    def test_glimmer_keys(self):
        k = glimmer_kind.sampling_keys
        self.assertEqual(k({}), " temperature=1.0 top_p=0.95 top_k=64")            # generation_config.json where nothing was said
        self.assertEqual(k({"temperature": 0.5}), " temperature=0.5 top_p=0.95 top_k=64")
        self.assertEqual(k({"temperature": 0}), " top_p=0.95 top_k=64")             # greedy: no key (the engine's own default)
        self.assertEqual(k({"top_k": 0}), " temperature=1.0 top_p=0.95 top_k=0")   # 0 is glimmer's "every candidate", not Strata's 64
        self.assertEqual(k({"top_k": 100}), " temperature=1.0 top_p=0.95 top_k=100")
        self.assertEqual(k({"min_p": 0.05, "seed": 3}), " temperature=1.0 top_p=0.95 top_k=64 min_p=0.05 seed=3")
        self.assertEqual(k({"repetition_penalty": 1.5, "logprobs": 3}), " temperature=1.0 top_p=0.95 top_k=64")   # never sent (refused before)
        self.assertEqual(k({"strata_glimmer_images": ["/tmp/a-b.png", "/tmp/c.png"]}), " temperature=1.0 top_p=0.95 top_k=64 image=/tmp/a-b.png image=/tmp/c.png")
        with self.assertRaises(ValueError):
            k({"strata_glimmer_images": ["/tmp/a b.png"]})                        # no %20 rule in glimmer_main.cpp: a space cannot be sent
        self.assertEqual(glimmer_kind.encode_path("/tmp/x%20y.png"), "/tmp/x%20y.png")   # taken as written, nothing decoded

    def test_nemochonk_keys(self):
        k = nemochonk_kind.sampling_keys
        self.assertEqual(k({}), " temperature=1.0 min_p=0.005")                     # generation_config.json; top_p 1.0 is ncx's own default
        self.assertEqual(k({"temperature": 0.3, "top_p": 0.9, "top_k": 40, "seed": 5}), " temperature=0.3 top_p=0.9 top_k=40 min_p=0.005 seed=5")
        self.assertEqual(k({"temperature": 0}), " min_p=0.005")                       # greedy: no key
        self.assertEqual(k({"min_p": 0}), " temperature=1.0 min_p=0.0")             # off stays off (not the engine's 0.005)
        self.assertEqual(k({"top_k": 0}), " temperature=1.0 top_k=0 min_p=0.005")    # ncx: 0 = all 512 candidates
        self.assertEqual(k({"repetition_penalty": 1.2}), " temperature=1.0 min_p=0.005")
        self.assertEqual(k({"strata_nemochonk_images": ["/tmp/a b.png", "/tmp/100%.png"]}),
                         " temperature=1.0 min_p=0.005 image=/tmp/a%20b.png image=/tmp/100%25.png")   # ncx_pct_decode reads %XX
        self.assertEqual(nemochonk_kind.decode_path("/tmp/a%20b.png"), "/tmp/a b.png")

    def test_the_server_s_sampling_keys_route_to_the_kinds(self):
        from serve.server import StrataEngine
        self.assertEqual(StrataEngine.sampling_keys({}, glimmer=True), glimmer_kind.sampling_keys({}))
        self.assertEqual(StrataEngine.sampling_keys({}, nemochonk=True), nemochonk_kind.sampling_keys({}))
        self.assertEqual(StrataEngine.sampling_keys({}), "")                         # every other engine: as before

    def test_refusals(self):
        import serve.server as S
        g, n = FakeEngine(glimmer_engine=True), FakeEngine(nemochonk_engine=True)
        for eng, req in ((g, {"logprobs": True}), (g, {"logit_bias": {"1": 5}}), (g, {"messages": [], "repetition_penalty": 1.2}),
                         (g, {"messages": [], "frequency_penalty": 0.3}), (g, {"messages": [], "presence_penalty": 0.3}),
                         (n, {"logprobs": True}), (n, {"logit_bias": {"1": 5}}), (n, {"messages": [], "repetition_penalty": 0.9}),
                         (n, {"messages": [], "frequency_penalty": 1.0}), (n, {"messages": [], "presence_penalty": -0.5})):
            with self.assertRaises(ValueError, msg=(req,)):
                S.refuse_for_split(eng, req)
        for eng, req in ((g, {"messages": [], "repetition_penalty": 1.0, "frequency_penalty": 0, "presence_penalty": 0}),
                         (n, {"messages": [], "min_p": 0.2}),                                 # min_p is taken
                         (g, {"repetition_penalty": 1.5}), (n, {"presence_penalty": 1.0}),   # the reasoning-loop retry's lever: not refused mid-reply
                         (FakeEngine(hy4_engine=True), {"messages": [], "repetition_penalty": 1.2}),
                         (FakeEngine(), {"logprobs": True})):
            S.refuse_for_split(eng, req)

    def test_end_ids_and_literals(self):
        tk = tokenizer(REPO / "models/glimmer15/tokenizer")
        self.assertEqual(glimmer_kind.end_ids(tk), {200008})                       # <|eot|>, the engine's eot_id
        self.assertEqual(glimmer_kind.literal_tags(tk), [])
        tk = tokenizer(REPO / "models/nemochonk/tokenizer")
        self.assertEqual(nemochonk_kind.end_ids(tk), {2})                          # </s>
        self.assertEqual(nemochonk_kind.literal_tags(tk), [])

    def test_model_names(self):
        from serve.server import default_model_name
        from serve.server_parts.http_api import FAMILY_MODEL_NAMES
        self.assertEqual(default_model_name({"arch": "glimmer15"}), "muse-glimmer-1.5")   # keyed by arch; the launcher always names model_name
        self.assertEqual(default_model_name({"arch": "nemochonk"}), "nemochonk-nano-95b-a7b")
        self.assertEqual(default_model_name({"arch": "nemochonk", "model_name": "nemochonk-ultra"}), "nemochonk-ultra")
        self.assertEqual(set(FAMILY_MODEL_NAMES), {"qwen4exp", "qwen35moe", "glimmer15", "nemochonk"})


# ------------------------------------------------------------------------------------------------ Muse Glimmer's dialect

class GlimmerDialect(unittest.TestCase):
    T = staticmethod(glimmer_kind.translate)

    def test_channels(self):
        self.assertEqual(self.T("to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>Hello there.<|eot|>"),
                         "<think>Let me think.</think>Hello there.")
        self.assertEqual(self.T("to=commentary<|message|>Checking now.<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>"),
                         "Checking now.Done.")
        self.assertEqual(self.T("Plain text without any recipient."), "Plain text without any recipient.")
        self.assertEqual(self.T("<|start|>assistant to=self<|message|>R<|eom|>"), "<think>R</think>")   # the header may carry its <|start|>assistant

    def test_a_tool_call_in_atem(self):
        call = ('to=self<|message|>plan<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n<atem:parameter name="days">3</atem:parameter>\n'
                '<atem:parameter name="celsius">true</atem:parameter>\n<atem:parameter name="unit">null</atem:parameter>\n'
                '<atem:parameter name="opts">{"a": [1, 2]}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>')
        self.assertEqual(self.T(call), '<think>plan</think><tool_call>\n<function=get_weather>\n<arguments>{"city": "Paris", "days": "3", "celsius": true, '
                         '"unit": null, "opts": {"a": [1, 2]}}</arguments>\n</function>\n</tool_call>')
        self.assertEqual(glimmer_kind.atem_calls('<atem:function_calls><atem:invoke name="a.b&quot;c">\n</atem:invoke></atem:function_calls>'), [('a.b"c', {})])
        # a tool recipient whose message is no call: text, as written
        self.assertEqual(self.T("to=get_weather<|message|>I cannot call that.<|eot|>"), "I cannot call that.")

    def test_streamed_token_by_token_through_the_parser(self):
        tk = tokenizer(REPO / "models/glimmer15/tokenizer")
        P = glimmer_kind.make_parser()

        def run(text, chunk=1, tools=None):
            ids = tk.encode(text, parse_special=True)
            p = P(thinking=True, tools=tools or [{"name": "get_weather", "parameters": {"type": "object"}}], stream_tools=True)
            detok, evs = Detokenizer(tk), []
            for i in range(0, len(ids), chunk):
                for t in ids[i:i + chunk]:
                    evs += p.feed(detok.push(t))
            return [(e.kind, e.text or "") if e.kind != "tool_call" else (e.kind, e.call.name, e.call.arguments) for e in evs + p.finish()]

        evs = run("to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Hi.<|eot|>")
        self.assertEqual([e for e in evs if e[0] == "reasoning"], [("reasoning", "Think"), ("reasoning", ".")])
        self.assertEqual("".join(e[1] for e in evs if e[0] == "content"), "Hi.")
        call = 'to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Rome</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>'
        evs = run(call, chunk=3)
        self.assertEqual([e for e in evs if e[0] == "tool_call"], [("tool_call", "get_weather", {"city": "Rome"})])
        # a forced call's opening (in the prompt) then the model's parameters: the stream starts inside the call
        p = P(thinking=False, tools=[{"name": "get_weather", "parameters": {"type": "object"}}], stream_tools=True)
        detok, evs = Detokenizer(tk), []
        for t in tk.encode(glimmer_kind.force_text("<tool_call>\n<function=get_weather>\n") + '<atem:parameter name="city">Rome</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>', parse_special=True):
            evs += p.feed(detok.push(t))
        self.assertEqual([(e.kind, e.call.name, e.call.arguments) for e in evs + p.finish() if e.kind == "tool_call"], [("tool_call", "get_weather", {"city": "Rome"})])
        # a cut-off reasoning channel: clean only between messages or in the reasoning with nothing held
        p = P(thinking=False)
        p.feed("to=self<|message|>thi")
        self.assertTrue(p.clean)
        p.feed("nk<|eom|><|start|>assistant to=get_weather<|message|><atem:fun")
        self.assertFalse(p.clean)

    def test_force_text(self):
        self.assertEqual(glimmer_kind.force_text("<tool_call>\n<function=get_weather>\n"),
                         '<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n')
        self.assertEqual(glimmer_kind.force_text("<tool_call>\n"), "<|eom|><|start|>assistant to=commentary<|message|>")
        self.assertIsNone(glimmer_kind.force_text(None))
        self.assertEqual(glimmer_kind.force_text("keep me"), "keep me")

    def test_template_kwargs_and_the_template(self):
        tk = glimmer_kind.template_kwargs
        self.assertEqual(tk({})["reasoning_effort"], "xhigh")                 # the template's own default
        self.assertEqual(tk({"reasoning_effort": "high"})["reasoning_effort"], "high")
        self.assertEqual(tk({"reasoning_effort": "max"})["reasoning_effort"], "xhigh")
        self.assertEqual(tk({"enable_thinking": False})["reasoning_effort"], "low")   # no thinking-off switch: the least
        self.assertNotIn("enable_thinking", tk({"enable_thinking": False}))
        tpl = ChatTemplate(REPO / "models/glimmer15/tokenizer" / "chat_template.jinja")
        self.assertTrue(glimmer_kind.install_template(tpl))
        self.assertTrue(tpl.caps["supports_tool_calls"] and tpl.caps["supports_images"] and tpl.caps["supports_parallel_tool_calls"])
        user = {"role": "user", "content": [{"type": "text", "text": "pic?"}, {"type": "image", "source": "data:image/png;base64,AA=="}]}
        out = tpl.render([user], reasoning_effort="low")
        self.assertIn("Reasoning strength: 8.", out)
        self.assertTrue(out.endswith("<|start|>user<|message|>pic?<|patch|><|eot|><|start|>assistant"), out[-80:])
        tools = [{"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        out = tpl.render([user, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}], tools=tools)
        self.assertIn('<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>', out)
        self.assertFalse(glimmer_kind.install_template(ChatTemplate(ROOT / "serve" / "chat_template.jinja")))   # another template: nothing changes


# ------------------------------------------------------------------------------------------------ NemoChonk's dialect

class NemochonkDialect(unittest.TestCase):
    T = staticmethod(nemochonk_dialect.translate)

    def test_channels_and_calls(self):
        self.assertEqual(self.T("[THINK]Let me think[/THINK]Hello there"), "<think>Let me think</think>Hello there")
        self.assertEqual(self.T('[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "n": 3}'),   # (</s> is a stop id: serve never feeds it)
                         '<think>plan</think><tool_call>\n<function=get_weather>\n<arguments>{"city": "Paris", "n": 3}</arguments>\n</function>\n</tool_call>')
        self.assertEqual(self.T("[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{\"x\": [1, 2]}"),
                         '<tool_call>\n<function=a>\n<arguments>{}</arguments>\n</function>\n</tool_call><tool_call>\n<function=b>\n<arguments>{"x": [1, 2]}</arguments>\n</function>\n</tool_call>')
        # the array form the pack's guide documents
        self.assertEqual(self.T('[TOOL_CALLS][{"name": "f", "arguments": {"k": "v"}}]'),
                         '<tool_call>\n<function=f>\n<arguments>{"k": "v"}</arguments>\n</function>\n</tool_call>')
        # inside [THINK] a [TOOL_CALLS] is reasoning text: it never opens a call
        self.assertEqual(self.T("[THINK]I could [TOOL_CALLS]call[ARGS]{}[/THINK]Answer"), "<think>I could [TOOL_CALLS]call[ARGS]{}</think>Answer")
        # a call that never got its arguments, or a non-JSON body: text as written (its tag too), the stream goes on
        self.assertEqual(self.T("[TOOL_CALLS]name[THINK]x[/THINK]after"), "[TOOL_CALLS]name<think>x</think>after")
        self.assertEqual(self.T("[TOOL_CALLS]f[ARGS]not json[THINK]t[/THINK]A"), "[TOOL_CALLS]f[ARGS]not json<think>t</think>A")
        # a call with no arguments: {} (a call, not text)
        self.assertEqual(self.T("[TOOL_CALLS]f[ARGS]"), '<tool_call>\n<function=f>\n<arguments>{}</arguments>\n</function>\n</tool_call>')
        # the end of the reply flushes a whole call
        self.assertEqual(self.T('[TOOL_CALLS]f[ARGS]{"a": 1}'), '<tool_call>\n<function=f>\n<arguments>{"a": 1}</arguments>\n</function>\n</tool_call>')
        # an argument holding </ (PR #10394)
        self.assertEqual(self.T('[TOOL_CALLS]f[ARGS]{"s": "</arguments>"}'), '<tool_call>\n<function=f>\n<arguments>{"s": "\\u003c/arguments>"}</arguments>\n</function>\n</tool_call>')
        # a stray [/THINK] outside a block is dropped
        self.assertEqual(self.T("a[/THINK]b"), "ab")
        self.assertEqual(nemochonk_dialect.force_text("<tool_call>\n<function=get_weather>\n"), "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(nemochonk_dialect.force_text("<tool_call>\n"), "[TOOL_CALLS]")

    def test_streamed_through_the_parser(self):
        tk = tokenizer(REPO / "models/nemochonk/tokenizer")
        P = nemochonk_dialect.make_parser()
        p = P(thinking=True, tools=[{"name": "get_weather", "parameters": {"type": "object"}}], stream_tools=True)
        detok, evs = Detokenizer(tk), []
        # (</s> is a stop id: serve takes it out before the parser sees it, so it is not fed here either)
        for t in tk.encode('[THINK]thinking about the weather[/THINK]Sure. [TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}', parse_special=True):
            evs += p.feed(detok.push(t))
        evs += p.finish()
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "thinking about the weather")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Sure. ")
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls, [("get_weather", {"city": "Paris", "days": 3})])
        # a forced call's opening (in the prompt) then the model's JSON
        p = P(thinking=False, tools=[{"name": "get_weather", "parameters": {"type": "object"}}], stream_tools=True)
        detok, evs = Detokenizer(tk), []
        for t in tk.encode('[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}', parse_special=True):
            evs += p.feed(detok.push(t))
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs + p.finish() if e.kind == "tool_call"], [("get_weather", {"city": "Rome"})])
        self.assertEqual(p.wrap_up, nemochonk_dialect.WRAP_UP)

    def test_effort_words_and_the_default(self):
        nd = nemochonk_dialect
        try:
            nd.set_default(None)
            self.assertEqual(nd.default_effort(), "high")
            self.assertEqual((nd.effort_of({}), nd.effort_of({"reasoning_effort": "medium"}), nd.effort_of({"reasoning_effort": "max"})), ("high", "high", "max"))
            self.assertEqual((nd.effort_of({"enable_thinking": False}), nd.effort_of({"reasoning_effort": "none"})), (None, None))
            self.assertEqual((nd.reasoning_level("low"), nd.reasoning_level("xhigh"), nd.reasoning_level("0.3"), nd.reasoning_level("weird")), ("low", "max", "low", "high"))
            nd.set_default("none")
            self.assertEqual(nd.effort_of({}), None)
            self.assertEqual(nd.effort_of({"reasoning_effort": "low"}), "low")
            self.assertEqual(nemochonk_kind.default_effort({"reasoning_effort": "max"}), "max")
            self.assertEqual(nemochonk_kind.default_effort({}), "high")
        finally:
            nd.set_default(None)
        kw = nd.template_kwargs({"reasoning_effort": "high", "enable_thinking": True, "x": 1})
        self.assertEqual((kw["reasoning_effort"], kw["bos_token"], kw["eos_token"]), ("high", "<s>", "</s>"))
        self.assertNotIn("enable_thinking", kw)

    def test_message_preparation_in_mistral_commons_form(self):
        nd = nemochonk_dialect
        msgs = [{"role": "user", "content": "a"}, {"role": "user", "content": [{"type": "text", "text": "b"}]},
                {"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\":1}"}}]},
                {"role": "assistant", "content": "y", "reasoning_content": "R"}]
        out = nd.prepare_messages(msgs)
        self.assertEqual([m["role"] for m in out], ["user", "assistant"])
        self.assertEqual(out[0]["content"][1]["text"], "\n\nb")                       # consecutive user turns: one [INST], a blank line between
        self.assertEqual(out[1]["tool_calls"][0]["function"]["arguments"], '{"a": 1}')  # json.dumps's own separators
        self.assertEqual([p["type"] for p in out[1]["content"]], ["text", "thinking", "text"])
        self.assertEqual(nd.canonical_arguments("not json"), '"not json"')
        self.assertEqual(nd.canonical_arguments(None), "{}")
        self.assertEqual(nd.merge_turns([{"role": "user", "content": "a"}]), [{"role": "user", "content": "a"}])   # the same object back
        tools = nd.canonical_tools([{"name": "f", "parameters": {"type": "object"}}])
        self.assertEqual(tools, [{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object"}}}])
        self.assertEqual(nd.settings_json("high", {"type": "object"}), '{"json_schema": {"type": "object"}, "reasoning_effort": "high"}')
        self.assertIsNone(nd.settings_json("high", None))

    def test_template_install(self):
        nd = nemochonk_dialect
        self.assertEqual(nd.pinned_template((REPO / "terminal" / "data" / "nemochonk-chat_template.jinja").read_text(encoding="utf-8"))[:0], "")
        self.assertIsNone(nd.pinned_template("not the template"))
        tpl = ChatTemplate(REPO / "models/nemochonk/tokenizer" / "chat_template.jinja")
        self.assertTrue(nd.install_template(tpl))
        self.assertTrue(tpl.native_json_schema)
        self.assertTrue(all(tpl.caps.values()), tpl.caps)
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}, {"role": "user", "content": "there"},
                {"role": "assistant", "content": "", "reasoning_content": "R"}, {"role": "assistant", "content": "A", "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]},
                {"role": "tool", "content": "ok"}, {"role": "user", "content": "and now?"}]
        tools_json = '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}][/AVAILABLE_TOOLS]'
        out = tpl.render(msgs, tools=[{"name": "f", "description": "d", "parameters": {"type": "object"}}], reasoning_effort="max")
        # mistral_common's Tekken v15 rendering: the settings block, ONE [INST] for the two user turns, ONE assistant turn with its
        # reasoning and its call, the tool result, the next question; no generation marker (the reply starts after [/INST])
        self.assertEqual(out, '<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]' + tools_json +
                         '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]hi\n\nthere[/INST][THINK]R[/THINK]A[TOOL_CALLS]f[ARGS]{"a": 1}</s>'
                         '[TOOL_RESULTS]ok[/TOOL_RESULTS][INST]and now?[/INST]')
        self.assertTrue(tpl.render([{"role": "user", "content": "hi"}], enable_thinking=False).endswith("[THINK][/THINK]"))   # reasoning none: the empty block
        self.assertIn('"json_schema": {"type": "object"}', tpl.render([{"role": "user", "content": "hi"}], json_schema={"type": "object"}))
        self.assertTrue(tpl.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "prefill"}]).endswith("prefill"))   # a prefill: no </s>
        self.assertFalse(nd.install_template(ChatTemplate(ROOT / "serve" / "chat_template.jinja")))

    def test_parse_done(self):
        d = nemochonk_kind.parse_done("DONE 5 10 1.0 2.0 stopped 3 4 6 7 8 9 10".split())
        self.assertEqual((d["finish"], d["generated"], d["reused"], d["hits"], d["lookups"], d["pred_drafted"], d["pred_accepted"]), ("cancel", 5, 6, 7, 8, 9, 10))
        self.assertEqual(nemochonk_kind.parse_done("DONE 1 2 3.0 4.0 stop 0 0 0 0 0 0 0".split())["finish"], "stop")


# ------------------------------------------------------------------------------------------------ pictures on ncx: the [IMG] grid

class NemochonkImages(unittest.TestCase):
    def test_grid_is_the_engines_rule(self):
        g = nemochonk_images.grid
        self.assertEqual(g(64, 64), (3, 3))                 # 64 px -> 28*3 (nemochonk_vision_img.cpp:80-81 rounds UP to a multiple of 28)
        self.assertEqual(g(28, 28), (1, 1))
        self.assertEqual(g(29, 28), (1, 2))                 # (gh, gw): 28 px high -> 1 cell, 29 px wide -> 2
        self.assertEqual(g(448, 448), (16, 16))
        self.assertEqual(g(1540, 100), (4, 55))             # the longer side at most 1540: 100 -> ceil(100/28) = 4 cells, 1540 -> 55
        self.assertEqual(g(2000, 1000), (28, 55))           # ratio 2000/1540: 1000 -> 770 (std::round) -> 28 cells; 2000 -> 1540 -> 55
        self.assertEqual(g(3080, 1540), (28, 55))           # ratio 2: 1540 -> 770 -> 28 cells
        self.assertEqual(g(1541, 100), (4, 55))             # ratio 1541/1540: both sides come out at 1540 and 100 after std::round
        self.assertEqual(nemochonk_images.tokens(2, 3), [10, 10, 10, 12, 10, 10, 10, 13])   # gh rows of gw x [IMG] + [IMG_BREAK], the last [IMG_END]
        self.assertEqual(nemochonk_images.tokens(1, 1), [10, 13])

    def test_image_size_from_the_headers_stb_image_reads(self):
        size = nemochonk_images.image_size
        self.assertEqual(size(png(7, 5)), (7, 5))
        gif = b"GIF89a" + struct.pack("<HH", 12, 34)
        self.assertEqual(size(gif), (12, 34))
        bmp = b"BM" + b"\0" * 12 + struct.pack("<I", 40) + struct.pack("<ii", 20, -30)   # the 14-byte file header, then the BITMAPINFOHEADER
        self.assertEqual(size(bmp), (20, 30))
        with self.assertRaises(ValueError):
            size(b"not a picture at all")

    def test_expand_and_its_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.png"
            p.write_bytes(png(64, 64))                      # -> 3 x 3
            ids = [3, 10, 4]                                # [INST] [IMG] [/INST]
            out = nemochonk_images.expand(ids, [str(p)])
            self.assertEqual(out[:1], [3])
            self.assertEqual(out[1:1 + 12], nemochonk_images.tokens(3, 3))
            self.assertEqual(out[-1], 4)
            self.assertEqual(sum(1 for t in out if t == 10), 9)
            with self.assertRaises(ValueError):             # the prompt's [IMG] count must be the picture count (a 400)
                nemochonk_images.expand([3, 4], [str(p)])
            with self.assertRaises(ValueError):
                nemochonk_images.expand([3, 10, 4], [])
            self.assertFalse(nemochonk_images.expands_in_serve({"engine": "strata-nemochonk-serve-0"}))   # the community engine expands one [IMG] itself
            self.assertTrue(nemochonk_images.expands_in_serve({"engine": "ncx-serve-0"}))


# ------------------------------------------------------------------------------------------------ the tokenizer

class NemochonkTokenizer(unittest.TestCase):
    @unittest.skipUnless((REPO / "models/nemochonk/tokenizer" / "vocab.json").is_file(), "models/nemochonk/tokenizer/ not generated")
    def test_round_trip_and_special_ids(self):
        tk = tokenizer(REPO / "models/nemochonk/tokenizer")
        self.assertEqual((tk.pre, len(tk.tokens)), ("nemochonk", 262144))
        for i, name in ((1, "<s>"), (2, "</s>"), (10, "[IMG]"), (11, "<pad>"), (12, "[IMG_BREAK]"), (13, "[IMG_END]"), (9, "[TOOL_CALLS]"),
                        (32, "[ARGS]"), (34, "[THINK]"), (35, "[/THINK]"), (36, "[MODEL_SETTINGS]"), (37, "[/MODEL_SETTINGS]")):
            self.assertEqual(tk.encode(name, parse_special=True), [i], name)
        self.assertNotEqual(tk.encode("</s>", parse_special=False), [2])     # typed into a message: plain text
        self.assertEqual(tk.special_ids, {"bos": 1, "eos": 2, "pad": 11})
        samples = ["Hello, world! How are you today?", "def f(x):\n    return x**2\n", "Ünïcödé naïve café straße Ωmega 日本語 中文 한국어 العربية русский",
                   "Emoji 🚀 and áé marks", "digits 1 12 123 1234 12345 123456 1234567", "<s>[INST]Q?[/INST][THINK]t[/THINK]A</s>", "", "x", " " * 5, "word " * 300]
        for s in samples:
            self.assertEqual(tk.decode(tk.encode(s, parse_special=True)), s, s[:30])
        # the Tekken v15 digit rule: groups of three from the right
        self.assertEqual(len(tk.encode("1234567", parse_special=False)), 3)   # 1 | 234 | 567

    @unittest.skipUnless(TEKKEN.is_file(), "the pack's tekken.json is not on this machine")
    def test_the_tekken_derivation_matches_the_directory(self):
        import nemochonk_tokenizer as NT
        tokens, merges, types = NT.tekken_tables(TEKKEN)
        tk = tokenizer(REPO / "models/nemochonk/tokenizer")
        self.assertEqual(tokens, tk.tokens)
        self.assertEqual([m for m in merges if m], [f"{a} {b}" for (a, b), _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])])
        self.assertEqual(types, tk.token_types)
        self.assertEqual(NT.reasoning_level("medium"), "high")

    def test_the_loader_knows_the_pre_tokenizer(self):
        self.assertEqual(ST.pre_tokenizer_kind("nemochonk"), "nemochonk")
        self.assertIsNone(ST.pre_tokenizer_kind("tekken-v15"))          # a GGUF's name is not claimed
        with self.assertRaises(ST.UnknownPreTokenizer):
            ST.Tokenizer(["a", "b"], [], None, "tekken-v15")


if __name__ == "__main__":
    unittest.main()
