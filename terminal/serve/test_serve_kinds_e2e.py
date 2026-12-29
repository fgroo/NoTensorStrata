"""`strata serve` on a Muse Glimmer 1.5 and a NemoChonk-Nano-95B-A7B run config, end to end, against tools/serve_kinds_fake_engine.py (which
speaks each engine's `--serve` line protocol as its source does: glimmer_main.cpp, nemochonk_serve.inc): the real serve/server.py process, the real
tokenizer directories of the tree (models/glimmer15/tokenizer/, models/nemochonk/tokenizer/) and the models' real chat templates, over HTTP on a free
127.0.0.1:29xxx port.  CPU only: no engine binary, no graphics card.  What the real engine adds is the token ids; everything on this side of
the pipe is the product.

    python -m pytest serve/test_serve_kinds_e2e.py
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # terminal/
REPO = Path(__file__).resolve().parents[2]            # the repository root: the tokenizer directories live there
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_tokenizer as ST  # noqa: E402
from serve import glimmer_kind, nemochonk_dialect, nemochonk_images, nemochonk_kind  # noqa: E402

SERVER = ROOT / "serve" / "server.py"
FAKE = ROOT / "tools" / "serve_kinds_fake_engine.py"


def tokenizer(directory: Path):
    """The directory as serve's own loader builds it (serve/server.py, the vocab.json branch)."""
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m for m in (directory / "merges.txt").read_text(encoding="utf-8").split("\n") if m]
    types = json.loads((directory / "token_type.json").read_text())
    cfg = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)


def free_port() -> int:
    """A free high loopback port (29xxx): never the production serve's (23420 / 23430 / 23440)."""
    for port in range(29000, 30000):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port in 29000..29999")


def clean_env(state: Path) -> dict:
    """The server's environment for a test run: the per-user state (the release-notice stamp under ~/.notensor, the launch records under
    ~/.local/state) redirected to scratch, so this run never touches the person's real state nor the live serve's engines."""
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "STRATA_NO_PRESET": "1", "STRATA_KEEP_LEFTOVERS": "1", "STRATA_LASTRUN": "0",
                "NOTENSOR_UPDATE_ALERT": "0", "NOTENSOR_STATE_DIR": str(state / "notensor"), "XDG_STATE_HOME": str(state / "xdg")})
    return env


def png(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (200, 100, 50)).save(out, format="PNG")
    return out.getvalue()


PNG_64 = base64.b64encode(png(64, 64)).decode("ascii")       # -> a 3 x 3 merged grid on ncx (12 prompt tokens), one <|patch|> on glimmer


class KindServe:
    """Shared by the two kinds (a mixin, not a TestCase: pytest collects only the concrete classes): they differ in their config, their
    spellings and their sampler words."""
    KIND = ""                     # "glimmer" | "nemochonk"
    EXE = ""
    FAMILY = ""
    TOKENIZER = None
    MODEL_NAME = ""
    CONTEXT = 0
    CARD_KEYS = {}                # the GEN keys a request that names nothing gets (the card's sampling)
    EOS = 0
    PICTURE_ARGS = []

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.state = cls.dir / "state"
        cls.state.mkdir()
        cls.tk = tokenizer(cls.TOKENIZER)
        cls.script = cls.dir / "script.json"
        cls.record = cls.dir / "gens.txt"
        cls.cfg_path = cls.dir / f"strata-{cls.KIND}-test.json"
        cls.port = free_port()
        cls.write_cfg(with_pictures=True)
        cls.proc = None

    @classmethod
    def model_args(cls, with_pictures: bool) -> list:
        raise NotImplementedError

    @classmethod
    def write_cfg(cls, with_pictures: bool) -> None:
        d = cls.dir
        exe = d / cls.EXE
        # the stand-in reads its kind from the program's name (sys.argv[0]'s base), as the launcher's contract names the engines: runpy would
        # overwrite argv[0], so main() is called with the name in front
        exe.write_text(f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(FAKE.parent)!r})\nimport serve_kinds_fake_engine as m\n"
                       f"sys.exit(m.main([{str(exe)!r}] + sys.argv[1:]))\n")
        exe.chmod(0o700)
        cfg = {"family": cls.FAMILY, "exe": str(exe), "args": cls.model_args(with_pictures) + ["--script", str(cls.script), "--record", str(cls.record)],
               "cwd": str(d), "tokenizer": str(cls.TOKENIZER), "model_name": cls.MODEL_NAME, "log": str(d / "engine.log"), "backend": "hip", "env": {}}
        cls.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        cls.cfg = cfg

    @classmethod
    def tearDownClass(cls):
        cls.stop()
        cls.tmp.cleanup()

    @classmethod
    def stop(cls):
        if cls.proc is not None and cls.proc.poll() is None:    # by PID (the Popen handle), never a pattern
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=30)
        cls.out = ""
        if cls.proc is not None:
            try:
                cls.out = cls.proc.stdout.read() or ""
            except (OSError, ValueError):
                pass
        cls.proc = None

    def ids_of(self, text: str) -> list[int]:
        return self.tk.encode(text, parse_special=True)

    def start(self, answers: list[list[int]], with_pictures: bool = True, env_extra: dict | None = None):
        type(self).stop()
        self.script.write_text(json.dumps(answers), encoding="utf-8")
        self.record.write_text("", encoding="utf-8")
        type(self).write_cfg(with_pictures)
        env = clean_env(self.state)
        env.update(env_extra or {})
        type(self).proc = subprocess.Popen([sys.executable, str(SERVER), "--engine", "strata", "--config", str(self.cfg_path),
                                            "--host", "127.0.0.1", "--port", str(self.port)],
                                           cwd=str(self.dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                           encoding="utf-8", errors="replace")
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.proc.poll() is not None:
                self.fail("serve exited with %s: %s" % (self.proc.returncode, (self.proc.stdout.read() or "")[-3000:]))
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
                c.request("GET", "/health")
                r = c.getresponse()
                r.read()
                c.close()
                if r.status == 200:
                    return
            except OSError:
                pass
            time.sleep(0.3)
        self.fail("serve did not answer /health within 180 s")

    def call(self, path: str, body: dict, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        data = r.read().decode("utf-8")
        c.close()
        return r.status, data

    def get(self, path: str):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read().decode("utf-8")
        c.close()
        return r.status, data

    def stream(self, body: dict) -> list[dict]:
        """The SSE events of a streaming chat request, as the JSON objects they carry (the [DONE] line excluded)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}), {"Content-Type": "application/json"})
        r = c.getresponse()
        events = []
        for raw in r.read().decode("utf-8").splitlines():
            if raw.startswith("data: ") and raw != "data: [DONE]":
                events.append(json.loads(raw[6:]))
        c.close()
        return events

    def gens(self) -> list[str]:
        return [x for x in self.record.read_text(encoding="utf-8").splitlines() if x.strip()]

    def last_gen(self) -> tuple[dict, list[int], str]:
        """(keys, prompt ids, raw line) of the last GEN the engine got."""
        line = [x for x in self.gens() if x.startswith("GEN ")][-1]
        f = line.split()
        keys = {}
        for tok in f[2:-1]:
            k, eq, v = tok.partition("=")
            keys.setdefault(k, []).append(v)
        return {k: (v[0] if len(v) == 1 else v) for k, v in keys.items()}, [int(x) for x in f[-1].split(",")], line

    def notes(self) -> list[str]:
        return [x for x in self.gens() if x.startswith("# fake-")]

    # ------------------------------------------------------------------ shared
    def test_models_and_health(self):
        self.start([self.ids_of("ok") + [self.EOS]])
        status, data = self.get("/v1/models")
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["data"][0]["id"], self.MODEL_NAME)
        status, data = self.get("/health")
        self.assertEqual(status, 200, data)
        h = json.loads(data)
        self.assertEqual(h["model"], self.MODEL_NAME)
        self.assertTrue(h["loaded"])
        self.assertEqual(h["max_context"], self.CONTEXT)             # READY <ctx> stop
        self.assertTrue(h["images"], h)                                # INFO images=1 -> has_vision()
        self.assertEqual(h["family"], self.FAMILY)
        # the start line the engine got: --serve first, the config's own flags and nothing of Flash-Next's
        log = (self.dir / "engine.log").read_text(encoding="utf-8")
        self.assertIn("engine started:", log)
        self.assertNotIn("--draft-conf", log)
        self.assertNotIn("--max-context", log.split("engine started:")[1].split("\n")[0])   # (glimmer's capacity is its own flag)

    def test_a_chat_answer_and_its_prompt(self):
        answer = "Hello there." if self.KIND == "glimmer" else "Hello there."
        self.start([self.ids_of(answer + self.END_TEXT)])
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "messages": [
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi to Zürich."}], "max_tokens": 50})
        self.assertEqual(status, 200, data)
        msg = json.loads(data)["choices"][0]
        self.assertEqual(msg["message"]["content"], answer)
        self.assertEqual(msg["finish_reason"], "stop")
        keys, ids, line = self.last_gen()
        prompt = self.tk.decode(ids)
        # the prompt is the model's own template with the texts in it, and the engine got the card's sampling where the request said nothing
        self.assertIn("Be brief.", prompt)
        self.assertIn("Say hi to Zürich.", prompt)
        self.assert_prompt_shape(prompt)
        self.assertEqual({k: v for k, v in keys.items() if k != "image"}, self.CARD_KEYS, line)
        self.assertEqual(json.loads(data)["usage"]["prompt_tokens"], len(ids))
        self.assertIn("images=0", self.notes()[-1], self.notes())          # no picture in this request

    def assert_prompt_shape(self, prompt: str) -> None:
        raise NotImplementedError

    def test_streaming_answer(self):
        self.start([self.ids_of("Hi." + self.END_TEXT)])
        events = self.stream({"model": self.MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20})
        text = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
        self.assertEqual(text, "Hi.")
        last = [e for e in events if e.get("choices")][-1]["choices"][0]
        self.assertEqual(last["finish_reason"], "stop")
        self.assertTrue(any(e.get("usage") for e in events), events[-1])

    def test_explicit_sampling_and_effort(self):
        self.start([self.ids_of("ok" + self.END_TEXT)])
        body = {"model": self.MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "temperature": 0.3, "top_p": 0.8,
                "top_k": 7, "min_p": 0.02, "seed": 5, "reasoning_effort": "low"}
        status, data = self.call("/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        keys, ids, line = self.last_gen()
        self.assertEqual((keys["temperature"], keys["top_p"], keys["top_k"], keys["min_p"], keys["seed"]), ("0.3", "0.8", "7", "0.02", "5"), line)
        prompt = self.tk.decode(ids)
        self.assert_effort_in_prompt(prompt, "low")
        # OpenAI's "high" is the template's own high (serve.frontend's Qwen table would have made it xhigh / max)
        status, data = self.call("/v1/chat/completions", {**body, "reasoning_effort": "high", "temperature": 0})
        self.assertEqual(status, 200, data)
        keys, ids, line = self.last_gen()
        self.assertNotIn("temperature", keys, line)            # temperature 0 is greedy: no key (both engines' default)
        self.assert_effort_in_prompt(self.tk.decode(ids), "high")
        # top_k 0 is "every candidate" for these engines (not Strata's cap of 64)
        status, data = self.call("/v1/chat/completions", {**body, "top_k": 0})
        keys, _, line = self.last_gen()
        self.assertEqual(keys["top_k"], "0", line)

    def assert_effort_in_prompt(self, prompt: str, level: str) -> None:
        raise NotImplementedError

    def test_reasoning_and_a_tool_call(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                                     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
        self.start([self.ids_of(self.reasoning_answer("Let me think.", "Hello there.")),
                    self.ids_of(self.tool_call_answer("get_weather", {"city": "Paris", "days": 3}))])
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100})
        self.assertEqual(status, 200, data)
        m = json.loads(data)["choices"][0]["message"]
        self.assertEqual(m["content"], "Hello there.")
        self.assertEqual(m["reasoning_content"], "Let me think.")
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "messages": [{"role": "user", "content": "weather in Paris?"}],
                                                         "tools": tools, "tool_choice": "auto", "max_tokens": 200})
        self.assertEqual(status, 200, data)
        choice = json.loads(data)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls", data)
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Paris", "days": 3}, data)
        # the tools reached the template in the model's own spelling
        _, ids, _ = self.last_gen()
        self.assert_tools_in_prompt(self.tk.decode(ids))

    def reasoning_answer(self, think: str, text: str) -> str:
        raise NotImplementedError

    def tool_call_answer(self, name: str, args: dict) -> str:
        raise NotImplementedError

    def assert_tools_in_prompt(self, prompt: str) -> None:
        raise NotImplementedError

    def test_forced_call_opens_in_the_prompt(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        self.start([self.ids_of(self.forced_call_rest("get_weather", {"city": "Rome"}))])
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "messages": [{"role": "user", "content": "weather in Rome?"}],
                                                         "tools": tools, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 200})
        self.assertEqual(status, 200, data)
        choice = json.loads(data)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls", data)
        self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Rome"}, data)
        _, ids, _ = self.last_gen()
        self.assertTrue(self.tk.decode(ids).endswith(self.forced_opening("get_weather")), self.tk.decode(ids)[-200:])

    def forced_call_rest(self, name: str, args: dict) -> str:
        raise NotImplementedError

    def forced_opening(self, name: str) -> str:
        raise NotImplementedError

    def test_refused_features(self):
        self.start([self.ids_of("ok" + self.END_TEXT)])
        for body in ({"logprobs": True, "top_logprobs": 3}, {"logit_bias": {"123": 10}}, {"repetition_penalty": 1.2},
                     {"frequency_penalty": 0.5}, {"presence_penalty": 0.5}):
            status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
                                                              "max_tokens": 10, **body})
            self.assertEqual(status, 400, (body, data))
            self.assertIn("not supported", data, data)
        # neutral penalties pass (they are the engines' own "off")
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
                                                          "max_tokens": 10, "repetition_penalty": 1.0, "frequency_penalty": 0, "presence_penalty": 0})
        self.assertEqual(status, 200, data)

    def test_a_picture(self):
        answer = "I see an orange square." if self.KIND == "glimmer" else "I see an orange square."
        self.start([self.ids_of(answer + self.END_TEXT)])
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "max_tokens": 50, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_64}}]}]})
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], answer)
        keys, ids, line = self.last_gen()
        self.assertEqual([keys["image"]] if isinstance(keys["image"], str) else keys["image"], [keys["image"]], line)
        self.assertEqual(len([k for k in line.split()[2:-1] if k.startswith("image=")]), 1, line)   # one picture, one key
        self.assert_picture_in_prompt(ids)
        self.assert_picture_path(keys["image"] if isinstance(keys["image"], str) else keys["image"][0])
        note = self.notes()[-1]
        self.assertIn("images=1", note)
        if self.KIND == "nemochonk":
            self.assertIn("img_tokens=9", note)          # 64 x 64 px -> a 3 x 3 merged grid (nemochonk_vision_img.cpp: 64 -> 28*3)

    def assert_picture_in_prompt(self, ids: list[int]) -> None:
        raise NotImplementedError

    def assert_picture_path(self, value: str) -> None:
        """The `image=` value as the engine reads it (glimmer: the path as written; ncx: percent-decoded)."""
        self.assertTrue(value.startswith("/tmp/strata-"), value)

    def test_without_the_picture_reader(self):
        self.start([self.ids_of("ok" + self.END_TEXT)], with_pictures=False)
        status, data = self.get("/health")
        self.assertFalse(json.loads(data)["images"], data)            # INFO has no images=1
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "max_tokens": 10, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG_64}}]}]})
        self.assertEqual(status, 400, data)
        self.assertIn("does not read pictures", data, data)
        status, data = self.call("/v1/chat/completions", {"model": self.MODEL_NAME, "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, data)


# ------------------------------------------------------------------------------------------------ Muse Glimmer 1.5

class GlimmerServe(KindServe, unittest.TestCase):
    KIND, EXE, FAMILY = "glimmer", "strata-glimmer", "glimmer15"
    TOKENIZER = REPO / "models/glimmer15/tokenizer"
    MODEL_NAME = "muse-glimmer-1.5-int4"
    CONTEXT = 32768
    CARD_KEYS = {"temperature": "1.0", "top_p": "0.95", "top_k": "64"}     # generation_config.json
    EOS, END_TEXT = 200008, "<|eot|>"

    @classmethod
    def model_args(cls, with_pictures: bool):
        d = cls.dir
        for name in ("target.fq4.json", "drafter.fq4.json", "vision.gguf"):
            (d / name).write_bytes(b"x")
        args = ["--model", str(d / "target.fq4.json"), "--draft", str(d / "drafter.fq4.json")]
        if with_pictures:
            args += ["--mmproj", str(d / "vision.gguf")]
        return args + ["--kv", "q4_0", "--capacity", "32768", "--elastic", "1", "--kv-init", "4096"]

    def assert_prompt_shape(self, prompt: str) -> None:
        self.assertTrue(prompt.startswith("<|start|>system<|message|>"), prompt[:80])
        self.assertIn("Reasoning strength: 512.", prompt)                   # the template's default level, xhigh
        self.assertTrue(prompt.endswith("<|start|>user<|message|>Say hi to Zürich.<|eot|><|start|>assistant"), prompt[-120:])
        self.assertNotIn("<|begin_of_text|>", prompt)

    def assert_effort_in_prompt(self, prompt: str, level: str) -> None:
        strength = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}[level]      # chat_template.jinja's reasoning_effort_map
        self.assertIn(f"Reasoning strength: {strength}.", prompt)

    def reasoning_answer(self, think: str, text: str) -> str:
        return f"to=self<|message|>{think}<|eom|><|start|>assistant to=user<|message|>{text}<|eot|>"

    def tool_call_answer(self, name: str, args: dict) -> str:
        params = "".join(f'<atem:parameter name="{k}">{json.dumps(v) if not isinstance(v, str) else v}</atem:parameter>\n' for k, v in args.items())
        return (f"to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{params}</atem:invoke>\n</atem:function_calls><|eot|>")

    def assert_tools_in_prompt(self, prompt: str) -> None:
        self.assertIn('<atem:invoke name="$FUNCTION_NAME">', prompt)
        self.assertIn('{"name": "get_weather", "description": "Weather of a city"', prompt)

    def forced_call_rest(self, name: str, args: dict) -> str:
        params = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in args.items())
        return f"{params}</atem:invoke>\n</atem:function_calls><|eot|>"

    def forced_opening(self, name: str) -> str:
        return f'<|eom|><|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'

    def assert_picture_in_prompt(self, ids: list[int]) -> None:
        # the template writes one <|patch|> (200092) for the picture part, in place; the engine expands it
        self.assertEqual(ids.count(200092), 1)
        prompt = self.tk.decode(ids)
        self.assertIn("What is this?<|patch|><|eot|>", prompt)


# ------------------------------------------------------------------------------------------------ NemoChonk-Nano-95B-A7B

class NemochonkServe(KindServe, unittest.TestCase):
    KIND, EXE, FAMILY = "nemochonk", "strata-nemochonk", "nemochonk"
    TOKENIZER = REPO / "models/nemochonk/tokenizer"
    MODEL_NAME = "nemochonk-ultra"
    CONTEXT = 131072
    CARD_KEYS = {"temperature": "1.0", "min_p": "0.005"}                  # generation_config.json (top_p 1.0 is ncx's own default: not sent)
    EOS, END_TEXT = 2, "</s>"

    @classmethod
    def model_args(cls, with_pictures: bool):
        d = cls.dir
        for name in ("NemoChonk-Nano-95B-A7B-Ultra.strata", "NemoChonk-Nano-95B-A7B-Vision.strata", "NemoChonk-Nano-95B-A7B-DMTP5.strata"):
            (d / name).write_bytes(b"x")
        args = ["--model", str(d / "NemoChonk-Nano-95B-A7B-Ultra.strata"), "--ctx", "131072"]
        if with_pictures:
            args += ["--vision", str(d / "NemoChonk-Nano-95B-A7B-Vision.strata"), "--vision-mode", "cpu"]
        return args + ["--dmtp5", str(d / "NemoChonk-Nano-95B-A7B-DMTP5.strata"), "--ram-gib", "40"]

    def assert_prompt_shape(self, prompt: str) -> None:
        self.assertTrue(prompt.startswith("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                                          "[INST]Say hi to Zürich.[/INST]"), prompt[:160])

    def assert_effort_in_prompt(self, prompt: str, level: str) -> None:
        self.assertIn(f'[MODEL_SETTINGS]{{"reasoning_effort": "{level}"}}[/MODEL_SETTINGS]', prompt)

    def reasoning_answer(self, think: str, text: str) -> str:
        return f"[THINK]{think}[/THINK]{text}</s>"

    def tool_call_answer(self, name: str, args: dict) -> str:
        return f"[TOOL_CALLS]{name}[ARGS]{json.dumps(args)}</s>"

    def assert_tools_in_prompt(self, prompt: str) -> None:
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city"', prompt)

    def forced_call_rest(self, name: str, args: dict) -> str:
        return f"{json.dumps(args)}</s>"

    def forced_opening(self, name: str) -> str:
        return f"[TOOL_CALLS]{name}[ARGS]"

    def assert_picture_in_prompt(self, ids: list[int]) -> None:
        # the template's one [IMG] became the engine's whole grid: 3 rows of 3 x [IMG] + [IMG_BREAK], the last break [IMG_END]
        grid = nemochonk_images.tokens(3, 3)
        self.assertIn("What is this?", self.tk.decode(ids))
        at = ids.index(10)
        self.assertEqual(ids[at:at + len(grid)], grid)
        self.assertEqual(sum(1 for t in ids if t == 10), 9)
        self.assertTrue(self.tk.decode(ids[:at]).endswith("[INST]What is this?"), self.tk.decode(ids[:at])[-40:])   # the picture sits in the user turn, after its text


if __name__ == "__main__":
    unittest.main()
