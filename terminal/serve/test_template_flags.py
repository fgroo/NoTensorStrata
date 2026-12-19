"""serve/test_template_flags.py - a request's chat_template_kwargs reach the template on every API (mock engine, no GPU).

chat_template_kwargs is the vLLM / llama.cpp convention: the object's keys are the chat template's own flags.  19.12.: the frontends
kept the three thinking-level keys and dropped every other one without a word (the Anthropic and Responses routes never read the
object), so a request's `terse: false` never reached the Qwen4 Sharp template: its terseness block sat on every system prompt and
prompt_tokens did not move (AGENT-COORDINATION 19.12. 04:38).  Now every key but the level's is forwarded as given and the template
decides - a name it does not know is inert, a wrong type is its own 400.

    python -m unittest serve.test_template_flags -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import RESERVED_TEMPLATE_KWARGS, ChatTemplate, anthropic_to_messages, openai_to_messages, template_flags  # noqa: E402
from serve.responses import ResponsesError, template_kwargs  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MSG = [{"role": "user", "content": "hello"}]
TERSE = "Answer directly, after thinking."          # the first sentence of the Sharp terseness block (chat_template_qwen4_sharp.jinja)


class TemplateFlagsInTheFrontends(unittest.TestCase):
    """The kwargs the three frontends build, without a server."""

    def test_openai_forwards_the_templates_own_flags(self):
        _, _, kw = openai_to_messages({"messages": MSG, "chat_template_kwargs": {"terse": False, "preserve_thinking": False}})
        self.assertEqual(kw, {"terse": False, "preserve_thinking": False})
        # a flag survives the thinking-off reset: enable_thinking: false drops the level, not the flags (it wiped everything read before it)
        _, _, kw = openai_to_messages({"messages": MSG, "reasoning_effort": "low",
                                       "chat_template_kwargs": {"terse": False, "enable_thinking": False}})
        self.assertEqual(kw, {"enable_thinking": False, "terse": False})
        _, _, kw = openai_to_messages({"messages": MSG, "chat_template_kwargs": {"enable_thinking": False, "terse": False}})
        self.assertEqual(kw, {"enable_thinking": False, "terse": False})

    def test_openai_still_translates_the_level_keys(self):
        """The three translated names keep their meaning (test_effort_paths pins the levels they render); a flag beside them rides along."""
        for ctk, want in (({"reasoning_effort": "low"}, {"reasoning_effort": "low"}),
                          ({"thinking_mode": "low"}, {"reasoning_effort": "low"}),
                          ({"enable_thinking": True}, {}),
                          ({"enable_thinking": False, "reasoning_effort": "low"}, {"enable_thinking": False}),
                          ({"enable_thinking": True, "reasoning_effort": "low", "terse": False}, {"reasoning_effort": "low", "terse": False})):
            with self.subTest(chat_template_kwargs=ctk):
                _, _, kw = openai_to_messages({"messages": MSG, "chat_template_kwargs": ctk})
                self.assertEqual(kw, want)

    def test_anthropic_forwards_the_flags_and_reads_its_own_level_fields(self):
        body = {"messages": MSG, "max_tokens": 8, "chat_template_kwargs": {"terse": False}}
        # think_unasked=True: the config's "anthropic_thinking": "model" - nothing asked, so the level kwargs stay empty and only the flag is left
        self.assertEqual(anthropic_to_messages(body, True)[2], {"terse": False})
        # the level keys in the object are the chat route's spelling: here thinking / output_config decide, as before
        body = {"messages": MSG, "max_tokens": 8, "output_config": {"effort": "low"},
                "chat_template_kwargs": {"terse": False, "reasoning_effort": "high", "enable_thinking": False}}
        self.assertEqual(anthropic_to_messages(body, True)[2], {"reasoning_effort": "low", "terse": False})

    def test_responses_forwards_the_flags(self):
        self.assertEqual(template_kwargs({"input": "hello", "chat_template_kwargs": {"terse": False}}, {}), {"terse": False})
        self.assertEqual(template_kwargs({"input": "hello", "reasoning": {"effort": "low"}, "chat_template_kwargs": {"terse": False}}, {}),
                         {"reasoning_effort": "low", "terse": False})
        # the level keys in the object stay reasoning.effort's business here (the shared level fills in, as before)
        self.assertEqual(template_kwargs({"input": "hello", "chat_template_kwargs": {"reasoning_effort": "high"}}, {"reasoning_effort": "low"}),
                         {"reasoning_effort": "low"})

    def test_a_reserved_name_is_refused_naming_the_key(self):
        """render()'s own parameters and the template's globals: a request must not set them (a passed variable shadows the
        template's raise_exception validator).  A 400 on every route, never a silent drop."""
        for k in sorted(RESERVED_TEMPLATE_KWARGS):
            with self.subTest(key=k):
                for call in (lambda: openai_to_messages({"messages": MSG, "chat_template_kwargs": {k: 1}}),
                             lambda: anthropic_to_messages({"messages": MSG, "max_tokens": 8, "chat_template_kwargs": {k: 1}}, False)):
                    with self.assertRaises(ValueError) as cm:
                        call()
                    self.assertIn(f"chat_template_kwargs.{k}", str(cm.exception))
                with self.assertRaises(ResponsesError) as cm:
                    template_kwargs({"input": "hello", "chat_template_kwargs": {k: 1}}, {})
                self.assertEqual(cm.exception.param, "chat_template_kwargs")
                self.assertIn(f"chat_template_kwargs.{k}", str(cm.exception))

    def test_a_truthy_non_object_is_refused_on_every_route(self):
        """The chat route's 400 (test_server.ChatTemplateKwargsShape) on the other two as well: the object is read everywhere now,
        so a wrong-typed one is named everywhere; falsy values stay ignored, as before."""
        for bad in ("x", 5, [1]):
            with self.subTest(chat_template_kwargs=bad):
                for call in (lambda: openai_to_messages({"messages": MSG, "chat_template_kwargs": bad}),
                             lambda: anthropic_to_messages({"messages": MSG, "max_tokens": 8, "chat_template_kwargs": bad}, False),
                             lambda: template_flags({"chat_template_kwargs": bad})):
                    with self.assertRaises(ValueError) as cm:
                        call()
                    self.assertIn("chat_template_kwargs", str(cm.exception))
                with self.assertRaises(ResponsesError) as cm:
                    template_kwargs({"input": "hello", "chat_template_kwargs": bad}, {})
                self.assertEqual(cm.exception.param, "chat_template_kwargs")
        for falsy in (None, {}, [], "", 0, False):
            with self.subTest(chat_template_kwargs=falsy):
                self.assertEqual(template_flags({"chat_template_kwargs": falsy}), {})


class TemplateFlagsReachThePrompt(unittest.TestCase):
    """End to end on the Qwen4 Sharp template: the request's terse reaches the rendered prompt on the three APIs, under the server's
    own default (server.py sets chat_template_defaults.terse from sharp_terse: on for a base Qwen4)."""
    SYSTEM = "You are brief."
    BODIES = (("/v1/chat/completions", {"messages": [{"role": "system", "content": SYSTEM}] + MSG}),
              ("/v1/messages", {"system": SYSTEM, "messages": MSG, "max_tokens": 8}),
              ("/v1/responses", {"instructions": SYSTEM, "input": "hello"}))

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>\nhm\n</think>\n\nok", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template_qwen4_sharp.jinja"))
        cls.svc.chat_template_defaults = {"terse": True}
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.config_effort = None
        self.svc.shared = {}

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        self.engine.last_prompt = []
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def prompt(self, path, body):
        """(the rendered prompt, its token count) of a 200 answer; the token count is the engine's own, the same on every API."""
        status, b = self.post(path, body)
        self.assertEqual(status, 200, (path, body, b))
        return self.tok.decode(self.engine.last_prompt), len(self.engine.last_prompt)

    def test_terse_off_reaches_the_prompt_on_every_api(self):
        self.assertTrue(getattr(self.svc.template, "_supports_terse", False))    # the template has the block
        for path, body in self.BODIES:
            with self.subTest(path=path):
                on, on_tokens = self.prompt(path, body)
                self.assertIn(TERSE, on)                              # the default: the block is on
                off, off_tokens = self.prompt(path, {**body, "chat_template_kwargs": {"terse": False}})
                self.assertNotIn(TERSE, off)                           # the request turned it off
                self.assertIn(self.SYSTEM, off)                        # the system message itself stays
                self.assertLess(off_tokens, on_tokens)                 # the live symptom: prompt_tokens did not move
                self.assertLess(len(off), len(on))

    def test_a_request_flag_beats_the_configured_default_both_ways(self):
        path, body = self.BODIES[0]
        self.svc.chat_template_defaults = {"terse": False}            # sharp_terse: false in the config
        try:
            on, _ = self.prompt(path, {**body, "chat_template_kwargs": {"terse": True}})
            self.assertIn(TERSE, on)
            off, _ = self.prompt(path, body)
            self.assertNotIn(TERSE, off)
        finally:
            self.svc.chat_template_defaults = {"terse": True}

    def test_a_wrong_typed_flag_is_the_templates_own_400(self):
        """No silent drop: the Sharp template refuses a terse that is not true / false / none, and the message is its own."""
        for path, body in self.BODIES:
            with self.subTest(path=path):
                status, b = self.post(path, {**body, "chat_template_kwargs": {"terse": "false"}})
                self.assertEqual(status, 400, b)
                self.assertIn("Unexpected terse false", b["error"]["message"])
                self.assertIn("Expected true, false or none", b["error"]["message"])

    def test_a_reserved_name_is_a_400_on_every_api(self):
        for path, body in self.BODIES:
            with self.subTest(path=path):
                status, b = self.post(path, {**body, "chat_template_kwargs": {"raise_exception": "x"}})
                self.assertEqual(status, 400, b)
                self.assertIn("chat_template_kwargs.raise_exception", b["error"]["message"])


if __name__ == "__main__":
    unittest.main()
