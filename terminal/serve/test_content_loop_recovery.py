"""CPU-only regression for opt-in content-loop recovery: python -m unittest serve.test_content_loop_recovery."""
import threading
import unittest
from serve.server import (Service, ByteTokenizer, MockEngine, HIGH_EFFORT,
                          content_loop_tail)


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


GOOD = 'A clean plan.\n</think>\nHere is the design, in full:\n\n'


def collapse():
    return GOOD + 'const karts = [];\n' + '.\n' * 30        # the IQ3_XXS answer-phase family


def run_case(enabled, scripts):
    tok = Tokenizer()
    ids = tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
        '<|im_end|>\n<|im_start|>user\nBuild the thing<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n', parse_special=True)
    engine = RecordingEngine(tok, scripts)
    service = Service(engine, tok, None)
    service.answer_room = False
    service.content_loop_recovery = enabled
    events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
    content = "".join(e.text for k, e in events if k == "event" and e.kind == "content")
    return engine, content


class ShortCollapseDetector(unittest.TestCase):
    def test_the_dot_run_fires(self):
        self.assertTrue(content_loop_tail(GOOD + 'const a = 1;\n' + '.\n' * 20))

    def test_the_short_sentence_loop_fires(self):
        self.assertTrue(content_loop_tail("Plan ready.\n" + "I'll write.\n" * 14))

    def test_ordinary_code_and_prose_never_fire(self):
        self.assertFalse(content_loop_tail(GOOD + 'function f(x) {\n  return x * 2;\n}\n' * 3))
        self.assertFalse(content_loop_tail("The renderer draws the track, the karts and the weather effects "
                                           "with a plain canvas pipeline, then hands the frame over. " * 5))

    def test_a_short_window_is_not_judged(self):
        self.assertFalse(content_loop_tail(GOOD + '.\n.\n'))


class ContentLoopRecovery(unittest.TestCase):
    def test_off_by_default_the_junk_is_delivered(self):
        engine, content = run_case(False, [collapse()])
        self.assertEqual(len(engine.calls), 1)
        self.assertIn('.\n', content)

    def test_recover_resumes_once_and_answers(self):
        engine, content = run_case(True, [collapse(), 'Recovered: the full game follows.'])
        self.assertEqual(len(engine.calls), 2)
        self.assertIn('Recovered: the full game follows.', content)

    def test_stop_ends_the_reply_as_length(self):
        engine, content = run_case("stop", [collapse()])
        self.assertEqual(len(engine.calls), 1)

    def test_recover_fires_in_the_thinking_channel_too(self):
        """The live failure: 3,584 thinking tokens collapsing into a bare '.' run with no </think> in sight."""
        tok = Tokenizer()
        ids = tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nBuild the thing<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        engine = RecordingEngine(tok, ['Reasoning about the architecture, listing modules and the loop. ' * 4 + '.\n' * 40,
                                       'Recovered plan: writing the files now.'])
        service = Service(engine, tok, None)
        service.answer_room = False
        service.content_loop_recovery = True
        list(service.run(ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)


if __name__ == "__main__":
    unittest.main()
