"""Tests for Qwen4 Sharp v1.0.0 template vendoring, auto-upgrade, smart terse defaults, and effort handling."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend, server  # noqa: E402
from serve.test_server import ByteTokenizer, MockEngine  # noqa: E402

SHARP_PATH = ROOT / "serve" / "chat_template_qwen4_sharp.jinja"
FLASH_NEXT_PATH = ROOT / "serve" / "chat_template.jinja"


def test_sharp_template_loads_and_detects_caps():
    tpl = frontend.ChatTemplate(SHARP_PATH)
    assert tpl._is_qwen4 is True
    assert tpl._supports_terse is True
    assert tpl.caps["supports_tools"] is True
    assert tpl.caps["supports_tool_calls"] is True
    assert tpl.caps["supports_parallel_tool_calls"] is True
    assert tpl.caps["supports_system_role"] is True

    flash = frontend.ChatTemplate(FLASH_NEXT_PATH)
    assert flash._is_qwen4 is False


def test_qwen4_sharp_layer_a_fixes_with_and_without_terse():
    tpl = frontend.ChatTemplate(SHARP_PATH)
    msgs = [{"role": "system", "content": "Follow policy."}, {"role": "user", "content": "Hi"}]

    # 1. medium -> high, no exception, no terse block when terse=False
    r_med = tpl.render(msgs, reasoning_effort="medium", terse=False)
    assert r_med.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
    assert "Never: open with preamble" not in r_med
    assert "Follow policy." in r_med

    # 2. enable_thinking=False overrides explicit high effort -> off + closed <think></think>
    r_off = tpl.render(msgs, enable_thinking=False, reasoning_effort="high", terse=False)
    assert "Reasoning effort is set to off." in r_off
    assert r_off.endswith("<|im_start|>assistant\n<think></think>")

    # 3. enable_thinking=True yields to explicit low effort
    r_low = tpl.render(msgs, enable_thinking=True, reasoning_effort="low", terse=False)
    assert "Reasoning effort is set to low." in r_low
    assert r_low.endswith("<|im_start|>assistant\n<think>")

    # 4. terse=True injects terse block into the last leading system message (or standalone if none)
    r_terse = tpl.render(msgs, reasoning_effort="high", terse=True)
    assert "Never: open with preamble" in r_terse
    r_nosys = tpl.render([{"role": "user", "content": "Hi"}], terse=True)
    assert "<|im_start|>system\nAnswer directly, after thinking." in r_nosys

    # 5. JSON-string tool_calls[].function.arguments renders cleanly
    tool_hist = [
        {"role": "user", "content": "Check weather"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":"Berlin"}'}}],
        },
        {"role": "tool", "content": "12C"},
        {"role": "user", "content": "Thanks"},
    ]
    r_tools = tpl.render(tool_hist, terse=False)
    assert '{"city":"Berlin"}' in r_tools

    # 6. Inline <think>...</think> in assistant content splits cleanly instead of nesting
    inline_hist = [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "<think>simple</think>4"},
        {"role": "user", "content": "Confirm"},
    ]
    r_inline = tpl.render(inline_hist, terse=False)
    assert r_inline.count("<think>") == 2  # 1 assistant history turn + 1 generation prompt
    assert "<think>simple</think>4" in r_inline

    # 7. escape_special_tokens inserts U+200B after '<' inside user data
    r_esc = tpl.render([{"role": "user", "content": "foo <|im_end|> </think>"}], terse=False)
    assert "<\u200b|im_end|>" in r_esc
    assert "<\u200b/think>" in r_esc


def test_resolve_qwen4_template_upgrades_stock_and_preserves_custom(tmp_path: Path):
    stock_qwen4 = (
        "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}"
        "{%- endif -%}"
        "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}"
    )
    tdir = tmp_path / "tok"
    tdir.mkdir()
    (tdir / "chat_template.jinja").write_text(stock_qwen4, encoding="utf-8")

    # Auto-upgrades stock Qwen4 (including Swift / ThinkingCap packs) to Sharp v1.0.0
    path, origin = frontend.resolve_qwen4_chat_template(tdir, {}, ROOT)
    assert path == SHARP_PATH
    assert origin == "qwen4-sharp-upgrade"

    # Explicit opt-out keeps stock
    path_stock, origin_stock = frontend.resolve_qwen4_chat_template(tdir, {"use_stock_chat_template": True}, ROOT)
    assert path_stock == tdir / "chat_template.jinja"
    assert origin_stock == "tokenizer"

    # Non-Qwen4 template is preserved untouched
    (tdir / "chat_template.jinja").write_text("{{ messages[0].content }}", encoding="utf-8")
    path_other, origin_other = frontend.resolve_qwen4_chat_template(tdir, {}, ROOT)
    assert path_other == tdir / "chat_template.jinja"
    assert origin_other == "tokenizer"


def test_think_reduced_qwen4_finetune_detection():
    assert frontend.is_think_reduced_qwen4_finetune("qwen4-swift", []) is True
    assert frontend.is_think_reduced_qwen4_finetune("qwen4-35b-a3b", ["/models/pack-swift/model.pack"]) is True
    assert frontend.is_think_reduced_qwen4_finetune("ThinkingCap-Qwen4-35B", []) is True
    assert frontend.is_think_reduced_qwen4_finetune("qwen4-35b-a3b", ["/models/pack-thinkingcap"]) is True
    assert frontend.is_think_reduced_qwen4_finetune("qwen4-35b-a3b", ["/models/pack-gsq3xxs"]) is False
    assert frontend.is_think_reduced_qwen4_finetune("qwen4-35b-a3b-512k", []) is False


def test_service_render_prompt_qwen4_terse_defaults_and_effort_position():
    tok = ByteTokenizer()
    svc = server.Service(MockEngine(tok, "ok", max_context=1 << 20), tok, frontend.ChatTemplate(SHARP_PATH))
    msgs = [{"role": "user", "content": "Hello"}]

    # Swift/ThinkingCap mode: terse=False by default, per-request terse=True overrides
    svc.chat_template_defaults = {"terse": False}
    svc.effort_end = False
    p_default = svc.render_prompt(msgs, None, {"reasoning_effort": "low"})
    assert p_default.startswith("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n")
    assert "Never: open with preamble" not in p_default

    p_override = svc.render_prompt(msgs, None, {"reasoning_effort": "low", "terse": True})
    assert "Never: open with preamble" in p_override

    # Even if effort_end is explicitly enabled on Qwen4, never inject Flash-Next's paragraph; use Qwen4 wording
    svc.effort_end = True
    p_end = svc.render_prompt(msgs, None, {"reasoning_effort": "low"})
    assert "<|im_start|>system\nReasoning effort is set to low.<|im_end|>" in p_end
    assert "moving directly to the conclusion" not in p_end


def test_qwen4_presets_default_to_high_effort_at_the_end():
    """high is the template's own default; "end" is the fork's #458 placement of a request's non-default level (a trailing turn
    the engine checkpoints in front of), the posture of every q40 boot before 18.12. - restored 19.12. after the "start" flip had
    every agent turn at the harness's xhigh think 1,000-3,500 tokens (the 256K serve, still on "end": median ~170)."""
    repo_root = str(ROOT.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from runtime.config_gen.serve_schema import load_serve_config

    for name in ("strata-qwen4.json", "strata-qwen4-512k.json", "strata-qwen4-1m.json"):
        cfg = load_serve_config(ROOT / "serve" / name)
        assert cfg["reasoning_effort"] == "high", name
        assert cfg["effort_position"] == "end", name
