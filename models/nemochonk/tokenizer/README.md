# NemoChonk-Nano 95B chat templates (optional community variants)

The stock `chat_template.jinja` (`3,117 B`, sha256 `e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093`) stays **unchanged** here so `serve/nemochonk_dialect.py:pinned_template()` and `terminal/data/nemochonk-chat_template.jinja` keep matching.

Two verbatim community templates are shipped alongside it — **kudos to [jackjusko](https://huggingface.co/jackjusko)** for creating, benchmarking, and publishing both:

| File | Source (fetched 2026-12-30, verbatim) | Bytes | SHA-256 | Notes |
| --- | --- | ---: | --- | --- |
| `chat_template_raw.jinja` | https://huggingface.co/jackjusko/NemoChonk-Nano-95B-Chat-Template | 18,038 | `de307db4d8555cb00cc0144f40fe7c0503e6b15783f5dbb9208b0e0fda52dbd4` | Canonical `mistral-common` template with `response_format`/`json_schema` and `{% generation %}` markers. Matches stock on `simple`, `sys_high`, and JSON-string tool arguments; requires `call_id`/`tool_call_id` on `role: "tool"` messages. |
| `chat_template_vibe.jinja` | https://huggingface.co/jackjusko/NemoChonk-Nano-95B-Vibe-Chat-Template | 20,763 | `1c2d66a7bd71502ff0c9edfa2c34a5032fd744546af8a6d8a0200169e420cc04` | Injects the Mistral Vibe-derived operating contract (~17.4 KB) into every `[SYSTEM_PROMPT]` (appended after yours, or emitted alone), plus image-first reordering and `enable_thinking == false -> low`. **Caveats:** emits literal `<s>`/`</s>` (verify BOS handling with `nemochonk_tokenizer`) and calls `tojson` directly on `tool_calls[].arguments` (OpenAI clients sending JSON-encoded strings get double-encoded). |

## How to use

Set `"chat_template"` in your NemoChonk serve config (default remains stock `chat_template.jinja`):

```json
"chat_template": "models/nemochonk/tokenizer/chat_template_vibe.jinja"
```

or switch to `models/nemochonk/tokenizer/chat_template_raw.jinja`.

*(All credit for the raw & Vibe templates goes to `jackjusko` on Hugging Face — kept verbatim so SHA-256s match upstream.)*
