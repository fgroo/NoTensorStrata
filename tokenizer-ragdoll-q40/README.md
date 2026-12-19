# tokenizer-sharp-ragdoll — the Qwen-Sharp chat template v1.0.0, ragdoll/qwen4 variant (for QWEN 4 = q40)

Source: https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates (`qwen4/chat_template.jinja`,
fetched 14.12.2026). Same base tokenizer as `tokenizer-sharp/` (vocab/merges/tokenizer.json/token_type
copied verbatim — only the chat template differs, which is all the HF repo publishes).

## What this variant is

Qwen4 Sharp chat template v1.0.0 (based on Qwen's official Qwen4 template @ 419177ea): Sharp v22.5.0's
terse block appended to the last leading system message (or its own system turn), case-insensitive
`reasoning_effort` with aliases, and input-gated switches. See the template header + the HF README.

## THIS TEMPLATE TARGETS QWEN 4 (q40 / qwen4_lite / the q4_lite pack)

The HF header says it plainly: based on Qwen's official **Qwen4** template (Qwen/Qwen4-35B-A3B
tokenizer-compat @ 419177ea). It is NOT a q38fn (Flash-Next) template — the q38fn side keeps
`tokenizer-sharp/` untouched.

## THE AUTHOR'S CAVEAT (recorded before anyone asks)

The author reports this template **may not work well with swift or the thinking cap**. So: it is an
OPTION, not a replacement. Validate your own outputs before relying on it.

## How to swap it into q40 (the pack's tokenizer dir — one file, with a backup)

The q40 pack's tokenizer lives at `<pack-store>/<pack>/tokenizer/` (what the serve config's
`"tokenizer"` points at). The swap:

    # from the repo root, with a backup first:
    cp <pack>/tokenizer/chat_template.jinja <pack>/tokenizer/chat_template.jinja.sharp.bak
    cp tokenizer-sharp-ragdoll/chat_template.jinja <pack>/tokenizer/chat_template.jinja

Swap back: restore the .bak (or the original template is `tokenizer-sharp/chat_template.jinja`'s
sibling content in git history). Restart the serve after the swap — the template is read per render.


## One serving-side deviation from the HF file (recorded, intentional)

The HF file carries HF's `{%- generation -%}` trainer marker (return_assistant_tokens_mask spans).
The engine's ChatTemplate renders with a plain jinja environment, which rejects that tag — the two
wrapper lines are stripped in this serving copy (the wrapped content is kept verbatim; the marker is
a training-time masking hint and a no-op for inference). The ORIGINAL unstripped file stays on HF.
