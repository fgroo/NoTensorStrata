# Swapping the q40 pack's chat template to the Sharp-ragdoll template

The q40 packs carry the chat template the serve renders conversations with:
`<pack>/tokenizer/chat_template.jinja`. The live GSQ3XXS pack tonight:

    <pack-dir>/tokenizer/

## The swap (backup first, restart after):

    PACK="${STRATA_PACK_DIR:-<pack-dir>}/tokenizer"
    REPO="${STRATA_REPO:-<repo-root>}"
    cp "$PACK/chat_template.jinja" "$PACK/chat_template.jinja.sharp.bak"
    cp "$REPO/models/qwen4/tokenizer-ragdoll/chat_template.jinja" \
       "$PACK/chat_template.jinja"
    # then restart the serve (the template is read per render at start)

## Swap back:

    cp "$PACK/chat_template.jinja.sharp.bak" "$PACK/chat_template.jinja"
    # restart the serve

## Also pack-specific variants on the same box: pack-iq3_xxs, pack-iq4_xs (same swap per pack).

## Validate after the swap: one serve turn and diff the rendered conversation — the Sharp-ragdoll
## template's terse block and reasoning_effort aliases should be visible in the rendered prompt.
