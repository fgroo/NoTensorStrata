"""`notstrata config` - one ASCII screen of how everything is configured (the owner, 10.12.: "a control cli
... so you can see, the selected paths, the vram reserve, the engram, drafter ... a way more flexible and
ascii cli, that is easier to understand how everything is configured").

Read-only: it prints the SAVED setup state (q40-setup.json), what the launch would do with it (the same
resolution order the launcher runs: CLI flag > saved state > config default), and what is actually on the
disk of the chosen quant (the pack, the trunk, the table, the drafters - described by their own headers,
never by name alone).  Every row carries its source ([setup] saved state / [cli] this launch's flag /
[disk] found on disk / [default] the built-in), so "why is this value in force" is one glance.

Also: `notstrata config --set reserve-mib 4096` writes the saved state directly (the one writing move) -
no setup re-run.  `--set` without a value or with an unknown key dies naming the keys.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SETTABLE = {
    "reserve-mib": ("reserve_mib", int, "the VRAM reserve in MiB (the launch passes --vram-reserve-mib)"),
    "kv-resident": ("kv_resident", int, "the VRAM-resident KV cell window (0 = full VRAM)"),
    "context": ("context", int, "the max context in tokens"),
    "draft-spec": ("draft_spec", int, "the drafter's speculation depth"),
    "draft-conf": ("draft_conf", float, "the drafter's acceptance confidence"),
    "quant": ("quant_tag", str, "the quant tag the launch serves (must be on disk)"),
}


def _exists(p: str | None) -> str:
    if not p:
        return ""
    return "" if Path(p).exists() else "  (MISSING)"


def load_state(state_dir: str | None = None) -> tuple[dict | None, Path]:
    from strata_control import model_state
    d = Path(state_dir).expanduser() if state_dir else model_state.state_dir()
    p = d / "q40-setup.json"
    try:
        return json.loads(p.read_text(encoding="utf-8-sig")), p
    except (OSError, ValueError):
        return None, p


def cli_overrides(argv: list[str]) -> dict:
    """What THIS launch's command line would override (the same flags the launcher accepts)."""
    out = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--vram-reserve-mib", "--kv-resident", "--ctx", "--quant") and i + 1 < len(argv):
            key = {"--vram-reserve-mib": "reserve_mib", "--kv-resident": "kv_resident",
                   "--ctx": "context", "--quant": "quant_tag"}[a]
            out[key] = argv[i + 1]
            i += 2
            continue
        i += 1
    return out


def build(state: dict | None, models_root: Path, cli: dict | None = None) -> list[str]:
    """The screen's lines (pure; render just prints)."""
    cli = cli or {}
    lines: list[str] = []
    add = lines.append
    s = state or {}
    bar = "=" * 74
    add(bar)
    add(" notstrata q40 - how everything is configured")
    add(bar)
    add("")
    add(f"  models root : {models_root}")
    if not state:
        add("  setup state : NONE (run: notstrata setup q40 - the built-in defaults apply)")
    else:
        add(f"  setup state : {state.get('_path', 'q40-setup.json')}")

    def row(label: str, key: str, human="", spell=str):
        v = s.get(key)
        src = "[setup]" if v is not None else "[default]"
        if key in cli:
            v, src = cli[key], "[cli]"
        if v is None:
            v = {"reserve_mib": 2048, "kv_resident": 32768, "context": 262144,
                 "draft_spec": 6, "draft_conf": 0.35}.get(key, "-")
            src = "[default]"
        extra = f" {human}" if human else ""
        miss = _exists(v) if (isinstance(v, str) and ("/" in v)) else ""
        add(f"  {label:<14}: {spell(v)}{extra}   {src}{miss}")

    add("")
    add("  --- serve posture (what the next `notstrata q40` uses) ---")
    row("vram reserve", "reserve_mib", "MiB (headroom the driver keeps on the card)")
    row("kv resident", "kv_resident", "cells in VRAM (0 = all VRAM, the rest streams from RAM)")
    row("kv format", "kv_format", "", str)
    row("context", "context", "tokens max")
    row("quant", "quant_tag")
    engram = s.get("engram") or {}
    ep = engram.get("path") or ""
    # the precision the file itself carries (its own header), not the choice word - the 10.12. bf16 wound
    prec = ""
    if ep and Path(ep).exists():
        try:
            from strata_control import layout
            role = layout.gguf_role(Path(ep))
            if role == "engram":
                _kvs, _tensors = layout._scanner().read_header(Path(ep))
                prec = layout._scanner()._QTYPE.get(_tensors[0][1], "?") if _tensors else "?"
        except Exception:
            prec = "?"
    if ep and not Path(ep).exists():
        add(f"  engram       : STALE - the state's file is gone: {ep}")
        add("                 fix: notstrata setup q40 --offline (it re-finds the table by content)")
    else:
        add(f"  engram       : {engram.get('choice', 'auto')} ({prec or '?'})   [setup]")
        if ep:
            add(f"  engram path  : {ep}")
    add("")
    add("  --- drafter ---")
    d = s.get("drafter", "dflash2")
    add(f"  drafter      : {d}   [setup]")
    row("spec depth", "draft_spec", "tokens guessed per step")
    row("accept conf", "draft_conf", "")
    for k, label in (("draft_model", "draft model"), ("draft_vocab", "draft vocab")):
        v = s.get(k)
        if v:
            add(f"  {label:<13}: {v}{_exists(v)}")
    add("")
    add("  --- the chosen quant's disk reality (described by their own headers) ---")
    try:
        from strata_control import q4_setup
        quants, drafters = q4_setup.scan_q4_assets(models_root)
        if quants:
            for q in quants:
                mark = " <- served" if q.tag == (cli.get("quant_tag") or s.get("quant_tag")) else ""
                trunk = "trunk+pack" if q.trunk_gguf else "PACK ONLY, NO TRUNK"
                add(f"  {q.tag:<10} : {trunk}, {q.experts_mib / 1024:.2f} GiB experts{mark}")
        else:
            add("  (no packs on disk)")
        if drafters:
            kinds = ", ".join(sorted({d.kind for d in drafters}))
            add(f"  drafters on disk: {kinds}")
    except Exception as exc:  # a scan failure must not take the screen down
        add(f"  (disk scan unavailable: {exc})")
    add("")
    add("  sources: [setup] the saved state - [cli] this launch's flags - [default] the built-in")
    add("  change without setup: notstrata config --set reserve-mib 4096   |  keys: " + ", ".join(sorted(SETTABLE)))
    add(bar)
    return lines


def set_key(state_path: Path, key: str, value: str) -> str:
    """--set: one key into the saved state (atomic; the one writing move this command has)."""
    if key not in SETTABLE:
        raise KeyError(f"unknown key '{key}' (settable: {', '.join(sorted(SETTABLE))})")
    field, cast, _doc = SETTABLE[key]
    try:
        v = cast(value)
    except ValueError:
        raise ValueError(f"{key} wants a {cast.__name__}, got '{value}'") from None
    state_path.parent.mkdir(parents=True, exist_ok=True)   # a first-run --set: no setup has run yet
    try:
        data = json.loads(state_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = {"model": "q40"}
    data[field] = v
    tmp = state_path.with_name(state_path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)
    return f"{key} -> {v} (saved to {state_path})"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    models_root = None
    state_dir = None
    set_pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--models" and i + 1 < len(argv):
            models_root = argv[i + 1]; i += 2; continue
        if a == "--state-dir" and i + 1 < len(argv):
            state_dir = argv[i + 1]; i += 2; continue
        if a == "--set" and i + 2 < len(argv):
            set_pairs.append((argv[i + 1], argv[i + 2])); i += 3; continue
        i += 1
    state, state_path = load_state(state_dir)
    if set_pairs:
        try:
            for k, v in set_pairs:
                print(set_key(state_path, k, v))
        except (KeyError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        state, _ = load_state(state_dir)
    from strata_control import q4_setup
    root = Path(models_root).expanduser() if models_root else q4_setup.resolve_models_root(None)
    for line in build(state, root, cli_overrides(argv)):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
