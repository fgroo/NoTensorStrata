"""The harness registry: what a serve publishes into pi's ~/.pi/agent/models.json, and the explicit catalog.

Two things write under the hand-made registry's provider (NoTensorStrata), both matching entries by id and never removing one:
- the serve publishes ITSELF (the launcher, once it is healthy; `notstrata harness-sync` by hand): one entry - the model_name of the
  derived config, the window it was started with (--ctx, not the preset's), images when an encoder is on, reasoning when an effort is
  set - `publish_served`. The person's other entries, and the provider's baseUrl/apiKey/compat, are never touched.
- the catalog is EXPLICIT (`strata connect --all-models`, `python -m strata_cli.launch.harness_registry publish`): every preset's
  entry as the launcher serves it, added where missing, never rewritten, never removed - "not from presets" ids are reported, kept.

The entries follow the hand-made convention ("<Family> · 128K", the window less a token of room for maxTokens, the thinking map and
compat block by family). A Qwen4-35B-A3B serve answers under the setup state's quant_tag (qwen4-35b-a3b-<tag>, the launcher's own
derivation), so the catalog reads that tag - or leaves the family out and says so rather than inventing an id. harness.py imports this
module for pi's file makers and for write_file's registry merge; this module imports harness only inside functions (no circle)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = ["ModelRecord", "models_from_presets", "catalog_notes", "q40_quant_tag", "state_dir", "default_root", "PI_FILE", "PI_PROVIDER",
           "PI_UPSERT", "pi_registry_entry", "pi_registry_provider", "pi_registry", "pi_models_all", "served_record", "publish_served",
           "served_from_health", "registry_targets", "render_all", "publish", "publish_line", "merge_registry", "registry_counts", "main"]


def _harness():
    """harness, imported when a function needs it (Target, write_file, render, find...): harness imports this module at load time."""
    from strata_cli.launch import harness
    return harness


def _j(obj) -> str:
    return json.dumps(obj, indent=2)


# ------------------------------------------------------------------------------------------------ the registry: every preset
#
# Two things publish into pi's ~/.pi/agent/models.json, both under the hand-made registry's provider (NoTensorStrata), both matching
# entries by id and never removing one:
# - the serve publishes ITSELF (the launcher, once it is healthy; `notstrata harness-sync` by hand): one entry - the model_name of the
#   derived config, the window it was started with (--ctx, not the preset's), images when an encoder is on, reasoning when an effort is
#   set - `publish_served`. The person's other entries, and the provider's baseUrl/apiKey/compat, are never touched.
# - the catalog is EXPLICIT (`strata connect --all-models`, `python -m strata_cli.launch.harness publish`): every preset's entry as
#   the launcher serves it, added where missing, never rewritten, never removed - "not from presets" ids are reported, kept.
# The entries follow the hand-made convention ("<Family> · 128K", the window less a token of room for maxTokens, the thinking map and
# compat block by family). A Qwen4-35B-A3B serve answers under the setup state's quant_tag (qwen4-35b-a3b-<tag>, the launcher's own
# derivation), so the catalog reads that tag - or leaves the family out and says so rather than inventing an id.

PRESETS_DIR = Path("terminal") / "serve"        # one launcher preset per strata-*.json
PRESETS_GLOB = "strata-*.json"
PI_FILE = "~/.pi/agent/models.json"
PI_PROVIDER = "NoTensorStrata"                  # the provider pi's models.json lists them under (the hand-made registry's)
PI_UPSERT = ("providers", PI_PROVIDER, "models")   # the list write_file matches by id instead of replacing
PI_SCHEMA = "https://pi.dev/schemas/models.schema.json"
PI_COMPAT = {"supportsStore": False, "supportsDeveloperRole": False, "supportsReasoningEffort": True,
             "thinkingFormat": "openai", "maxTokensField": "max_tokens", "supportsUsageInStreaming": True}
PI_THINKING: dict[str, dict] = {                # by family: the levels pi offers -> the effort word the server takes (None: the level is not offered)
    "nemochonk": {"off": "none", "minimal": None, "low": "low", "medium": None, "high": "high", "xhigh": "max", "max": "max"},
    "glimmer15": {"off": "none", "minimal": None, "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"},
    "qwen4": {"off": "none", "minimal": None, "low": "low", "medium": None, "high": "high", "xhigh": "xhigh", "max": None},
}
_FAMILY_DISPLAY = {"nemochonk": "NemoChonk-Nano-95B-A7B Ultra", "glimmer15": "Muse Glimmer 1.5 30B FQ4",   # as the hand-made registry spells them
                   "qwen4": "Qwen4-35B-A3B", "qwen38fn": "Qwen3.8-Flash-Next", "inkling2mini": "Inkling-2-Mini"}
_BASE_NAMES = {"nemochonk": "nemochonk-nano-95b-a7b-ultra", "glimmer15": "muse-glimmer-1.5-30b-fq4",      # a served id: the family's base, then
               "qwen4": "qwen4-35b-a3b", "qwen38fn": "qwen3.8-flash-next", "inkling2mini": "inkling-2-mini"}    # its quant tag / window / variant
Q40_BASE = _BASE_NAMES["qwen4"]                 # the launcher serves Qwen4-35B-A3B as qwen4-35b-a3b-<quant_tag>[-512k|-1m] (notstrata, the
                                                # q40 derivation: cfg["model_name"] = f"qwen4-35b-a3b-{picked}{suffix}"), the tag from the
                                                # setup state's quant_tag (<state>/q40-setup.json, else q4-setup.json) or --quant
_VARIANT_DISPLAY = {"trunk-mx": "NemoChonk-Nano-95B-A7B Ultra-trunk-MX",                  # the model variants (packs), the same spelling
                    "iq3xxs-mx-prior": "NemoChonk-Nano-95B-A7B IQ3_XXS + MX + prior"}
_CONTEXT_TOKEN = re.compile(r"\d+(k|m)?")     # a variant that only names the window (128k, 1m): not a model variant
_NO_EFFORT = ("none", "off", "no_think")


def state_dir(root: Path) -> Path:
    """Where the launcher keeps its setup state: $NOTENSOR_STATE_DIR, else ~/.notensor-dev in a dev tree (docs/dev-log marks it), else ~/.notensor."""
    env = os.environ.get("NOTENSOR_STATE_DIR")
    if env:
        return Path(env)
    return Path.home() / (".notensor-dev" if (root / "docs" / "dev-log").is_dir() else ".notensor")


def q40_quant_tag(root: Path) -> str | None:
    """The quant tag the launcher serves Qwen4-35B-A3B under, from the setup state; None when no state names one."""
    for name in ("q40-setup.json", "q4-setup.json"):
        try:
            tag = json.loads((state_dir(root) / name).read_text(encoding="utf-8-sig")).get("quant_tag")
        except (OSError, ValueError, AttributeError):
            continue
        if tag:
            return str(tag)
    return None


def catalog_notes(root: str | Path | None = None) -> list[str]:
    """What the catalog could not list: a family whose served id needs a state file that is not there."""
    root = Path(root) if root else default_root()
    if q40_quant_tag(root) is None and any((root / PRESETS_DIR).glob("strata-qwen4*.json")):
        return [f"{Q40_BASE}-*: served as {Q40_BASE}-<quant_tag> from {state_dir(root)}/q40-setup.json, which names none - not listed "
                "(a serve publishes its own id)"]
    return []


@dataclass(frozen=True)
class ModelRecord:
    """One model a serve of this tree answers under, as a harness registry lists it."""

    id: str                                     # what the server answers under: identity.model_name, Qwen4's with its quant tag
    context: int                                # context.max_tokens
    input: tuple[str, ...]                      # ("text",) or ("text", "image") when the preset loads an image encoder
    reasoning: bool                             # serve.reasoning_effort names a level
    family: str                                 # identity.family
    variant: str = ""                           # identity.variant: a window (128k) or a model variant (trunk-mx)
    experimental: bool = False                  # the description says EXPERIMENTAL
    presets: tuple[str, ...] = ()               # the preset files serving this id (two engines can share one, as Inkling-2-Mini's do)
    tag: str = ""                               # the quant tag the launcher serves a Qwen4 id with (gsq3xxs)

    @property
    def name(self) -> str:
        """The hand-made convention: "<Family> · 128K", a quant tag after the family ("Qwen4-35B-A3B gsq3xxs · 256K"); a model variant is
        spelled out after the family - unless two presets share the id, when the variant names the engine, not the model, and is left out."""
        return _registry_name(self.family, self.variant if len(self.presets) < 2 else "", self.context, self.experimental, self.tag)


def default_root() -> Path:
    """The tree this module ships in (terminal/strata_cli/launch/harness.py is three folders down): where the presets are read when no root is named."""
    return Path(__file__).resolve().parents[3]


def _context_label(context: int) -> str:
    if context % 1048576 == 0:
        return f"{context // 1048576}M"
    if context % 1024 == 0:
        return f"{context // 1024}K"
    return f"{round(context / 1000)}K"


def _registry_name(family: str, variant: str, context: int, experimental: bool, tag: str = "") -> str:
    stem = _FAMILY_DISPLAY.get(family) or (family or "strata").replace("-", " ").title()
    if variant and not _CONTEXT_TOKEN.fullmatch(variant.lower()):
        stem = _VARIANT_DISPLAY.get(variant.lower()) or f"{stem} {variant}"
    elif tag:
        stem = f"{stem} {tag}"
    return f"{stem} · {_context_label(context)}" + (" (experimental)" if experimental else "")


def _served_id(model_id: str, tag: str | None) -> str | None:
    """The id the launcher serves a preset's model_name under: the launcher's own derivation. A Qwen4-35B-A3B preset names the base
    (qwen4-35b-a3b[-512k|-1m]) and the serve answers as qwen4-35b-a3b-<quant_tag>[-512k|-1m]; without a tag (no setup state) None."""
    if model_id == Q40_BASE or model_id.startswith(Q40_BASE + "-"):
        return f"{Q40_BASE}-{tag}{model_id[len(Q40_BASE):]}" if tag else None
    return model_id                                      # every other family serves its preset's model_name as it is


def _record(cfg, preset: str, tag: str | None) -> ModelRecord | None:
    """One preset file -> its record; None for a file that names no model or window, or whose served id needs a tag there is no state for."""
    if not isinstance(cfg, dict):
        return None
    ident = cfg.get("identity") or {}
    model_id = _served_id(str(ident.get("model_name") or "").strip(), tag)
    context = (cfg.get("context") or {}).get("max_tokens")
    if not model_id or not isinstance(context, int) or isinstance(context, bool) or context <= 0:
        return None
    media = cfg.get("media") or {}
    vision = media.get("vision_mode") != "off" and bool(media.get("mmproj") or media.get("pack"))
    effort = (cfg.get("serve") or {}).get("reasoning_effort")
    reasoning = effort not in (None, "", False, 0) and str(effort).strip().lower() not in _NO_EFFORT
    description = str(ident.get("description") or "").strip()
    family = str(ident.get("family") or "")
    return ModelRecord(model_id, int(context), ("text", "image") if vision else ("text",), reasoning, family,
                       str(ident.get("variant") or ""), description.upper().startswith("EXPERIMENTAL"), (preset,),
                       tag if family == "qwen4" else "")


def models_from_presets(repo_root: str | Path | None = None) -> list[ModelRecord]:
    """Every launcher preset under <repo_root>/terminal/serve/strata-*.json, one record per served id, in preset order: the id is what
    the launcher serves (identity.model_name, Qwen4's with the setup state's quant_tag), the window context.max_tokens, images when the
    preset loads an encoder, reasoning when it sets an effort. Two presets serving one id give one record naming both. A family whose
    served id needs a state file that is not there is left out (catalog_notes says so). ValueError when two presets disagree on the
    id's window, input or reasoning."""
    root = Path(repo_root) if repo_root else default_root()
    tag = q40_quant_tag(root)
    out: dict[str, ModelRecord] = {}
    for path in sorted((root / PRESETS_DIR).glob(PRESETS_GLOB)):
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue                                # a half-written preset lists nothing
        rec = _record(cfg, path.name, tag)
        if rec is None:
            continue
        first = out.get(rec.id)
        if first is None:
            out[rec.id] = rec
        elif (first.context, first.input, first.reasoning) != (rec.context, rec.input, rec.reasoning):
            raise ValueError(f"{first.presets[0]} and {path.name} both serve '{rec.id}' with a different window, input or reasoning: "
                             "one id, one registry entry")
        else:
            out[rec.id] = replace(first, presets=first.presets + (path.name,))
    return list(out.values())


def pi_registry_entry(r: ModelRecord) -> dict:
    """One preset as the hand-made NoTensorStrata registry lists it: the window less a token of room for maxTokens, and - for a
    reasoning family whose levels are known - the thinking map and the compat block pi needs to talk to the server."""
    model = {"id": r.id, "name": r.name, "reasoning": r.reasoning, "input": list(r.input),
             "contextWindow": r.context, "maxTokens": r.context - 8}
    if r.reasoning and r.family in PI_THINKING:
        model["thinkingLevelMap"] = dict(PI_THINKING[r.family])
        model["compat"] = dict(PI_COMPAT)
    return model


def pi_registry_provider(t: Target, repo_root: str | Path | None = None, models: list[dict] | None = None) -> dict:
    """The NoTensorStrata provider with EVERY preset: one merge document, so write_file upserts its models by id. A server without a
    key gets the hand-made registry's placeholder ("dummy": any text passes). `models` replaces the catalog's list (the served one)."""
    return {"name": PI_PROVIDER, "baseUrl": t.base, "apiKey": t.key if t.key and t.key != _harness().PLACEHOLDER_KEY else "dummy",
            "api": "openai-completions", "compat": dict(PI_COMPAT),
            "models": [pi_registry_entry(r) for r in models_from_presets(repo_root)] if models is None else models}


def pi_registry(t: Target, repo_root: str | Path | None = None) -> str:
    """What the serve publishes by itself: the registry alone - nothing of the person's settings."""
    return _j({"$schema": PI_SCHEMA, "providers": {PI_PROVIDER: pi_registry_provider(t, repo_root)}})


def pi_models_all(t: Target, repo_root: str | Path | None = None) -> str:
    """pi's models.json as `strata connect pi` renders it: the one target under `strata` (as it always did) and every preset under
    NoTensorStrata - the registry the serve keeps up."""
    return _j({"$schema": PI_SCHEMA, "providers": {**json.loads(_harness().pi_models(t))["providers"], PI_PROVIDER: pi_registry_provider(t, repo_root)}})


def _family_of(model_id: str) -> tuple[str, str, str]:
    """A served id -> (family, variant, quant tag) by the family base names: nemochonk-nano-95b-a7b-ultra-512k -> (nemochonk, 512k, "")."""
    for family, base in _BASE_NAMES.items():
        if model_id == base or model_id.startswith(base + "-"):
            rest = model_id[len(base):].lstrip("-")
            tag = ""
            if family == "qwen4" and rest:                   # <quant tag>[-512k|-1m]: the tag may hold a dash (ud-q2)
                head, _, tail = rest.rpartition("-")
                tag, rest = (head, tail) if _CONTEXT_TOKEN.fullmatch(tail.lower()) and (head or tail == rest) else (rest, "")
            return family, rest, tag
    return "", "", ""


def served_record(model: str, context: int, vision: bool, reasoning: bool, repo_root: str | Path | None = None) -> ModelRecord:
    """What a running serve answers as, as one registry record: the catalog's record for the id when there is one (its name, thinking map,
    experimental mark), with the SERVED window, images and reasoning in place of the preset's; else one read off the id itself."""
    rec = next((r for r in models_from_presets(repo_root) if r.id == model), None)
    if rec is not None:
        return replace(rec, context=int(context), input=("text", "image") if vision else ("text",), reasoning=bool(reasoning))
    family, variant, tag = _family_of(model)
    return ModelRecord(model, int(context), ("text", "image") if vision else ("text",), bool(reasoning), family, variant.lower(),
                       variant.lower() in _VARIANT_DISPLAY, (), tag)


def publish_served(model: str, context: int, vision: bool = False, reasoning: bool = True, *, url: str | None = None,
                   repo_root: str | Path | None = None, dry_run: bool = False) -> dict:
    """The serve publishes ITSELF: one entry for the model it answers as, with the window it was started with - upserted by id (added,
    or updated when the served one differs), nothing else touched: no other entry, and not the provider's baseUrl/apiKey/compat (the
    address only names a provider the file does not have yet). Same result shape as `publish`, mode "served"; never raises."""
    result = {"ok": True, "mode": "served", "harness": "pi", "files": [], "models": 1, "added": 0, "updated": 0, "unchanged": 0,
              "kept_ids": [], "differs_ids": [], "skipped": []}
    try:
        from strata_cli.launch import settings as S
        if not (model or "").strip() or not isinstance(context, int) or isinstance(context, bool) or context <= 0:
            raise ValueError("a served model needs its id and its window (--model M --context N)")
        H = _harness()
        t = H.target(url or f"http://127.0.0.1:{S.DEFAULT_PORT}", None, "", None)
        entry = pi_registry_entry(served_record(model, context, vision, reasoning, repo_root))
        spec = {"path": PI_FILE, "kind": "json", "merge": True, "upsert": list(PI_UPSERT), "upsert_update": True,
                "text": _j({"$schema": PI_SCHEMA, "providers": {PI_PROVIDER: pi_registry_provider(t, models=[entry])}})}
        written = H.write_file(spec, if_unchanged=True, dry_run=dry_run)
    except OSError as exc:
        result["ok"] = False
        result["error"] = f"{PI_FILE}: {exc.strerror or exc}"
        return result
    except ValueError as exc:
        result["ok"] = False
        result["error"] = str(exc)
        return result
    result["files"].append(written)
    for k in ("models", "added", "updated", "unchanged", "kept_ids", "differs_ids"):
        result[k] = written.get(k, [] if k.endswith("_ids") else 0)
    return result


def registry_targets(t: Target, repo_root: str | Path | None = None) -> list[Target]:
    """The --model target first, then every preset the tree has under its own id and window (one already named is not repeated)."""
    H = _harness()
    out = [t]
    for r in models_from_presets(repo_root):
        if r.id != t.model:
            out.append(H.Target(url=t.url, key=t.key, model=r.id, context=r.context))
    return out


def render_all(h: Harness, t: Target, repo_root: str | Path | None = None) -> dict:
    """`render` with every preset (connect --all-models): a file that can hold several models (FileSpec.make_all) lists them all; one that
    holds a single model (Codex's config, Claude Code's settings, a default-model setting) keeps the --model one. `all_models` says which,
    and `skipped` names a family whose served id the catalog could not derive. Explicit only - a serve publishes itself (`publish_served`)."""
    ts = registry_targets(t, repo_root)
    out = _harness().render(h, t)
    for n, f in enumerate(h.files):
        if f.make_all:
            out["files"][n]["text"] = f.make_all(ts)
    out["all_models"] = {"models": [x.model for x in ts],
                         "single_model_files": [f.path for f in h.files if not f.make_all and not f.upsert_by],
                         "skipped": catalog_notes(repo_root)}
    return out


def publish(harness_id: str, url: str, key: str | None = None, *, repo_root: str | Path | None = None, dry_run: bool = False) -> dict:
    """The CATALOG, explicit only (`python -m strata_cli.launch.harness publish`; never the launcher - a serve publishes itself with
    `publish_served`): every preset's entry added where the registry lacks it, nothing rewritten, nothing removed - an entry that differs
    from its preset and an id no preset serves stay as they are and are named (`differs_ids`, `kept_ids`). Only the files with a
    FileSpec.publish document are written (pi's models.json, never the person's settings), with write_file's backup, and left alone when
    nothing is added. `skipped` names a family the catalog could not derive. A failed write comes back as `ok` False with the error."""
    H = _harness()
    h = H.find(harness_id)
    if h is None:
        near = H.closest_name(harness_id)
        return {"ok": False, "harness": harness_id, "error": f"There is no app called '{harness_id}'." + (f" Did you mean '{near}'?" if near else "")}
    files = [f for f in h.files if f.publish]
    if not files:
        return {"ok": False, "harness": h.id, "error": f"{h.title} has no registry the serve publishes to"}
    result = {"ok": True, "mode": "catalog", "harness": h.id, "files": [], "models": 0, "added": 0, "updated": 0, "unchanged": 0,
              "kept_ids": [], "differs_ids": [], "skipped": catalog_notes(repo_root)}
    try:
        t = H.target(url, key, "", None)
        for f in files:
            spec = H.file_spec(f, t)
            spec["text"] = f.publish(t, repo_root)
            written = H.write_file(spec, if_unchanged=True, dry_run=dry_run)
            result["files"].append(written)
            for k in ("models", "added", "updated", "unchanged"):
                result[k] += written.get(k, 0)
            for k in ("kept_ids", "differs_ids"):
                result[k] += written.get(k, [])
    except (OSError, ValueError) as exc:
        result["ok"] = False
        result["error"] = f"{f.path}: {exc.strerror or exc}"
    return result


def publish_line(result: dict) -> str:
    """The one line a publish prints. The serve's own: "[harness] pi: 1 model published (added|updated|unchanged)". The catalog's:
    "[harness] pi: 12 models published (2 added, 0 updated, 8 unchanged); differs from its preset, kept: ...; not from presets, kept: ..."."""
    if not result.get("ok"):
        return f"[harness] {result.get('harness')}: publish failed - {result.get('error')}"
    if result.get("mode") == "served":
        word = "added" if result["added"] else "updated" if result["updated"] else "unchanged"
        return f"[harness] {result['harness']}: 1 model published ({word})  [" + ", ".join(dict.fromkeys(w["action"] for w in result["files"])) + "]"
    line = f"[harness] {result['harness']}: {result['models']} models published ({result['added']} added, {result['updated']} updated"
    if result["unchanged"]:
        line += f", {result['unchanged']} unchanged"
    line += ")"
    if result["differs_ids"]:
        line += f"; differs from its preset, kept: {', '.join(result['differs_ids'])}"
    if result["kept_ids"]:
        line += f"; not from presets, kept: {', '.join(result['kept_ids'])}"
    for note in result.get("skipped") or []:
        line += f"; {note}"
    return line + "  [" + ", ".join(dict.fromkeys(w["action"] for w in result["files"])) + "]"


def _dig(doc, keys):
    """The value at `keys` in a nested dict, None when the path is not there."""
    for k in keys:
        if not isinstance(doc, dict) or k not in doc:
            return None
        doc = doc[k]
    return doc


def registry_counts(doc, keys) -> dict:
    """The counts for a registry written into a file that had none: every entry is an addition."""
    items = _dig(doc, keys)
    n = len(items) if isinstance(items, list) else 0
    return {"models": n, "added": n, "updated": 0, "unchanged": 0, "kept_ids": [], "differs_ids": []}


def merge_registry(old, new, keys, update: bool = False):
    """`_merge`, except for the list at `keys` - one provider's models: its dicts are matched by `id`. An id new to the file is added
    (after the entries already there, which keep their place); one that is the same is unchanged; one that differs is replaced in place
    only with `update` (the serve publishing itself), else left exactly as the person wrote it and named in `differs_ids` (the catalog is
    add-only). Nothing is ever removed: an id the incoming list does not carry stays and is named in `kept_ids`. The provider's own keys
    (baseUrl, apiKey, compat...) are the file's when it has them - only a provider new to the file takes the incoming ones. Every other
    key of the file merges as before. Returns (merged, counts)."""
    counts = {"models": 0, "added": 0, "updated": 0, "unchanged": 0, "kept_ids": [], "differs_ids": []}
    merged = _harness().merge(old, new)
    fresh = _dig(new, keys)
    if not isinstance(fresh, list):
        return merged, counts
    counts["models"] = len(fresh)
    was = _dig(old, keys)
    out = list(was) if isinstance(was, list) else []
    place: dict[str, int] = {}
    for n, item in enumerate(out):                    # the first entry under an id is the one; a second one is the person's, kept too
        key = item.get("id") if isinstance(item, dict) else None
        if isinstance(key, str) and key not in place:
            place[key] = n
    for item in fresh:
        key = item.get("id") if isinstance(item, dict) else None
        n = place.get(key) if isinstance(key, str) else None
        if n is None:
            counts["added"] += 1
            out.append(item)
            if isinstance(key, str):
                place[key] = len(out) - 1
        elif out[n] == item:
            counts["unchanged"] += 1
        elif update:
            out[n] = item
            counts["updated"] += 1
        else:
            counts["differs_ids"].append(key)
    counts["kept_ids"] = [k for k in place if k not in {item.get("id") for item in fresh if isinstance(item, dict)}]
    parent = _dig(old, keys[:-1])
    node = merged                                     # the path exists in `merged` (new carries it); this only walks down to the list
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    if isinstance(parent, dict):                      # the provider's own keys stay the file's (never touched)
        node.clear()
        node.update(parent)
    node[keys[-1]] = out
    return merged, counts


def served_from_health(url: str) -> dict:
    """What an answering serve says it serves (/health: model, max_context, images) - for `harness-sync` by hand, without a derived config.
    reasoning is not reported; the caller's flag decides it."""
    import urllib.request
    with urllib.request.urlopen(_harness().server_root(url) + "/health", timeout=3) as resp:
        doc = json.loads(resp.read().decode("utf-8"))
    if not doc.get("model") or not doc.get("max_context"):
        raise ValueError("the server's /health names no model or window")
    return {"model": doc["model"], "context": int(doc["max_context"]), "vision": bool(doc.get("images"))}


def main(argv: list[str] | None = None) -> int:
    """The launcher's two calls, one line out, exit 1 on a failure (a hand run sees it; the launch path only warns and goes on):
    `publish-served pi --model M --context N [--vision] [--no-reasoning] [--url URL]` - the hook, once the serve is healthy, and
    `notstrata harness-sync` by hand (without --model it reads the answering serve's /health); and the EXPLICIT catalog,
    `publish pi [--url URL] [--key KEY]`. --dry-run counts and writes nothing."""
    import argparse
    from strata_cli.launch import settings as S
    p = argparse.ArgumentParser(prog="strata_cli.launch.harness", description="Publish into an app's registry: what a serve serves, or - explicitly - every preset.")
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("publish-served", "the model a serve answers as, with the window it was started with (the serve's own publish)"),
                       ("publish", "every preset of the tree, added where the registry lacks it (the catalog; explicit only)")):
        s = sub.add_parser(name, help=text, description=text)
        s.add_argument("harness", help="the app: pi")
        s.add_argument("--url", default=f"http://127.0.0.1:{S.DEFAULT_PORT}", help="the server address (default: the default serve port)")
        s.add_argument("--repo-root", default=None, help="the tree whose terminal/serve/strata-*.json are read (default: this module's)")
        s.add_argument("--dry-run", action="store_true", help="count what the publish would do; write nothing")
    served = sub.choices["publish-served"]
    served.add_argument("--model", default=None, help="the served model id (default: the answering serve's /health)")
    served.add_argument("--context", type=int, default=None, help="the served window in tokens (default: /health's max_context)")
    served.add_argument("--vision", action="store_true", help="the serve reads images (an encoder is on)")
    served.add_argument("--no-reasoning", action="store_true", help="the serve sets no reasoning effort (default: reasoning on)")
    sub.choices["publish"].add_argument("--key", default=None, help="the API key (default: none - the registry's placeholder)")
    a = p.parse_args(argv)
    try:
        if a.command == "publish":
            result = publish(a.harness, a.url, a.key, repo_root=a.repo_root, dry_run=a.dry_run)
        else:
            values = {"model": a.model, "context": a.context, "vision": bool(a.vision)}
            if not values["model"] or values["context"] is None:
                seen = served_from_health(a.url)
                values = {**seen, "vision": values["vision"] or seen["vision"]}
            if not values["model"] or not values["context"]:
                raise ValueError("no serve to read the served model from - pass --model M --context N")
            result = publish_served(values["model"], values["context"], values["vision"], not a.no_reasoning,
                                    url=a.url, repo_root=a.repo_root, dry_run=a.dry_run)
    except Exception as exc:                        # noqa: BLE001 - the hook must never see a traceback
        result = {"ok": False, "harness": a.harness, "error": f"{type(exc).__name__}: {exc}"}
    print(publish_line(result) + ("  [dry-run: nothing written]" if a.dry_run else ""))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
