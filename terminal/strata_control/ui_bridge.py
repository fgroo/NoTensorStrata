"""Shared modular parser bridge for NoTensorStrata's Web UI and WinForms launcher.

Single source of truth for folder/model inspection (reusing ``terminal/bin/shard_scan.py``
GGUF header classification plus ``.fq4.json`` / ``.strata`` / pack checks),
serve-config parsing (both canonical ``schema_version: 2`` and legacy v1 flat ``args``),
and validation (delegating to ``q4_setup._validate_serve_v2_or_raise`` and
``config_migrate.canonicalize_env_to_strata``).

CLI usage:
  python -m strata_control.ui_bridge inspect-folder --path DIR
  python -m strata_control.ui_bridge parse-config --path FILE
  python -m strata_control.ui_bridge validate-config --path FILE
  python -m strata_control.ui_bridge inspect-tuning [--family ID] [--tables-dir DIR]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

from strata_control import config_migrate, model_profiles, q4_setup, therock, tune_hermetic, ui_actions


def _load_shard_scan(repo_root: Path) -> Any:
    """Import canonical ``terminal/bin/shard_scan.py`` without duplicating GGUF header parsing."""
    mod_path = repo_root / "terminal" / "bin" / "shard_scan.py"
    if not mod_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("notensor_shard_scan", str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _catalog_map() -> dict[str, dict[str, Any]]:
    cat = ui_actions.load_ui_catalog()
    return {m["id"]: dict(m) for m in cat.get("models", []) if isinstance(m, dict) and "id" in m}


def detect_family_from_text(text: str) -> str:
    low = (text or "").lower()
    if "glimmer" in low or ".fq4.json" in low or ".fq4bin" in low:
        return "glimmer15"
    if "nemochonk" in low or "ultra-trunk" in low or "dmtp5" in low or ".strata" in low:
        return "nemochonk"
    if "inkling" in low or "ink-2-mini" in low or "inkling2" in low:
        return "inkling2mini"
    if any(tok in low for tok in ("qwen3.8", "qwen38", "flash-next", "q38fn", "q38")):
        return "q38"
    if any(tok in low for tok in ("qwen4", "trunk40", "q40")):
        return "q40"
    return ""


def _normalize_family_tag(raw: str) -> str:
    low = (raw or "").strip().lower()
    if low in ("qwen4", "q40"):
        return "q40"
    if low in ("qwen38fn", "q38fn", "q38", "flash-next"):
        return "q38"
    if low in ("glimmer", "glimmer15"):
        return "glimmer15"
    if low in ("nemochonk", "ncx"):
        return "nemochonk"
    if low in ("inkling2mini", "inkling", "ink"):
        return "inkling2mini"
    return detect_family_from_text(low)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1073741824:
        return f"{num_bytes / 1073741824.0:.2f} GB"
    return f"{num_bytes / 1048576.0:.1f} MB"


def _meta_bundle(family: str) -> dict[str, Any]:
    cmap = _catalog_map()
    if not family or family not in cmap:
        return {
            "family": "",
            "family_short": "AUTO-DETECT",
            "uses_engram": False,
            "engram_label": "Auto — enabled after model detect",
            "layout_format": "",
            "relayout_tool": "",
            "pills": ["pack\\dense.bin (Qwen)", "*.fq4.json (Glimmer)", "*.strata (NemoChonk)", "direct .gguf (Inkling)"],
        }
    fam = family
    m = cmap.get(fam, {})
    uses = bool(m.get("uses_engram", fam in ("q40", "q38")))
    pills = list(m.get("pills") or [])
    if len(pills) < 4:
        pills = ["pack\\dense.bin", "trunk40-*.gguf", "dflash2 / mtp-rt\\", "BF16 engram"]
    return {
        "family": fam,
        "family_short": str(m.get("short") or fam.upper()),
        "uses_engram": uses,
        "engram_label": str(m.get("engram_label") or ("PLE / Engram shard" if uses else "Not used (ple_gguf: null)")),
        "layout_format": str(m.get("layout_format") or ""),
        "relayout_tool": str(m.get("relayout_tool") or ""),
        "pills": pills[:4],
    }


def _scan_dir_artifacts(root: Path) -> dict[str, Any]:
    pack_dir = ""
    dense_found = False
    index_found = False
    mtp_dir = ""
    mtp_sidecar = ""
    dflash2_pack = ""
    dspark_file = ""
    profile_path = ""
    fq4_target = ""
    fq4_bin = ""
    fq4_draft = ""
    strata_main = ""
    strata_dmtp = ""
    strata_vis = ""
    gguf_trunk = ""
    gguf_stock_shard1 = ""
    gguf_stock_single = ""
    gguf_stock_bytes = 0
    gguf_ple = ""
    gguf_vision = ""
    for dirpath, _dirnames, filenames in os.walk(root):
        dpath = Path(dirpath)
        dlow = dpath.name.lower()
        has_dense = (dpath / "dense.bin").is_file()
        has_index = (dpath / "index.txt").is_file()
        if "mtp" in dlow:
            if not mtp_dir and ((dpath / "experts.bin").is_file() or has_dense):
                mtp_dir = str(dpath)
        else:
            if has_dense:
                dense_found = True
            if has_index:
                index_found = True
            if not pack_dir and has_dense and has_index:
                pack_dir = str(dpath)
        for fn in sorted(filenames):
            low = fn.lower()
            full = str(dpath / fn)
            if not profile_path and "expert-profile" in low and low.endswith(".bin"):
                profile_path = full
            elif not dflash2_pack and low.endswith(".pack") and ("dflash" in low or low.startswith("df2")):
                dflash2_pack = full
            elif not dflash2_pack and low == "dflash2.bin" and (dpath / "manifest.json").is_file():
                dflash2_pack = full
            elif low.endswith(".fq4.json"):
                if "draft" in low or "assistant" in low:
                    if not fq4_draft:
                        fq4_draft = full
                elif not fq4_target:
                    fq4_target = full
            elif low.endswith(".fq4bin") and not fq4_bin:
                fq4_bin = full
            elif low.endswith(".strata"):
                if "dmtp" in low and not strata_dmtp:
                    strata_dmtp = full
                elif "vision" in low and not strata_vis:
                    strata_vis = full
                elif not strata_main:
                    strata_main = full
            elif low.endswith(".gguf"):
                if "mmproj" in low and not gguf_vision:
                    gguf_vision = full
                elif not mtp_sidecar and low.startswith("mtp-"):
                    mtp_sidecar = full
                elif not dspark_file and low.startswith("dspark"):
                    dspark_file = full
                elif not dflash2_pack and low.startswith("dflash"):
                    dflash2_pack = full
                elif any(t in low for t in ("ngram", "engram", "ple")) and not gguf_ple:
                    gguf_ple = full
                elif "trunk" in low and not gguf_trunk:
                    gguf_trunk = full
                elif "-00001-of-" in low and not gguf_stock_shard1:
                    gguf_stock_shard1 = full
                    try:
                        gguf_stock_bytes = os.path.getsize(full)
                    except OSError:
                        pass
                elif not gguf_stock_single:
                    gguf_stock_single = full
    return {
        "pack_dir": pack_dir, "dense_found": dense_found, "index_found": index_found,
        "mtp_dir": mtp_dir, "mtp_sidecar": mtp_sidecar, "dflash2_pack": dflash2_pack, "dspark_file": dspark_file, "profile_path": profile_path,
        "fq4_target": fq4_target, "fq4_bin": fq4_bin, "fq4_draft": fq4_draft,
        "strata_main": strata_main, "strata_dmtp": strata_dmtp, "strata_vis": strata_vis,
        "gguf_trunk": gguf_trunk, "gguf_stock_shard1": gguf_stock_shard1,
        "gguf_stock_single": gguf_stock_single, "gguf_stock_bytes": gguf_stock_bytes,
        "gguf_ple": gguf_ple, "gguf_vision": gguf_vision,
    }


def _drafter_meta(art: dict[str, Any], fam: str) -> dict[str, Any]:
    df2 = art.get("dflash2_pack") or ""
    dsp = art.get("dspark_file") or ""
    mtp_dir = art.get("mtp_dir") or ""
    mtp_sc = art.get("mtp_sidecar") or ""
    fq4_d = art.get("fq4_draft") or ""
    dmtp = art.get("strata_dmtp") or ""
    if fam == "glimmer15":
        dk, dp = ("fq4_draft", fq4_d) if fq4_d else ("none", "")
    elif fam == "nemochonk":
        dk, dp = ("dmtp5", dmtp) if dmtp else ("none", "")
    elif df2:
        dk, dp = "dflash2", df2
    elif mtp_dir:
        dk, dp = "mtp", mtp_dir
    elif mtp_sc:
        dk, dp = "mtp", mtp_sc
    elif dsp:
        dk, dp = "dspark", dsp
    else:
        dk, dp = "none", ""
    return {
        "dflash2_pack": df2, "dspark_file": dsp,
        "mtp_sidecar": mtp_sc,
        "drafter_kind": dk,
        "drafter_path": dp,
        "has_builtin_mtp": bool(mtp_dir or mtp_sc),
    }


def inspect_folder(path_str: str, repo_root: Path | None = None) -> dict[str, Any]:
    """Inspect a model folder using ``shard_scan.py`` GGUF headers plus FQ4/strata/pack rules."""
    repo = repo_root or ui_actions.resolve_repo_root()
    raw = (path_str or "").strip()
    if not raw:
        mb = _meta_bundle("")
        return {"ok": True, "path": "", "ready": False, "complete": False, "verdict_kind": 0, "verdict_title": "", "verdict_detail": "", "verdict_action": "", "verdict_mode": 0, "missing": [], "pill_states": [False, False, False, False], "pill_required": [True, True, True, True], **mb}
    root = Path(raw)
    if not root.exists():
        mb = _meta_bundle("")
        return {"ok": False, "path": raw, "ready": False, "complete": False, "verdict_kind": 3, "verdict_title": "Folder not found", "verdict_detail": f"{raw} does not exist.", "verdict_action": "Check again", "verdict_mode": 3, "missing": ["folder"], "pill_states": [False, False, False, False], "pill_required": [True, True, True, True], **mb}

    art = _scan_dir_artifacts(root if root.is_dir() else root.parent)
    if root.is_file():
        rlow = root.name.lower()
        if rlow.endswith(".fq4.json"):
            art["fq4_target"] = str(root)
        elif rlow.endswith(".strata") and "dmtp" not in rlow and "vision" not in rlow:
            art["strata_main"] = str(root)
        elif rlow.endswith(".gguf"):
            art["gguf_stock_single"] = str(root)

    # Header-aware GGUF classification via terminal/bin/shard_scan.py (never guesses engram/vision from names alone).
    header_engram = ""
    header_qtype = ""
    header_vision = ""
    header_arch = ""
    header_name = ""
    header_missing: list[int] = []
    header_entry = ""
    scan_mod = _load_shard_scan(repo)
    if scan_mod is not None and root.is_dir():
        try:
            sres = scan_mod.scan(str(root))
            for ent in sres.get("connectors", []) or []:
                if not ent.get("backup") and not header_vision:
                    header_vision = str(ent.get("path") or "")
            for ent in sres.get("other", []) or []:
                if not ent.get("backup") and ent.get("role") == "engram" and not header_engram:
                    header_engram = str(ent.get("path") or "")
                    header_qtype = str(ent.get("engram_qtype") or "")
            for cand in sres.get("candidates", []) or []:
                for eng in cand.get("engrams", []) or []:
                    if not eng.get("backup") and not header_engram:
                        header_engram = str(eng.get("path") or "")
                        header_qtype = str(eng.get("qtype") or "")
                if cand.get("serves_experts") and not header_entry:
                    header_entry = str(cand.get("entry") or "")
                    header_missing = list(cand.get("missing_members") or [])
                    if not header_arch:
                        header_arch = str(cand.get("arch") or "")
                    if not header_name:
                        header_name = str(cand.get("model_name") or "")
        except Exception:
            pass

    ple_path = header_engram or art["gguf_ple"]
    vision_path = header_vision or art["gguf_vision"] or art["strata_vis"]

    # 1. Glimmer 1.5 FQ4 container
    if art["fq4_target"]:
        mb = _meta_bundle("glimmer15")
        has_bin = bool(art["fq4_bin"])
        has_draft = bool(art["fq4_draft"])
        return {
            "ok": True, "path": raw, "format": "fq4",
            "pack_dir": "", "dense_found": has_bin, "index_found": True,
            "model_file": art["fq4_target"], "ple_path": "", "engram_qtype": "",
            "mtp_dir": "", "draft_file": art["fq4_draft"], "vision_file": vision_path,
            "profile_path": art["profile_path"], "stock_shard": "",
            "ready": True, "complete": True, "missing": [],
            "pill_states": [True, has_bin, has_draft, False],
            "pill_required": [True, True, False, False],
            "verdict_kind": 1, "verdict_title": "Glimmer 1.5 FQ4 container found",
            "verdict_detail": f"{Path(art['fq4_target']).name}  ·  no engram/PLE needed",
            "verdict_action": "Use this folder", "verdict_mode": 1, **_drafter_meta(art, mb["family"]), **mb,
        }

    # 2. NemoChonk .strata pack
    if art["strata_main"]:
        mb = _meta_bundle("nemochonk")
        has_dmtp = bool(art["strata_dmtp"])
        has_vis = bool(art["strata_vis"])
        return {
            "ok": True, "path": raw, "format": "strata",
            "pack_dir": "", "dense_found": True, "index_found": True,
            "model_file": art["strata_main"], "ple_path": "", "engram_qtype": "",
            "mtp_dir": "", "draft_file": art["strata_dmtp"], "vision_file": vision_path,
            "profile_path": art["profile_path"], "stock_shard": "",
            "ready": True, "complete": True, "missing": [],
            "pill_states": [True, has_dmtp, has_vis, False],
            "pill_required": [True, False, False, False],
            "verdict_kind": 1, "verdict_title": "NemoChonk .strata pack found",
            "verdict_detail": f"{Path(art['strata_main']).name}  ·  no engram/PLE needed",
            "verdict_action": "Use this folder", "verdict_mode": 1, **_drafter_meta(art, mb["family"]), **mb,
        }

    # 3. Classify family from header arch/model_name + paths
    hint_text = " ".join([raw, header_arch, header_name, art["gguf_trunk"], art["gguf_stock_shard1"], art["gguf_stock_single"], header_entry])
    detected = detect_family_from_text(hint_text)
    mb = _meta_bundle(detected)

    # 4. Direct GGUF families (ink, glimmer15 GGUF, nemochonk GSQ-RCO GGUF)
    if not mb["uses_engram"] and (art["gguf_stock_single"] or art["gguf_trunk"] or header_entry):
        mfile = art["gguf_trunk"] or header_entry or art["gguf_stock_single"]
        is_ink = mb["family"] == "inkling2mini"
        return {
            "ok": True, "path": raw, "format": "gguf_direct",
            "pack_dir": "", "dense_found": True, "index_found": False,
            "model_file": mfile, "ple_path": "", "engram_qtype": "",
            "mtp_dir": "", "draft_file": "", "vision_file": vision_path,
            "profile_path": art["profile_path"], "stock_shard": "",
            "ready": True, "complete": len(header_missing) == 0,
            "missing": [f"shard {i+1}" for i in header_missing],
            "pill_states": [True, False, bool(art["dflash2_pack"] or art["dspark_file"]), False],
            "pill_required": [True, False, False, False],
            "verdict_kind": 1,
            "verdict_title": "Direct GGUF model found — ready to load" if is_ink else f"{mb['family_short']} GGUF found — ready to load",
            "verdict_detail": f"{Path(mfile).name}  ·  no pack or engram/PLE needed",
            "verdict_action": "Use this folder", "verdict_mode": 1, **_drafter_meta(art, mb["family"]), **mb,
        }

    # 5. Qwen4 / Qwen3.8 pack + trunk + header-verified engram/PLE
    has_pack = bool(art["pack_dir"])
    has_trunk = bool(art["gguf_trunk"])
    has_mtp = bool(art["mtp_dir"])
    has_ple = bool(ple_path)
    missing: list[str] = []
    if not has_pack:
        missing.append("pack folder (dense.bin + index.txt)")
    if not has_trunk:
        missing.append("trunk GGUF")
    if not has_ple:
        missing.append(mb["engram_label"])
    if header_missing:
        missing.extend(f"shard {i+1}" for i in header_missing)

    has_any_draft = bool(has_mtp or art["dflash2_pack"] or art["mtp_sidecar"] or art["dspark_file"])
    pill_states = [art["dense_found"] and art["index_found"], has_trunk, has_any_draft, has_ple]
    if has_pack or has_trunk:
        parts: list[str] = []
        if has_pack:
            parts.append(f"pack {Path(art['pack_dir']).name}")
        if has_trunk:
            parts.append(Path(art["gguf_trunk"]).name)
        if has_ple:
            qtag = f" ({header_qtype})" if header_qtype else ""
            parts.append(f"PLE/engram{qtag} {Path(ple_path).name}")
        if art["dflash2_pack"]:
            parts.append("DFlash2 pack")
        if has_mtp:
            parts.append("MTP rt")
        elif art["mtp_sidecar"]:
            parts.append("MTP sidecar")
        if art["profile_path"]:
            parts.append("expert profile")
        full = has_pack and has_trunk
        return {
            "ok": True, "path": raw, "format": "pack_gguf",
            "pack_dir": art["pack_dir"], "dense_found": art["dense_found"], "index_found": art["index_found"],
            "model_file": art["gguf_trunk"], "ple_path": ple_path, "engram_qtype": header_qtype,
            "mtp_dir": art["mtp_dir"], "draft_file": "", "vision_file": vision_path,
            "profile_path": art["profile_path"], "stock_shard": "",
            "ready": full, "complete": full and has_ple, "missing": missing,
            "pill_states": pill_states, "pill_required": [True, True, True, True],
            "verdict_kind": 1 if full else 2,
            "verdict_title": "Prepared Strata pack found" if full else ("Trunk GGUF found — no complete pack yet" if not has_pack else "Runtime pack found — no trunk GGUF yet"),
            "verdict_detail": "  ·  ".join(parts) if parts else "Check folder contents",
            "verdict_action": "Use this folder", "verdict_mode": 1, **_drafter_meta(art, mb["family"]), **mb,
        }

    if art["dense_found"] or art["index_found"]:
        return {
            "ok": True, "path": raw, "format": "partial_pack",
            "pack_dir": "", "dense_found": art["dense_found"], "index_found": art["index_found"],
            "model_file": "", "ple_path": ple_path, "engram_qtype": header_qtype,
            "mtp_dir": art["mtp_dir"], "draft_file": "", "vision_file": vision_path,
            "profile_path": art["profile_path"], "stock_shard": "",
            "ready": False, "complete": False, "missing": missing,
            "pill_states": pill_states, "pill_required": [True, True, True, True],
            "verdict_kind": 2, "verdict_title": "Partial pack — needs both dense.bin and index.txt",
            "verdict_detail": "Keep dense.bin and index.txt in the same pack\\ directory.",
            "verdict_action": "Check again", "verdict_mode": 3, **_drafter_meta(art, mb["family"]), **mb,
        }

    stock = art["gguf_stock_shard1"] or art["gguf_stock_single"]
    if stock:
        sz = art["gguf_stock_bytes"]
        if not sz:
            try:
                sz = os.path.getsize(stock)
            except OSError:
                sz = 0
        role = "shard 1" if art["gguf_stock_shard1"] else "single file"
        return {
            "ok": True, "path": raw, "format": "stock_gguf",
            "pack_dir": "", "dense_found": False, "index_found": False,
            "model_file": "", "ple_path": ple_path, "engram_qtype": header_qtype,
            "mtp_dir": art["mtp_dir"], "draft_file": "", "vision_file": vision_path,
            "profile_path": art["profile_path"], "stock_shard": stock,
            "ready": False, "complete": False, "missing": missing,
            "pill_states": pill_states, "pill_required": [True, True, True, True],
            "verdict_kind": 2, "verdict_title": "Stock GGUF download — not prepared yet",
            "verdict_detail": f"{Path(stock).name}  ·  {_format_bytes(sz)}  ·  {role}  ·  prepare into a pack",
            "verdict_action": "Prepare this GGUF", "verdict_mode": 2, **_drafter_meta(art, mb["family"]), **mb,
        }

    if ple_path:
        qtag = f" ({header_qtype})" if header_qtype else ""
        return {
            "ok": True, "path": raw, "format": "engram_only",
            "pack_dir": "", "dense_found": False, "index_found": False,
            "model_file": "", "ple_path": ple_path, "engram_qtype": header_qtype,
            "mtp_dir": art["mtp_dir"], "draft_file": "", "vision_file": vision_path,
            "profile_path": art["profile_path"], "stock_shard": "",
            "ready": False, "complete": False, "missing": ["pack folder", "trunk GGUF"],
            "pill_states": pill_states, "pill_required": [True, True, True, True],
            "verdict_kind": 4, "verdict_title": f"Engram / PLE table found{qtag}",
            "verdict_detail": f"{Path(ple_path).name}  ·  pick it in N-GRAM / ENGRAM / PLE below",
            "verdict_action": "", "verdict_mode": 0, **_drafter_meta(art, mb["family"]), **mb,
        }

    return {
        "ok": True, "path": raw, "format": "empty",
        "pack_dir": "", "dense_found": False, "index_found": False,
        "model_file": "", "ple_path": "", "engram_qtype": "",
        "mtp_dir": art["mtp_dir"], "draft_file": "", "vision_file": vision_path,
        "profile_path": art["profile_path"], "stock_shard": "",
        "ready": False, "complete": False, "missing": missing,
        "pill_states": pill_states, "pill_required": [True, True, True, True],
        "verdict_kind": 3, "verdict_title": "Nothing usable found here",
        "verdict_detail": "No pack, .fq4.json, .strata, trunk GGUF, or stock download inside.",
        "verdict_action": "Check again", "verdict_mode": 3, **_drafter_meta(art, mb["family"]), **mb,
    }


def parse_serve_config(doc: dict[str, Any], label: str = "config.json") -> dict[str, Any]:
    """Normalize either canonical ``schema_version: 2`` or legacy flat v1 serve JSON."""
    warnings: list[str] = []
    if not isinstance(doc, dict):
        return {"ok": False, "error": "config root must be a JSON object", "warnings": warnings}

    schema_v = doc.get("schema_version")
    canon_doc, _renamed = config_migrate.canonicalize_env_to_strata(doc)
    env_clean = dict(canon_doc.get("env") or {}) if isinstance(canon_doc.get("env"), dict) else {}

    if schema_v == 2 or ("identity" in doc and "paths" in doc):
        is_nested = any(isinstance(doc.get(k), dict) for k in ("identity", "paths", "media"))
        if is_nested:
            try:
                q4_setup._validate_serve_v2_or_raise(doc, label)
            except Exception as exc:
                warnings.append(str(exc))
        ident = doc.get("identity") if isinstance(doc.get("identity"), dict) else {}
        paths = doc.get("paths") if isinstance(doc.get("paths"), dict) else {}
        ctx = doc.get("context") if isinstance(doc.get("context"), dict) else {}
        draft = doc.get("draft") if isinstance(doc.get("draft"), dict) else {}
        media = doc.get("media") if isinstance(doc.get("media"), dict) else {}
        fam = _normalize_family_tag(str(ident.get("family") or ident.get("model_name") or doc.get("model") or "")) or "q40"
        mb = _meta_bundle(fam)
        ple = str(paths.get("ple_gguf") or doc.get("ple_gguf") or "")
        raw_ctx = ctx.get("max_tokens") if ctx else doc.get("context")
        raw_kvr = ctx.get("kv_resident_tokens") if ctx else doc.get("kv_resident")
        raw_res = ctx.get("vram_reserve_mib") if ctx else doc.get("reserve_mib")
        engram_on = bool(doc.get("engram_enabled", bool(ple))) if not is_nested else bool(ple)
        return {
            "ok": True, "schema_version": 2, "flat_setup": not is_nested, **mb,
            "model_name": str(ident.get("model_name") or doc.get("model") or ""),
            "exe": str(ident.get("exe") or ""),
            "port": int(ident.get("port") or doc.get("port") or 23420),
            "host": "127.0.0.1",
            "pack_dir": str(paths.get("pack") or doc.get("pack_dir") or ""),
            "model_file": str(paths.get("model") or doc.get("trunk_gguf") or ""),
            "dense_same_as_trunk": bool(paths.get("dense_gguf") and paths.get("dense_gguf") == paths.get("model")),
            "ple_path": ple if mb["uses_engram"] else "",
            "ple_io": "direct",
            "no_ple": (not mb["uses_engram"]) or (not engram_on),
            "expert_profile": str(paths.get("expert_profile") or ""),
            "kv_format": str(ctx.get("kv_format") or doc.get("kv_format") or ""),
            "max_context": int(raw_ctx) if isinstance(raw_ctx, (int, float)) and raw_ctx > 0 else None,
            "kv_resident": int(raw_kvr) if isinstance(raw_kvr, (int, float)) else None,
            "vram_reserve_mib": int(raw_res) if isinstance(raw_res, (int, float)) else None,
            "mtp_dir": str(draft.get("model") or doc.get("draft_model") or doc.get("qwen4_mtp") or ""),
            "drafting": str(doc.get("drafting") or doc.get("drafter") or draft.get("mode") or "auto"),
            "drafter_builtin": bool(doc.get("drafter_builtin", False)),
            "vision_mmproj": str(media.get("mmproj") or ""),
            "vision_exe": str(media.get("exe") or ""),
            "vision_on": str(media.get("vision_mode") or "off") != "off",
            "env": env_clean, "warnings": warnings,
        }

    # Legacy flat v1 serve JSON (`args` list)
    args = [str(x) for x in (doc.get("args") or [])] if isinstance(doc.get("args"), list) else []
    parsed: dict[str, Any] = {
        "pack_dir": "", "model_file": "", "dense_same_as_trunk": False,
        "ple_path": "", "ple_io": "direct", "no_ple": False, "expert_profile": "",
        "kv_format": "", "max_context": None, "kv_resident": None, "prefill_tokens": None,
        "vram_reserve_mib": None, "conv_cache_mib": None, "parallel_slots": None,
        "mtp_dir": str(doc.get("draft_model") or doc.get("qwen4_mtp") or ""), "drafting": str(doc.get("drafting") or "auto"), "drafter_builtin": bool(doc.get("drafter_builtin", False)), "spec_len": None, "spec_min_p": "", "deterministic": False,
        "vision_mmproj": "", "vision_exe": "", "vision_on": False,
    }
    i = 0
    while i < len(args):
        k = args[i]
        v = args[i + 1] if i + 1 < len(args) else ""
        if k == "--pack": parsed["pack_dir"] = v; i += 2
        elif k == "--native": parsed["model_file"] = v; i += 2
        elif k == "--native-dense-gguf": parsed["dense_same_as_trunk"] = True; i += 2
        elif k == "--ple-gguf": parsed["ple_path"] = v; i += 2
        elif k == "--ple-io": parsed["ple_io"] = v; i += 2
        elif k == "--no-ple": parsed["no_ple"] = True; i += 1
        elif k == "--expert-profile": parsed["expert_profile"] = v; i += 2
        elif k == "--kv": parsed["kv_format"] = v; i += 2
        elif k == "--max-context": parsed["max_context"] = int(v) if v.isdigit() else None; i += 2
        elif k == "--kv-resident": parsed["kv_resident"] = int(v) if v.isdigit() else None; i += 2
        elif k == "--prefill": parsed["prefill_tokens"] = int(v) if v.isdigit() else None; i += 2
        elif k == "--vram-reserve-mib": parsed["vram_reserve_mib"] = int(v) if v.isdigit() else None; i += 2
        elif k == "--conversation-cache-mib": parsed["conv_cache_mib"] = int(v) if v.isdigit() else None; i += 2
        elif k == "--parallel": parsed["parallel_slots"] = int(v) if v.isdigit() else None; i += 2
        elif k == "--draft": parsed["drafting"] = v; i += 2
        elif k in ("--mtp", "--draft-model", "--dspark"): parsed["mtp_dir"] = v; i += 2
        elif k == "--spec": parsed["spec_len"] = int(v) if v.isdigit() else None; i += 2
        elif k == "--spec-min-p": parsed["spec_min_p"] = v; i += 2
        elif k == "--deterministic": parsed["deterministic"] = True; i += 1
        elif k == "--vision": parsed["vision_on"] = True; i += 1
        elif k == "--mmproj": parsed["vision_mmproj"] = v; i += 2
        elif k == "--vision-exe": parsed["vision_exe"] = v; i += 2
        else: i += 1

    fam = _normalize_family_tag(str(doc.get("model_name") or parsed["model_file"] or doc.get("exe") or "")) or "q40"
    mb = _meta_bundle(fam)
    if not mb["uses_engram"]:
        parsed["ple_path"] = ""
        parsed["no_ple"] = True
    warnings.append("Legacy flat v1 config detected; consider migrating to schema_version: 2.")
    return {
        "ok": True, "schema_version": 1, **mb,
        "model_name": str(doc.get("model_name") or ""),
        "exe": str(doc.get("exe") or ""),
        "port": int(doc.get("port") or 23420),
        "host": str(doc.get("host") or "127.0.0.1"),
        **parsed, "env": env_clean, "warnings": warnings,
    }




def _find_tuner_binary(repo_root: Path, therock_root: Path | None = None) -> tuple[str, str]:
    """Locate ``tune_rocblas_v2`` (preferred) or legacy ``tune_rocblas`` without executing it."""
    is_win = os.name == "nt"
    v2_names = ("tune_rocblas_v2.exe",) if is_win else ("tune_rocblas_v2",)
    v1_names = ("tune_rocblas.exe",) if is_win else ("tune_rocblas",)
    roots: list[Path] = [repo_root / "terminal" / "tools" / "bin"]
    if therock_root is not None:
        roots.extend([therock_root / "bin", therock_root])
    for d in sorted(repo_root.glob("build*")):
        if d.is_dir():
            roots.extend([d, d / "Release"])
    for d in sorted((repo_root / "terminal").glob("*build*")):
        if d.is_dir():
            roots.extend([d, d / "Release"])
    for base in roots:
        for nm in v2_names:
            cand = base / nm
            if cand.is_file():
                return str(cand), "v2"
    for base in roots:
        for nm in v1_names:
            cand = base / nm
            if cand.is_file():
                return str(cand), "v1-legacy"
    return "", ""


def inspect_rocblas_tuning(
    repo_root: str | Path,
    family: str = "",
    tables_dir: str = "",
    *,
    explicit_therock_root: str | Path | None = None,
    os_tag_override: str = "",
) -> dict[str, Any]:
    """Inspect active TheRock ``rocblas`` sha16 identity and ``STRATA_ROCBLAS_TUNING_V2`` tables.

    Reuses ``strata_control.therock`` and ``strata_control.tune_hermetic`` so neither the Web UI
    nor the WinForms launcher duplicates V2 header parsing or falls back to legacy v1 flags.
    """
    root = Path(repo_root)
    os_tag = os_tag_override or ("windows" if os.name == "nt" else "linux")
    fam = _normalize_family_tag(family)
    if fam in ("q40", "qwen4"):
        geometry = "q4_lite"
    elif fam in ("q38", "qwen38fn"):
        geometry = "flash_next"
    else:
        geometry = ""

    lib_sha16 = ""
    rocblas_path = ""
    rocblas_version = ""
    therock_root: Path | None = None
    tr_tables_base: Path | None = None
    try:
        ident = tune_hermetic.active_rocblas_identity(explicit_root=explicit_therock_root, repo_root=root)
        therock_root, tr_tables_base = ident.root, ident.tables_dir.parent
        lib_sha16, rocblas_path, rocblas_version = ident.lib_sha16, str(ident.rocblas_path), ident.rocblas_version
    except Exception:
        try:
            stack = therock.discover_therock(explicit_root=str(explicit_therock_root) if explicit_therock_root else None, repo_root=root)
            if stack is not None:
                therock_root = stack.root
                rocblas_version = stack.rocblas_version or ""
        except Exception:
            pass

    scan_dirs: list[Path] = []
    if tables_dir and Path(tables_dir).is_dir():
        scan_dirs.append(Path(tables_dir))
    if therock_root is not None:
        tr_tables = tr_tables_base or (therock_root.resolve().parent / "tables")
        for sub in (tr_tables / lib_sha16 if lib_sha16 else None, tr_tables / "current"):
            if sub is not None and sub.is_dir() and sub not in scan_dirs:
                scan_dirs.append(sub)
    for mp in sorted((root / "models").glob("*/tables")):
        if mp.is_dir() and mp not in scan_dirs:
            scan_dirs.append(mp)
    hip_dir = root / "terminal" / "tools" / "hip"
    if hip_dir.is_dir() and hip_dir not in scan_dirs:
        scan_dirs.append(hip_dir)

    seen: set[str] = set()
    bundled: list[dict[str, Any]] = []
    matched: list[dict[str, Any]] = []
    for d in scan_dirs:
        for txt in sorted(d.glob("*.txt")):
            key = txt.name.lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                hdr, _, rows = tune_hermetic.parse_v2_table(txt.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if hdr.os_tag != os_tag:
                continue
            entry = {
                "path": str(txt),
                "name": txt.name,
                "arch": hdr.arch,
                "version": hdr.version,
                "os": hdr.os_tag,
                "lib_sha16": hdr.lib_sha16,
                "mp": hdr.mp,
                "rows": len(rows),
            }
            bundled.append(entry)
            if lib_sha16 and hdr.lib_sha16 == lib_sha16:
                matched.append(entry)

    tuner_exe, tuner_version = _find_tuner_binary(root, therock_root)
    out_base = (
        ((tr_tables_base or therock_root.resolve().parent / "tables") / lib_sha16)
        if (therock_root is not None and lib_sha16)
        else (root / "therock" / "tables" / (lib_sha16 or "pending"))
    )
    recommended_args: list[str] = []
    if geometry:
        tag = f"{geometry}-{lib_sha16 or 'local'}"
        recommended_args = [
            "--geometry", geometry,
            "--min-gain", "1.05",
            "--ci", "0.95",
            "--paired-rounds", "8",
            "--l2-flush-mib", "128",
            "--cache", str(out_base / f"cache-{tag}.tsv"),
            "--evidence-out", str(out_base / f"evidence-{tag}.jsonl"),
            "--tuning-out", str(out_base / f"rocblas-v2-{tag}.txt"),
            "--note", f"launcher-v2 {tag}",
        ]

    if lib_sha16 and matched:
        status = "active"
        summary = f"V2 active (lib={lib_sha16}, {len(matched)} table{'s' if len(matched) != 1 else ''})"
    elif lib_sha16 and bundled:
        status = "mismatch"
        summary = f"lib={lib_sha16} has no matching V2 table ({len(bundled)} bundled for other hash)"
    elif lib_sha16:
        status = "missing"
        summary = f"No V2 table for lib={lib_sha16} — run tune_rocblas_v2"
    elif bundled:
        status = "bundled"
        summary = f"{len(bundled)} V2 {os_tag} table(s) bundled — install TheRock to verify lib sha16"
    else:
        status = "no_runtime"
        summary = "No TheRock runtime or V2 tables detected"

    return {
        "ok": True,
        "status": status,
        "summary": summary,
        "os": os_tag,
        "family": fam,
        "geometry": geometry,
        "needs_custom_cases": bool(fam and not geometry),
        "lib_sha16": lib_sha16,
        "rocblas_path": rocblas_path,
        "rocblas_version": rocblas_version,
        "tables_dir": str(out_base),
        "matched_tables": matched[:12],
        "bundled_count": len(bundled),
        "bundled_tables": bundled[:12],
        "tuner_exe": tuner_exe,
        "tuner_version": tuner_version,
        "recommended_args": recommended_args,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shared modular UI parser bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect-folder")
    p_ins.add_argument("--path", required=True)
    p_cfg = sub.add_parser("parse-config")
    p_cfg.add_argument("--path", required=True)
    p_val = sub.add_parser("validate-config")
    p_val.add_argument("--path", required=True)
    p_tun = sub.add_parser("inspect-tuning")
    p_tun.add_argument("--family", default="")
    p_tun.add_argument("--tables-dir", default="")
    args = ap.parse_args(argv)
    if args.cmd == "inspect-folder":
        print(json.dumps(inspect_folder(args.path), ensure_ascii=False))
        return 0
    if args.cmd == "inspect-tuning":
        print(json.dumps(inspect_rocblas_tuning(Path(__file__).resolve().parents[2], args.family, args.tables_dir), ensure_ascii=False))
        return 0
    cfg_path = Path(args.path)
    if not cfg_path.is_file():
        print(json.dumps({"ok": False, "error": f"file not found: {cfg_path}"}))
        return 1
    try:
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    if args.cmd == "parse-config":
        print(json.dumps(parse_serve_config(doc, cfg_path.name), ensure_ascii=False))
        return 0
    if doc.get("schema_version") == 2:
        try:
            q4_setup._validate_serve_v2_or_raise(doc, cfg_path.name)
            print(json.dumps({"ok": True, "schema_version": 2, "warnings": []}))
        except Exception as exc:
            print(json.dumps({"ok": False, "schema_version": 2, "error": str(exc)}))
            return 1
    else:
        rep = config_migrate.plan_file_migration(cfg_path)
        print(json.dumps({"ok": True, "schema_version": 1, "migration_plan": str(rep)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
