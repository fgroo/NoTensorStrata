#!/usr/bin/env python3
"""shard_scan.py — classify GGUF files in a models root and group them into models.

Roles are read from the files' own GGUF headers (KV metadata + tensor names),
never from filenames or hardcoded paths:

  connector  general.architecture == clip (the mmproj vision projector)
  engram     carries a per_layer_token_embd.weight tensor (the PLE table)
  mtp        tensors named mtp.* / nextn* (the draft head)
  experts    a split GGUF set carrying blk.* / token_embd tensors (the MoE run)
  metadata   a split member with no tensors (its siblings carry the weights)
  lora       tensors under lora.*

A "candidate" is one model: all files of a split set in the same directory.
The complete-candidates list is what the launchers serve from.  A candidate's quant_tag is read off its
shard's own name (the pinned files of strata_control/manifests/q40.py: UD-IQ3_XXS -> iq3_xxs,
GSQ-RCO-IQ3_XXS -> gsq3xxs) wherever the files lie - a quant folder or flat in the family folder
(strata_control/layout.py, 08.12.: "every shard in a single unnested folder"); "" when the name is not
one of the manifest's or the manifest is not in this tree.

usage:
  shard_scan.py [--json] [--root DIR]     # DIR defaults to $MODELS_ROOT or ./models

Output (human) lists candidates with their roles; --json prints one JSON object.
"""

import fnmatch
import json
import os
import re
import struct
import sys
from collections import defaultdict

# GGUF metadata value types (GGUF v2/v3 spec)
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# partial GGML quant-type map, for the engram flavor note only (30 = BF16: the table the folder holds
# when the pin says Q8_0 - the 10.12. wound; it must be named, not "type30")
_QTYPE = {0: "F32", 1: "F16", 2: "Q4_0", 6: "Q5_0", 8: "Q8_0", 20: "IQ4_NL", 24: "IQ1_S", 30: "BF16"}

_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _read_string(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def read_header(path):
    """Return (kvs, tensor_names) — reads only the header, never the tensor data."""
    kvs, tensors = {}, []
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        struct.unpack("<I", f.read(4))  # version
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        for _ in range(n_kv):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            if vtype == 9:  # array: type, count, values (skim, keep first few)
                (etype,) = struct.unpack("<I", f.read(4))
                (count,) = struct.unpack("<Q", f.read(8))
                if etype == 8:
                    kvs[key] = [_read_string(f) for _ in range(min(count, 4))]
                    # fast-forward remaining strings
                    for _ in range(count - 4):
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                    kvs[key] = kvs[key] if count <= 4 else kvs[key] + [f"<{count - 4} more>"]
                else:
                    fmt = _SCALAR.get(etype)
                    if fmt is None:
                        raise ValueError(f"unknown array elem type {etype}")
                    f.seek(struct.calcsize(fmt) * count, 1)
                    kvs[key] = f"<{count} values>"
            elif vtype == 8:
                kvs[key] = _read_string(f)
            elif vtype in _SCALAR:
                size = struct.calcsize(_SCALAR[vtype])
                kvs[key] = struct.unpack(_SCALAR[vtype], f.read(size))[0]
            else:
                raise ValueError(f"unknown metadata type {vtype}")
        for _ in range(n_tensors):
            name = _read_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            f.seek(8 * n_dims, 1)
            (qtype,) = struct.unpack("<I", f.read(4))
            f.seek(8, 1)  # offset
            tensors.append((name, qtype))
    return kvs, tensors


def classify(kvs, tensors):
    names = [n for n, _ in tensors]
    arch = kvs.get("general.architecture", "")
    if arch == "clip" or any(n.startswith(("mm.", "mmproj")) for n in names):
        return "connector"
    if any(n.startswith(("mtp.", "nextn")) for n in names):
        return "mtp"
    if "per_layer_token_embd.weight" in names:
        return "engram"
    if any(n.startswith("lora.") or ".lora" in n for n in names):
        return "lora"
    if not names:
        return "metadata"
    if any(n.startswith(("blk.", "token_embd", "output.")) for n in names):
        return "experts"
    return "unknown"


_MANIFEST_TAGS: dict[str, str] | None = None


def _manifest_tags() -> dict[str, str]:
    """The q40 manifest's shard names by quant tag (its own published names), once a process; empty without the manifest."""
    global _MANIFEST_TAGS
    if _MANIFEST_TAGS is None:
        tags: dict[str, str] = {}
        try:
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from strata_control.manifests import q40
            for tag, q in q40.QWEN4_QUANTS.items():
                for fid in q.file_ids:
                    spec = q40.QWEN4_FILES.get(fid)
                    if spec is None:
                        continue
                    if spec.remote_path:
                        tags[os.path.basename(spec.remote_path)] = tag
                    if spec.local_rel:
                        tags[os.path.basename(spec.local_rel)] = tag
        except Exception:  # noqa: BLE001 - a tree without the manifest: no tags, by name only
            pass
        _MANIFEST_TAGS = tags
    return _MANIFEST_TAGS


def quant_tag(file_name: str) -> str:
    """The quant tag a shard's own name carries in the q40 manifest, or "" when it carries none."""
    return _manifest_tags().get(os.path.basename(file_name), "")


def find_ggufs(root):
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        depth = os.path.relpath(dirpath, root).count(os.sep)
        if depth > 1:
            _dirnames[:] = []
            continue
        for fn in sorted(filenames):
            low = fn.lower()
            if fnmatch.fnmatch(low, "*.gguf") or fnmatch.fnmatch(low, "*.gguf_file") or fnmatch.fnmatch(low, "*.bak"):
                found.append(os.path.join(dirpath, fn))
    return found


def scan(root):
    files = []
    for path in find_ggufs(root):
        try:
            kvs, tensors = read_header(path)
        except (ValueError, OSError, struct.error) as e:   # a stub with the GGUF magic and no header (a 24-byte placeholder) ends here too
            files.append({"path": path, "error": str(e)})
            continue
        role = classify(kvs, tensors)
        base = os.path.basename(path)
        m = _SPLIT_RE.match(base)
        size = os.path.getsize(path)
        ent = {
            "path": path,
            "dir": os.path.dirname(path),
            "file": base,
            "role": role,
            "bytes": size,
            "arch": kvs.get("general.architecture", ""),
            "model_name": kvs.get("general.name", ""),
            "size_label": kvs.get("general.size_label", ""),
        }
        if role == "connector":
            # what the vision encoder loads the file as (its refusal names it: "unknown projector type: X");
            # Flash-Next's readers spell it under either key
            ent["projector_type"] = kvs.get("clip.vision.projector_type") or kvs.get("clip.projector_type", "")
        if m:
            ent["split_base"], ent["split_no"], ent["split_count"] = m.group(1), int(m.group(2)) - 1, int(m.group(3))
        elif base.lower().endswith(".bak"):
            ent["backup"] = True
            stem = base[:-4]
            m2 = _SPLIT_RE.match(stem)
            if m2:
                ent["split_base"], ent["split_no"], ent["split_count"] = m2.group(1), int(m2.group(2)) - 1, int(m2.group(3))
        if role == "engram":
            ent["engram_qtype"] = _QTYPE.get(tensors[0][1], f"type{tensors[0][1]}")
        files.append(ent)

    # group split members into candidates (same dir + same split base)
    groups = defaultdict(list)
    singles = []
    for ent in files:
        if "split_base" in ent:
            groups[(ent["dir"], ent["split_base"], ent["split_count"])].append(ent)
        else:
            singles.append(ent)

    stray_engrams = [f for f in singles if f.get("role") == "engram"]
    candidates = []
    for (mdir, sbase, scount), members in sorted(groups.items()):
        present = sorted(m.get("split_no", -1) for m in members)
        missing = [p for p in range(scount) if p not in present]
        complete = present == list(range(scount))
        has_experts = any(m["role"] == "experts" for m in members)
        eng = [m for m in members if m["role"] == "engram"]
        fam_dir = os.path.dirname(mdir)
        sibling_engrams = [
            e for e in stray_engrams
            if os.path.dirname(e["dir"]) in (fam_dir, mdir) or e["dir"] in (fam_dir, mdir)
        ]
        is_qwen4 = any(m["arch"] == "qwen4exp" for m in members) and ("qwen4-35b" in sbase.lower() or "qwen4-35b" in mdir.lower())
        if not complete and scount == 2 and present == [0] and has_experts and ("gsq" in sbase.lower() or is_qwen4) and sibling_engrams:
            # All Qwen4-35B-A3B quants (regardless of lab) share a standalone engram table (BF16 preferred).
            complete = True
            missing = []
            eng = list(eng) + sibling_engrams
        eng.sort(key=lambda e: (0 if e.get("engram_qtype") == "BF16" else 1 if e.get("engram_qtype") == "Q8_0" else 2, e["path"]))
        cand = {
            "dir": mdir,
            "split_base": sbase,
            "quant_tag": next((t for t in (quant_tag(m["file"]) for m in members) if t), ""),
            "split_count": scount,
            "arch": next((m["arch"] for m in members if m["arch"]), ""),
            "model_name": next((m["model_name"] for m in members if m["model_name"]), sbase),
            "size_label": next((m["size_label"] for m in members if m["size_label"]), ""),
            "complete": complete,
            "serves_experts": has_experts,
            "members_present": present,
            "missing_members": missing,
            "entry": next((m["path"] for m in members if m.get("split_no") == 0), None),
            "experts_bytes": sum(m["bytes"] for m in members if m["role"] != "engram"),
            "engrams": [{"path": m["path"], "qtype": m.get("engram_qtype", "?"), "bytes": m["bytes"], "backup": m.get("backup", False)} for m in eng],
            "bytes": sum(m["bytes"] for m in members),
        }
        candidates.append(cand)

    # single-file models become candidates of their own (split_count 1)
    for ent in singles:
        if ent.get("role") == "experts":
            candidates.append({
                "dir": ent["dir"], "split_base": os.path.basename(ent["path"]), "split_count": 1,
                "quant_tag": quant_tag(ent["file"]),
                "arch": ent["arch"], "model_name": ent["model_name"], "size_label": ent["size_label"],
                "complete": True, "serves_experts": True, "members_present": [0], "missing_members": [],
                "entry": ent["path"], "experts_bytes": ent["bytes"], "engrams": [], "bytes": ent["bytes"],
            })

    connectors = [f for f in files if f.get("role") == "connector"]
    mtps = [f for f in files if f.get("role") == "mtp"]
    return {"root": root, "candidates": sorted(candidates, key=lambda c: c["dir"]), "connectors": connectors, "mtp": mtps, "other": [f for f in files if f.get("role") in ("unknown", "lora") or "error" in f] + stray_engrams}


def human(res):
    print(f"models root: {res['root']}")
    if not res["candidates"] and not res["connectors"] and not res["mtp"]:
        print("  (no GGUF files found)")
    for c in res["candidates"]:
        flag = "ok " if c["complete"] and c["serves_experts"] else "INCOMPLETE"
        print(f"- {c['model_name']}  [{c['size_label'] or c['arch']}]  {flag}")
        print(f"    dir:     {c['dir']}")
        miss = c.get("missing_members") or []
        sc = c["split_count"]
        miss_s = f" (missing {', '.join(f'{p + 1:05d}-of-{sc:05d}' for p in miss)})" if miss else ""
        print(f"    split:   {c['split_count']} parts, present {c['members_present']}{miss_s}, experts {c['experts_bytes'] / 2**30:.1f} GiB")
        print(f"    entry:   {c['entry']}")
        for e in c["engrams"]:
            tag = " (backup)" if e["backup"] else ""
            print(f"    engram:  {e['qtype']}{tag}, {e['bytes'] / 2**30:.1f} GiB: {e['path']}")
    for m in res["connectors"]:
        print(f"- connector: {m['path']} ({m['bytes'] / 2**30:.2f} GiB)")
    for m in res["mtp"]:
        print(f"- mtp:       {m['path']}")
    for m in res["other"]:
        if "error" in m:
            print(f"- unreadable: {m['path']} ({m['error']})")
        else:
            print(f"- {m.get('role', '?')}: {m['path']}")


def main():
    args = sys.argv[1:]
    as_json = "--json" in args
    root = None
    if "--root" in args:
        root = args[args.index("--root") + 1]
    if root is None:
        root = os.environ.get("MODELS_ROOT") or os.environ.get("NOTENSOR_MODELS") or "./models"
    res = scan(root)
    print(json.dumps(res, indent=2)) if as_json else human(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
