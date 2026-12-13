"""The pull path (the lookatmyquant shape, the owner, 10.12.: "it was 3 commands and then it was ready to
go"): one manifest per machine class lists a FINISHED pack - quantized once upstream, published complete -
and `setup q40 --pull` downloads it with sha256 verification.  No raw vendor shards, no iq_pack on the
user's machine, no trunk build: the pack IS the artifact, as `lamq generate <repo>` takes a finished file.

The manifest lives beside the packs on the same repo (STRATA_PACK_MIRROR overrides the base URL for a
hermetic test mirror).  File layout on the remote:

  <base>/<machine-class>/manifest.json     [{tag, display_name, vram_gib, files: [{path, bytes, sha256}]}]
  <base>/<machine-class>/<tag>/...         the pack files at their layout-relative paths

Everything lands under the family folder exactly where the serve reads it (strata/pack-<tag>/,
strata/trunk40-<tag>.gguf, ...), so a pulled install and a built install are indistinguishable
downstream.  Never-clobber applies here too: an existing file at a target path is preserved aside.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from strata_control import atomic, hf_fetch, netpolicy

_HASH_BUF = 8 << 20

#: Where a pull manifest is looked up when STRATA_PACK_MIRROR is unset (the publish repo's raw base;
#: replaced by publish.sh with the real account/repo)
DEFAULT_PULL_BASE = "https://huggingface.co/noensorstrata/packs/resolve/main"


def pull_base() -> str:
    return os.environ.get("STRATA_PACK_MIRROR") or DEFAULT_PULL_BASE


def machine_class(gpu_arch: str, vram_mib: int) -> str:
    """The coarse class a manifest is published under: the reference card is amd-gfx1030-16g."""
    a = (gpu_arch or "").lower()
    if a.startswith("gfx103"):
        return "amd-gfx1030-16g" if vram_mib >= 14000 else "amd-gfx1030-8g"
    if a.startswith("gfx11"):
        return "amd-rdna3"
    if a.startswith("gfx12"):
        return "amd-rdna4"
    return "generic"


class PullError(RuntimeError):
    """One plain sentence of what is wrong and what to do."""


def _url(base: str, rel: str) -> str:
    return f"{base.rstrip('/')}/{rel.lstrip('/')}"


def _get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "notstrata-setup"})
    with netpolicy.open_url(lambda r, timeout=None, _t=timeout: netpolicy.urlopen(r, timeout=timeout or _t), req) as resp:
        return resp.read()


def fetch_manifest(machine: str, base: str | None = None, log: Callable[[str], None] = print) -> dict:
    """The machine class's pull manifest (validated)."""
    b = base or pull_base()
    url = _url(b, f"{machine}/manifest.json")
    try:
        raw = _get(url)
    except (urllib.error.URLError, OSError) as exc:
        raise PullError(f"the pack manifest for {machine} is not reachable at {url}: {exc.reason if hasattr(exc, 'reason') else exc}") from exc
    try:
        m = json.loads(raw)
    except ValueError as exc:
        raise PullError(f"the pack manifest at {url} is not valid JSON") from exc
    if not isinstance(m, dict) or not isinstance(m.get("quants"), list) or not m["quants"]:
        raise PullError(f"the pack manifest at {url} has no quants list")
    for q in m["quants"]:
        if not isinstance(q.get("tag"), str) or not isinstance(q.get("files"), list) or not q["files"]:
            raise PullError(f"the pack manifest's {q.get('tag')!r} entry has no files list")
        for f in q["files"]:
            if not (isinstance(f.get("path"), str) and isinstance(f.get("bytes"), int) and f["bytes"] > 0
                    and isinstance(f.get("sha256"), str) and len(f["sha256"]) == 64):
                raise PullError(f"the pack manifest's {q['tag']!r} has a file entry missing path/bytes/sha256")
    return m


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_BUF)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pull_quant(family_dir: Path, machine: str, quant_tag: str | None, *,
               base: str | None = None, log: Callable[[str], None] = print) -> dict:
    """Download the machine's best (or the named) finished pack into the family folder.

    Returns {"tag", "files", "bytes"} of what was pulled.  A file that is already present with the right
    hash is kept (an interrupted pull resumes at zero cost); anything else at a target path is preserved
    aside (hf_fetch's never-clobber rule); every downloaded file is hash-checked BEFORE it takes its
    place, so a pulled install is never half-wrong."""
    m = fetch_manifest(machine, base=base, log=log)
    b = base or pull_base()
    pick = None
    if quant_tag:
        pick = next((q for q in m["quants"] if q["tag"] == quant_tag), None)
        if pick is None:
            raise PullError(f"{machine}'s pack manifest has no '{quant_tag}' (have: {', '.join(q['tag'] for q in m['quants'])})")
    else:
        pick = m["quants"][0]           # the manifest's order IS the recommendation
    log(f"  [pull] {pick['tag']} ({pick.get('display_name', '')}): "
        f"{sum(f['bytes'] for f in pick['files']) / 1e9:.1f} GB <- {b}/{machine}/{pick['tag']}")

    done: list[str] = []
    total = 0
    for f in pick["files"]:
        dst = family_dir / f["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file():
            if dst.stat().st_size == f["bytes"] and _sha(dst) == f["sha256"]:
                log(f"  [ok] {f['path']} (already present, hash matches)")
                done.append(f["path"])
                total += f["bytes"]
                continue
            kept = hf_fetch._kept_path(dst)
            atomic.replace(dst, kept)
            log(f"  [keep] {kept.name}: preserved aside - the pull takes {dst.name}'s place")
        url = _url(b, f"{machine}/{pick['tag']}/{f['path']}")
        part = dst.with_name(dst.name + ".pullpart")
        log(f"  [fetch] {f['path']} ({f['bytes'] / 1e9:.2f} GB)")
        try:
            data = _get(url, timeout=180.0)
        except (urllib.error.URLError, OSError) as exc:
            reason = exc.reason if hasattr(exc, "reason") else exc
            raise PullError(f"the download of {f['path']} failed ({reason}); re-run setup - a finished file resumes, a partial one restarts") from exc
        if len(data) != f["bytes"]:
            raise PullError(f"{f['path']}: the mirror sent {len(data)} B, the manifest says {f['bytes']} B - the mirror is stale, re-run later")
        got = hashlib.sha256(data).hexdigest()
        if got != f["sha256"]:
            raise PullError(f"{f['path']}: SHA-256 mismatch (got {got[:12]}..., manifest says {f['sha256'][:12]}...) - the mirror is corrupt, re-run later")
        part.write_bytes(data)
        atomic.replace(part, dst)
        log(f"  [ok] {f['path']} (verified)")
        done.append(f["path"])
        total += f["bytes"]
    return {"tag": pick["tag"], "files": done, "bytes": total}
