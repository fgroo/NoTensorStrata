"""Standalone pinned Hugging Face downloader and SHA-256 verifier for NoTensorStrata."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from strata_control import atomic, netpolicy, tls
from strata_control.manifests.schema import RemoteFileSpec

_HASH_BUF = 8 << 20
_READ_BUF = 1 << 20


class FetchError(RuntimeError):
    """Actionable download or integrity failure."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message if not hint else f"{message}\n  {hint}")
        self.message = message
        self.hint = hint


def sha256_file(path: Path, progress_cb: Callable[[int, int], None] | None = None) -> str:
    """Compute SHA-256 hex digest of `path` using buffered reads."""
    total = path.stat().st_size
    done_bytes = 0
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_BUF)
            if not chunk:
                break
            h.update(chunk)
            done_bytes += len(chunk)
            if progress_cb is not None:
                progress_cb(done_bytes, total)
    return h.hexdigest()


def _done_path(dst: Path) -> Path:
    return dst.with_name(dst.name + ".done")


def _part_path(dst: Path) -> Path:
    return dst.with_name(dst.name + ".part")


def _kept_path(dst: Path) -> Path:
    """The next free preserve-aside name: m.gguf.kept, then m.gguf.kept-2, ...  The 10.12. wound's rule:
    a download may take the layout's place, but whatever sits there is preserved aside first - never deleted,
    never overwritten."""
    kept = dst.with_name(dst.name + ".kept")
    n = 1
    while kept.exists():
        n += 1
        kept = dst.with_name(f"{dst.name}.kept-{n}")
    return kept


def is_verified(dst: Path, spec: RemoteFileSpec) -> bool:
    """True when `dst` exists with exact pinned size and a `.done` stamp: the pinned one (its SHA-256 was matched once), or
    the one that recorded an accepted upload of another revision - which is trusted only while the file's fingerprint
    (first and last MiB) is still the one that was accepted."""
    mark = _done_path(dst)
    if not (dst.is_file() and mark.is_file()):
        return False
    try:
        if dst.stat().st_size != spec.bytes:
            return False
        data = json.loads(mark.read_text(encoding="utf-8"))
        if int(data.get("bytes", -1)) != spec.bytes:
            return False
        if data.get("accepted_unpinned"):
            return bool(data.get("fingerprint")) and data.get("fingerprint") == fingerprint(dst)
        return data.get("sha256") == spec.sha256
    except (OSError, ValueError, TypeError):
        return False


def fingerprint(path: Path) -> str:
    """A cheap tripwire, not a proof: the SHA-256 of the file's first and last MiB (the whole file when it is that small).
    An accepted upload is remembered by it, so a file replaced or truncated-and-refilled under the same name and size
    is seen again by the content check that took it."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(min(size, 1 << 20)))
        if size > 2 << 20:
            f.seek(size - (1 << 20))
        h.update(f.read(1 << 20) if size > 1 << 20 else b"")
    return h.hexdigest()


def write_done_mark(dst: Path, spec: RemoteFileSpec) -> None:
    tmp = dst.with_name(dst.name + ".done.tmp")
    tmp.write_text(json.dumps({"sha256": spec.sha256, "bytes": spec.bytes, "commit": spec.commit}), encoding="utf-8")
    atomic.replace(tmp, _done_path(dst))


def write_accepted_mark(dst: Path, spec: RemoteFileSpec, actual_sha256: str, why: str) -> None:
    """The stamp of a file of the pinned size that is another upload of the same thing, taken on its content (`why`): it is
    remembered by its OWN hash and fingerprint and under no commit, so nothing ever calls it the pinned file."""
    tmp = dst.with_name(dst.name + ".done.tmp")
    tmp.write_text(json.dumps({"sha256": actual_sha256, "bytes": spec.bytes, "commit": None, "pinned_commit": spec.commit,
                               "pinned_sha256": spec.sha256, "accepted_unpinned": why, "fingerprint": fingerprint(dst)}),
                   encoding="utf-8")
    atomic.replace(tmp, _done_path(dst))


def verify_file(dst: Path, spec: RemoteFileSpec) -> bool:
    """Check `dst` byte size + SHA-256 and write `.done` stamp on match."""
    if not dst.is_file() or dst.stat().st_size != spec.bytes:
        return False
    if sha256_file(dst) != spec.sha256:
        return False
    write_done_mark(dst, spec)
    return True


def _local_candidates(spec: RemoteFileSpec, dst: Path, local_dirs: list[Path]) -> list[Path]:
    """Everywhere the pinned file may already be, in priority order: the layout's place, a local source folder (by its
    relative path, its repository path, its name), and - since the downloads lie flat in the family folder
    (strata_control/layout.py, 08.12.) - one folder under the family folder by its own name (a quant folder, engram/,
    MTP/, mmproj-vision/ of an earlier layout), by size.  ALL candidates are returned, not the first: the identity model
    (09.12.) makes the CONTENT the contract and the pin only the upload - a candidate whose content says it is not this
    step's file is skipped and the search goes on, so a wrong-class file beside the right one no longer hides it."""
    candidates = [dst]
    for base in local_dirs:
        candidates.append(base / spec.local_rel)
        candidates.append(base / spec.remote_path)
        candidates.append(base / Path(spec.remote_path).name)
    # (sibling folders are adoptions, and only while the layout's place is free: a file of the wrong size or hash THERE
    # is the caller's error to raise, not something to quietly replace from a sibling folder - fetch_file decides that)
    name = Path(spec.remote_path).name
    if not dst.exists() and dst.parent.is_dir():
        for sub in sorted(dst.parent.iterdir()):
            if sub.is_dir() and sub.name not in ("strata", ".cache"):
                candidates.append(sub / name)
    out: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        try:
            if not cand.is_file() or cand.stat().st_size != spec.bytes:
                continue
        except OSError:
            continue
        key = cand.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
    return out


def _link_or_copy(src: Path, dst: Path) -> None:
    """A hard link when one filesystem holds both (a 27 GB shard adopted in no time and no room), a copy across two."""
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    shutil.copyfile(src, dst)


def _copy_if_file_url(url: str, dst: Path) -> bool:
    if url.startswith("file://"):
        src = Path(url[7:])
    elif not url.startswith(("http://", "https://")):
        src = Path(url)
    else:
        return False
    if not src.is_file():
        raise FetchError(f"local mirror file not found: {src}")
    part = _part_path(dst)
    shutil.copyfile(src, part)
    atomic.replace(part, dst)
    return True


def _head_content_length(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "notstrata-setup"})
    with netpolicy.open_url(netpolicy.urlopen, req) as resp:
        raw = resp.headers.get("Content-Length")
        return int(raw) if raw and str(raw).isdigit() else None


def _download_http_range(
    url: str,
    part: Path,
    expected_bytes: int,
    progress_cb: Callable[[int, int], None] | None = None,
) -> None:
    offset = part.stat().st_size if part.is_file() else 0
    if offset > expected_bytes:
        part.unlink(missing_ok=True)
        offset = 0
    if offset == expected_bytes:
        return

    stall = netpolicy.StallClock()
    no_progress = 0
    while offset < expected_bytes:
        prev_offset = offset
        headers = {"User-Agent": "notstrata-setup"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with netpolicy.open_url(netpolicy.urlopen, req) as resp:
                status = getattr(resp, "status", 200)
                if offset > 0 and status == 200:
                    # Server ignored Range; restart cleanly from 0
                    offset = 0
                mode = "r+b" if offset > 0 and part.exists() else "wb"
                with part.open(mode) as fh:
                    if offset > 0 and mode == "r+b":
                        fh.seek(offset)
                    while offset < expected_bytes:
                        chunk = resp.read(_READ_BUF)
                        if not chunk:
                            break
                        fh.write(chunk)
                        offset += len(chunk)
                        stall.progress(offset)
                        if progress_cb is not None:
                            progress_cb(offset, expected_bytes)
            if offset < expected_bytes:
                stall.progress(offset)
                if offset > prev_offset:
                    no_progress = 0
                else:
                    no_progress += 1
                if stall.expired() or no_progress >= 5:
                    msg, hint = stall.words(url, offset, expected_bytes)
                    raise FetchError(
                        f"truncated HTTP stream from {url} ({offset}/{expected_bytes} B): {msg}",
                        hint,
                    )
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.is_file() and part.stat().st_size >= expected_bytes:
                break
            raise
        except (OSError, http.client.HTTPException) as exc:
            stall.progress(offset)
            if offset > prev_offset:
                no_progress = 0
            else:
                no_progress += 1
            if stall.expired() or no_progress >= 5:
                raise FetchError(f"download interrupted from {url}: {exc}") from exc


def fetch_file(
    spec: RemoteFileSpec,
    family_dir: Path,
    *,
    offline: bool = False,
    local_dirs: list[Path] | None = None,
    base_override: str | None = None,
    dry_run: bool = False,
    progress_cb: Callable[[int, int], None] | None = None,
    log: Callable[[str], None] = print,
    accept_unpinned: Callable[[Path], tuple[bool, str]] | None = None,
) -> Path:
    """Ensure `spec` exists at `family_dir / spec.local_rel` with verified size and SHA-256.

    `accept_unpinned`: a file of the pinned size whose hash is another upload's is taken when this says, from its
    content, that it is what the step needs (`(True, why)`; the Qwen4 shards: a later upload of the same model).  It is
    said so, and remembered under its own hash."""
    spec.validate()
    dst = spec.target_path(family_dir)
    if is_verified(dst, spec):
        mark = _done_path(dst)
        try:
            data = json.loads(mark.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            data = {}
        note = f" (an earlier upload, accepted on its content: {data['accepted_unpinned']})" if data.get("accepted_unpinned") else ""
        log(f"  [ok] {spec.local_rel} (verified{note})")
        return dst

    # Adopt already-present files before any network I/O - every candidate, in priority order: the SHA-256 match wins;
    # else the step's own content check says whether the file IS what the step needs whatever upload it is (the identity
    # model, 09.12.: the class is the contract, the pin only says which upload), and a candidate that is not this step's
    # file is skipped and the search goes on.  A wrong file at the layout's place is still the caller's error to raise.
    for cand in _local_candidates(spec, dst, local_dirs or []):
        log(f"  [check] verifying existing {cand} ...")
        got = sha256_file(cand)
        if got == spec.sha256:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if cand.resolve() != dst.resolve():
                if not dry_run:
                    part = _part_path(dst)
                    _link_or_copy(cand, part)
                    atomic.replace(part, dst)
                    write_done_mark(dst, spec)
            else:
                if not dry_run:
                    write_done_mark(dst, spec)
            log(f"  [ok] {spec.local_rel} (SHA-256 matched local file)")
            return dst
        at_place = cand.resolve() == dst.resolve()
        if accept_unpinned is not None:
            ok, why = accept_unpinned(cand)
            if ok:
                if not at_place:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dry_run:
                        part = _part_path(dst)
                        _link_or_copy(cand, part)
                        atomic.replace(part, dst)
                if not dry_run:
                    write_accepted_mark(dst, spec, got, why)
                log(f"  [ok] {spec.local_rel}: {why}; it is another upload than the pinned one "
                    f"(hash {got[:12]}..., pinned {spec.sha256[:12]}...)"
                    + ("" if at_place else f" - taken from {cand}"))
                return dst
        if at_place:
            raise FetchError(
                f"existing file {dst} has wrong SHA-256 (got {got[:12]}..., expected {spec.sha256[:12]}...) and its "
                f"content says it is not this step's file either",
                f"remove or replace {dst} and re-run setup",
            )
        log(f"  [skip] {cand}: not this step's file on its content; looking on")

    if spec.local_only:
        raise FetchError(
            f"missing local-only file: {dst} ({spec.bytes} B)",
            f"place {spec.local_rel} at {dst} (sha256 {spec.sha256}); no pinned Hugging Face URL is registered",
        )
    if offline:
        raise FetchError(
            f"missing required file in --offline mode: {dst} ({spec.bytes} B)",
            f"download from {spec.hf_url()} (sha256 {spec.sha256}) or omit --offline",
        )

    url = (
        f"{base_override.rstrip('/')}/{spec.repo}/resolve/{spec.commit}/{spec.remote_path.lstrip('/')}"
        if base_override
        else spec.hf_url()
    )
    if dry_run:
        log(f"  [plan] download {spec.local_rel} ({spec.bytes / 1e9:.2f} GB) <- {url}")
        return dst

    tls.install()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # never-clobber (the owner, 10.12.: an online setup overwrote their model files): a file of the pinned
    # size with other content already raised above; this catches a different-size file the candidates'
    # size filter skipped - it is preserved aside, the download takes the place, nothing is overwritten.
    if dst.exists():
        kept = _kept_path(dst)
        atomic.replace(dst, kept)
        log(f"  [keep] {kept.name}: preserved aside - the download takes {dst.name}'s place")
    part = _part_path(dst)
    log(f"  [fetch] {spec.local_rel} ({spec.bytes / 1e9:.2f} GB) <- {spec.repo}@{spec.commit[:8]}")

    if not _copy_if_file_url(url, dst):
        try:
            remote_len = _head_content_length(url)
            if remote_len is not None and remote_len != spec.bytes:
                raise FetchError(
                    f"remote size mismatch for {url}: server reports {remote_len} B, manifest expects {spec.bytes} B",
                    "check pinned commit in manifest before downloading",
                )
            _download_http_range(url, part, spec.bytes, progress_cb=progress_cb)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise FetchError(
                    f"pinned HF file not found (HTTP 404): {url}",
                    "verify commit hash in manifest or pass local files with --offline",
                ) from exc
            raise FetchError(f"HTTP {exc.code} downloading {url}") from exc
        except netpolicy.NetFailure as exc:
            raise FetchError(f"network error fetching {url}: {exc}") from exc

        if not part.is_file() or part.stat().st_size != spec.bytes:
            got = part.stat().st_size if part.is_file() else 0
            raise FetchError(
                f"incomplete download for {spec.local_rel}: got {got} B, expected {spec.bytes} B",
                "re-run setup to resume from .part",
            )
        got_sha = sha256_file(part)
        if got_sha != spec.sha256:
            bad = dst.with_name(dst.name + ".bad")
            atomic.replace(part, bad)
            raise FetchError(
                f"SHA-256 mismatch for {spec.local_rel}: got {got_sha}, expected {spec.sha256}",
                f"quarantined corrupted download at {bad}",
            )
        atomic.replace(part, dst)
    else:
        if dst.stat().st_size != spec.bytes or sha256_file(dst) != spec.sha256:
            dst.unlink(missing_ok=True)
            raise FetchError(f"local mirror copy for {spec.local_rel} failed size/SHA-256 check")

    write_done_mark(dst, spec)
    log(f"  [ok] {spec.local_rel} (SHA-256 verified)")
    return dst

