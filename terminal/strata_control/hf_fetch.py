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


def is_verified(dst: Path, spec: RemoteFileSpec) -> bool:
    """True when `dst` exists with exact pinned size and matching `.done` stamp."""
    mark = _done_path(dst)
    if not (dst.is_file() and mark.is_file()):
        return False
    try:
        if dst.stat().st_size != spec.bytes:
            return False
        data = json.loads(mark.read_text(encoding="utf-8"))
        return data.get("sha256") == spec.sha256 and int(data.get("bytes", -1)) == spec.bytes
    except (OSError, ValueError, TypeError):
        return False


def write_done_mark(dst: Path, spec: RemoteFileSpec) -> None:
    tmp = dst.with_name(dst.name + ".done.tmp")
    tmp.write_text(json.dumps({"sha256": spec.sha256, "bytes": spec.bytes, "commit": spec.commit}), encoding="utf-8")
    atomic.replace(tmp, _done_path(dst))


def verify_file(dst: Path, spec: RemoteFileSpec) -> bool:
    """Check `dst` byte size + SHA-256 and write `.done` stamp on match."""
    if not dst.is_file() or dst.stat().st_size != spec.bytes:
        return False
    if sha256_file(dst) != spec.sha256:
        return False
    write_done_mark(dst, spec)
    return True


def _find_local_candidate(spec: RemoteFileSpec, dst: Path, local_dirs: list[Path]) -> Path | None:
    candidates = [dst]
    for base in local_dirs:
        candidates.append(base / spec.local_rel)
        candidates.append(base / spec.remote_path)
        candidates.append(base / Path(spec.remote_path).name)
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size == spec.bytes:
                return cand
        except OSError:
            continue
    return None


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
) -> Path:
    """Ensure `spec` exists at `family_dir / spec.local_rel` with verified size and SHA-256."""
    spec.validate()
    dst = spec.target_path(family_dir)
    if is_verified(dst, spec):
        log(f"  [ok] {spec.local_rel} (verified)")
        return dst

    # Adopt already-present file on disk or in local source folders before any network I/O
    cand = _find_local_candidate(spec, dst, local_dirs or [])
    if cand is not None:
        log(f"  [check] verifying existing {cand} ...")
        if sha256_file(cand) == spec.sha256:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if cand.resolve() != dst.resolve():
                if not dry_run:
                    part = _part_path(dst)
                    shutil.copyfile(cand, part)
                    atomic.replace(part, dst)
                    write_done_mark(dst, spec)
            else:
                if not dry_run:
                    write_done_mark(dst, spec)
            log(f"  [ok] {spec.local_rel} (SHA-256 matched local file)")
            return dst
        if cand.resolve() == dst.resolve():
            raise FetchError(
                f"existing file {dst} has wrong SHA-256 (expected {spec.sha256[:12]}...)",
                f"remove or replace {dst} and re-run setup",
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

