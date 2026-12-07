"""Video content parts as frames (v1): a `video_url` part is N JPEG frames extracted with ffmpeg, each sent through
the EXISTING image path preceded by a text part "frame at X.Xs" - the model family's video template (mtmd's
MTMD_VIDEO_TEMPLATE, the upstream llama.cpp pin already carries it) mimicked textually.  No model change, no engine
change, 0 VRAM: the vision reader sees plain pictures, exactly as it does for images.  Read by frontend.py (chat
completions) and responses.py (Responses); /health's "videos" and the model's input modalities read ffmpeg_available().
"""
from __future__ import annotations

import base64
import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path

from serve.server_parts.http_api import BadBody

LOGGER = logging.getLogger(__name__)

#: The model family's own sampling rate (fps=2 with do_sample_frames=True is the Qwen VL default).
VIDEO_FPS = 2.0
#: A frame's long edge, in px (the scale filter never upscales).
FRAME_MAX_EDGE = 768
#: ffmpeg's mjpeg quality, -q:v 2 (best) .. 31 (worst); 3 lands around JPEG quality 85.
FRAME_QUALITY = 3
#: The most frames one video may produce.
FRAME_MAX = 24
#: The most one video's bytes may hold (data: URL or local file alike): BadBody 413 beyond it.
VIDEO_MAX_BYTES = 128 << 20
#: The frame policy as /health states it (beside "videos": true).
#: The family defaults (configure() returns here for absent keys - the globals above are the live policy).
_FAMILY_FPS, _FAMILY_EDGE, _FAMILY_MAX = VIDEO_FPS, FRAME_MAX_EDGE, FRAME_MAX


def configure(video_cfg: dict) -> None:
    """The config's vision.video block overrides the family defaults (06.12.: videos are default-on, declared in
    the configs beside images).  Absent keys return to the family defaults; the derived strings are rebuilt."""
    global VIDEO_FPS, FRAME_MAX_EDGE, FRAME_MAX, VIDEO_FRAMES_POLICY, SCALE_FILTER
    VIDEO_FPS = float(video_cfg.get("fps", _FAMILY_FPS))
    FRAME_MAX_EDGE = int(video_cfg.get("long_edge", _FAMILY_EDGE))
    FRAME_MAX = int(video_cfg.get("max_frames", _FAMILY_MAX))
    VIDEO_FRAMES_POLICY = f"fps={VIDEO_FPS:g}, long edge {FRAME_MAX_EDGE} px, at most {FRAME_MAX} frames"
    SCALE_FILTER = ("scale=w='min(%d,iw)':h='min(%d,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
                    % (FRAME_MAX_EDGE, FRAME_MAX_EDGE))


VIDEO_FRAMES_POLICY = f"fps={VIDEO_FPS:g}, long edge {FRAME_MAX_EDGE} px, at most {FRAME_MAX} frames"
#: v1's scope: a longer video asks for a trim (a 400 that says so).
VIDEO_MAX_S = 300.0
#: One ffmpeg call's wall clock: a stuck extraction is an error the client can act on, not a hung request thread.
FFMPEG_TIMEOUT_S = 120
VIDEO_PART = "video_url"
#: Local file suffixes ffmpeg's demuxer probe is happy to be hinted with; anything else reads as .mp4 (it sniffs).
VIDEO_SUFFIXES = (".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi", ".ts")
#: Long edge <= FRAME_MAX_EDGE, aspect kept, never upscaled, even dimensions (video frames decode cleaner so).
SCALE_FILTER = ("scale=w='min(%d,iw)':h='min(%d,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
                % (FRAME_MAX_EDGE, FRAME_MAX_EDGE))
_DURATION = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")

#: The startup probe's answer (None: not probed yet).  Probed once (ffmpeg -version), then remembered.
_FFMPEG: bool | None = None
#: sha256 of a video's bytes -> its frame parts.  Chat replays the whole conversation every request, so the same
#: video would be re-extracted per turn; four entries bound it (~10 MB of base64 at the caps).
_FRAME_CACHE: "OrderedDict[str, list[dict]]" = OrderedDict()
_FRAME_CACHE_MAX = 4


def ffmpeg_available() -> bool:
    """Whether ffmpeg answers (`ffmpeg -version`), probed once and remembered; /health's "videos", the model's input
    modalities and every video part read the cached answer."""
    global _FFMPEG
    if _FFMPEG is None:
        if shutil.which("ffmpeg") is None:
            _FFMPEG = False
        else:
            try:
                r = subprocess.run(["ffmpeg", "-nostdin", "-version"], capture_output=True, timeout=15)
                _FFMPEG = r.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                _FFMPEG = False
        LOGGER.info("video: ffmpeg %s", "available" if _FFMPEG else "NOT found (video_url parts are refused)")
    return _FFMPEG


def _video_bytes(source: str) -> bytes:
    """A video part's URL -> its bytes: a data: URL (any mime, the base64 after the comma) or a local file
    (file:///abs/path.mp4 or /abs/path.mp4).  More than VIDEO_MAX_BYTES is a BadBody 413; a network path is refused
    like the images' loader (Vision.load) refuses one - a file://host/... would make Windows sign in to that host."""
    if not isinstance(source, str) or not source:
        raise ValueError("a video_url part needs a URL: a data: video (base64) or a local file path")
    if source.startswith(("http://", "https://")):
        raise ValueError("this server does not download video URLs (v1): send the video as a data: URL "
                         "or a local file path")
    if source.startswith("data:"):
        payload = source.split(",", 1)[1] if "," in source else ""
        try:
            data = base64.b64decode(payload)
        except (ValueError, IndexError) as e:                # no comma, or not base64
            raise ValueError(f"the video's data: URL could not be read ({e})") from None
    else:
        path = source[7:] if source.startswith("file://") else source
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if path.replace("/", "\\").startswith(("\\\\", "\\??\\")) or host and not re.fullmatch(
                r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("a video file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if not path or not os.path.isfile(path):
            raise ValueError(f"the video file does not exist: {path}")
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            raise ValueError(f"the video could not be read from {path} ({e})") from None
    if len(data) > VIDEO_MAX_BYTES:
        raise BadBody(413, f"the video is {len(data) >> 20} MiB; this server reads at most "
                           f"{VIDEO_MAX_BYTES >> 20} MiB per video (v1)")
    return data


def _suffix(source: str) -> str:
    """The temp file's extension: the data URL's mime (video/webm -> .webm) or the local file's own, .mp4 as the
    default (ffmpeg sniffs the content; the hint only keeps the demuxer guess short)."""
    m = re.match(r"data:video/([\w.+-]+)[;,]", source) if isinstance(source, str) else None
    if m:
        name = m[1].replace("x-matroska", "mkv").replace("quicktime", "mov")
        return "." + name.split("+")[0]
    path = source[7:] if isinstance(source, str) and source.startswith("file://") else (source or "")
    ext = os.path.splitext(path)[1].lower()
    return ext if ext in VIDEO_SUFFIXES else ".mp4"


def _duration(src: Path) -> float | None:
    """The container's duration in seconds, from ffmpeg's own report (no ffprobe needed), None when it cannot be told
    (then the frames are only capped at FRAME_MAX and labelled by their position, i/VIDEO_FPS)."""
    try:
        r = subprocess.run(["ffmpeg", "-nostdin", "-threads", "0", "-i", str(src)], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = _DURATION.search(r.stderr.decode("utf-8", "replace"))
    if not m:
        return None
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


def _extract(data: bytes, suffix: str, want: int | None) -> list[tuple[float, bytes]]:
    """The video's bytes -> its frames as (seconds, JPEG bytes): VIDEO_FPS frames a second, long edge
    FRAME_MAX_EDGE, most `want` (None: min(ceil(duration*VIDEO_FPS), FRAME_MAX), the family's own default)."""
    with tempfile.TemporaryDirectory(prefix="strata-video-") as d:
        src = Path(d) / f"in{suffix}"
        src.write_bytes(data)
        seconds = _duration(src)
        if seconds is not None and seconds > VIDEO_MAX_S:
            raise ValueError(f"the video is {seconds:.0f} s long; this server reads at most 5 minutes (v1) - "
                             "trim it first")
        if want is not None:
            n = want
        elif seconds is not None:
            n = min(max(1, math.ceil(seconds * VIDEO_FPS)), FRAME_MAX)
        else:
            n = FRAME_MAX
        out = str(Path(d) / "f%03d.jpg")
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "0", "-i", str(src), "-vf", SCALE_FILTER,
               "-frames:v", str(n), "-q:v", str(FRAME_QUALITY), "-f", "image2", out]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise ValueError(f"ffmpeg did not finish in {FFMPEG_TIMEOUT_S} s: the video may be damaged or too long "
                             "for this box - try a shorter one") from None
        if r.returncode != 0:
            why = r.stderr.decode("utf-8", "replace").strip().splitlines()
            raise ValueError("ffmpeg could not read the video" + (f" ({why[-1][:200]})" if why else
                             " - check that the file plays"))
        # the fps filter's output frame k sits at about k/VIDEO_FPS (a stream that starts at a nonzero PTS drifts
        # from its true position: v1 labels positions, as the textual template does)
        frames = [(i / VIDEO_FPS, p.read_bytes()) for i, p in
                  enumerate(sorted(Path(d).glob("f*.jpg")))]
        LOGGER.debug("video: %d frame(s) from %.1f s, %d KiB in", len(frames), seconds or -1.0, len(data) >> 10)
        return frames


def _frame_parts(data: bytes, suffix: str, want: int | None) -> list[dict]:
    frames = _extract(data, suffix, want)
    if not frames:
        raise ValueError("the video gave no frames: ffmpeg decoded none of it - check that the file plays")
    parts = []
    for t, jpg in frames:
        parts.append({"type": "text", "text": f"frame at {t:.1f}s"})
        parts.append({"type": "image_url",
                      "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")}})
    return parts


def video_frames_parts(part: dict, where: str) -> list[dict]:
    """One video_url part -> the parts the template reads: per frame a "frame at X.Xs" text part then an image_url
    part with the frame as a JPEG data URL.  `where` names the part in the request (messages[0].content[1] and the
    like) for the error messages.  A request error is a ValueError (a 400 that says so); an oversized video is a
    BadBody 413.  Extraction results are remembered per video (the chat replays history on every request)."""
    url = part.get("video_url")
    want = None
    if isinstance(url, dict):
        want = url.get("frames")
        url = url.get("url")
    if want is not None and (isinstance(want, bool) or not isinstance(want, int) or not 1 <= want <= FRAME_MAX):
        raise ValueError(f"{where}.video_url.frames must be an integer from 1 to {FRAME_MAX}")
    if not ffmpeg_available():
        raise ValueError("video needs ffmpeg - install it (Arch: pacman -S ffmpeg)")
    data = _video_bytes(url)
    key = hashlib.sha256(data).hexdigest() + ("" if want is None else f":{want}")
    frames = _FRAME_CACHE.get(key)
    if frames is None:
        frames = _frame_parts(data, _suffix(url if isinstance(url, str) else ""), want)
        _FRAME_CACHE[key] = frames
        while len(_FRAME_CACHE) > _FRAME_CACHE_MAX:
            _FRAME_CACHE.popitem(last=False)
    return list(frames)


def expand_video_parts(content, where: str):
    """A message's raw content with its video parts swapped for their frame parts, in place in the order given (the
    frames then flow into the existing image pipeline unchanged).  A str, a None or a list without a video part comes
    back unchanged."""
    if not isinstance(content, list) or not any(isinstance(p, dict) and p.get("type") == VIDEO_PART for p in content):
        return content
    out = []
    for j, p in enumerate(content):
        if isinstance(p, dict) and p.get("type") == VIDEO_PART:
            out.extend(video_frames_parts(p, f"{where}[{j}]"))
        else:
            out.append(p)
    return out
