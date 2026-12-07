"""Native video (v2) decode, beside v1's serve/videos.py: a video part's frames are extracted with ffmpeg and sent as
TEMPORAL PAIRS through `strata-vision --native-video` (ENCV), so the model's temporal Conv3d patch taps
(v.patch_embd.weight and .1) see different frames and the prompt carries Qwen's native
`<t.t seconds><|vision_start|><|video_pad|>...` group framing instead of frames-as-images.  v1 (`videos.py`) is the
shipped path and stays untouched; this module is read by server.py (the native media encode, the config schema) and
frontend.py (the part shapes).

The reader protocol this codes against (docs/qwen38-rdna2/NATIVE-VIDEO-PLAN-20261207.md §2A-2): the reader
advertises `READY <out_dim> own VIDEO_PAIR1` when --native-video is active, takes
`ENCV <frame0> <frame1> <output>` (std::quoted parsing, so space-free names are sent plain like ENC's), and writes a
standard SVE1 file {magic 0x31455653, n, nx, ny, out_dim} + n*out_dim float32 rows, printing `OK <n> <nx> <ny> <ms>`.
It fails cleanly before READY when the mmproj lacks v.patch_embd.weight.1.
"""
from __future__ import annotations

import atexit
import base64
import hashlib
import json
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

VIDEO_PAD = "<|video_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
VIDEO_PAD_TOKEN = 248057            # <|video_pad|> in the qwen4exp / q4_lite vocabulary (the tokenizer gate's one id)
VIDEO_MODES = ("native", "frames", "auto")
VIDEO_ARCHS = (None, "qwen4exp", "q4_lite")   # the families the native path is accepted on (None = the default qwen4exp)

#: The schema's family defaults (the plan §2C-1: Qwen VL's fps=2, the #4067 resource bounds).
DEFAULT_FPS = 2.0
DEFAULT_MAX_PAIRS = 64
DEFAULT_MAX_DURATION_S = 300.0
DEFAULT_MAX_BYTES = 64 << 20
DEFAULT_TOKENS_PER_PAIR = 256       # -> the reader's --video-max-tokens (its bounds are 8..1024)

FFPROBE_TIMEOUT_S = 30              # one ffprobe call's wall clock (the duration must be known for uniform sampling)
FFMPEG_TIMEOUT_S = 120              # one extraction call's, as v1's
#: A frame's long edge, in px: the extraction never upscales and keeps the I/O bounded; the reader smart-resizes to
#: its --video-max-tokens anyway.  A schema key would be a knob nobody asked for (the plan's video block has none).
FRAME_EDGE = 768
FRAME_QUALITY = 3                   # ffmpeg's mjpeg quality, v1's
SCALE_FILTER = ("scale=w='min(%d,iw)':h='min(%d,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
                % (FRAME_EDGE, FRAME_EDGE))
#: Local file suffixes ffprobe/ffmpeg's demuxer probe is happy to be hinted with; anything else reads as .mp4.
VIDEO_SUFFIXES = (".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi", ".ts")

_FFPROBE: bool | None = None        # the startup probe's answer (None: not probed yet), like videos._FFMPEG
#: abs path -> whether the binary's bytes carry the probed marker (remembered for the process's life)
_BINARY_MARKS: dict = {}
#: sha256 of a video's bytes (+ fps, the pair cap) -> its extraction dir with the pair files.  Chat replays the whole
#: conversation every request, so the same video would be re-probed and re-extracted per turn; four entries bound it
#: (v1's _FRAME_CACHE holds the JPEG bytes instead; here the files must stay on disk for the reader's ENCV).
_PAIR_CACHE: "OrderedDict[str, tuple[Path, list[tuple[int, str, str, float]]]]" = OrderedDict()
_PAIR_CACHE_MAX = 4


def clear_video_cache() -> None:
    """Drop every cached extraction (tests, and the cache watcher that wants the disk space back)."""
    while _PAIR_CACHE:
        _, (d, _) = _PAIR_CACHE.popitem()
        shutil.rmtree(d, ignore_errors=True)


atexit.register(clear_video_cache)


def ffprobe_available() -> bool:
    """Whether ffprobe answers (`ffprobe -version`), probed once and remembered: the native decode reads the video's
    duration and geometry from it (v1 gets the duration out of ffmpeg's own report; uniform sampling needs the exact
    number, and the plan's gate names ffprobe beside ffmpeg)."""
    global _FFPROBE
    if _FFPROBE is None:
        if shutil.which("ffprobe") is None:
            _FFPROBE = False
        else:
            try:
                # ffprobe takes no -nostdin (ffmpeg's option) and reads no stdin of its own
                r = subprocess.run(["ffprobe", "-version"], capture_output=True, timeout=15)
                _FFPROBE = r.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                _FFPROBE = False
        LOGGER.info("video: ffprobe %s", "available" if _FFPROBE else "NOT found (native video parts are refused)")
    return _FFPROBE


def video_settings(value) -> dict:
    """The run config's "video" block validated and filled with the family defaults (the plan §2C-1):
    {"enabled": bool, "mode": "native"|"frames"|"auto", "fps": 2.0, "max_pairs": 64, "max_duration_seconds": 300.0,
    "max_bytes": 64 MiB, "tokens_per_pair": 256}.  An absent block is the shipped v1 posture: videos on as frames.
    A wrong entry is a clean startup error (ValueError), named by its key."""
    if value is None or value == {}:
        return {"enabled": True, "mode": "frames", "fps": DEFAULT_FPS, "max_pairs": DEFAULT_MAX_PAIRS,
                "max_duration_seconds": DEFAULT_MAX_DURATION_S, "max_bytes": DEFAULT_MAX_BYTES,
                "tokens_per_pair": DEFAULT_TOKENS_PER_PAIR}
    if not isinstance(value, dict):
        raise ValueError('"video" must be an object with enabled, mode, fps, max_pairs, max_duration_seconds, '
                         "max_bytes and tokens_per_pair")
    unknown = sorted(set(value) - {"enabled", "mode", "fps", "max_pairs", "max_duration_seconds", "max_bytes",
                                   "tokens_per_pair"})
    if unknown:
        raise ValueError(f'"video" says {", ".join(map(repr, unknown))}, which is not a video setting (the keys are '
                         "enabled, mode, fps, max_pairs, max_duration_seconds, max_bytes, tokens_per_pair)")
    enabled = value.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f'"video".enabled must be true or false, not {enabled!r}')
    mode = value.get("mode", "auto" if enabled else "frames")
    if mode not in VIDEO_MODES:
        raise ValueError(f'"video".mode must be one of {", ".join(VIDEO_MODES)}, not {mode!r}')
    defaults = {"fps": DEFAULT_FPS, "max_pairs": DEFAULT_MAX_PAIRS, "max_duration_seconds": DEFAULT_MAX_DURATION_S,
                "max_bytes": DEFAULT_MAX_BYTES, "tokens_per_pair": DEFAULT_TOKENS_PER_PAIR}
    for key, lo, hi, whole, what in (("fps", 0.01, 60.0, False, "frames a second"),
                                     ("max_pairs", 1, 256, True, "temporal pairs per video"),
                                     ("max_duration_seconds", 0.1, 3600.0, False, "seconds per video"),
                                     ("max_bytes", 1 << 20, 1 << 30, True, "bytes per video"),
                                     ("tokens_per_pair", 8, 1024, True, "tokens per pair (the reader's "
                                      "--video-max-tokens bounds are 8..1024)")):
        v = value.get(key, defaults[key])
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or not lo <= v <= hi:
            raise ValueError(f'"video".{key} must be {what} from {lo:g} to {hi:g}, not {v!r}')
    return {"enabled": enabled, "mode": mode, "fps": float(value.get("fps", defaults["fps"])),
            "max_pairs": int(value.get("max_pairs", defaults["max_pairs"])),
            "max_duration_seconds": float(value.get("max_duration_seconds", defaults["max_duration_seconds"])),
            "max_bytes": int(value.get("max_bytes", defaults["max_bytes"])),
            "tokens_per_pair": int(value.get("tokens_per_pair", defaults["tokens_per_pair"]))}


def wants_native(video: dict) -> bool:
    """Whether the config asks for the native path at all (an explicit `native`, or `auto`): the engine and the
    reader only get their --native-video then."""
    return bool(video.get("enabled")) and video.get("mode") in ("native", "auto")


def native_flags_for(video: dict, marks_native: bool) -> bool:
    """Whether THIS binary (the engine or the reader) gets --native-video.  An explicit "native" always passes: a
    build without the flag refuses it loudly at start, and the owner asked for native (silently frames would hide
    it).  "auto" passes only when the binary itself advertises the feature - its `native_video` (the engine's
    INFO line) or `VIDEO_PAIR1` (the reader's READY line) string, probed in the binary's bytes (`binary_has`), the
    same stand-in `notstrata` uses for the Inkling family switch - so an old build keeps running silently as frames."""
    if not wants_native(video):
        return False
    return True if video["mode"] == "native" else bool(marks_native)


def binary_has(exe, needle: bytes) -> bool:
    """Whether the binary's bytes contain `needle` (a one-pass scan, remembered per path and needle): the cheap
    stand-in for a full start, used to decide whether an auto serve may pass --native-video.  False when missing."""
    path = os.path.abspath(str(exe)) if exe else ""
    if not path or not os.path.isfile(path):
        return False
    mark = (path, needle)
    if mark not in _BINARY_MARKS:
        hit = False
        try:
            with open(path, "rb") as f:
                tail = b""
                while True:
                    chunk = f.read(1 << 22)
                    if not chunk:
                        break
                    if needle in tail + chunk:
                        hit = True
                        break
                    tail = chunk[-len(needle):]
        except OSError:
            hit = False
        _BINARY_MARKS[mark] = hit
    return _BINARY_MARKS[mark]


def native_video_gate(*, enabled, vision, reader_ready_line, engine_info, video_pad_id, ffmpeg_ok, ffprobe_ok,
                      arch=None) -> list[str]:
    """The full capability check for the native path (the plan §2C-1), -> the misses in words ([] = ready):
    video.enabled, the vision encoder configured, the reader's READY line carrying VIDEO_PAIR1, the engine's
    INFO native_video=1, the tokenizer encoding <|video_pad|> to the single id 248057, ffmpeg and ffprobe present,
    and an architecture that has a native video path at all (None / qwen4exp / q4_lite)."""
    misses = []
    if not enabled:
        misses.append("video.enabled is false (no-video)")
    if not vision:
        misses.append("no vision encoder is configured (the config has no vision block)")
    elif "VIDEO_PAIR1" not in (reader_ready_line or ""):
        misses.append("the vision reader did not advertise VIDEO_PAIR1 (a build or start without --native-video)")
    if (engine_info or {}).get("native_video") != 1:
        misses.append("the engine did not report INFO native_video=1 (a build or start without --native-video)")
    if video_pad_id != VIDEO_PAD_TOKEN:
        misses.append(f"the tokenizer does not encode <|video_pad|> to the single id {VIDEO_PAD_TOKEN}")
    if not ffmpeg_ok:
        misses.append("ffmpeg is not available")
    if not ffprobe_ok:
        misses.append("ffprobe is not available")
    if arch not in VIDEO_ARCHS:
        misses.append(f"the model family {arch!r} has no native video path (qwen4exp / q4_lite)")
    return misses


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


def _source_bytes(source: str, max_bytes: int) -> bytes:
    """A native video part's source -> its bytes: a data: video URL (base64) or a local file (file:///abs/path or
    /abs/path), the same rule as v1: no http(s) download and no network/UNC path (a file://host/... would make
    Windows sign in to that host).  More than `max_bytes` is a BadBody 413; anything else unreadable is a ValueError
    (a 400 that says so)."""
    if not isinstance(source, str) or not source:
        raise ValueError("a video part needs a source: a data: video (base64) or a local file path")
    if source.startswith(("http://", "https://")):
        raise ValueError("this server does not download video URLs: send the video as a data: URL or a local "
                         "file path")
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
    if len(data) > max_bytes:
        raise BadBody(413, f"the video is {len(data) >> 20} MiB; this server reads at most "
                           f"{max_bytes >> 20} MiB per video (native video)")
    return data


def _probe(src: Path) -> tuple[float, tuple[int, int] | None]:
    """The container's duration in seconds and its video stream's (width, height), from ffprobe with the local-file
    whitelist only.  A video ffprobe cannot time is refused: uniform sampling across [0, duration] needs the number."""
    if not ffprobe_available():
        raise ValueError("native video needs ffprobe - install it (Arch: pacman -S ffmpeg)")
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
                            "-show_entries", "format=duration:stream=width,height,codec_type", "-of", "json",
                            str(src)], capture_output=True, timeout=FFPROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise ValueError(f"ffprobe did not finish in {FFPROBE_TIMEOUT_S} s: the video may be damaged") from None
    except OSError as e:
        raise ValueError(f"ffprobe could not be run ({e})") from None
    if r.returncode != 0:
        why = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError("ffprobe could not read the video" + (f" ({why[-1][:200]})" if why else
                                                               " - check that the file plays"))
    try:
        info = json.loads(r.stdout)
        duration = float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("the video's duration could not be read (native video samples it uniformly across the "
                         "whole clip)") from None
    geometry = None
    for st in info.get("streams") or []:
        if st.get("codec_type") == "video" and st.get("width") and st.get("height"):
            geometry = (int(st["width"]), int(st["height"]))
            break
    return duration, geometry


def _extract(data: bytes, suffix: str, fps: float, max_pairs: int, max_duration_s: float,
             work: Path) -> list[tuple[int, str, str, float]]:
    """-> [(pair index, frame0 path, frame1 path, mean timestamp), ...]: N = ceil(duration*fps) frames sampled
    uniformly across [0, duration] (the fps filter at N/duration), an odd tail frame duplicated so the pairs are
    complete, each pair's timestamp the mean of its two frames'.  More than 2*max_pairs frames is capped by the
    sampling rate itself (the filter runs at the reduced rate), never by cutting a clip's end off."""
    src = work / f"in{suffix}"
    src.write_bytes(data)
    duration, _geometry = _probe(src)
    if duration <= 0:
        raise ValueError("the video's duration could not be read (native video samples it uniformly across the "
                         "whole clip)")
    if duration > max_duration_s:
        raise ValueError(f"the video is {duration:.0f} s long; this server reads at most {max_duration_s:.0f} s "
                         "(native video) - trim it first")
    n_wanted = min(max(2, math.ceil(duration * fps)), 2 * max_pairs)
    eff = n_wanted / duration
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(src),
           "-vf", f"fps={eff:.6f},{SCALE_FILTER}", "-q:v", str(FRAME_QUALITY), "-f", "image2",
           str(work / "f%04d.jpg")]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise ValueError(f"ffmpeg did not finish in {FFMPEG_TIMEOUT_S} s: the video may be damaged or too long "
                         "for this box - try a shorter one") from None
    if r.returncode != 0:
        why = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError("ffmpeg could not read the video" + (f" ({why[-1][:200]})" if why else
                                                              " - check that the file plays"))
    frames = [str(p) for p in sorted(work.glob("f*.jpg"))]
    if not frames:
        raise ValueError("the video gave no frames: ffmpeg decoded none of it - check that the file plays")
    if len(frames) > 2 * max_pairs:                  # the filter's rounding margin; the cap holds all the same
        frames = frames[:2 * max_pairs]
    indices = list(range(len(frames)))
    if len(indices) % 2:
        frames.append(frames[-1])                    # the odd tail frame is duplicated (Qwen's own rule: the last
        indices.append(indices[-1])                  # temporal patch repeats its last frame, timestamp included)
    pairs = [(i, frames[2 * i], frames[2 * i + 1], (indices[2 * i] / eff + indices[2 * i + 1] / eff) / 2)
             for i in range(len(frames) // 2)]
    LOGGER.debug("video: %d pair(s) from %.1f s at fps %g (effective %.3f), %d KiB in",
                 len(pairs), duration, fps, eff, len(data) >> 10)
    return pairs


def prepare_video(source: str, *, fps: float = DEFAULT_FPS, max_pairs: int = DEFAULT_MAX_PAIRS,
                  max_duration_s: float = DEFAULT_MAX_DURATION_S,
                  max_bytes: int = DEFAULT_MAX_BYTES) -> list[tuple[int, str, str, float]]:
    """A native video part's source -> [(pair index, frame0 path, frame1 path, mean timestamp), ...].

    The video's bytes are read (data: URL or a local file, at most `max_bytes`), ffprobe reads its duration and
    geometry, and ffmpeg extracts ceil(duration*fps) frames (at most 2*max_pairs) sampled uniformly across
    [0, duration] into a temp dir; consecutive frames are paired (0,1) (2,3) ..., an odd tail frame is duplicated so
    the last pair is complete, and each pair's timestamp is the mean of its two frames'.  The extraction is remembered
    per video (the chat replays its history every request); a failed path cleans the temp dir it made, and evicted or
    finished cache entries are removed too.  No network."""
    data = _source_bytes(source, max_bytes)
    key = hashlib.sha256(data).hexdigest()[:32] + f":{fps:g}:{max_pairs}"
    hit = _PAIR_CACHE.get(key)
    if hit is not None:
        _PAIR_CACHE.move_to_end(key)
        return list(hit[1])
    with tempfile.TemporaryDirectory(prefix="strata-video2-") as d:
        pairs = _extract(data, _suffix(source), fps, max_pairs, max_duration_s, Path(d))
        keep = Path(tempfile.mkdtemp(prefix="strata-video2-keep-"))   # outside the extraction dir: it outlives it
        try:
            for _, f0, f1, _ in pairs:               # the pair files move into the folder the cache keeps (a
                for f in set((f0, f1)):              # duplicated tail frame is one file named by both entries)
                    os.replace(f, keep / Path(f).name)
        except OSError as e:
            shutil.rmtree(keep, ignore_errors=True)
            raise ValueError(f"the video's frames could not be kept ({e})") from None
        pairs = [(i, str(keep / Path(f0).name), str(keep / Path(f1).name), t) for i, f0, f1, t in pairs]
        _PAIR_CACHE[key] = (keep, pairs)
        while len(_PAIR_CACHE) > _PAIR_CACHE_MAX:
            _, (old, _) = _PAIR_CACHE.popitem(last=False)
            shutil.rmtree(old, ignore_errors=True)
        return list(pairs)
