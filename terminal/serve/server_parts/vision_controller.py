"""Moved unchanged out of serve/server.py (file split, cleanup step 5): the picture reader (`Vision`, with
`elastic_ask_mib` and the shed/promote rungs).  `serve.server` imports `Vision` back, so every old spelling
(`server.Vision`, `Vision.elastic_ask_mib`, `VisionNoRoom` raised from a start, ...) keeps working.

The reader's knobs a test shortens on `serve.server` (`popen`, `VISION_READY_S`, `VISION_ENCODE_S`, `card_free_mib`,
`IMAGE_URL_MAX`) still live in the monolith: the class reads them through `_server()` at call time, so a patch of the
old spelling reaches the moved code exactly as it reached the monolith."""
from __future__ import annotations
import base64
import contextlib
import hashlib
import math
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

from serve.server_parts.base import PICTURE_FORMATS
from serve.server_parts.engines import (
    ClientGone,
    VisionNoRoom,
    network_path,
    vision_log_size,
    vision_log_tail,
    vision_start_error,
)
from strata_control import reader_room
from strata_control import vision_reader


def _server():
    """`serve.server`, looked up late (the knobs' home; see the module docstring)."""
    import serve.server as server
    return server


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once.  With --native-video the reader
    also takes `ENCV <frame0> <frame1> <out>` and writes a temporal pair's embeddings (native video v2, serve/video.py),
    advertising VIDEO_PAIR1 on its READY line."""

    cache_batches = 0   # requests inside batch(): their encoded files stay until they copied them

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="strata-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="strata-vision-"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False):
        args = self.reader_args(cfg)
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload
        # AMD: the GPU reader (strata-vision-hip) has the CPU reader (strata-vision, same program, no GPU runtime) to
        # fall back on when it does not start; _start switches to it by itself
        # the NVIDIA reader (strata-vision) is the CPU reader too, without --gpu: a GPU reader that does not start, resident or on demand, reads on the
        # processor instead of ending the launch (owner, 2026-11-10); the person's image limit stays
        cpu = vision_reader.cpu_fallback(cfg, same_program=True)
        self.fallback = (self.reader_args(cpu), log, env) if cpu else None
        self.gpu_spawn, self.cpu_spawn = self.spawn, self.fallback   # an on-demand reader tries the GPU one again at every start
        self.on_cpu = False                             # the CPU reader is what runs (the GPU one did not start, or there was no room)
        self.cpu_only = not cfg.get("gpu")              # a CPU reader by choice: an on-demand start asks the expert cache for nothing
        self.cpu_note = None                            # why, in words for the person (strata_control/reader_room.py), when the card had no room
        self.reader = None                              # "own" (Strata's) or "mtmd" (llama.cpp's) from the READY line; None for an older reader
        self.ready_line = ""                            # the whole READY line: VIDEO_PAIR1 marks the native temporal-pair reader
        self.proc = None
        self.stopped = True
        self.lock = threading.RLock()
        self.cache: dict[str, tuple[Path, int]] = {}
        self.video_cache: dict[str, tuple[Path, int]] = {}   # native video pairs' encodes, by the two frames' bytes' hash
        # opt-in (the vision section's "elastic": true, with the config's "vram_elastic"): the encoder starts with the
        # first picture and stops after elastic_idle_s without one; while it runs, the engine's expert cache keeps
        # elastic_mib of VRAM free for it (Service._vision_up / _vision_idle_down)
        self.max_tokens = self.token_limit(cfg)
        self.elastic = cfg.get("elastic") is True
        self.elastic_mib = self.elastic_ask_mib(cfg, self.max_tokens)
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120)
        # The VRAM shed floor (08.12. night, the owner's second desktop crash): when free VRAM is under this and
        # the GPU reader is resident, the reader unloads NOW instead of waiting out elastic_idle_s - the desktop's
        # compositor dies first when the card runs out (kwin's 5.2 MiB / 2 MiB-aligned buffer failed at ~1 GiB
        # free).  The next picture reloads the reader.  0 = off; the default prices one reader's room of headroom.
        self.shed_free_mib = self.shed_floor_mib(cfg)
        raw_promote = cfg.get("promote_free_mib")
        try:
            self.promote_free_mib = 0 if raw_promote is None or raw_promote == "" else max(0, int(raw_promote))
        except (TypeError, ValueError):
            self.promote_free_mib = 0
        # On Linux elastic GPU vision (AMDGPU/KFD), leaving the GPU encoder alive while the LLM runs long
        # prefills triggers ~60 s queue stalls ("waiting for the GPU (attention, router) at layer 1").
        # Default to unloading the GPU encoder + settling right before LLM prefill; override with
        # vision.unload_after_encode: false or vision.unload_settle_s: 0.
        if "unload_after_encode" in cfg and cfg["unload_after_encode"] is not None:
            self.unload_after_encode = bool(cfg["unload_after_encode"])
        else:
            self.unload_after_encode = bool(self.elastic and not self.cpu_only and sys.platform.startswith("linux"))
        raw_settle = cfg.get("unload_settle_s")
        if raw_settle is None or raw_settle == "":
            self.unload_settle_s = 1.0 if self.unload_after_encode else 0.0
        else:
            try:
                self.unload_settle_s = max(0.0, float(raw_settle))
            except (TypeError, ValueError):
                self.unload_settle_s = 1.0 if self.unload_after_encode else 0.0
        if not lazy and not self.elastic:
            try:
                self._start()
            except Exception:
                self.shutdown()
                raise

    # What a picture may become when the config does not say (setup writes the same numbers, setup.VISION): an old, hand-edited or migrated
    # config without vision.max_tokens left the reader unclamped, and #3690 saw one picture become 93,700 image tokens (I7).  A key that is
    # there is the person's: 0 means no limit, as before.
    DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}

    @staticmethod
    def elastic_ask_mib(cfg: dict, max_tokens: int, *, backend: str | None = None) -> int:
        """The VRAM kept for an elastic reader: the config's elastic_mib when set, else HIP_ELASTIC_MIB (1,344 MiB)
        for the AMD HIP reader (whose pad counts inside --vram-reserve-mib), else the reader's need (never below 2,048)."""
        if cfg.get("elastic_mib"):
            return int(cfg["elastic_mib"])
        if backend == "hip" or Path(str(cfg.get("exe") or "")).stem.lower() == vision_reader.GPU_READER:
            return vision_reader.HIP_ELASTIC_MIB
        return max(2048, math.ceil(reader_room.reader_needs_mib(max_tokens)))

    @staticmethod
    def shed_floor_mib(cfg: dict) -> int:
        """The VRAM shed floor of a vision section (`"shed_free_mib"`): 1,200 MiB unless the config says
        otherwise (0 = off; see __init__'s comment). One helper so the server's startup advisory names the
        same number this class sheds under."""
        raw = cfg.get("shed_free_mib")
        try:
            return 1200 if raw is None or raw == "" else max(0, int(raw))
        except (TypeError, ValueError):
            return 1200

    @staticmethod
    def token_limit(cfg: dict) -> int:
        """The --max-tokens of a reader config: its max_tokens, else the default of its kind (GPU 1024, CPU 300)."""
        if cfg.get("max_tokens") is not None:
            try:
                return max(0, int(cfg["max_tokens"]))
            except (TypeError, ValueError):
                pass
        return Vision.DEFAULT_MAX_TOKENS["gpu" if cfg.get("gpu") else "cpu"]

    @staticmethod
    def reader_args(cfg: dict) -> list:
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
        threads = cfg.get("threads", "auto")
        if threads == "auto":                          # 06.12.: the measured sweet spot on the 8C/16T reference box
            threads = min(12, max(4, (os.cpu_count() or 8) - 4))   # (12 threads: the tower ~10 % faster than 8; >12 flat)
        if threads:
            args += ["--threads", str(threads)]
        limit = Vision.token_limit(cfg)
        if limit:
            args += ["--max-tokens", str(limit)]
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        if cfg.get("native_video"):                     # native video v2: the temporal-pair reader (serve/video.py)
            args.append("--native-video")
            args += ["--video-max-tokens", str(int(cfg.get("video_max_tokens") or 256))]
        return args

    def demote_to_cpu(self) -> bool:
        """The hierarchy's demote rung (08.12. night, the owner: "just offloads into system ram, like hierarchy"):
        under VRAM pressure the GPU reader steps down and the CPU reader (system RAM, no VRAM) takes the pictures
        - video keeps working, slower - and the GPU reader's ~0.9 GiB goes back to the card.  False when there is
        no CPU reader to step down to."""
        if getattr(self, "on_cpu", False) or getattr(self, "cpu_only", False) or not getattr(self, "fallback", None):
            return False
        self.unload()
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        return True

    def can_promote_to_gpu(self) -> bool:
        """Demoted and a GPU reader is available: promotable when the card has headroom again."""
        return bool(getattr(self, "on_cpu", False) and getattr(self, "gpu_spawn", None))

    def promote_to_gpu(self):
        """Step back up: the next start is the GPU reader again (a failed GPU start still falls back to the
        CPU reader, as always)."""
        if self.can_promote_to_gpu():
            self.spawn, self.on_cpu = self.gpu_spawn, False

    def _ensure_dir(self) -> bool:
        """#3370: a temp cleaner (Windows Storage Sense) removes the empty work folder while the encoder is unloaded; the next
        start then failed with WinError 267 for as long as the server lived.  Make it again; pictures cached in it are gone.
        True when it was made again: a reader that is running has its `cwd` in the removed folder (#5755), so it cannot see
        the files of the new one and has to be started again."""
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache.clear()
            video_cache = getattr(self, "video_cache", None)    # test stand-ins built by __new__ have none
            if video_cache is not None:
                video_cache.clear()                             # a wiped folder holds no pair files either
            return True
        return False

    def _start(self):
        """Start the reader.  When a GPU reader that has a CPU reader to fall back on does not start (the GPU runtime does not
        load, the card is not in its build, the card is busy), the CPU reader is started instead, for good, with one log line
        and no question."""
        try:
            self._start_gpu_reader()
        except (RuntimeError, OSError) as e:
            fallback = getattr(self, "fallback", None)
            if fallback is None:
                raise
            why = " ".join(str(e).split())[:240]
            again = " until it is idle" if getattr(self, "elastic", False) else ""
            self.cpu_note = self.no_room_note(e.room) if isinstance(e, VisionNoRoom) else self.not_started_note()
            print(f"[strata] the GPU picture reader did not start ({why}); pictures are read on the CPU{again}", flush=True)
            self.spawn, self.fallback, self.on_cpu = fallback, None, True
            self._start_reader()

    def _start_gpu_reader(self):
        """`_start_reader`, tried again when the start failed in the GPU context itself on a Linux Arm machine with shared memory (DGX Spark; see
        vision_reader.retry_gpu_start): a new spawn may start while less than CONTEXT_RETRY_BUDGET_S have passed since the first one started, at most CONTEXT_RETRIES
        times, CONTEXT_RETRY_WAIT_S apart.  Every other start, and the last failure, are `_start_reader`'s as before (the CPU reader follows in `_start`).
        STRATA_VIT_PROF=1 (the reader's diagnostic switch) prints the retry count and the time of a start that needed one."""
        args, log, _env = self.spawn
        retries = 0
        first = time.monotonic()                      # the first spawn's start: a new spawn may start only within vision_reader.CONTEXT_RETRY_BUDGET_S of it
        prof = bool(os.environ.get("STRATA_VIT_PROF"))
        while True:
            since = vision_log_size(log)
            try:
                res = self._start_reader()
                if prof and retries:
                    print(f"vit-prof: GPU reader started after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                return res
            except (RuntimeError, OSError) as e:
                text = str(e) + chr(10) + vision_log_tail(log, since=since)
                if not vision_reader.retry_gpu_start(linux=sys.platform.startswith("linux"), arm=platform.machine().lower() in ("aarch64", "arm64"),
                                                     hip="hip" in Path(str(args[0])).name.lower(), text=text, retries_done=retries,
                                                     next_start_s=time.monotonic() - first + vision_reader.CONTEXT_RETRY_WAIT_S):
                    if prof and retries:
                        print(f"vit-prof: GPU reader did not start after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                    raise
                retries += 1
                time.sleep(vision_reader.CONTEXT_RETRY_WAIT_S)

    def no_room_note(self, room) -> str:
        """The sentence for the person when the card had no room for the reader and the processor reads instead: which card (as nvidia-smi numbers it), what
        the reader needed, what is free now that it is gone."""
        amd, visible = self.visible_cards()
        card = reader_room.physical_card(room.device, visible)
        need = reader_room.whole_need_mib(room.need_mib, getattr(self, "max_tokens", None))       # the reader's whole need at its limit, not the one allocation that failed
        return reader_room.on_processor(card, need, _server().card_free_mib(card, amd) if card is not None else None)

    def not_started_note(self) -> str:
        """The sentence for the person when the GPU reader did not start for any other reason and the processor reads instead: the card it would have used
        (the first one it is shown), and where the reason is (the engine log, which is the reader's stderr)."""
        _amd, visible = self.visible_cards()
        card = None if sys.platform == "darwin" else reader_room.physical_card(0, visible)       # a Mac has no numbered cards
        return reader_room.not_started_on_processor(card, getattr(self.spawn[1], "name", None))

    def visible_cards(self):
        """(is it the AMD reader, the cards its environment shows it: CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES or None)."""
        args, _log, env = self.spawn
        amd = "hip" in Path(str(args[0])).name.lower()
        return amd, (env if env is not None else os.environ).get("HIP_VISIBLE_DEVICES" if amd else "CUDA_VISIBLE_DEVICES")

    def use_cpu(self) -> bool:
        """The next start is the CPU reader's (the card has no room for the GPU one): False when there is no CPU reader to use."""
        if self.fallback is None:
            return False
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        return True

    def _start_reader(self):
        args, log, env = self.spawn
        self._ensure_dir()
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        since = vision_log_size(log)                      # this start's own lines of a log that earlier starts wrote to as well
        self.proc = _server().popen("the image encoder", args, role="vision", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                          env=env, cwd=self.dir)
        strays: list[str] = []
        try:
            line = self._await_ready(_server().VISION_READY_S, strays)
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            self.proc, self.stopped = None, True
            if _server().VISION_READY_S:
                raise RuntimeError(vision_start_error("", log, waited=_server().VISION_READY_S, strays=strays, since=since)) from None
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            proc, self.proc = self.proc, None
            self.stopped = True
            code = proc.poll() if hasattr(proc, "poll") else None   # an encoder that died by itself has its status already
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if code is None:
                code = getattr(proc, "returncode", None)
            message = vision_start_error(line, log, code, strays=strays, since=since)
            room = reader_room.find((line + chr(10) + chr(10).join(strays) + chr(10) + vision_log_tail(log, since=since)).splitlines())
            raise (VisionNoRoom(message, room) if room else RuntimeError(message))
        self.stopped = False
        # "READY <n_embd> <reader>": the reader that runs (own: Strata's; an older strata-vision says only "READY <n_embd>", or "mtmd" for llama.cpp's).
        # Since 0.2.16 strata-vision has no other reader to fall back on: a GPU reader that does not start is replaced by the CPU reader (_start).
        words = line.split()
        self.ready_line = line.strip()                  # kept whole: VIDEO_PAIR1 is the native temporal-pair reader's mark
        self.reader = words[2] if len(words) > 2 else None

    #: how long a reader that has already ended may still hold its output pipe open (a debugger attached to it, a child it started) before the start is
    #: judged: the pipe's end does not come, the process's end is what counts.
    READY_GRACE_S = 2.0
    #: lines kept from a reader's output before its answer (and written to the log): enough to see what it said, not a flood
    STRAY_KEEP = 20

    def _await_ready(self, timeout: float | None, strays: list) -> str:
        """The reader's answer to its start: "READY ..." or "ERR ..." (what strata-vision prints on stdout; everything else it says goes to stderr),
        or "" when it has ended.  Any other line on stdout is a stray line - a debugger a crashing reader started, a library's banner - and is not an
        answer: it is kept in `strays` (the last STRAY_KEEP), written to the log, and the wait goes on.  A reader that is only printing is never killed.
        The wait has ONE deadline of `timeout` s (None: for ever); on it the reader is killed and the read raises RuntimeError, as `_readline` does.  A
        reader whose process has ended while a debugger or a child still holds its pipe open counts as ended after READY_GRACE_S.  The thread that
        reads stops at the answer, so the encode answers that follow are never taken by it."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            while True:
                try:
                    line = proc.stdout.readline()
                except (OSError, ValueError):           # killed under the read
                    line = ""
                got.put(line)
                if not line or line.startswith(("READY", "ERR")):
                    return

        threading.Thread(target=read, daemon=True).start()
        deadline = None if timeout is None else time.monotonic() + timeout
        ended_at = None
        said = 0
        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                try:
                    proc.kill()
                except OSError:
                    pass
                raise RuntimeError(f"the vision encoder did not start: it said nothing for {timeout:.0f} s")
            try:
                line = got.get(timeout=0.25 if deadline is None else max(0.01, min(0.25, deadline - now)))
            except queue.Empty:
                code = proc.poll() if hasattr(proc, "poll") else None
                if code is not None:
                    ended_at = now if ended_at is None else ended_at
                    if now - ended_at >= self.READY_GRACE_S:
                        return ""
                continue
            if not line or line.startswith(("READY", "ERR")):
                return line
            stray = line.strip()
            if stray:
                strays.append(stray[:300])
                del strays[:-self.STRAY_KEEP]
                said += 1
                if said <= self.STRAY_KEEP:
                    print(f"[strata] the image encoder printed on its output, not an answer: {stray[:200]}", flush=True)

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()
        self.stopped = True
        if self.elastic and self.on_cpu:                # the next start tries the card again
            self.spawn, self.fallback, self.on_cpu = self.gpu_spawn, self.cpu_spawn, False
            self.cpu_note = None

    def all_cached(self, sources: list) -> bool:
        """Every picture of `sources` was encoded already (a conversation sends its pictures with each turn): no reader has to run."""
        try:
            with self.lock:
                self._ensure_dir()
                return all(hashlib.sha256(self.normalize(src if isinstance(src, bytes) else self.load(src))).hexdigest()[:32] in self.cache
                           for src in sources)
        except (ValueError, OSError):
            return False                                # encode() says what is wrong with it

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None
        self.stopped = True
        self._start()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if path and os.path.isfile(path):
            try:
                return Path(path).read_bytes()
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  One that cannot be read is a ValueError (a 400 that says so), not a dropped connection."""
        too_big = f"the image URL's file is over {_server().IMAGE_URL_MAX >> 20} MiB"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "strata"}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > _server().IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(_server().IMAGE_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > _server().IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes, *, force: bool = False) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow)."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if not force and ((jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a")):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def _trim_cache(self):
        """The caller holds self.lock; keep at most 64 images once no batch still needs their paths."""
        while len(self.cache) > 64:
            old = next(iter(self.cache))
            self.cache.pop(old)[0].unlink(missing_ok=True)


    @contextlib.contextmanager
    def batch(self):
        """Keep encoded files until a request has copied them.  Acquire the service FIFO before this lock."""
        with self.lock:
            self.cache_batches += 1
            try:
                yield
            finally:
                self.cache_batches -= 1
                if not self.cache_batches:
                    self._trim_cache()


    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures."""
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens).  `source`: what load() reads, or the image's bytes.
        `keep`: files the caller still needs (never evicted by this call)."""
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()              # #5755: that reader's cwd is the removed folder, so the file written below is
                                            # invisible to it and every picture would fail until the server is restarted
            if key in self.cache:
                self.cache[key] = self.cache.pop(key)                  # most recently used last
                return self.cache[key]
            if self.proc is None or self.proc.stdin is None:
                # an elastic encoder not started yet, or one that was unloaded - start it here instead of
                # refusing: the callers' _vision_up is an optimization (VRAM scheduling), not a precondition,
                # and a caller that skipped it (the all_cached shortcut, a race with the idle unload) made
                # this raise "the picture reader is not running" as a 400 (the 10.12. wound)
                self.restart()
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            try:
                self.proc.stdin.write(f"ENC {img.name} {out.name}\n")      # relative to the encoder's cwd (#480)
                self.proc.stdin.flush()
                try:
                    line = self._readline(_server().VISION_ENCODE_S, "the image could not be read").strip()
                    if line.startswith("ERR cannot read the image"):
                        converted = self.normalize(data, force=True)
                        if converted != data:
                            img.write_bytes(converted)
                            self.proc.stdin.write(f"ENC {img.name} {out.name}\n")
                            self.proc.stdin.flush()
                            line = self._readline(_server().VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                    self.stopped = True                   # alive() is False, so the next request starts it again
                    raise ValueError(str(e)) from None
            finally:                                                   # #352: also when the encoder's pipe is gone
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            self.warn_if_over_limit(self.cache[key][1])
            if not self.cache_batches:
                held = {str(p) for p in keep} | {str(out)}
                for old in list(self.cache):                           # oldest first, but never one still in use
                    if len(self.cache) <= 64:
                        break
                    if str(self.cache[old][0]) not in held:
                        self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def warn_if_over_limit(self, tokens: int) -> None:
        """I7: one picture that became more than 4 times the limit is logged with the numbers, so the next report has them (the reader's own
        stderr has the warm-up line).  A reader built before the limit was enforced inside it (strata-vision refuses these now) still lets them by."""
        limit = getattr(self, "max_tokens", 0)
        if limit and tokens > 4 * limit:
            print(f"[strata] images: one picture became {tokens} image tokens, more than 4 times the limit of {limit} (vision.max_tokens); "
                  "the picture reader is not applying its limit. Update the engine, and send the line 'strata-vision: warmed up at N image "
                  "tokens' from the reader's log with the report", flush=True)

    @staticmethod
    def video_cache_key(frame0, frame1) -> str:
        """A temporal pair's cache key: the two frames' bytes' hash (the pair is what the tower encodes)."""
        return hashlib.sha256(Path(frame0).read_bytes() + Path(frame1).read_bytes()).hexdigest()[:32]

    def video_cached(self, key: str) -> bool:
        """Whether a temporal pair's embeddings are already on disk (a conversation replays its video every turn)."""
        with self.lock:
            self._ensure_dir()
            return key in self.video_cache

    def encode_video(self, frame0, frame1, keep=()) -> tuple[Path, int]:
        """-> (SVE1 embeddings file, number of temporal tokens) for one frame pair: `ENCV <frame0> <frame1> <out>`
        to a reader started with --native-video (it answers `OK <n> <nx> <ny> <ms>`, the file is the standard SVE1
        record {0x31455653, n, nx, ny, out_dim} + rows).  Cached by the pair's key, as encode() is by the image's;
        `keep`: pair files this request still needs (never evicted here)."""
        data0 = Path(frame0).read_bytes()
        data1 = Path(frame1).read_bytes()
        key = hashlib.sha256(data0 + data1).hexdigest()[:32]
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()              # #5755, as encode(): that reader's cwd is the removed folder
            if key in self.video_cache:
                self.video_cache[key] = self.video_cache.pop(key)               # most recently used last
                return self.video_cache[key]
            if self.proc is None or self.proc.stdin is None:
                self.restart()                     # as encode(): start here, never refuse (the 10.12. wound)
            f0, f1, out = self.dir / f"{key}-f0.img", self.dir / f"{key}-f1.img", self.dir / f"{key}.sve"
            f0.write_bytes(data0)
            f1.write_bytes(data1)
            try:
                # relative to the reader's cwd (#480); the names have no space, so they need no std::quoted marks
                self.proc.stdin.write(f"ENCV {f0.name} {f1.name} {out.name}\n")
                self.proc.stdin.flush()
                try:
                    line = self._readline(_server().VISION_ENCODE_S, "the video could not be read").strip()
                except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                    self.stopped = True                   # alive() is False, so the next request starts it again
                    raise ValueError(str(e)) from None
            finally:                                                  # #352: also when the encoder's pipe is gone
                f0.unlink(missing_ok=True)
                f1.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the video could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.video_cache[key] = (out, int(line.split()[1]))
            if not self.cache_batches:
                held = {str(p) for p in keep} | {str(out)}
                for old in list(self.video_cache):                    # oldest first, but never one still in use
                    if len(self.video_cache) <= 64:
                        break
                    if str(self.video_cache[old][0]) not in held:
                        self.video_cache.pop(old)[0].unlink(missing_ok=True)
            return self.video_cache[key]

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            self.stopped = True
            return
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                pipe.close()
        self.stopped = True

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)


