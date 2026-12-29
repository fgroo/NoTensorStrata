"""A stand-in for two engine programs that speaks each one's `--serve` line protocol and answers with canned token ids (CPU only: no
graphics card, no model).  For tests of serve against the protocols before (and beside) the real engines:

    strata-glimmer      engine/src/glimmer15/glimmer_main.cpp: parse_gen :262-303, run_serve_line_proto :305-533
    strata-nemochonk    models/nemochonk/runtime/nemochonk_serve.inc: the GEN reader :479-522, the answer :638-788; nemochonk_main.cu flags :4613-4657

The kind is read from the program's name (sys.argv[0]'s base: strata-glimmer / strata-nemochonk) or from SERVE_KINDS_FAKE=glimmer|nemochonk.
Test-only flags (the real engines ignore what they do not know): --script FILE (a JSON list of token ids, or a list of such lists, one per
request in turn, the last one repeating), --record FILE (every GEN line as received, one per line), --delay S between tokens (cancel tests).

glimmer protocol:  INFO images=1 vision_reader=cpu (with --mmproj)  READY <capacity> stop;  GEN <max_new> [temperature= top_p= top_k= min_p=
                  ignore_eos= cache_prompt= pos0= image=<path> seed=] <ids>  ->  T <id> ...  DONE <produced> <prompt_n> <pp_ms> <tg_ms>
                  <stop|length|cancel> 0 0 0;  an unknown key is ignored;  a picture: `<|patch|>` 200092 in the prompt is expanded by the
                  engine, a picture with no `<|patch|>` is put in front (both only counted here: the prompt_n of DONE is the ids as sent).
nemochonk (ncx):   INFO engine=ncx-serve-0 arch=nemochonk backend=cuda ... images=0|1 prefix_cache=1  READY <ctx> stop;  GEN <max_new>
                  [temperature=|temp= top_p= min_p= top_k= seed= prefill= image=<path> predict=<ids>] <ids>  ->  [RESUME n]  PP <o> <n>
                  <ms> <tok/s>  T <id> ...  DONE <gen> <n> <pp_ms> <tg_ms> <stop|length|stopped> <mtp_acc> <mtp_drafted> <reused>
                  <hits> <lookups> <pred_drafted> <pred_accepted>;  ERR invalid_max_new | empty_prompt | bad_token | prompt_exceeds_ctx |
                  images_not_enabled | image_failed <why> | image_token_count <n> placeholders vs <m> image tokens (no DONE after an ERR).
                  The picture rule is the engine's (serve/nemochonk_images.py: ncx_load_image_rgb's sizing, gh*gw id-10 tokens after the
                  resumed prefix), so a prompt with the wrong count is refused here as it is there.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

GLIMMER_FLAGS = {"--model": 1, "--draft": 1, "--gpus": 1, "--capacity": 1, "--max-context": 1, "--max-tokens": 1, "--kv": 1, "--elastic": 1,
                 "--kv-init": 1, "--mmproj": 1, "--mmproj-ram": 1, "--image-cache-mib": 1, "--image-cache-dir": 1, "--image-cache-disk-mib": 1,
                 "--image-cache-disk-days": 1, "--split-layer": 1, "--temp": 1, "--serve": 0, "--serve-stdio": 0, "--ids": 1, "--help": 0, "-h": 0,
                 "--export-tokenizer": 2}
GLIMMER_KEYS = {"temperature", "top_p", "top_k", "min_p", "ignore_eos", "cache_prompt", "pos0", "image", "seed"}
GLIMMER_EOS, GLIMMER_EOT, GLIMMER_PATCH = 200001, 200008, 200092

NCX_FLAGS = {"--model": 1, "--info": 1, "--kv": 0, "--ids": 1, "--gen": 1, "--prompts": 1, "--out": 1, "--teacher-dir": 1, "--dmtp5": 1,
             "--cpu-experts": 1, "--prefix-cache": 1, "--max-ckpts": 1, "--conversation-cache-mib": 1, "--conversation-cache-slots": 1,
             "--conversation-cache-min-tokens": 1, "--vision": 1, "--vision-mode": 1, "--image": 1, "--ids-file": 1, "--taps": 1,
             "--max-prompts": 1, "--first-prompt": 1, "--ctx": 1, "--tmax": 1, "--vram-gib": 1, "--gpu-total-gib": 1, "--ram-gib": 1,
             "--vram-reserve-mib": 1, "--vram-reserve": 1, "--predict": 1, "--spec": 1, "--no-mtp": 0, "--no-look": 0, "--no-pred": 0,
             "--peer-device": 1, "--peer-auto": 0, "--peer-staged": 0, "--peer-share0": 1, "--vram-gib1": 1, "--serve": 0, "--version": 0, "-v": 0}
NCX_KEYS = {"temperature", "temp", "top_p", "min_p", "top_k", "seed", "prefill", "image", "predict"}
NCX_VOCAB, NCX_EOS, NCX_IMG, NCX_IMG_BREAK, NCX_IMG_END = 262144, 2, 10, 12, 13
TEST_FLAGS = {"--script": 1, "--record": 1, "--delay": 1}


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def parse_args(argv, known: dict, ignore_unknown: bool):
    """The engine's own rule: a known flag and its value; an unknown flag is one token (glimmer says so on stderr, ncx says nothing)."""
    opts, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a in known or a in TEST_FLAGS:
            n = known.get(a, TEST_FLAGS.get(a))
            if n:
                if i + n >= len(argv):
                    say(f"ERR {a} needs a value")
                    sys.exit(2)
                opts[a] = argv[i + 1] if n == 1 else argv[i + 1:i + 1 + n]
                i += n
            else:
                opts[a] = True
        elif not ignore_unknown:
            sys.stderr.write(f"[fake engine] Unknown argument: {a}\n")
        else:
            sys.stderr.write(f"[fake engine] ignoring unknown argument: {a}\n")
        i += 1
    return opts


def load_scripts(path) -> list[list[int]]:
    """The canned answers: a JSON list of ids, or a list of such lists.  A file that is not there (yet) or unreadable: no answers, the default one."""
    try:
        data = json.loads(open(path, encoding="utf-8").read())
    except (OSError, ValueError):
        return []
    if data and isinstance(data[0], list):
        return data
    return [data]


def read_record(path) -> str:
    return open(path, "a", encoding="utf-8")


def pct_decode(s: str) -> str:
    """nemochonk_serve.inc:311-318 ncx_pct_decode."""
    out, i = [], 0
    while i < len(s):
        if s[i] == "%" and i + 2 < len(s) + 0 and all(c in "0123456789abcdefABCDEF" for c in s[i + 1:i + 3]) and i + 2 < len(s):
            out.append(chr(int(s[i + 1:i + 3], 16)))
            i += 3
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


class Reader:
    """stdin on a thread, so STOP is seen while a request runs (as both engines do)."""

    def __init__(self):
        self.lines: list[str] = []
        self.cv = threading.Condition()
        self.eof = False
        self.stop_for = 0       # ncx: the number of GEN lines queued when a STOP arrived
        self.n_gen = 0

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        for line in sys.stdin:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if line == "STOP":
                with self.cv:
                    self.stop_for = self.n_gen
                continue
            with self.cv:
                if line.startswith("GEN "):
                    self.n_gen += 1
                self.lines.append(line)
                self.cv.notify_all()
        with self.cv:
            self.eof = True
            self.cv.notify_all()

    def next(self, timeout=None):
        with self.cv:
            if not self.lines and not self.eof:
                self.cv.wait(timeout)
            if self.lines:
                return self.lines.pop(0)
            return None

    def stopped(self, gen_no: int) -> bool:
        with self.cv:
            return self.stop_for >= gen_no


def emit(script, max_new, eos_ids, stop, delay, say_line, stopped_word):
    """The tokens of one request: `T <id>` per token, the end token's line too; the finish word by how it ended."""
    made, finish = 0, "length"
    for tok in script:
        if stop():
            return made, stopped_word
        if made >= max_new:
            break
        say_line(f"T {tok}")
        made += 1
        if tok in eos_ids:
            return made, "stop"
        if delay:
            time.sleep(delay)
    if stop():
        return made, stopped_word
    return made, ("stop" if made < max_new else "length")


# ------------------------------------------------------------------------------------------------ glimmer

def serve_glimmer(opts) -> int:
    capacity = int(opts.get("--capacity", opts.get("--max-context", 32768)))
    delay = float(opts.get("--delay", 0))
    scripts = load_scripts(opts["--script"]) if "--script" in opts else []
    record = read_record(opts["--record"]) if "--record" in opts else None
    if "--mmproj" in opts:
        say("INFO images=1 vision_reader=cpu")
    say(f"READY {capacity} stop")
    rd = Reader().start()
    n_req = 0
    while True:
        line = rd.next()
        if line is None:
            return 0
        if line == "QUIT":
            return 0
        if line == "STOP":
            continue
        if not line.startswith("GEN "):
            say(f"ERR this engine serves GEN, STOP and QUIT only (got: {line[:64]})")
            continue
        if record:
            record.write(line + "\n")
            record.flush()
        f = line.split()
        if len(f) < 3:
            say("ERR GEN needs a token count and ids")
            continue
        try:
            max_new = int(f[1])
        except ValueError:
            max_new = 0
        if max_new < 1:
            say("ERR GEN max_new must be at least 1")
            continue
        keys = {}
        for tok in f[2:-1]:
            k, eq, v = tok.partition("=")
            if eq:
                keys.setdefault(k, []).append(v)       # the engine's parser: a repeated key keeps every value (image=), one value otherwise
        images = keys.get("image", [])
        try:
            ids = [int(x) for x in f[-1].split(",") if x]
        except ValueError:
            say("ERR GEN has a token id outside the int32 range")
            continue
        if not ids:
            say("ERR GEN had no ids")
            continue
        if any(t < 0 or t >= 202048 for t in ids):
            say("ERR token outside vocabulary")
            continue
        if len(ids) + max_new > capacity:
            say(f"ERR the prompt and its {max_new} new tokens need {len(ids) + max_new} of {capacity} context positions")
            continue
        if images and "--mmproj" not in opts:
            say("ERR no_mmproj")
            continue
        bad_img = next((p for p in images if not os.path.isfile(p)), None)
        if bad_img is not None:
            say(f"ERR cannot read image {bad_img}")
            continue
        pads = sum(1 for t in ids if t == GLIMMER_PATCH)
        if record:
            record.write(f"# fake-glimmer: images={len(images)} patches={pads} prepended={int(bool(images) and pads == 0)}\n")
            record.flush()
        script = scripts[min(n_req, len(scripts) - 1)] if scripts else [ord("o"), ord("k"), GLIMMER_EOT]
        n_req += 1
        t0 = time.monotonic()
        made, finish = emit(script, max_new, (GLIMMER_EOS, GLIMMER_EOT), lambda: rd.stopped(n_req), delay, say, "cancel")
        say(f"DONE {made} {len(ids)} {(time.monotonic() - t0) * 1000:.1f} {(time.monotonic() - t0) * 1000:.1f} {finish} 0 0 0")


# ------------------------------------------------------------------------------------------------ nemochonk (ncx)

def serve_ncx(opts) -> int:
    ctx = int(opts.get("--ctx", 8192))
    delay = float(opts.get("--delay", 0))
    scripts = load_scripts(opts["--script"]) if "--script" in opts else []
    record = read_record(opts["--record"]) if "--record" in opts else None
    has_vision = "--vision" in opts
    say(f"INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab={NCX_VOCAB} chunk=512 vram_experts=0/1 expert_slots=0 "
        f"experts=1 expert_cache_mib=0 mtp={1 if '--dmtp5' in opts else 0} images={1 if has_vision else 0} prefix_cache=1")
    say(f"READY {ctx} stop")
    rd = Reader().start()
    live: list[int] = []
    n_req = 0
    while True:
        line = rd.next()
        if line is None:
            return 0
        if line in ("QUIT", "EXIT"):
            return 0
        if not line.startswith("GEN "):
            continue                                        # nemochonk_serve.inc:476: anything else is skipped without a word
        n_req += 1
        gen_no = n_req
        f = line.split()
        try:
            max_new = max(0, int(f[1]))
        except (ValueError, IndexError):
            say("ERR invalid_max_new")
            continue
        temp, top_p, min_p, top_k, seed, prefill_only, images, csv = 0.0, 1.0, 0.005, 0, 42, False, [], ""
        for tok in f[2:]:
            k, eq, v = tok.partition("=")
            if not eq:
                csv = tok
                continue
            if k in ("temperature", "temp"):
                temp = float(v)
            elif k == "top_p":
                top_p = float(v)
            elif k == "min_p":
                min_p = float(v)
            elif k == "top_k":
                top_k = int(v)
            elif k == "seed":
                seed = int(v)
            elif k == "prefill":
                prefill_only = v != "0"
            elif k == "image":
                images.append(pct_decode(v))
            elif k == "predict":
                pass
        if prefill_only:
            max_new = 0
        if record:
            record.write(line + "\n")
        ids = []
        try:
            ids = [int(x) for x in csv.split(",") if x]
        except ValueError:
            ids = []
        if not ids:
            say("ERR empty_prompt")
            continue
        if any(t < 0 or t >= NCX_VOCAB for t in ids):
            say("ERR bad_token")
            continue
        if len(ids) >= ctx:
            say("ERR prompt_exceeds_ctx")
            continue
        # the checkpoint to resume from: the longest prefix of `live` (what the last request left) that starts `ids`
        reused = 0
        n = min(len(live), len(ids) - 1)
        while reused < n and live[reused] == ids[reused]:
            reused += 1
        total_new = 0
        if images:
            if not has_vision:
                say("ERR images_not_enabled (start with --vision PACK)")
                continue
            ok = True
            for p in images:
                try:
                    if not os.path.isfile(p):
                        raise ValueError("cannot open " + p)
                    gh, gw = _file_grid(p)
                except Exception as e:  # noqa: BLE001
                    say(f"ERR image_failed {e}")
                    ok = False
                    break
                total_new += gh * gw
            if not ok:
                continue
            n10 = sum(1 for t in ids[reused:] if t == NCX_IMG)
            if n10 != total_new:
                say(f"ERR image_token_count {n10} placeholders vs {total_new} image tokens")
                continue
        if record:
            record.write(f"# fake-ncx: images={len(images)} img_tokens={total_new} reused={reused}\n")
            record.flush()
        live = list(ids)
        if reused:
            say(f"RESUME {reused}")
        t0 = time.monotonic()
        o, n = reused, len(ids)
        while o < n:
            o = min(n, o + 512)
            now = time.monotonic()
            say(f"PP {o} {n} {(now - t0) * 1000:.2f} {(o - reused) / max(1e-9, now - t0):.2f}")
            if rd.stopped(gen_no):
                break
        pp_ms = (time.monotonic() - t0) * 1000.0
        if rd.stopped(gen_no):
            say(f"DONE 0 {n} {pp_ms:.2f} 0.00 stopped 0 0 {reused} 0 0")
            continue
        if max_new == 0:
            say(f"DONE 0 {n} {pp_ms:.2f} 0.00 length 0 0 {reused} 0 0")
            continue
        script = scripts[min(n_req - 1, len(scripts) - 1)] if scripts else [NCX_EOS]
        t1 = time.monotonic()
        made, finish = emit(script, max_new, (NCX_EOS,), lambda: rd.stopped(gen_no), delay, say, "stopped")
        if made >= max_new and finish not in ("stop", "stopped"):
            finish = "length"
        say(f"DONE {made} {n} {pp_ms:.2f} {(time.monotonic() - t1) * 1000:.2f} {finish} 0 0 {reused} 0 0 0 0")


def _file_grid(path):
    """The engine's own sizing of a picture file (serve/nemochonk_images.file_grid: nemochonk_vision_img.cpp)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from serve import nemochonk_images
    return nemochonk_images.file_grid(path)


def kind_of(argv) -> str:
    forced = os.environ.get("SERVE_KINDS_FAKE")
    if forced:
        return forced.strip().lower()
    base = os.path.basename(argv[0]).lower()
    if base.startswith("strata-nemochonk"):
        return "nemochonk"
    return "glimmer"


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    kind = kind_of(argv)
    args = argv[1:]
    if kind == "glimmer" and args[:1] == ["--export-tokenizer"]:
        # glimmer_main.cpp:622: the exported tokenizer is serve's own format; the stand-in copies the tree's models/glimmer15/tokenizer/
        import shutil
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "models", "glimmer15", "tokenizer")
        if os.path.isfile(os.path.join(src, "vocab.json")):
            shutil.copytree(src, args[2], dirs_exist_ok=True)
            sys.stdout.write(f"wrote {args[2]}: vocab 202048, merges 439802, token types 202048, template 17034 bytes\n")
            return 0
        return 1
    if kind == "glimmer":
        opts = parse_args(args, GLIMMER_FLAGS, ignore_unknown="--serve" in args)
        if "--serve" not in opts:
            sys.stderr.write("ERR this stand-in only serves\n")
            return 2
        return serve_glimmer(opts)
    opts = parse_args(args, NCX_FLAGS, ignore_unknown=True)
    if "--serve" not in opts:
        sys.stderr.write("ncx: no command (use serve / --serve)\n")
        return 1
    return serve_ncx(opts)


if __name__ == "__main__":
    sys.exit(main())
