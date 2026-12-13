import json
import os

# NOTE: the models subpaths below are the archive layout the 12.12. record was taken on (the pre-flat
# "old-hierarchy" scheme, since removed); adapt them to your own model folder. NOTENSOR_MODELS is required.
# This file is a release copy: docs/dev-log references and the tuning tables it mentions live in the dev tree.
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("NOTENSOR_WIN", r"C:\notensor-windows")) / "notstratadev"
LOG_DIR = Path(os.environ.get("NOTENSOR_WIN", r"C:\notensor-windows")) / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
TUNING_FILE = str(ROOT / "terminal" / "tools" / "hip" / "gfx1030-rocblas-5.10.0.bbbcf44c3-q4lite.txt")


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class SimpleTokenizer:
    def __init__(self, tok_dir: Path) -> None:
        self.vocab: dict[str, int] = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
        self.id_to_tok: list[str] = [""] * len(self.vocab)
        for s, i in self.vocab.items():
            self.id_to_tok[i] = s
        b2u = bytes_to_unicode()
        self.b2u = b2u
        self.u2b = {v: k for k, v in b2u.items()}
        self.special: dict[str, int] = {}
        for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
            if s in self.vocab:
                self.special[s] = self.vocab[s]

    def encode_plain(self, text: str) -> list[int]:
        mapped = "".join(self.b2u[b] for b in text.encode("utf-8"))
        ids: list[int] = []
        i = 0
        n = len(mapped)
        while i < n:
            matched = False
            for length in range(min(24, n - i), 0, -1):
                sub = mapped[i : i + length]
                tid = self.vocab.get(sub)
                if tid is not None:
                    ids.append(tid)
                    i += length
                    matched = True
                    break
            if not matched:
                tid = self.vocab.get(mapped[i])
                if tid is not None:
                    ids.append(tid)
                i += 1
        return ids

    def encode_chat(self, user_text: str) -> list[int]:
        im_s = self.special["<|im_start|>"]
        im_e = self.special["<|im_end|>"]
        return (
            [im_s]
            + self.encode_plain("user\n" + user_text)
            + [im_e]
            + self.encode_plain("\n")
            + [im_s]
            + self.encode_plain("assistant\n")
        )

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for tid in ids:
            if 0 <= tid < len(self.id_to_tok):
                tok = self.id_to_tok[tid]
                if tok in self.special:
                    raw.extend(tok.encode("utf-8"))
                else:
                    for ch in tok:
                        b = self.u2b.get(ch)
                        if b is not None:
                            raw.append(b)
                        else:
                            raw.extend(ch.encode("utf-8"))
        return raw.decode("utf-8", errors="replace")


def load_tokenizer() -> SimpleTokenizer:
    p = Path(str(Path(os.environ["NOTENSOR_MODELS"]) / "qwen4-35b-a3b/old-hierarchy/strata/pack-gsq3xxs/tokenizer"))
    return SimpleTokenizer(p)


def build_prompts(tok: SimpleTokenizer) -> list[tuple[str, list[int], int]]:
    short_ids = tok.encode_chat(
        "Explain briefly in three sentences why GPUs are faster than CPUs for matrix multiplication."
    )

    doc_a = (
        (ROOT / "docs" / "Q40.md").read_text(encoding="utf-8")
        + "\n\n"
        + (ROOT / "docs" / "AMD_HIP.md").read_text(encoding="utf-8")
    )
    doc_a_ids = tok.encode_plain(doc_a)
    tail = [tok.special["<|im_end|>"]] + tok.encode_plain("\n") + [tok.special["<|im_start|>"]] + tok.encode_plain("assistant\n")

    def repeat_to(target_len: int, prefix: str, seed_ids: list[int]) -> list[int]:
        body = tok.encode_plain(prefix) + seed_ids
        while len(body) < target_len:
            body.extend(seed_ids)
        return body[: target_len - len(tail)] + tail

    p2k_ids = repeat_to(2048, "Document A (2K benchmark): ", doc_a_ids)
    doc_b_ids = tok.encode_plain((ROOT / "docs" / "DETAILS.md").read_text(encoding="utf-8"))
    p8k_ids = repeat_to(8192, "Document B (8K benchmark): ", doc_b_ids)
    p48k_ids = repeat_to(48000, "Document C (48K streamed-KV benchmark): ", doc_b_ids)

    return [
        ("short_chat", short_ids, 128),
        ("prefill_2k", p2k_ids, 64),
        ("prefill_8k", p8k_ids, 64),
        ("big_ctx_48k", p48k_ids, 64),
    ]


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    rocm_devel = str(Path(os.environ.get("NOTENSOR_WIN", r"C:\notensor-windows")) / ".venv") + r"\Lib\site-packages\_rocm_sdk_devel"
    env["ROCM_HOME"] = rocm_devel
    env["HIP_PATH"] = rocm_devel
    env["PATH"] = rf"{rocm_devel}\bin;" + env.get("PATH", "")
    env.update({
        "GPU_PINNED_MIN_XFER_SIZE": "1048576",
        "STRATA_L3_LOOKAHEAD": "0",
        "STRATA_B6_MMVQ_ROWS": "1",
        "STRATA_PREFILL_EQUAL": "0",
        "STRATA_HIP_PROMPT_F16": "1",
        "STRATA_SH_STREAM": "0",
        "STRATA_VERIFY_ASYNC_LAUNCH": "1",
        "GPU_ENABLE_PAL_SDMA": "1",
        "STRATA_SPEC_PCUM": "1",
        "STRATA_SPEC_PCUM_S1": "0.20",
        "STRATA_LOOKUP_CAP_T": "3",
        "STRATA_EXPDEC": "1",
        "STRATA_EXPDEC_R": "2",
        "STRATA_EXPDEC_MINB": "4",
        "STRATA_EXPDEC_DOWN": "1",
        "STRATA_EXPDEC_DR": "4",
        "STRATA_EXPDEC_DRB": "0",
        "STRATA_ROCBLAS_TUNING": TUNING_FILE,
    })
    return env


def kill_strata() -> None:
    try:
        subprocess.run(["taskkill", "/F", "/IM", "strata.exe"], capture_output=True, timeout=15)
    except Exception:
        pass


def run_part_a(tok: SimpleTokenizer) -> dict[str, object]:
    strata_dir = str(Path(os.environ["NOTENSOR_MODELS"]) / "qwen4-35b-a3b/old-hierarchy/strata")
    cmd = [
        str(Path(os.environ.get("NOTENSOR_WIN", r"C:\notensor-windows")) / "notstratadev/build-q4lite/strata.exe"),
        "--serve",
        "--pack", rf"{strata_dir}\pack-gsq3xxs",
        "--native", rf"{strata_dir}\trunk40-gsq3xxs.gguf",
        "--native-dense-gguf", rf"{strata_dir}\trunk40-gsq3xxs.gguf",
        "--ple-gguf", str(Path(os.environ["NOTENSOR_MODELS"]) / "qwen4-35b-a3b/old-hierarchy/Qwen4-35B-A3B-engram-Q8_0.pdl.gguf_file"),
        "--ple-io", "mmap",
        "--spec", "6",
        "--spec-min-p", "0.4",
        "--expert-profile", rf"{strata_dir}\expert-profile-q4.bin",
        "--expert-cache", "auto",
        "--vram-reserve-mib", "1408",
        "--prefill", "auto",
        "--kv", "nvfp4",
        "--kv-resident", "32768",
        "--pcie-frac", "0.30",
        "--max-context", "1048576",
        "--conversation-cache-slots", "0",
        "--draft", "dflash2",
        "--draft-model", rf"{strata_dir}\dflash2-q4-q4.pack",
        "--draft-tap", "block-input",
        "--draft-fallback", "none",
        "--mtp-draft-vocab", rf"{strata_dir}\mtp-q4-rt\draft_vocab.bin",
        "--draft-conf", "0.35",
    ]
    prompts = build_prompts(tok)
    log_path = LOG_DIR / "07-1m-bench.log"
    out_path = LOG_DIR / "07-1m-bench.json"

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=build_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    log_f = open(log_path, "w", encoding="utf-8", errors="replace")

    def drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            log_f.write(line)
            log_f.flush()

    t_err = threading.Thread(target=drain_stderr, daemon=True)
    t_err.start()

    res: dict[str, object] = {"ready": False, "ready_line": None, "prompts": {}, "error": None}
    try:
        assert proc.stdout is not None and proc.stdin is not None
        t0 = time.monotonic()
        ready_line = None
        while time.monotonic() - t0 < 240.0:
            line = proc.stdout.readline()
            if not line:
                break
            s = line.strip()
            if s == "READY" or s.startswith("READY "):
                ready_line = s
                res["ready"] = True
                res["ready_line"] = ready_line
                res["load_s"] = round(time.monotonic() - t0, 2)
                break
        if ready_line is None:
            rc = proc.poll()
            if rc is None:
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    rc = None
            raise RuntimeError(f"1M serve did not emit READY (rc={rc})")

        print(f"[1M Part A] READY in {res['load_s']}s: {ready_line}", flush=True)
        for p_name, ids, max_new in prompts:
            req = f"GEN {max_new} " + ",".join(str(i) for i in ids) + "\n"
            t_req0 = time.monotonic()
            proc.stdin.write(req)
            proc.stdin.flush()

            gen_ids: list[int] = []
            done_line = ""
            err_line = ""
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"EOF during {p_name} (rc={proc.poll()})")
                s = line.strip()
                if s.startswith("T "):
                    gen_ids.append(int(s.split()[1]))
                elif s.startswith("ERR "):
                    err_line = s
                    break
                elif s.startswith("DONE "):
                    done_line = s
                    break

            wall_s = time.monotonic() - t_req0
            rec: dict[str, object] = {
                "prompt_tok": len(ids),
                "max_new": max_new,
                "wall_s": round(wall_s, 3),
                "done_line": done_line,
                "err_line": err_line,
                "coherent_snippet": tok.decode(gen_ids)[:240] if gen_ids else "",
            }
            if done_line:
                parts = done_line.split()
                if len(parts) >= 8:
                    gen_n = int(parts[1])
                    pp_n = int(parts[2])
                    pp_ms = float(parts[3])
                    dec_ms = float(parts[4])
                    acc = int(parts[6])
                    off = int(parts[7])
                    rec.update({
                        "gen_tok": gen_n,
                        "pp_n": pp_n,
                        "pp_ms": pp_ms,
                        "dec_ms": dec_ms,
                        "pp_tps": round(pp_n / (pp_ms / 1000.0), 2) if pp_ms > 0 else 0.0,
                        "dec_tps": round(gen_n / (dec_ms / 1000.0), 2) if dec_ms > 0 else 0.0,
                        "reason": parts[5],
                        "draft_accepted": acc,
                        "draft_offered": off,
                    })
            res["prompts"][p_name] = rec  # type: ignore[index]
            print(
                f"  {p_name:<12} pp_tps={rec.get('pp_tps')} dec_tps={rec.get('dec_tps')} "
                f"draft={rec.get('draft_accepted')}/{rec.get('draft_offered')} reason={rec.get('reason') or err_line}",
                flush=True,
            )

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=15)
        res["exit_code"] = proc.returncode
    except Exception as exc:
        res["error"] = str(exc)
        print(f"[1M Part A ERROR] {exc}", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        kill_strata()
        t_err.join(timeout=2)
        log_f.close()

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    kv_lines = [ln.strip() for ln in log_text.splitlines() if "KV streaming:" in ln]
    commit_lines = [ln.strip() for ln in log_text.splitlines() if "Windows commit:" in ln]
    slots_m = re.findall(r"strata generate: expert cache (\d+) slots", log_text)
    hit_rates = [float(m) for m in re.findall(r"decode expert cache hit rate: ([0-9.]+)%", log_text)]
    res["kv_streaming_lines"] = kv_lines
    res["windows_commit_lines"] = commit_lines
    res["expert_slots"] = int(slots_m[-1]) if slots_m else None
    res["expert_hit_pcts"] = hit_rates
    res["rocblas_tuning_active"] = "rocBLAS tuning enabled" in log_text
    res["large_pages_error_1314"] = "VirtualAlloc error 1314" in log_text
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def run_part_b() -> dict[str, object]:
    stdout_log = LOG_DIR / "07-1m-http-stdout.log"
    out_json = LOG_DIR / "07-1m-http-smoke.json"
    url_base = "http://127.0.0.1:18081"
    log_f = open(stdout_log, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        ["pwsh", "-NoProfile", "-File", str(Path(os.environ.get("NOTENSOR_WIN", r"C:\notensor-windows")) / "run-q40-1m.ps1"), "-Port", "18081"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    res: dict[str, object] = {"error": None}
    try:
        t0 = time.monotonic()
        models_resp = None
        while time.monotonic() - t0 < 240.0:
            if proc.poll() is not None:
                raise RuntimeError(f"1M HTTP server exited early (rc={proc.returncode})")
            try:
                status, data = http_json(f"{url_base}/v1/models", timeout=3.0)
                if status == 200:
                    models_resp = data
                    break
            except Exception:
                time.sleep(2.0)
        if models_resp is None:
            raise RuntimeError("Timed out waiting for 1M /v1/models")
        ready_s = round(time.monotonic() - t0, 3)

        t1 = time.monotonic()
        status, chat_resp = http_json(
            f"{url_base}/v1/chat/completions",
            payload={
                "model": "qwen4-35b-a3b-1m",
                "messages": [{"role": "user", "content": "What is 19 * 24? Answer briefly in one sentence."}],
                "max_tokens": 96,
                "stream": False,
            },
            timeout=120.0,
        )
        req_s = round(time.monotonic() - t1, 3)
        res = {
            "ready_s": ready_s,
            "models_status": 200,
            "models": models_resp,
            "chat_status": status,
            "chat_elapsed_s": req_s,
            "chat_response": chat_resp,
        }
        print(f"[1M Part B] READY in {ready_s}s, HTTP {status} in {req_s}s", flush=True)
    except Exception as exc:
        res = {"error": str(exc)}
        print(f"[1M Part B ERROR] {exc}", flush=True)
    finally:
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        except Exception:
            pass
        kill_strata()
        log_f.close()
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> int:
    tok = load_tokenizer()
    res_a = run_part_a(tok)
    if not res_a.get("ready") or res_a.get("error"):
        print("Skipping Part B because Part A failed.", flush=True)
        return 1
    res_b = run_part_b()
    if res_b.get("error") or res_b.get("chat_status") != 200:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
