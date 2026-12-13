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
    p2k_body = tok.encode_plain("Document A (2K prompt benchmark): " + doc_a)
    while len(p2k_body) < 2048:
        p2k_body = p2k_body + tok.encode_plain("\n" + doc_a)
    p2k_tail = [tok.special["<|im_end|>"]] + tok.encode_plain("\n") + [tok.special["<|im_start|>"]] + tok.encode_plain("assistant\n")
    p2k_ids = p2k_body[: 2048 - len(p2k_tail)] + p2k_tail

    doc_b = (ROOT / "docs" / "DETAILS.md").read_text(encoding="utf-8")
    p8k_body = tok.encode_plain("Document B (8K prompt benchmark): " + doc_b)
    while len(p8k_body) < 8192:
        p8k_body = p8k_body + tok.encode_plain("\n" + doc_b)
    p8k_tail = [tok.special["<|im_end|>"]] + tok.encode_plain("\n") + [tok.special["<|im_start|>"]] + tok.encode_plain("assistant\n")
    p8k_ids = p8k_body[: 8192 - len(p8k_tail)] + p8k_tail

    return [
        ("short_chat", short_ids, 128),
        ("prefill_2k", p2k_ids, 64),
        ("prefill_8k", p8k_ids, 64),
    ]


def build_base_env(extra_env: dict[str, str]) -> dict[str, str]:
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
    for k in ("STRATA_SH_STREAM", "STRATA_VERIFY_ASYNC_LAUNCH", "GPU_ENABLE_PAL_SDMA"):
        env.pop(k, None)
    env.update(extra_env)
    return env


def build_cmd(vram_reserve_mib: int) -> list[str]:
    strata_dir = str(Path(os.environ["NOTENSOR_MODELS"]) / "qwen4-35b-a3b/old-hierarchy/strata")
    return [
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
        "--vram-reserve-mib", str(vram_reserve_mib),
        "--prefill", "auto",
        "--kv", "nvfp4",
        "--kv-resident", "32768",
        "--pcie-frac", "0.30",
        "--max-context", "16384",
        "--conversation-cache-slots", "0",
        "--draft", "dflash2",
        "--draft-model", rf"{strata_dir}\dflash2-q4-q4.pack",
        "--draft-tap", "block-input",
        "--draft-fallback", "none",
        "--mtp-draft-vocab", rf"{strata_dir}\mtp-q4-rt\draft_vocab.bin",
        "--draft-conf", "0.35",
    ]


def kill_strata() -> None:
    try:
        subprocess.run(["taskkill", "/F", "/IM", "strata.exe"], capture_output=True, timeout=15)
    except Exception:
        pass


def parse_arm_log(log_text: str) -> dict[str, object]:
    slots_m = re.findall(r"strata generate: expert cache (\d+) slots", log_text)
    vram_load_m = re.findall(r"strata serve: (\d+) MiB of VRAM free with everything loaded", log_text)
    warmup_m = re.search(r"window warm-up:.*total (\d+) ms", log_text)
    tuning_ok = "rocBLAS tuning enabled" in log_text
    large_pages_err = "VirtualAlloc error 1314" in log_text
    large_pages_ok = (not large_pages_err) and ("large pages" in log_text or "VirtualLock" in log_text)
    hit_rates = [float(m) for m in re.findall(r"decode expert cache hit rate: ([0-9.]+)%", log_text)]
    return {
        "expert_slots": int(slots_m[-1]) if slots_m else None,
        "vram_free_after_load_mib": int(vram_load_m[-1]) if vram_load_m else None,
        "warmup_ms": int(warmup_m.group(1)) if warmup_m else None,
        "large_pages_ok": large_pages_ok,
        "large_pages_error_1314": large_pages_err,
        "rocblas_tuning_active": tuning_ok,
        "expert_hit_pcts": hit_rates,
    }


def run_arm(
    name: str,
    extra_env: dict[str, str],
    vram_reserve_mib: int,
    tok: SimpleTokenizer,
    prompts: list[tuple[str, list[int], int]],
) -> dict[str, object]:
    log_path = LOG_DIR / f"07-arm-{name}.log"
    env = build_base_env(extra_env)
    cmd = build_cmd(vram_reserve_mib)

    print(f"\n=== ARM {name} (reserve={vram_reserve_mib}, env={extra_env}) ===", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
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

    arm_res: dict[str, object] = {
        "arm": name,
        "extra_env": extra_env,
        "vram_reserve_mib": vram_reserve_mib,
        "ready": False,
        "load_s": None,
        "prompts": {},
        "exit_code": None,
        "error": None,
    }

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
                arm_res["ready"] = True
                arm_res["load_s"] = round(time.monotonic() - t0, 2)
                break
        if ready_line is None:
            rc = proc.poll()
            if rc is None:
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    rc = None
            raise RuntimeError(f"Did not emit READY (rc={rc})")

        print(f"  READY in {arm_res['load_s']}s: {ready_line}", flush=True)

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
            arm_res["prompts"][p_name] = rec  # type: ignore[index]
            print(
                f"    {p_name:<11} pp_tps={rec.get('pp_tps')} dec_tps={rec.get('dec_tps')} "
                f"draft={rec.get('draft_accepted')}/{rec.get('draft_offered')} reason={rec.get('reason') or err_line}",
                flush=True,
            )

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=15)
        arm_res["exit_code"] = proc.returncode
    except Exception as exc:
        arm_res["error"] = str(exc)
        print(f"  ARM ERROR: {exc}", flush=True)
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
    parsed = parse_arm_log(log_text)
    arm_res.update(parsed)
    hit_rates = parsed["expert_hit_pcts"]
    for idx, p_name in enumerate([p[0] for p in prompts]):
        if p_name in arm_res["prompts"] and idx < len(hit_rates):  # type: ignore[operator]
            arm_res["prompts"][p_name]["expert_hit_pct"] = hit_rates[idx]  # type: ignore[index]
    return arm_res


def main() -> int:
    tok = load_tokenizer()
    prompts = build_prompts(tok)
    arms = [
        ("sh0_res2048", {"STRATA_SH_STREAM": "0"}, 2048),
        ("sh0_async_res2048", {"STRATA_SH_STREAM": "0", "STRATA_VERIFY_ASYNC_LAUNCH": "1"}, 2048),
        ("sh0_sdma_res2048", {"STRATA_SH_STREAM": "0", "GPU_ENABLE_PAL_SDMA": "1"}, 2048),
        ("sh0_both_res1408", {"STRATA_SH_STREAM": "0", "STRATA_VERIFY_ASYNC_LAUNCH": "1", "GPU_ENABLE_PAL_SDMA": "1"}, 1408),
    ]
    all_results = []
    for name, env_map, res_mib in arms:
        res = run_arm(name, env_map, res_mib, tok, prompts)
        all_results.append(res)
        if not res["ready"] or res.get("error"):
            print(f"Stopping sweep early because arm {name} hit error: {res.get('error')}", flush=True)
            break

    out_path = LOG_DIR / "07-tuning-sweep.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
