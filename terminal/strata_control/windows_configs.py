"""Generate optimal runnable Windows serve JSONs for all 5 Strata model families.

Uses `strata_control.model_profiles` as the single source of truth for hardware-
and OS-adaptive env tuning, official model-card sampling and thinking defaults,
VRAM reserve, and NemoChonk CPU expert counts. Zero hardcoded paths or GPU-model
assumptions; safely skips broken/0-byte Linux symlinks (`WinError 448`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

from . import model_profiles, q4_setup, therock


def _is_valid_file(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _is_valid_dir(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_dir()
    except OSError:
        return False


def _backup_if_diff(target: Path, new_text: str) -> Path | None:
    if not target.is_file():
        return None
    try:
        if target.read_text(encoding="utf-8", errors="replace") == new_text:
            return None
    except OSError:
        return None
    ts = time.strftime("%Y%m%d-%H%M%S")
    bak = target.with_name(f"{target.name}.bak-setup-{ts}")
    shutil.copy2(target, bak)
    return bak


def _write_json(out_dir: Path, name: str, obj: dict[str, Any]) -> tuple[str, str | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(obj, indent=2) + "\n"
    target = out_dir / name
    bak = _backup_if_diff(target, body)
    target.write_text(body, encoding="utf-8")
    return str(target), (str(bak) if bak is not None else None)


def _find_first(roots: Sequence[Path], rel_candidates: Sequence[str]) -> Path | None:
    for rel in rel_candidates:
        for r in roots:
            p = r / rel.replace("\\", "/")
            if _is_valid_file(p):
                return p
    return None


def _dedup_roots(raw_roots: Sequence[str | Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for item in raw_roots:
        for part in str(item).split(";"):
            part = part.strip()
            if not part:
                continue
            p = Path(part)
            key = str(p).lower().rstrip("\\/")
            if key not in seen and _is_valid_dir(p):
                seen.add(key)
                out.append(p)
    return out


def generate_all_windows_configs(
    *,
    models_roots: Sequence[str | Path],
    repo_root: Path,
    out_dir: Path | None = None,
    families: Sequence[str] = ("all",),
) -> dict[str, Any]:
    roots = _dedup_roots(models_roots)
    if not roots:
        raise FileNotFoundError(f"No readable model root directories found in: {list(models_roots)}")

    default_out = Path(os.environ["NOTENSOR_WIN"]) if os.environ.get("NOTENSOR_WIN") else (Path(repo_root) / "logs" / "windows-configs")
    target_dir = Path(out_dir) if out_dir else default_out
    term_dir = Path(repo_root) / "terminal"
    hip_dir = term_dir / "tools" / "hip"

    cpu = q4_setup.detect_cpu()
    mem = q4_setup.detect_memory()
    gpu = q4_setup.detect_gpu()
    stack = therock.discover_therock(explicit_root=os.environ.get("NOTENSOR_THEROCK_ROOT") or None)
    rb_ver = (stack.rocblas_version if stack else None) or gpu.rocblas_version
    backend = gpu.backend if gpu.backend in ("hip", "cuda") else "hip"
    reserve_mib = model_profiles.recommend_vram_reserve_mib(gpu, os_tag="windows")
    cpu_experts = model_profiles.recommend_cpu_experts(cpu)

    lib_dirs: list[str] = []
    if stack and stack.bin_dir:
        lib_dirs.append(str(stack.bin_dir))
    elif os.environ.get("NOTENSOR_THEROCK_ROOT"):
        lib_dirs.append(str(Path(os.environ["NOTENSOR_THEROCK_ROOT"]) / "bin"))

    want = {f.strip().lower() for f in families if f.strip()}
    do_all = not want or "all" in want
    written: list[str] = []
    backups: list[str] = []
    skipped: dict[str, str] = {}
    q38_pack_ready: bool | None = None
    q38_mtp_ready: bool | None = None

    def _record(path_s: str, bak_s: str | None) -> None:
        written.append(path_s)
        if bak_s:
            backups.append(bak_s)

    # 1. Qwen4-35B-A3B (q40, q40-512k, q40-1m)
    if do_all or any(k in want for k in ("q40", "q40-512k", "q40-1m")):
        q4_root = None
        for r in roots:
            try:
                quants, _ = q4_setup.scan_q4_assets(r)
                if any(_is_valid_file(q.trunk_gguf) for q in quants):
                    q4_root = r
                    break
            except OSError:
                continue
        if q4_root is not None:
            res = q4_setup.generate_windows_serve_configs(
                models_root=q4_root, repo_root=repo_root, out_dir=target_dir, reserve_mib=reserve_mib,
            )
            written.extend(res["written"])
            backups.extend(res["backups"])
        else:
            skipped["q40"] = "no valid non-empty pack-*/trunk40-*.gguf found"

    # 2. Muse-Glimmer-1.5-30B (glimmer15, glimmer15-128k)
    if do_all or any(k in want for k in ("glimmer", "glimmer15", "glimmer15-128k")):
        gl_exe = term_dir / "glimmer_windows_build" / "strata-glimmer.exe"
        gl_target = _find_first(roots, (
            r"muse-glimmer15-int4\fq4-hybrid\target-hybrid.fq4.json",
            r"muse-glimmer15\Muse-Glimmer-1.5-30B-IQ2_XXS.gguf",
            r"muse-glimmer15\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf",
            r"muse-glimmer15\Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf",
        ))
        gl_draft = None
        if gl_target is not None:
            if gl_target.name.endswith(".fq4.json"):
                gl_draft = _find_first(roots, (
                    r"muse-glimmer15-int4\fq4\drafter.fq4.json",
                    r"muse-glimmer15\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
                ))
            else:
                gl_draft = _find_first(roots, (
                    r"muse-glimmer15\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
                    r"muse-glimmer15\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                ))
        gl_mmproj = _find_first(roots, (
            r"muse-glimmer15\mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        ))
        if _is_valid_file(gl_exe) and gl_target is not None:
            gl_kv = model_profiles.recommend_kv_format("glimmer15", gpu) or "q4_0"
            gl_env = model_profiles.recommend_family_env(
                "glimmer15", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=gl_kv,
            )
            gl_st = model_profiles.model_sampling_and_thinking("glimmer15")
            for fname, mname, cap, lname in (
                ("glimmer15-windows.json", "muse-glimmer-1.5-30b-fq4", "32768", "strata-glimmer15-serve.log"),
                ("glimmer15-128k-windows.json", "muse-glimmer-1.5-30b-fq4-128k", "131072", "strata-glimmer15-128k-serve.log"),
            ):
                args = ["--model", str(gl_target)]
                if gl_draft is not None:
                    args.extend(["--draft", str(gl_draft)])
                if gl_mmproj is not None:
                    args.extend(["--mmproj", str(gl_mmproj)])
                args.extend(["--kv", gl_kv, "--capacity", cap, "--elastic", "1", "--kv-init", "4096"])
                obj = {
                    "exe": str(gl_exe),
                    "args": args,
                    "cwd": str(gl_exe.parent),
                    "tokenizer": str(Path(repo_root) / "tokenizer-glimmer15"),
                    "model_name": mname,
                    "log": str(target_dir / "logs" / lname),
                    "lib_dirs": lib_dirs,
                    "backend": backend,
                    "port": 23420,
                    "arch": "glimmer15",
                    "family": "glimmer15",
                    **gl_st,
                    "env": dict(gl_env),
                }
                _record(*_write_json(target_dir, fname, obj))
        else:
            skipped["glimmer15"] = "missing strata-glimmer.exe or valid model file"

    # 3. NemoChonk-Nano-95B-A7B (nemochonk, nemochonk-512k, nemochonk-1m)
    if do_all or any(k in want for k in ("nemochonk", "nemochonk-512k", "nemochonk-1m")):
        nc_exe = term_dir / "nemochonk_windows_build" / "strata-nemochonk.exe"
        nc_pack = _find_first(roots, (
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Ultra.strata",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf",
            r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf",
        ))
        nc_dmtp = _find_first(roots, (r"nemochonk-nano\NemoChonk-Nano-95B-A7B-DMTP5.strata",))
        nc_vis = _find_first(roots, (r"nemochonk-nano\NemoChonk-Nano-95B-A7B-Vision.strata",))
        if _is_valid_file(nc_exe) and nc_pack is not None:
            nc_kv = model_profiles.recommend_kv_format("nemochonk", gpu) or "q8_0"
            nc_env = model_profiles.recommend_family_env(
                "nemochonk", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=nc_kv,
            )
            nc_st = model_profiles.model_sampling_and_thinking("nemochonk")
            for fname, mname, ctx, lname in (
                ("nemochonk-windows.json", "nemochonk-nano-95b-a7b-ultra", "131072", "strata-nemochonk-serve.log"),
                ("nemochonk-512k-windows.json", "nemochonk-nano-95b-a7b-ultra-512k", "524288", "strata-nemochonk-512k-serve.log"),
                ("nemochonk-1m-windows.json", "nemochonk-nano-95b-a7b-ultra-1m", "1048576", "strata-nemochonk-1m-serve.log"),
            ):
                args = ["--model", str(nc_pack), "--ctx", ctx]
                if nc_vis is not None:
                    args.extend(["--vision", str(nc_vis), "--vision-mode", "cpu"])
                nc_is_gguf = nc_pack.suffix.lower() == ".gguf"
                use_dmtp5 = nc_dmtp is not None and not nc_is_gguf
                if use_dmtp5:
                    args.extend(["--dmtp5", str(nc_dmtp)])
                args.extend(["--vram-reserve-mib", str(reserve_mib), "--spec", "1" if use_dmtp5 else "0", "--cpu-experts", str(cpu_experts)])
                obj = {
                    "exe": str(nc_exe),
                    "args": args,
                    "cwd": str(nc_exe.parent),
                    "tokenizer": str(Path(repo_root) / "tokenizer-nemochonk"),
                    "model_name": mname,
                    "log": str(target_dir / "logs" / lname),
                    "lib_dirs": lib_dirs,
                    "backend": backend,
                    "port": 23420,
                    "arch": "nemochonk",
                    "family": "nemochonk",
                    **nc_st,
                    "env": dict(nc_env),
                }
                _record(*_write_json(target_dir, fname, obj))
        else:
            skipped["nemochonk"] = "missing strata-nemochonk.exe or NemoChonk model (.strata / GSQ-RCO .gguf)"

    # 4. Inkling-2-Mini (ink)
    if do_all or "ink" in want:
        ink_exe = term_dir / "flash_next_windows_build" / "src" / "inkling2" / "strata-inkling.exe"
        ink_gguf = _find_first(roots, (
            r"inkling-2-mini\inkling-2-Mini-UD-IQ1_S.gguf",
            r"inkling-2-mini\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            r"inkling-2-mini\Inkling-2-Mini-UD-Q2_K_XL.gguf",
        ))
        if ink_gguf is None:
            for r in roots:
                d = r / "inkling-2-mini"
                if _is_valid_dir(d):
                    for g in sorted(d.glob("*.gguf")):
                        if _is_valid_file(g):
                            ink_gguf = g
                            break
                if ink_gguf is not None:
                    break
        if _is_valid_file(ink_exe) and ink_gguf is not None:
            ink_env = model_profiles.recommend_family_env(
                "ink", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver,
            )
            ink_st = model_profiles.model_sampling_and_thinking("ink")
            obj = {
                "exe": str(ink_exe),
                "arch": "inkling2_loop",
                "cwd": str(ink_exe.parent),
                "backend": backend,
                "port": 23420,
                "lib_dirs": lib_dirs,
                "args": ["--native", str(ink_gguf), "--max-context", "65536", "--vram-reserve-mib", str(reserve_mib)],
                "tokenizer": str(Path(repo_root) / "tokenizer-inkling2-mini"),
                "log": str(target_dir / "logs" / "strata-inkling-2-mini-serve.log"),
                "model_name": "inkling-2-mini",
                **ink_st,
                "env": dict(ink_env),
            }
            _record(*_write_json(target_dir, "ink-windows.json", obj))
        else:
            skipped["ink"] = "missing strata-inkling.exe or valid inkling-2-mini GGUF"

    # 5. Qwen3.8-Flash-Next (q38)
    if do_all or any(k in want for k in ("q38", "q38fn")):
        q38_exe = term_dir / "flash_next_windows_build" / "strata.exe"
        q38_shard = _find_first(roots, (
            r"qwen3.8-flash-next\Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf",
        ))
        q38_pack_ready = False
        q38_mtp_ready = False
        if _is_valid_file(q38_exe) and q38_shard is not None:
            q38_pack = None
            for cand in (
                *(r / "qwen3.8-flash-next" / "strata" / "pack-ud31" for r in roots),
                *(r / "pack" / "qwen38fn-ud31" for r in roots),
                target_dir / "pack" / "qwen38fn-ud31",
            ):
                if _is_valid_dir(cand):
                    q38_pack = cand
                    q38_pack_ready = True
                    break
            if q38_pack is None:
                q38_pack = target_dir / "pack" / "qwen38fn-ud31"
            q38_mtp = None
            for cand in (
                *(r / "pack" / "mtp-rt-final" for r in roots),
                target_dir / "pack" / "mtp-rt-final",
            ):
                if _is_valid_file(cand / "dense.txt"):
                    q38_mtp = cand
                    q38_mtp_ready = True
                    break
            q38_kv = model_profiles.recommend_kv_format("q38", gpu) or "fp16"
            q38_env = model_profiles.recommend_family_env(
                "q38", cpu=cpu, gpu=gpu, mem=mem, os_tag="windows",
                tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=q38_kv,
            )
            q38_st = model_profiles.model_sampling_and_thinking("q38")
            args = [
                "--pack", str(q38_pack),
                "--native", str(q38_shard),
                "--ple-io", "mmap",
                "--prefill", "auto",
            ]
            if q38_mtp is not None:
                args.extend(["--mtp", str(q38_mtp)])
            args.extend([
                "--spec", "6", "--spec-min-p", "0.4",
                "--expert-cache", "auto",
                "--expert-cache-per-layer",
                "--vram-reserve-mib", str(reserve_mib),
                "--max-context", "140000",
                "--kv", q38_kv,
                "--pcie-frac", "0.30",
                "--prompt-cache-tail",
                "--conversation-cache-mib", "6144",
                "--conversation-cache-min-tokens", "1024",
                "--conversation-spill-persist",
            ])
            prof_q38 = None
            for p_cand in (
                term_dir / "data" / "expert-profile-ud31.bin",
                term_dir / "data" / "expert-profile.bin",
            ):
                if _is_valid_file(p_cand):
                    prof_q38 = p_cand
                    break
            if prof_q38 is not None:
                args.extend(["--expert-profile", str(prof_q38)])
            dvoc_q38 = term_dir / "data" / "draft_vocab_latin.bin"
            if q38_mtp is not None and _is_valid_file(dvoc_q38):
                args.extend(["--mtp-draft-vocab", str(dvoc_q38)])
            q38_mmproj = _find_first(roots, (
                r"qwen3.8-flash-next\mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf",
            ))
            vis_exe = term_dir / "vision_hip_windows_build" / "bin" / "strata-vision-hip.exe"
            obj = {
                "exe": str(q38_exe),
                "args": args,
                "cwd": str(q38_exe.parent),
                "tokenizer": str(Path(repo_root) / "tokenizer-sharp-q38fn"),
                "model_name": "swift-ud31-strata",
                "log": str(target_dir / "logs" / "strata-q38fn-serve.log"),
                "lib_dirs": lib_dirs,
                "backend": backend,
                "port": 23420,
                **q38_st,
                "env": dict(q38_env),
            }
            if q38_mmproj is not None and _is_valid_file(vis_exe):
                obj["vision"] = {
                    "exe": str(vis_exe),
                    "mmproj": str(q38_mmproj),
                    "model": "",
                    "gpu": True,
                    "elastic": True,
                    "elastic_mib": 1024,
                    "elastic_idle_s": 180,
                    "max_tokens": 300,
                    "threads": "auto",
                    "video": {"fps": 2, "long_edge": 768, "max_frames": 24},
                }
                obj["video"] = {"enabled": True, "mode": "auto", "fps": 2.0, "max_pairs": 64, "tokens_per_pair": 256}
            _record(*_write_json(target_dir, "q38-windows.json", obj))
        else:
            skipped["q38"] = "missing flash_next_windows_build/strata.exe or Qwen3.8-Flash-Next shard"

    return {
        "written": written,
        "backups": backups,
        "skipped": skipped,
        "q38_pack_ready": q38_pack_ready,
        "q38_mtp_ready": q38_mtp_ready,
        "rocblas_version": rb_ver,
        "gpu_arch": gpu.arch,
        "gpu_family": gpu.family,
        "reserve_mib": reserve_mib,
        "cpu_experts": cpu_experts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate optimal runnable Windows serve configs for all 5 Strata families")
    ap.add_argument("--models", nargs="+", default=None, help="One or more model root directories")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default NOTENSOR_WIN)")
    ap.add_argument("--family", nargs="+", default=["all"], help="Families to emit (all, q40, glimmer15, nemochonk, ink, q38)")
    args = ap.parse_args(argv)

    roots = args.models or ([os.environ["NOTENSOR_MODELS"]] if os.environ.get("NOTENSOR_MODELS") else [])
    if not roots:
        ap.error("pass --models <dir> [dir2 ...] or set NOTENSOR_MODELS")
    res = generate_all_windows_configs(
        models_roots=roots,
        repo_root=Path(__file__).resolve().parents[2],
        out_dir=args.out_dir,
        families=args.family,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
