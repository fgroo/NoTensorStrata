"""Unified manifest-backed `notstrata setup <model>` CLI (Phase 2: zero-question defaults + §5b interactive mode)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Callable

from strata_control import artifact_runner, hf_fetch, inkling_family, model_state, q4_setup, rocm_check
from strata_control.manifests import q40 as q40_manifest


def _ask_choice(prompt: str, options: list[tuple[str, str]], default_key: str, input_fn: Callable[[str], str]) -> str:
    print(f"\n{prompt}")
    for idx, (key, label) in enumerate(options, 1):
        mark = " (default)" if key == default_key else ""
        print(f"  {idx}. {key:<10} - {label}{mark}")
    try:
        raw = input_fn(f"Select option or number [{default_key}]: ").strip()
    except EOFError:
        return default_key
    if not raw:
        return default_key
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1][0]
    for key, _ in options:
        if raw.lower() == key.lower():
            return key
    print(f"  Unknown choice '{raw}', keeping {default_key}.")
    return default_key


def _print_q40_requirements_header(quant_tag: str, gpu: q4_setup.GpuProfile, mem: q4_setup.MemoryProfile) -> None:
    qspec = q40_manifest.QWEN4_QUANTS.get(quant_tag, q40_manifest.QWEN4_QUANTS["iq3_xxs"])
    need_disk_gb = round(qspec.experts_gib * 2.2 + 12.0, 1)
    print(f"=== Qwen4-35B-A3B ({qspec.tag}) Setup Summary ===")
    print(f"  Hardware : {gpu.name} ({gpu.backend}:{gpu.arch}, {gpu.vram_total_mib} MiB VRAM) | RAM {mem.ram_total_gib:.1f} GiB ({mem.ram_avail_gib:.1f} GiB free)")
    print(f"  Estimates: ~{need_disk_gb:.0f} GB NVMe disk (shards + pack), {qspec.experts_gib:.2f} GiB experts")


def install_path_wrapper(repo_root: Path) -> str:
    """The launcher on PATH (the owner's super-easy-setup ask): write ~/.local/bin/notstrata with this repo's
    absolute path baked in - idempotent.  Returns '' when it is on PATH, else the one-time export hint."""
    local_bin = Path.home() / ".local" / "bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    wrapper = local_bin / "notstrata"
    wrapper.write_text(f'#!/bin/sh\nexec "{repo_root}/terminal/bin/notstrata" "$@"\n')
    wrapper.chmod(0o755)
    path = os.environ.get("PATH", "")
    if str(local_bin) not in path.split(os.pathsep):
        return f"note: {local_bin} is not on your PATH - add it once:  export PATH=\"$HOME/.local/bin:$PATH\""
    return ""


def _setup_q40(args: argparse.Namespace, input_fn: Callable[[str], str] = input) -> int:
    models_root = q4_setup.resolve_models_root(args.models)
    terminal_dir = Path(__file__).resolve().parents[1]
    hip_dir = terminal_dir / "tools" / "hip"

    cpu = q4_setup.detect_cpu()
    mem = q4_setup.detect_memory()
    gpu = q4_setup.detect_gpu()

    quant_tag = args.quant or "iq3_xxs"
    ple_choice = args.engram
    drafter_choice = args.drafter
    vision_choice = args.vision
    download_mode = "offline" if args.offline else "online"
    ctx = args.ctx
    reserve_mib = max(q4_setup.DEFAULT_VRAM_RESERVE_MIB, args.reserve_mib)
    kv_res_override = args.kv_resident

    if quant_tag not in q40_manifest.QWEN4_QUANTS:
        print(f"error: unknown Qwen4 quant '{quant_tag}' (valid: {', '.join(q40_manifest.QWEN4_QUANTS)})", file=sys.stderr)
        return 2

    _print_q40_requirements_header(quant_tag, gpu, mem)

    if args.interactive and not args.plan:
        # Addition 1 (Plan §5b): online pinned download vs offline local verify-only
        download_mode = _ask_choice(
            "Download mode:",
            [
                ("online", "Download missing files from pinned Hugging Face commits (SHA-256 verified)"),
                ("offline", "Verify local files against the same pins without network access"),
            ],
            download_mode,
            input_fn,
        )

        # Addition 2 & 3 (Plan §5b): quant table with STATUS and HOW OPTIMISED
        print("\nAvailable Qwen4 quantizations (manifest-backed):")
        for line in q4_setup.format_quant_picker_table(gpu, ctx, reserve_mib):
            print(line)
        quant_opts = [(q.tag, f"{q.status} - {q.display_name}") for q in q40_manifest.QWEN4_QUANTS.values()]
        quant_tag = _ask_choice("Select quantization:", quant_opts, quant_tag, input_fn)
        picked_spec = q40_manifest.QWEN4_QUANTS[quant_tag]
        if picked_spec.status in ("parity-only", "unsupported"):
            print(f"  [note] {quant_tag} is marked '{picked_spec.status}': {picked_spec.status_reason}")

        ple_choice = _ask_choice(
            "Select PLE / n-gram table:",
            [
                ("bundled", "Bundled IQ4_NL table (default for Unsloth quants; no extra download)"),
                ("q8", "Unsloth Q8_0 engram (rel. RMSE 0.0053, ~21.8 GB)"),
                ("gsq-q8", "ISTA-DASLab GSQ-RCO Q8_0 ngram table (~21.8 GB)"),
                ("gsq-bf16", "ISTA-DASLab GSQ-RCO BF16 ngram table (~41.0 GB)"),
            ],
            "bundled" if ple_choice == "auto" else ple_choice,
            input_fn,
        )
        drafter_choice = _ask_choice(
            "Select speculative drafter:",
            [
                ("dflash2", "DFlash2 block drafter Q4_0 (~0.45 GB VRAM, fastest RDNA2 default)"),
                ("mtp", "In-tree MTP Q8_0 drafter (~2.13 GB VRAM)"),
                ("both", "Build both DFlash2 and MTP drafters"),
                ("none", "No drafter"),
            ],
            drafter_choice,
            input_fn,
        )
        vision_choice = _ask_choice(
            "Select vision encoder:",
            [
                ("cpu", "CPU offload mmproj-F16 (0 MiB VRAM, recommended on 16 GB cards)"),
                ("gpu", "GPU vision mmproj-F16"),
                ("off", "Disable vision download"),
            ],
            vision_choice,
            input_fn,
        )
        reserve_mib = q4_setup._ask_int(
            "\nGPU VRAM reserve in MiB (>= 2048 recommended for desktop/KFD stability)",
            reserve_mib,
            q4_setup.DEFAULT_VRAM_RESERVE_MIB,
            input_fn=input_fn,
        )
        ctx = q4_setup._ask_int(
            "Total max context window (tokens)",
            ctx,
            8192,
            input_fn=input_fn,
        )
        default_kvr = 0 if gpu.is_uma else (kv_res_override if kv_res_override is not None else q4_setup.DEFAULT_KV_RESIDENT)
        if default_kvr > 0 and q4_setup._ask_yes_no(
            f"Enable RAM KV streaming by default (--kv-resident {default_kvr})?",
            default=True,
            input_fn=input_fn,
        ):
            kv_res_override = q4_setup._ask_int(
                "VRAM-resident KV window size (32768 recommended)",
                default_kvr,
                4096,
                input_fn=input_fn,
            )
        elif default_kvr == 0:
            kv_res_override = 0
        else:
            kv_res_override = 0

    try:
        mplan = q40_manifest.resolve_q40_selection(
            quant_tag,
            ple=ple_choice,
            drafter=drafter_choice,
            vision=vision_choice,
            download_mode=download_mode,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.plan:
        quants_on_disk, drafters_on_disk = q4_setup.scan_q4_assets(models_root)
        if not quants_on_disk:
            quants_on_disk, drafters_on_disk = q4_setup.synthesize_manifest_quants(models_root, drafter_kind=drafter_choice)
        plan = q4_setup.plan_q4_setup(
            cpu, gpu, mem, quants_on_disk, drafters_on_disk,
            selected_quant_tag=quant_tag, context=ctx, reserve_mib=reserve_mib, rocblas_table_dir=hip_dir,
        )
        if args.json:
            print(json.dumps({
                "model": "q40",
                "download_mode": download_mode,
                "quant": quant_tag,
                "ple": mplan.ple_choice,
                "drafter": mplan.drafter,
                "vision": mplan.vision,
                "total_download_bytes": mplan.total_download_bytes,
                "plan": asdict(plan),
            }, indent=2, default=str))
        else:
            print(q4_setup.format_plan_human(plan))
            print("\n  Pinned Files:")
            for sp in mplan.file_specs:
                print(f"    - {sp.local_rel} ({sp.bytes / 1e9:.2f} GB) <- {sp.repo}@{sp.commit[:8]}")
        return 0

    try:
        res = q40_manifest.prepare_q40(
            models_root,
            terminal_dir,
            quant_tag=quant_tag,
            ple=ple_choice,
            drafter=drafter_choice,
            vision=vision_choice,
            download_mode=download_mode,
            local_dirs=[Path(p).expanduser() for p in (args.local_dir or [])],
            base_override=args.base_url,
            dry_run=False,
            force_artifacts=args.force_artifacts,
            log=print,
        )
    except (hf_fetch.FetchError, artifact_runner.ArtifactError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    quants_on_disk, drafters_on_disk = q4_setup.scan_q4_assets(models_root)
    if not quants_on_disk:
        quants_on_disk, drafters_on_disk = q4_setup.synthesize_manifest_quants(models_root, drafter_kind=drafter_choice)

    plan = q4_setup.plan_q4_setup(
        cpu, gpu, mem, quants_on_disk, drafters_on_disk,
        selected_quant_tag=res.quant_tag, context=ctx, reserve_mib=reserve_mib, rocblas_table_dir=hip_dir,
    )
    use_kvr = (kv_res_override > 0) if kv_res_override is not None else (plan.recommend_kv_resident > 0)
    use_df2 = (drafter_choice in ("dflash2", "both")) and (plan.recommend_drafter == "dflash2")
    save_target = Path(args.save) if args.save else model_state.prefs_path("q40")
    saved = q4_setup.save_prefs(
        plan,
        use_kvr,
        use_df2,
        save_target,
        kv_resident_override=kv_res_override,
        reserve_mib_override=reserve_mib,
        context_override=ctx,
    )

    if gpu.backend == "hip":
        rc_rep = rocm_check.inspect_rocm(probe_rocminfo=False)
        if not rc_rep["build_ok"]:
            print(f"  [warn] ROCm build packages missing ({', '.join(rc_rep['missing_build'])})")
            print(f"         {rc_rep['install_hint_build']}")

    if args.json:
        print(json.dumps({"saved_path": str(save_target), "state": saved}, indent=2, default=str))
    else:
        print(f"\nSaved setup state to {save_target}")
        hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
        if hint:
            print(hint)
        print(f"ready: notstrata q40")
    return 0


def _setup_q38(args: argparse.Namespace) -> int:
    models_root = q4_setup.resolve_models_root(args.models)
    mem = q4_setup.detect_memory()
    gpu = q4_setup.detect_gpu()
    print("=== Qwen3.8-Flash-Next (q38) Setup ===")
    print(f"  Hardware : {gpu.name} ({gpu.backend}:{gpu.arch}, {gpu.vram_total_mib} MiB VRAM) | RAM {mem.ram_total_gib:.1f} GiB")
    print("  Estimates: ~66-92 GB NVMe disk (UD-IQ1_S + engram + pack), ~31 GiB expert arena")
    payload = {
        "model": "q38",
        "models_root": str(models_root),
        "context": args.ctx if args.ctx != q4_setup.DEFAULT_CONTEXT else 140_000,
        "vision": args.vision,
        "download_mode": "offline" if args.offline else "online",
    }
    if args.plan:
        if args.json:
            print(json.dumps(payload, indent=2))
        return 0
    save_target = Path(args.save) if args.save else model_state.prefs_path("q38")
    model_state.save_model_prefs("q38", payload, out_path=save_target)
    print(f"Saved setup state to {save_target}")
    print("Check shards/pack/homogenized shard-2 status: notstrata doctor q38")
    hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
    if hint:
        print(hint)
    print("ready: notstrata q38")
    return 0


def _setup_ink(args: argparse.Namespace) -> int:
    models_root = q4_setup.resolve_models_root(args.models)
    print("=== Inkling-2-Mini (ink) Setup ===")
    payload = {
        "model": "ink",
        "models_root": str(models_root),
        "context": args.ctx if args.ctx != q4_setup.DEFAULT_CONTEXT else 32_768,
        "pins": sorted(inkling_family.FILES.keys()),
    }
    if args.plan:
        if args.json:
            print(json.dumps(payload, indent=2))
        return 0
    save_target = Path(args.save) if args.save else model_state.prefs_path("ink")
    model_state.save_model_prefs("ink", payload, out_path=save_target)
    print(f"Saved setup state to {save_target}")
    hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
    if hint:
        print(hint)
    print("ready: notstrata ink")
    return 0


def main(argv: list[str] | None = None, input_fn: Callable[[str], str] = input) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Extract optional `--models DIR` first (notstrata prepends `--models ROOT` before user args)
    model_name = "q40"
    filtered: list[str] = []
    i = 0
    saw_model = False
    while i < len(raw):
        tok = raw[i]
        if tok == "--models" and i + 1 < len(raw):
            filtered.extend([tok, raw[i + 1]])
            i += 2
            continue
        if not saw_model and not tok.startswith("-"):
            try:
                model_name = model_state.normalize_model(tok)
                saw_model = True
                i += 1
                continue
            except ValueError:
                print(f"error: unknown model '{tok}' (expected q40, q38, or ink)", file=sys.stderr)
                return 2
        filtered.append(tok)
        i += 1

    ap = argparse.ArgumentParser(prog="notstrata setup", description="Per-model setup for NoTensorStrata")
    ap.add_argument("--models", default=None, help="Models root directory")
    ap.add_argument("--quant", default=None, help="Quant tag (e.g. iq3_xxs, gsq3xxs)")
    ap.add_argument("--engram", default="auto", choices=("auto", "bundled", "q8", "bf16", "gsq-q8", "gsq-bf16"),
                    help="PLE/engram table source (default: bundled IQ4_NL)")
    ap.add_argument("--drafter", default="dflash2", choices=("dflash2", "dflash2-q8", "mtp", "both", "none"),
                    help="Speculative drafter choice (default: dflash2)")
    ap.add_argument("--vision", default="cpu", choices=("cpu", "gpu", "off"), help="Vision encoder placement")
    ap.add_argument("--offline", action="store_true", help="Verify local files against pins without network")
    ap.add_argument("--local-dir", action="append", default=[], help="Extra local directory to adopt files from")
    ap.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ctx", type=int, default=q4_setup.DEFAULT_CONTEXT, help="Target max context window")
    ap.add_argument("--reserve-mib", type=int, default=q4_setup.DEFAULT_VRAM_RESERVE_MIB, help="GPU VRAM reserve in MiB")
    ap.add_argument("--kv-resident", type=int, default=None, help="VRAM-resident KV cell window (0 = full VRAM)")
    ap.add_argument("-i", "--interactive", action="store_true", help="Interactive §5b setup wizard")
    ap.add_argument("--plan", action="store_true", help="Print plan without downloading or saving")
    ap.add_argument("--yes", action="store_true", help="Accepted for compatibility (default is non-interactive)")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    ap.add_argument("--force-artifacts", action="store_true", help="Rebuild local artifacts even if stamps exist")
    ap.add_argument("--save", default=None, help="Override setup state output JSON path")
    args = ap.parse_args(filtered)

    if model_name == "q40":
        return _setup_q40(args, input_fn=input_fn)
    if model_name == "q38":
        return _setup_q38(args)
    return _setup_ink(args)


if __name__ == "__main__":
    raise SystemExit(main())
