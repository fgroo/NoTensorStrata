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


#: What the MTP drafter costs on disk when it is built from the shard's own block instead of the published sidecar
#: (the block written out, the runtime, and the builder's staging copy while it runs)
MTP_FROM_SHARD_GB = 5.2


def _print_q40_requirements_header(quant_tag: str, gpu: q4_setup.GpuProfile, mem: q4_setup.MemoryProfile,
                                   mtp_from_shard: bool = False) -> None:
    qspec = q40_manifest.QWEN4_QUANTS.get(quant_tag, q40_manifest.QWEN4_QUANTS["iq3_xxs"])
    need_disk_gb = round(qspec.experts_gib * 2.2 + 12.0 + (MTP_FROM_SHARD_GB if mtp_from_shard else 0.0), 1)
    print(f"=== Qwen4-35B-A3B ({qspec.tag}) Setup Summary ===")
    print(f"  Hardware : {gpu.name} ({gpu.backend}:{gpu.arch}, {gpu.vram_total_mib} MiB VRAM) | RAM {mem.ram_total_gib:.1f} GiB ({mem.ram_avail_gib:.1f} GiB free)")
    extra = f" - includes {MTP_FROM_SHARD_GB} GB for the MTP drafter built from the shard" if mtp_from_shard else ""
    print(f"  Estimates: ~{need_disk_gb:.0f} GB NVMe disk (shards + pack){extra}, {qspec.experts_gib:.2f} GiB experts")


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

    # The saved setup state is the default quant (08.12. trap: a plain `setup q40 --plan` on an existing install
    # planned the manifest's first tag and read as a quant flip).  --quant wins; the source is said.
    saved_quant = None
    try:
        prefs_path = q4_setup.default_prefs_path()
        saved_quant = json.loads(prefs_path.read_text(encoding="utf-8-sig")).get("quant_tag") or None
    except (OSError, ValueError):
        pass
    quant_tag = args.quant or saved_quant or "iq3_xxs"
    if saved_quant and not args.quant:
        print(f"  Installed quant from the saved setup state: {quant_tag}", file=sys.stderr)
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

    # the same rule the plan and prepare_q40 use: the shard's own block only when the sidecar cannot be had
    from_shard = drafter_choice in ("mtp", "both") and q40_manifest.plan_from_shard(
        models_root, offline=args.offline, local_dirs=[Path(p).expanduser() for p in (args.local_dir or [])])
    _print_q40_requirements_header(quant_tag, gpu, mem, mtp_from_shard=from_shard)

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
        print("\nAvailable Qwen4 quantizations (the same model, compressed differently):")
        for line in q4_setup.format_quant_picker_table(gpu, ctx, reserve_mib):
            print(line)
        quant_opts = [(q.tag, q4_setup.quant_option(q)) for q in q40_manifest.QWEN4_QUANTS.values()]
        quant_tag = _ask_choice("Select quantization (a number, or its tag):", quant_opts, quant_tag, input_fn)
        picked_spec = q40_manifest.QWEN4_QUANTS[quant_tag]
        if picked_spec.status in ("parity-only", "unsupported"):
            print(f"  [note] {quant_tag} is marked '{picked_spec.status}': {picked_spec.status_reason}")

        ple_choice = _ask_choice(
            "Select the n-gram table (engram) - the same table whichever lab filed it:",
            [
                ("bundled", "The table that comes with the model: Unsloth's second shard (IQ4_NL), or GSQ-RCO's own n-gram file"
                            " - nothing more to find"),
                ("q8", "A separate Q8_0 table (21.8 GB), more precise than the bundled IQ4_NL - an existing one anywhere under"
                       " the models folder is used"),
                ("bf16", "A separate BF16 table (41.0 GB), the most precise"),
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
                ("gpu", "On the card while a picture or a video is read, then given back (nothing held when idle; "
                        "the CPU when the card is full)"),
                ("cpu", "CPU offload mmproj-F16 (0 MiB VRAM; a video clip takes about 7x longer)"),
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
        # the plan for the chosen quant, so that the question says what THIS machine is recommended (the plan the end of the setup saves)
        quants_now, drafters_now = q4_setup.scan_q4_assets(models_root)
        if not quants_now:
            quants_now, drafters_now = q4_setup.synthesize_manifest_quants(models_root, drafter_kind=drafter_choice)
        wplan = q4_setup.plan_q4_setup(
            cpu, gpu, mem, quants_now, drafters_now,
            selected_quant_tag=quant_tag, context=ctx, reserve_mib=reserve_mib, rocblas_table_dir=hip_dir,
            kv_format=args.kv,
        )
        rec_kvr = wplan.recommend_kv_resident
        if rec_kvr > 0:
            print(f"\n  Recommended on this machine: {wplan.kv_reason}")
        default_kvr = 0 if gpu.is_uma else (kv_res_override if kv_res_override is not None
                                           else (rec_kvr or q4_setup.DEFAULT_KV_RESIDENT))
        if default_kvr > 0 and q4_setup._ask_yes_no(
            f"Enable RAM KV streaming by default (--kv-resident {default_kvr})?"
            + (" (recommended on this machine)" if rec_kvr > 0 else ""),
            default=rec_kvr > 0,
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
            # the plan shows what an offline run without the sidecar would do (prepare_q40 decides for real)
            mtp_from_shard=args.plan and q40_manifest.plan_from_shard(
                models_root, offline=args.offline, local_dirs=[Path(p).expanduser() for p in (args.local_dir or [])]),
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
            kv_format=args.kv,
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
            # the marks use the setup's own resolution: the exact place first, then the content rules
            # (a table found elsewhere by size and header, an adopt under another name) - not a bare is_file
            family_dir = models_root / q40_manifest.QWEN4_MANIFEST.family_dir_name
            have, missing, to_dl = 0, 0, 0
            lines = []
            for sp in mplan.file_specs:
                gb = sp.bytes / 1e9
                at_place = family_dir / sp.local_rel
                if at_place.is_file():
                    have += 1
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {sp.repo}@{sp.commit[:8]} — present")
                    continue
                if sp.role in q40_manifest.TABLE_ROLES and \
                        q40_manifest.find_table(models_root, family_dir, sp, log=lambda _m: None) is not None:
                    have += 1
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {sp.repo}@{sp.commit[:8]} — present "
                                 "(the table on disk, under its own name)")
                    continue
                same_size = [p.name for p in family_dir.glob("*") if p.is_file() and p.stat().st_size == sp.bytes]
                if same_size:
                    have += 1
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {sp.repo}@{sp.commit[:8]} — present as "
                                 f"{same_size[0]} (same size; verified on download)")
                    continue
                missing += 1
                to_dl += sp.bytes
                lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {sp.repo}@{sp.commit[:8]} — missing "
                             f"(to download: {gb:.2f} GB)")
            print("\n  Pinned Files:")
            for line in lines:
                print(line)
            print(f"    summary: {have} present, {missing} missing"
                  + (f" (to download: {to_dl / 1e9:.2f} GB)" if missing else " (everything is on disk)"))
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
        kv_format=args.kv,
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
        engram={"choice": ple_choice, "path": str(res.ple_path)},   # the link: the launch reads this table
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
    ap.add_argument("--engram", default="auto", choices=("auto", "bundled", "q8", "bf16"),
                    help="The n-gram table: auto (the quant's own), bundled (comes with the model), or a separate q8 / bf16 table "
                         "- an existing one anywhere under the models folder is used")
    ap.add_argument("--drafter", default="dflash2", choices=("dflash2", "dflash2-q8", "mtp", "both", "none"),
                    help="Speculative drafter choice (default: dflash2)")
    ap.add_argument("--vision", default="gpu", choices=("cpu", "gpu", "off"),
                    help="Vision encoder placement (default: gpu - on the card while a picture or a video is read, the CPU otherwise)")
    ap.add_argument("--kv", default=None, choices=q4_setup.KV_FORMATS,
                    help="KV cache format (default: the card's rule - fp16 on RDNA2). int8 halves the KV VRAM of fp16 on the "
                         "native int8 dot path; q4_0 is the fork's rotated 4-bit (a quarter); k8v4 int8 K with rotated q4_0 V")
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
