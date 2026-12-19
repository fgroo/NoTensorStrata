"""Unified manifest-backed `notstrata setup <model>` CLI (Phase 2: zero-question defaults + §5b interactive mode)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Callable

from strata_control import artifact_runner, config_migrate, folder_dialog, hf_fetch, inkling_family, model_state, q4_setup, rocm_check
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


def _is_dev_tree(repo_root: Path) -> bool:
    """The dev tree's marker (the launcher uses the same rule): docs/dev-log/ - the release tree has none."""
    return (repo_root / "docs" / "dev-log").is_dir()


def install_path_wrapper(repo_root: Path) -> str:
    """The launcher on PATH (the owner's super-easy-setup ask): write ~/.local/bin/<name> with this repo's
    absolute path baked in - idempotent.  The NAME follows the tree (the 10.12. split): a dev tree installs
    `notstratadev` pointed at ~/.notensor-dev (setup.sh's shim, mirrored here so a `notstrata setup` on the
    dev tree never clobbers the release tree's `notstrata`); the release tree installs `notstrata`.
    Returns '' when it is on PATH, else the one-time export hint."""
    local_bin = Path.home() / ".local" / "bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    if _is_dev_tree(repo_root):
        name = "notstratadev"
        wrapper = local_bin / name
        wrapper.write_text(
            f'#!/bin/sh\nNOTENSOR_STATE_DIR="${{NOTENSOR_STATE_DIR:-$HOME/.notensor-dev}}"\n'
            f'export NOTENSOR_STATE_DIR\nexec "{repo_root}/terminal/bin/notstrata" "$@"\n')
    else:
        name = "notstrata"
        wrapper = local_bin / name
        wrapper.write_text(f'#!/bin/sh\nexec "{repo_root}/terminal/bin/notstrata" "$@"\n')
    wrapper.chmod(0o755)
    path = os.environ.get("PATH", "")
    if str(local_bin) not in path.split(os.pathsep):
        return f"note: {local_bin} is not on your PATH - add it once:  export PATH=\"$HOME/.local/bin:$PATH\""
    return ""


def add_local_bin_to_path() -> str:
    """Put ~/.local/bin on PATH for good: append the export line to the user's shell rc
    (~/.bashrc / ~/.zshrc / ~/.profile, picked by $SHELL).  Idempotent - skipped when the directory
    is already on PATH or the rc already adds it.  Opt-in: the caller decides (--add-path or a yes)."""
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin in os.environ.get("PATH", "").split(os.pathsep):
        return "~/.local/bin is already on PATH - nothing to add"
    shell = os.environ.get("SHELL", "")
    rc = Path.home() / (".zshrc" if "zsh" in shell else ".bashrc" if "bash" in shell else ".profile")
    line = 'export PATH="$HOME/.local/bin:$PATH"'
    try:
        existing = rc.read_text(encoding="utf-8") if rc.is_file() else ""
    except OSError:
        existing = ""
    if ".local/bin" in existing:
        return f"{rc} already puts ~/.local/bin on PATH - nothing to add"
    try:
        with open(rc, "a", encoding="utf-8") as f:
            f.write(f"\n# NoTensorStrata: the notstrata wrapper on PATH (added by setup)\n{line}\n")
    except OSError as exc:
        return f"could not write {rc}: {exc} - add it by hand:  export PATH=\"$HOME/.local/bin:$PATH\""
    return f"added ~/.local/bin to PATH in {rc} - open a new shell, or: source {rc}"


def offer_path_option(args: argparse.Namespace, hint: str, input_fn: Callable[[str], str] = input) -> None:
    """The wrapper is installed; when ~/.local/bin is not on PATH, --add-path puts it there for good and
    interactive mode asks.  Otherwise the hint stands (printed here)."""
    if not hint:
        return
    if getattr(args, "add_path", False):
        print(add_local_bin_to_path())
        return
    if getattr(args, "interactive", False):
        if q4_setup._ask_yes_no("Add ~/.local/bin to your PATH now? (writes to your shell rc)",
                                default=False, input_fn=input_fn):
            print(add_local_bin_to_path())
            return
    print(hint)


def _setup_q40(args: argparse.Namespace, input_fn: Callable[[str], str] = input) -> int:
    models_root = q4_setup.resolve_models_root(args.models)
    terminal_dir = Path(__file__).resolve().parents[1]
    hip_dir = terminal_dir / "tools" / "hip"

    cpu = q4_setup.detect_cpu()
    mem = q4_setup.detect_memory()
    gpu = q4_setup.detect_gpu()

    # Scan FIRST (the owner, 10.12.: "we start by looking at the directory and then auto detect what is
    # already there ... changing order == better").  The folder is read before any question: what is built,
    # what lies there raw, which precision the n-gram table really carries (the bf16-in-the-folder wound).
    disk_lines, disk = q4_setup.describe_q40_disk(models_root)
    print(f"=== {models_root} (the folder first) ===")
    for line in disk_lines:
        print(line)

    # The saved setup state is the default quant only when the disk still holds it (08.12. trap, 10.12.
    # order-flip): a built pack of another quant wins over a stale saved choice, and the source is said.
    saved_quant = None
    try:
        prefs_path = q4_setup.default_prefs_path()
        saved_quant = json.loads(prefs_path.read_text(encoding="utf-8-sig")).get("quant_tag") or None
    except (OSError, ValueError):
        pass
    quant_tag = q4_setup.default_quant_from_disk(disk, args.quant or saved_quant)
    if args.quant:
        pass
    elif saved_quant and quant_tag != saved_quant:
        print(f"  default quant: {quant_tag} (the disk's built pack; the saved state says {saved_quant}, "
              "which is not on disk)")
    elif saved_quant and (quant_tag in disk["built_tags"] or quant_tag in disk["raw_tags"]):
        print(f"  default quant: {quant_tag} (the saved setup state, and it is on disk)")
    elif saved_quant:
        print(f"  default quant: {quant_tag} (the saved setup state; the folder holds nothing of it yet)")
    ple_choice = args.engram
    drafter_choice = args.drafter
    vision_choice = args.vision
    download_mode = "offline" if args.offline else "online"
    ctx = args.ctx
    reserve_mib = max(q4_setup.DEFAULT_VRAM_RESERVE_MIB, args.reserve_mib)
    kv_res_override = args.kv_resident

    # --pull (the lookatmyquant shape, the owner, 10.12.: "it was 3 commands and then it was ready to go"):
    # the machine class's finished pack is downloaded complete - no raw shards, no local iq_pack run.  The
    # normal flow below saves the state, so a pulled install serves exactly like a built one.
    if getattr(args, "pull", False):
        from strata_control import pull_packs
        family_dir = models_root / q40_manifest.QWEN4_MANIFEST.family_dir_name
        machine = pull_packs.machine_class(gpu.arch, gpu.vram_total_mib)
        try:
            res = pull_packs.pull_quant(family_dir, machine, args.quant, log=print)
        except pull_packs.PullError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        quant_tag = res["tag"]
        print(f"  pulled {quant_tag}: {len(res['files'])} file(s), {res['bytes'] / 1e9:.2f} GB verified")
        quants_on_disk, drafters_on_disk = q4_setup.scan_q4_assets(models_root)
        if not drafters_on_disk:
            # a pulled pack may ship without drafters (a separate pull/file): the synthetic MTP asset keeps
            # the save alive - the state records the pack; the drafter is built or pulled on a later run
            print("  [note] no drafter on disk - the state saves without one (setup --drafter later, or pull the drafter pack)")
            _q2, drafters_on_disk = q4_setup.synthesize_manifest_quants(models_root, drafter_kind="mtp")
        plan = q4_setup.plan_q4_setup(
            cpu, gpu, mem, quants_on_disk, drafters_on_disk,
            selected_quant_tag=quant_tag, context=ctx, reserve_mib=reserve_mib, rocblas_table_dir=hip_dir,
            kv_format=args.kv,
        )
        save_target = Path(args.save) if args.save else model_state.prefs_path("q40")
        q4_setup.save_prefs(
            plan,
            (kv_res_override or q4_setup.DEFAULT_KV_RESIDENT) > 0,
            drafter_choice in ("dflash2", "both"),
            save_target,
            kv_resident_override=kv_res_override,
            reserve_mib_override=reserve_mib,
            context_override=ctx,
            engram={"choice": "pulled", "path": ""},
            vision=vision_choice,
        )
        print(f"Saved setup state to {save_target}")
        hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
        offer_path_option(args, hint, input_fn)
        print("ready: notstrata q40")
        return 0

    if quant_tag not in q40_manifest.QWEN4_QUANTS:
        print(f"error: unknown Qwen4 quant '{quant_tag}' (valid: {', '.join(q40_manifest.QWEN4_QUANTS)})", file=sys.stderr)
        return 2

    # the same rule the plan and prepare_q40 use: the shard's own block only when the sidecar cannot be had
    local_dirs = [Path(p).expanduser() for p in (args.local_dir or [])]
    if args.interactive and not args.plan and not args.models:
        # Addition 0 (the owner, 09.12.): where the model files live or should live - a native folder dialog on
        # a desktop (zenity/kdialog), a typed path on a TTY; the saved root is the default, and a folder that
        # already holds shards is adopted from, not just the install place.  --path/--models wins (a flag never dialogues).
        picked = folder_dialog.pick_folder(
            "Where are the model files (or where should they be installed)?", models_root, input_fn=input_fn)
        if picked is not None and picked != models_root:
            models_root = picked
            if picked not in local_dirs:
                local_dirs.append(picked)
            disk_lines, disk = q4_setup.describe_q40_disk(models_root)
            print(f"=== {models_root} (re-scanned) ===")
            for line in disk_lines:
                print(line)
            quant_tag = q4_setup.default_quant_from_disk(disk, args.quant or saved_quant)

    # the engram default is what the folder holds (the 10.12. wound): the quant's own precision first; when
    # only another precision is on disk, that one is used instead of reaching for the network
    want_qspec = q40_manifest.QWEN4_QUANTS[quant_tag]
    want_ple_id = want_qspec.bundled_ple_id or want_qspec.default_ple_id
    want_prec = q40_manifest.ENGRAM_PRECISION.get(want_ple_id, "")
    have_flavors = disk["engram_flavors"]
    if ple_choice == "auto" and have_flavors and not any(p.upper() == want_prec.upper() for p in have_flavors):
        found_prec, _found_path, _found_b = disk["engrams"][0]
        flip = {"Q8_0": "q8", "BF16": "bf16", "IQ4_NL": "iq4"}.get(found_prec.upper())
        if flip:
            ple_choice = flip
            print(f"  n-gram table: the folder holds {found_prec}, not the quant's own {want_prec} - "
                  f"using it (--engram q8|bf16|iq4 to choose another)")
    if not have_flavors:
        print(f"  n-gram table: none on disk - the {want_prec} one is the pin "
              f"(--engram q8|bf16|iq4 for another)")
    elif ple_choice == "auto":
        print(f"  n-gram table: the quant's own ({want_prec} is on disk)")

    from_shard = drafter_choice in ("mtp", "both") and q40_manifest.plan_from_shard(
        models_root, offline=args.offline, local_dirs=local_dirs)
    _print_q40_requirements_header(quant_tag, gpu, mem, mtp_from_shard=from_shard)

    if args.interactive and not args.plan:
        # Addition 1 (Plan §5b), asked only when the disk leaves a gap (the 10.12. scan-first order): a
        # covered folder just says it verifies offline.
        covered = q4_setup.disk_covers_q40(disk, quant_tag, drafter_choice, vision_choice)
        if covered:
            download_mode = "offline"
            print("  download mode: offline - everything these choices need is already on disk")
        else:
            download_mode = _ask_choice(
                "Download mode:",
                [
                    ("online", "Download missing files from pinned Hugging Face commits (SHA-256 verified)"),
                    ("offline", "Verify local files against the same pins without network access"),
                ],
                download_mode,
                input_fn,
            )

        # Addition 2 & 3 (Plan §5b): quant table with STATUS and HOW OPTIMISED; the default is the disk's
        built_marks = {t for t in disk["built_tags"]}
        print("\nAvailable Qwen4 quantizations (the same model, compressed differently):")
        for line in q4_setup.format_quant_picker_table(gpu, ctx, reserve_mib):
            print(line)
        quant_opts = [(q.tag, q4_setup.quant_option(q) + (" [on disk]" if q.tag in built_marks else ""))
                      for q in q40_manifest.QWEN4_QUANTS.values()]
        quant_tag = _ask_choice("Select quantization (a number, or its tag):", quant_opts, quant_tag, input_fn)
        picked_spec = q40_manifest.QWEN4_QUANTS[quant_tag]
        if picked_spec.status in ("parity-only", "unsupported"):
            print(f"  [note] {quant_tag} is marked '{picked_spec.status}': {picked_spec.status_reason}")

        # the n-gram table: ASKED when the folder holds more than one flavor (the owner, 10.12.: "why is
        # no selection in the setup process, which engram i want to choose from the ones i found?") - the
        # default is the quant's own precision (or the only flavor found); the question names each file
        ple_choice = "bundled" if ple_choice == "auto" else ple_choice
        found_by_prec: dict[str, tuple[str, int]] = {}
        for qtype, path, nbytes in disk["engrams"]:
            found_by_prec.setdefault(qtype.upper(), (str(path), int(nbytes)))
        if len(found_by_prec) > 1:
            want_ple_id2 = picked_spec.bundled_ple_id or picked_spec.default_ple_id
            want_prec2 = q40_manifest.ENGRAM_PRECISION.get(want_ple_id2, "")
            default_key = {"Q8_0": "q8", "BF16": "bf16", "IQ4_NL": "iq4"}.get(want_prec2.upper(),
                                                                             sorted(found_by_prec)[0].lower())
            opts = []
            for prec_u, (ppath, pnbytes) in sorted(found_by_prec.items()):
                key = {"Q8_0": "q8", "BF16": "bf16", "IQ4_NL": "iq4"}.get(prec_u, prec_u.lower())
                opts.append((key, f"{prec_u}  {pnbytes / 1e9:.1f} GB  {Path(ppath).name}"))
            ple_choice = _ask_choice(
                "Select n-gram table (the precision to serve):", opts, default_key, input_fn)
        kinds = {d.kind for d in disk["drafters"]}
        if drafter_choice == "dflash2" and "dflash2" not in kinds and "mtp" in kinds:
            drafter_choice = "mtp"     # the disk's drafter: the dflash2 pack is not there, the MTP runtime is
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
        # the reserve and the context stay at this machine's defaults / the saved state (--reserve-mib / --ctx
        # are the parameters for a different one; the wizard no longer asks them - the owner's 09.12. spec)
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
        # the memory settings in ONE confirmation (the owner's 09.12. spec: the wizard got shorter) - the answer
        # is about RAM KV streaming; the reserve and the context ride along at their defaults, said in the question.
        default_kvr = 0 if gpu.is_uma else (kv_res_override if kv_res_override is not None
                                           else (rec_kvr or q4_setup.DEFAULT_KV_RESIDENT))
        if default_kvr > 0:
            stream_note = (f"RAM KV streaming by default at --kv-resident {default_kvr}"
                           + (" (recommended on this machine)" if rec_kvr > 0 else ""))
            if q4_setup._ask_yes_no(
                f"Use this machine's recommended settings? VRAM reserve {reserve_mib} MiB, "
                f"context {ctx} tokens, {stream_note}",
                default=rec_kvr > 0,
                input_fn=input_fn,
            ):
                kv_res_override = default_kvr
            else:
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
                models_root, offline=args.offline, local_dirs=local_dirs),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.plan:
        quants_on_disk, drafters_on_disk = disk["quants"], disk["drafters"]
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
            local_dirs=local_dirs,
            base_override=args.base_url,
            dry_run=False,
            force_artifacts=args.force_artifacts,
            log=print,
        )
    except (hf_fetch.FetchError, artifact_runner.ArtifactError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # re-scanned after prepare: the build just added the packs the scan above ran before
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
        vision=vision_choice,
    )
    mig_reports = config_migrate.scan_state_dir(
        state_dir=save_target.parent, tools_hip_dir=hip_dir, apply=True
    )
    if any(r.applied for r in mig_reports):
        print(config_migrate.format_reports_human([r for r in mig_reports if r.applied]))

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
        offer_path_option(args, hint, input_fn)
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
        "schema_version": config_migrate.SCHEMA_VERSION,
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
    offer_path_option(args, hint)
    print("ready: notstrata q38")
    return 0


def _setup_ink(args: argparse.Namespace) -> int:
    models_root = q4_setup.resolve_models_root(args.models)
    print("=== Inkling-2-Mini (ink) Setup ===")
    payload = {
        "schema_version": config_migrate.SCHEMA_VERSION,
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
    offer_path_option(args, hint)
    print("ready: notstrata ink")
    return 0


def main(argv: list[str] | None = None, input_fn: Callable[[str], str] = input) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Extract optional `--models DIR` first (notstrata prepends `--models ROOT` before user args)
    model_name = "q40"
    filtered: list[str] = []
    i = 0
    saw_model = False
    # a value-taking flag's value is not a model word (the 11.12. flag-style invocations:
    # `--path /somewhere` used to feed "/somewhere" to the model scan and die there)
    value_flags = {"--path", "--models", "--quant", "--engram", "--drafter", "--vision", "--kv", "--ctx",
                   "--reserve-mib", "--kv-resident", "--save", "--local-dir", "--base-url"}
    prev_takes_value = False
    while i < len(raw):
        tok = raw[i]
        if tok == "--models" and i + 1 < len(raw):
            filtered.extend([tok, raw[i + 1]])
            i += 2
            prev_takes_value = False
            continue
        if prev_takes_value:
            filtered.append(tok)
            prev_takes_value = False
            i += 1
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
        prev_takes_value = tok in value_flags
        filtered.append(tok)
        i += 1

    ap = argparse.ArgumentParser(prog="notstrata setup", description="Per-model setup for NoTensorStrata")
    # --path (the owner, 10.12.: "./setup.sh --interactive --offline --path <dir>" should just work) is the
    # spoken alias of --models and lands in the same place: a flag never dialogues, the folder browser only
    # opens when neither flag is given.
    ap.add_argument("--path", "--models", dest="models", default=None, help="Models root directory")
    ap.add_argument("--quant", default=None, help="Quant tag (e.g. iq3_xxs, gsq3xxs)")
    ap.add_argument("--engram", default="auto", choices=("auto", "bundled", "q8", "bf16"),
                    help="The n-gram table: auto (the quant's own), bundled (comes with the model), or a separate q8 / bf16 table "
                         "- an existing one anywhere under the models folder is used")
    ap.add_argument("--drafter", default="dflash2", choices=("dflash2", "dflash2-q8", "mtp", "both", "none"),
                    help="Speculative drafter choice (default: dflash2)")
    ap.add_argument("--vision", default="gpu", choices=("cpu", "gpu", "off"),
                    help="Vision encoder placement (default: gpu - on the card while a picture or a video is read, the CPU otherwise)")
    ap.add_argument("--kv", default=None, choices=q4_setup.KV_FORMATS,
                    help="KV cache format (default: nvfp4 recommended on RDNA1/2/3/CUDA, fp8 on RDNA4). "
                         "nvfp4 cuts host KV RAM ~3.5x and is fastest on decode; int8 halves fp16; "
                         "q4_0 is rotated 4-bit; k8v4 int8 K with rotated q4_0 V; fp16 restores exact cache")
    ap.add_argument("--offline", action="store_true", help="Verify local files against pins without network")
    ap.add_argument("--local-dir", action="append", default=[], help="Extra local directory to adopt files from")
    ap.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ctx", type=int, default=q4_setup.DEFAULT_CONTEXT, help="Target max context window")
    ap.add_argument("--reserve-mib", type=int, default=q4_setup.DEFAULT_VRAM_RESERVE_MIB, help="GPU VRAM reserve in MiB")
    ap.add_argument("--kv-resident", type=int, default=None,
                    help="VRAM-resident KV cell window (default: 32768 recommended on discrete GPUs with >32K context; 0 = full VRAM)")
    ap.add_argument("-i", "--interactive", action="store_true", help="Interactive §5b setup wizard")
    ap.add_argument("--plan", action="store_true", help="Print plan without downloading or saving")
    ap.add_argument("--pull", action="store_true",
                    help="Download this machine's FINISHED pack from the pack mirror (no raw shards, no local "
                         "build; STRATA_PACK_MIRROR overrides the mirror, --quant names the tag)")
    ap.add_argument("--yes", "-y", action="store_true", help="Accepted for compatibility (default is non-interactive)")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    ap.add_argument("--force-artifacts", action="store_true", help="Rebuild local artifacts even if stamps exist")
    ap.add_argument("--save", default=None, help="Override setup state output JSON path")
    ap.add_argument("--add-path", action="store_true",
                    help="Put ~/.local/bin on PATH for good (append the export line to your shell rc; "
                         "only when it is not already on PATH)")
    args = ap.parse_args(filtered)

    if model_name == "q40":
        return _setup_q40(args, input_fn=input_fn)
    if model_name == "q38":
        return _setup_q38(args)
    return _setup_ink(args)


if __name__ == "__main__":
    raise SystemExit(main())
