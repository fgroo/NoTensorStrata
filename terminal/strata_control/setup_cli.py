"""Unified manifest-backed `notstrata setup <model>` CLI (Phase 2: zero-question defaults + §5b interactive mode)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
from typing import Callable

from strata_control import artifact_runner, config_migrate, folder_dialog, hf_fetch, inkling_family, model_profiles, model_state, q4_setup, rocm_check, therock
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


def _stdin_is_tty() -> bool:
    try:
        return sys.stdin is not None and bool(sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _can_prompt(args: argparse.Namespace, input_fn: Callable[[str], str] = input) -> bool:
    """Interactive prompting is allowed only when --interactive is set, --yes is absent, and stdin can answer
    (either a caller-supplied test `input_fn` or an actual TTY)."""
    if getattr(args, "yes", False) or not getattr(args, "interactive", False):
        return False
    if input_fn is input and not _stdin_is_tty():
        return False
    return True


def _os_summary() -> str:
    return f"{platform.system()} {platform.machine()}".strip()


def _q40_quant_provenance(args: argparse.Namespace, saved_quant: str | None, quant_tag: str, disk: dict) -> str:
    if getattr(args, "quant", None):
        return "flag (--quant)"
    if saved_quant and quant_tag != saved_quant:
        return f"disk built pack (overrides stale saved {saved_quant})"
    if saved_quant and (quant_tag in disk.get("built_tags", ()) or quant_tag in disk.get("raw_tags", ())):
        return "saved state (present on disk)"
    if saved_quant:
        return "saved state"
    if quant_tag in disk.get("built_tags", ()):
        return "disk (built pack)"
    if quant_tag in disk.get("raw_tags", ()):
        return "disk (raw shards)"
    return "manifest default"


def _migrate_existing_install(
    state_dir: Path,
    tools_hip_dir: Path,
    *,
    yes: bool = False,
    can_prompt: bool = False,
    input_fn: Callable[[str], str] = input,
    skip_migrate: bool = False,
    os_tag: str | None = None,
    quiet: bool = False,
) -> dict:
    """Detect and backup-safely migrate an existing installation before setup writes new state.

    - Copy-migrates legacy `q4-setup.json` -> `q40-setup.json` when `q40-setup.json` does not yet exist,
      always preserving a timestamped `q4-setup.json.bak-migrate-<ts>` backup (never deletes user data).
    - Previews pending `config_migrate` updates (`schema_version < 2`, stale `5.8.0`/cross-tree
      `STRATA_ROCBLAS_TUNING`, `elastic_mib`, `/opt/rocm/lib`, Windows `STRATA_SH_STREAM=1`, etc.).
    - Prompts in interactive TTY mode (without `--yes`), auto-applies in `--yes` / non-TTY mode,
      and defers when `--skip-migrate` is set or user declines.
    """
    result: dict = {"legacy_copied": False, "applied": [], "backups": [], "skipped": False, "pending": 0}
    if not state_dir.is_dir():
        return result

    legacy_q4 = state_dir / "q4-setup.json"
    target_q40 = state_dir / "q40-setup.json"
    has_legacy_copy = legacy_q4.is_file() and not target_q40.is_file()

    def _run_migrate(*, apply: bool) -> list[config_migrate.FileReport]:
        paths = config_migrate.discover_config_files(state_dir)
        if os_tag is not None:
            return config_migrate.migrate_paths(
                paths,
                tools_hip_dir=tools_hip_dir.resolve(),
                apply=apply,
                os_tag=os_tag,
            )
        return config_migrate.scan_state_dir(
            state_dir=state_dir,
            tools_hip_dir=tools_hip_dir,
            apply=apply,
        )

    preview = _run_migrate(apply=False)
    pending_reports = [r for r in preview if r.changes and not r.error]
    if not has_legacy_copy and not pending_reports:
        return result

    result["pending"] = (1 if has_legacy_copy else 0) + sum(len(r.changes) for r in pending_reports)
    if not quiet:
        bar = "+" + "-" * 67 + "+"
        print(bar)
        print("| Existing installation detected -- Migration Plan                  |")
        print(bar)
        if has_legacy_copy:
            print(f"  - copy {legacy_q4.name} -> {target_q40.name}")
            print(f"      backup: {legacy_q4.name}.bak-migrate-<timestamp> (original kept)")
        for rep in pending_reports:
            print(f"  - [pending] {rep.path} ({rep.kind})")
            for ch in rep.changes:
                print(f"      * {ch.field}: {ch.old!r} -> {ch.new!r}  ({ch.reason})")
        print("  Backup guarantee: originals are preserved as *.bak-migrate-<timestamp>")
        print("  User overrides (kv_format, models-dir, explicit paths) are preserved.")
        print(bar)

    if skip_migrate:
        if not quiet:
            print("  [migrate] skipped (--skip-migrate); existing files left unchanged.")
        result["skipped"] = True
        return result

    if can_prompt and not yes:
        try:
            ans = input_fn("Apply backup-safe migration now? [Y/n]: ").strip().lower()
        except EOFError:
            ans = "n"
        if ans not in ("", "y", "yes"):
            if not quiet:
                print("  [migrate] deferred by user; existing files left unchanged.")
            result["skipped"] = True
            return result

    if has_legacy_copy:
        bak = config_migrate._backup_file(legacy_q4)
        shutil.copy2(legacy_q4, target_q40)
        result["legacy_copied"] = True
        result["backups"].append(str(bak))
        if not quiet:
            print(f"  [migrated] copied {legacy_q4.name} -> {target_q40.name} (backup: {bak})")

    applied_reports = _run_migrate(apply=True)
    migrated = [r for r in applied_reports if r.applied]
    for r in migrated:
        result["applied"].append(r.path)
        if r.backup_path:
            result["backups"].append(r.backup_path)
    if migrated and not quiet:
        print(config_migrate.format_reports_human(migrated))
    return result


def _print_pre_apply_plan(
    model_name: str,
    *,
    gpu_label: str,
    models_root: Path,
    defaults: list[tuple[str, str, str]],
    writes: list[str],
    mode_label: str = "apply",
) -> None:
    """Compact rustup-style Detect -> Plan summary printed before any state mutation."""
    print(f"\n--- Setup Plan ({model_name}, {mode_label}) ---")
    print(f"  Detect : {_os_summary()} | {gpu_label}")
    print(f"  Models : {models_root}")
    for key, val, prov in defaults:
        print(f"  {key:<7}: {val}  [{prov}]")
    print("  Writes :")
    for w in writes:
        print(f"    - {w}")


def _confirm_apply(
    args: argparse.Namespace,
    input_fn: Callable[[str], str] = input,
    prompt: str = "Proceed with this setup plan? [Y/n]: ",
) -> bool:
    """Confirm before applying changes on an interactive TTY; never blocks with --yes or non-TTY stdin."""
    if getattr(args, "yes", False) or not getattr(args, "interactive", False):
        return True
    if input_fn is input and not _stdin_is_tty():
        return True
    try:
        raw = input_fn(prompt).strip().lower()
    except EOFError:
        return False
    return raw in ("", "y", "yes")


def _format_headless_command(
    model_name: str,
    *,
    models_root: Path,
    args: argparse.Namespace,
    quant_tag: str | None = None,
    engram: str | None = None,
    drafter: str | None = None,
    vision: str | None = None,
    kv: str | None = None,
    ctx: int | None = None,
    reserve_mib: int | None = None,
    kv_resident: int | None = None,
    pull: bool = False,
) -> str:
    parts = ["notstrata", "setup", model_name, "--models", shlex.quote(str(models_root))]
    if pull:
        parts.append("--pull")
    if quant_tag:
        parts.extend(["--quant", shlex.quote(quant_tag)])
    if engram:
        parts.extend(["--engram", shlex.quote(engram)])
    if drafter:
        parts.extend(["--drafter", shlex.quote(drafter)])
    if vision:
        parts.extend(["--vision", shlex.quote(vision)])
    if kv:
        parts.extend(["--kv", shlex.quote(kv)])
    if ctx is not None:
        parts.extend(["--ctx", str(ctx)])
    if reserve_mib is not None:
        parts.extend(["--reserve-mib", str(reserve_mib)])
    if kv_resident is not None:
        parts.extend(["--kv-resident", str(kv_resident)])
    if getattr(args, "offline", False):
        parts.append("--offline")
    for ld in (getattr(args, "local_dir", None) or []):
        parts.extend(["--local-dir", shlex.quote(str(ld))])
    if getattr(args, "save", None):
        parts.extend(["--save", shlex.quote(str(args.save))])
    if getattr(args, "force_artifacts", False):
        parts.append("--force-artifacts")
    if getattr(args, "add_path", False):
        parts.append("--add-path")
    parts.append("--yes")
    return " ".join(parts)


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
    if _can_prompt(args, input_fn):
        try:
            accepted = q4_setup._ask_yes_no(
                "Add ~/.local/bin to your PATH now? (writes to your shell rc)",
                default=False, input_fn=input_fn,
            )
        except (EOFError, StopIteration):
            accepted = False
        if accepted:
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
    can_prompt = _can_prompt(args, input_fn)
    quant_prov = _q40_quant_provenance(args, saved_quant, quant_tag, disk)
    engram_prov = "flag (--engram)" if args.engram != "auto" else "auto (quant default)"
    gpu_label = f"{gpu.name} ({gpu.backend}:{gpu.arch}, {gpu.vram_total_mib} MiB VRAM) | RAM {mem.ram_total_gib:.1f} GiB" 

    # --pull (the lookatmyquant shape, the owner, 10.12.: "it was 3 commands and then it was ready to go"):
    # the machine class's finished pack is downloaded complete - no raw shards, no local iq_pack run.  The
    # normal flow below saves the state, so a pulled install serves exactly like a built one.
    if getattr(args, "pull", False):
        from strata_control import pull_packs
        family_dir = models_root / q40_manifest.QWEN4_MANIFEST.family_dir_name
        machine = pull_packs.machine_class(gpu.arch, gpu.vram_total_mib)
        save_target = Path(args.save) if args.save else model_state.prefs_path("q40")
        if not args.json:
            _print_pre_apply_plan(
                "q40",
                gpu_label=gpu_label,
                models_root=models_root,
                defaults=[
                    ("Quant", args.quant or quant_tag, quant_prov),
                    ("Mode", "pull finished pack", f"machine class {machine}"),
                    ("Vision", vision_choice, "flag/default"),
                ],
                writes=[
                    f"Download verified pack into {family_dir}",
                    f"Write setup state to {save_target}",
                ],
                mode_label="pull",
            )
        if can_prompt and input_fn is input and not _confirm_apply(args, input_fn):
            print("Aborted (no changes written).")
            return 1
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
        print("Reproduce: " + _format_headless_command(
            "q40", models_root=models_root, args=args, quant_tag=quant_tag,
            vision=vision_choice, kv=args.kv, ctx=ctx, reserve_mib=reserve_mib,
            kv_resident=kv_res_override, pull=True,
        ))
        print("ready: notstrata q40")
        return 0

    if quant_tag not in q40_manifest.QWEN4_QUANTS:
        print(f"error: unknown Qwen4 quant '{quant_tag}' (valid: {', '.join(q40_manifest.QWEN4_QUANTS)})", file=sys.stderr)
        return 2

    # the same rule the plan and prepare_q40 use: the shard's own block only when the sidecar cannot be had
    local_dirs = [Path(p).expanduser() for p in (args.local_dir or [])]
    if can_prompt and not args.plan and not args.models:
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
            quant_prov = _q40_quant_provenance(args, saved_quant, quant_tag, disk)

    # Standing rule: BF16 engram is the default for all Qwen4 quants regardless of lab (default_ple_id first);
    # when only another precision is on disk, that one is used instead of reaching for the network.
    want_qspec = q40_manifest.QWEN4_QUANTS[quant_tag]
    want_ple_id = want_qspec.default_ple_id or want_qspec.bundled_ple_id
    want_prec = q40_manifest.ENGRAM_PRECISION.get(want_ple_id, "")
    have_flavors = disk["engram_flavors"]
    if ple_choice == "auto" and have_flavors and not any(p.upper() == want_prec.upper() for p in have_flavors):
        found_prec, _found_path, _found_b = disk["engrams"][0]
        flip = {"Q8_0": "q8", "BF16": "bf16", "IQ4_NL": "iq4"}.get(found_prec.upper())
        if flip:
            ple_choice = flip
            engram_prov = f"disk auto-select ({found_prec})"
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

    if can_prompt and not args.plan:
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
        quant_prov = "interactive selection" 
        picked_spec = q40_manifest.QWEN4_QUANTS[quant_tag]
        if picked_spec.status in ("parity-only", "unsupported"):
            print(f"  [note] {quant_tag} is marked '{picked_spec.status}': {picked_spec.status_reason}")

        # the n-gram table: ASKED when the folder holds more than one flavor (the owner, 10.12.: "why is
        # no selection in the setup process, which engram i want to choose from the ones i found?") - the
        # default is the quant's own precision (or the only flavor found); the question names each file
        found_by_prec: dict[str, tuple[str, int]] = {}
        for qtype, path, nbytes in disk["engrams"]:
            found_by_prec.setdefault(qtype.upper(), (str(path), int(nbytes)))
        if len(found_by_prec) > 1:
            want_ple_id2 = picked_spec.default_ple_id or picked_spec.bundled_ple_id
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
                src = "local-only" if sp.local_only else f"{sp.repo}@{sp.commit[:8]}"
                at_place = family_dir / sp.local_rel
                if at_place.is_file():
                    have += 1
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {src} — present")
                    continue
                if sp.role in q40_manifest.TABLE_ROLES and \
                        q40_manifest.find_table(models_root, family_dir, sp, log=lambda _m: None) is not None:
                    have += 1
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {src} — present "
                                 "(the table on disk, under its own name)")
                    continue
                same_size = [p.name for p in family_dir.glob("*") if p.is_file() and p.stat().st_size == sp.bytes]
                if same_size:
                    have += 1
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {src} — present as "
                                 f"{same_size[0]} (same size; verified on download)")
                    continue
                missing += 1
                if sp.local_only:
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {src} — missing "
                                 f"(local-only: place at {at_place})")
                else:
                    to_dl += sp.bytes
                    lines.append(f"    - {sp.local_rel} ({gb:.2f} GB) <- {src} — missing "
                                 f"(to download: {gb:.2f} GB)")
            print("\n  Pinned Files:")
            for line in lines:
                print(line)
            print(f"    summary: {have} present, {missing} missing"
                  + (f" (to download: {to_dl / 1e9:.2f} GB)" if missing else " (everything is on disk)"))
        return 0

    save_target = Path(args.save) if args.save else model_state.prefs_path("q40")
    if not args.json:
        family_dir = models_root / q40_manifest.QWEN4_MANIFEST.family_dir_name
        writes = [f"Verify/prepare artifacts under {family_dir} (mode: {download_mode})"]
        writes.append(f"Write setup state to {save_target}")
        if args.add_path:
            writes.append("Update shell rc to add ~/.local/bin to PATH")
        _print_pre_apply_plan(
            "q40",
            gpu_label=gpu_label,
            models_root=models_root,
            defaults=[
                ("Quant", quant_tag, quant_prov),
                ("Engram", ple_choice, engram_prov),
                ("Drafter", drafter_choice, "interactive" if can_prompt else "flag/default"),
                ("Vision", vision_choice, "interactive" if can_prompt else "flag/default"),
                ("Mode", download_mode, "flag (--offline)" if args.offline else "auto/default"),
                ("Context", f"{ctx} tokens (reserve {reserve_mib} MiB)", "flag/default"),
            ],
            writes=writes,
        )
    if can_prompt and input_fn is input and not _confirm_apply(args, input_fn):
        print("Aborted (no changes written).")
        return 1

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

    effective_kvr = kv_res_override if kv_res_override is not None else (plan.recommend_kv_resident if use_kvr else 0)
    reproduce_cmd = _format_headless_command(
        "q40",
        models_root=models_root,
        args=args,
        quant_tag=res.quant_tag,
        engram=ple_choice,
        drafter=drafter_choice,
        vision=vision_choice,
        kv=args.kv,
        ctx=ctx,
        reserve_mib=reserve_mib,
        kv_resident=effective_kvr,
    )
    if args.json:
        print(json.dumps({"saved_path": str(save_target), "state": saved, "reproduce": reproduce_cmd}, indent=2, default=str))
    else:
        print(f"\nSaved setup state to {save_target}")
        hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
        offer_path_option(args, hint, input_fn)
        print(f"Reproduce: {reproduce_cmd}")
        print("ready: notstrata q40")
    return 0


def _probe_family_stack():
    """Best-effort hardware + ROCm stack probe for non-q40 setup handlers."""
    try:
        cpu = q4_setup.detect_cpu()
        mem = q4_setup.detect_memory()
        gpu = q4_setup.detect_gpu()
    except Exception:  # noqa: BLE001
        cpu = q4_setup.CpuProfile(model_name="unknown", physical_cores=4, logical_cores=8, l3_mib=0, isa_class="other", flags=[])
        mem = q4_setup.MemoryProfile(ram_total_gib=0.0, ram_avail_gib=0.0)
        gpu = q4_setup.classify_gpu("other", "unknown", "unknown", 0)
    rb_ver = getattr(gpu, "rocblas_version", None)
    if getattr(gpu, "backend", "") == "hip":
        try:
            stack = therock.discover_therock(explicit_root=os.environ.get("NOTENSOR_THEROCK_ROOT") or None)
            if stack and stack.rocblas_version:
                rb_ver = stack.rocblas_version
        except Exception:  # noqa: BLE001
            pass
    hip_dir = Path(__file__).resolve().parents[1] / "tools" / "hip"
    return cpu, mem, gpu, rb_ver, hip_dir


def _setup_q38(args: argparse.Namespace, input_fn: Callable[[str], str] = input) -> int:
    models_root = q4_setup.resolve_models_root(args.models)
    cpu, mem, gpu, rb_ver, hip_dir = _probe_family_stack()
    ctx = args.ctx if getattr(args, "ctx_given", args.ctx != q4_setup.DEFAULT_CONTEXT) else 140_000
    reserve_mib = args.reserve_mib if args.reserve_mib != q4_setup.DEFAULT_VRAM_RESERVE_MIB else model_profiles.recommend_vram_reserve_mib(gpu)
    kv_format = args.kv or model_profiles.recommend_kv_format("q38", gpu) or "fp16"
    env = model_profiles.recommend_family_env(
        "q38", cpu=cpu, gpu=gpu, mem=mem, tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=kv_format,
    )
    download_mode = "offline" if args.offline else "online"
    save_target = Path(args.save) if args.save else model_state.prefs_path("q38")
    payload = {
        "schema_version": config_migrate.SCHEMA_VERSION,
        "model": "q38",
        "models_root": str(models_root),
        "context": ctx,
        "reserve_mib": reserve_mib,
        "kv_format": kv_format,
        "vision": args.vision,
        "download_mode": download_mode,
        **model_profiles.model_sampling_and_thinking("q38"),
        "env": env,
        "hardware": model_profiles.hardware_summary(cpu, mem, gpu),
    }
    if not (args.plan and args.json):
        print("=== Qwen3.8-Flash-Next (q38) Setup ===")
        print(f"  Hardware : {gpu.name} ({gpu.backend}:{gpu.arch}, {gpu.vram_total_mib} MiB VRAM) | RAM {mem.ram_total_gib:.1f} GiB")
        print("  Estimates: ~66-92 GB NVMe disk (UD-IQ1_S + engram + pack), ~31 GiB expert arena")
        _print_pre_apply_plan(
            "q38",
            gpu_label=f"{gpu.name} ({gpu.backend}:{gpu.arch}, {gpu.vram_total_mib} MiB VRAM) | RAM {mem.ram_total_gib:.1f} GiB",
            models_root=models_root,
            defaults=[
                ("Context", f"{ctx} tokens", "flag (--ctx)" if args.ctx != q4_setup.DEFAULT_CONTEXT else "q38 default"),
                ("Vision", args.vision, "flag/default"),
                ("Mode", download_mode, "flag (--offline)" if args.offline else "default"),
            ],
            writes=[f"Write setup state to {save_target}"],
            mode_label="plan" if args.plan else "apply",
        )
    if args.plan:
        if args.json:
            print(json.dumps(payload, indent=2))
        return 0
    if _can_prompt(args, input_fn) and input_fn is input and not _confirm_apply(args, input_fn):
        print("Aborted (no changes written).")
        return 1
    model_state.save_model_prefs("q38", payload, out_path=save_target)
    reproduce_cmd = _format_headless_command("q38", models_root=models_root, args=args, vision=args.vision, ctx=ctx)
    print(f"Saved setup state to {save_target}")
    print("Check shards/pack/homogenized shard-2 status: notstrata doctor q38")
    hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
    offer_path_option(args, hint, input_fn)
    print(f"Reproduce: {reproduce_cmd}")
    print("ready: notstrata q38")
    return 0


def _setup_ink(args: argparse.Namespace, input_fn: Callable[[str], str] = input) -> int:
    models_root = q4_setup.resolve_models_root(args.models)
    cpu, mem, gpu, rb_ver, hip_dir = _probe_family_stack()
    ctx_given = getattr(args, "ctx_given", args.ctx != q4_setup.DEFAULT_CONTEXT)
    ctx = args.ctx if ctx_given else 65_536
    reserve_mib = args.reserve_mib if args.reserve_mib != q4_setup.DEFAULT_VRAM_RESERVE_MIB else model_profiles.recommend_vram_reserve_mib(gpu)
    env = model_profiles.recommend_family_env(
        "inkling2mini", cpu=cpu, gpu=gpu, mem=mem, tools_hip_dir=hip_dir, rocblas_version=rb_ver,
    )
    save_target = Path(args.save) if args.save else model_state.prefs_path("inkling2mini")
    payload = {
        "schema_version": config_migrate.SCHEMA_VERSION,
        "model": "inkling2mini",
        "models_root": str(models_root),
        "context": ctx,
        "reserve_mib": reserve_mib,
        "pins": sorted(inkling_family.FILES.keys()),
        **model_profiles.model_sampling_and_thinking("inkling2mini"),
        "env": env,
        "hardware": model_profiles.hardware_summary(cpu, mem, gpu),
    }
    if not (args.plan and args.json):
        print("=== Inkling-2-Mini (ink) Setup ===")
        _print_pre_apply_plan(
            "inkling2mini",
            gpu_label=f"{gpu.name} ({gpu.backend}:{gpu.arch}, {gpu.vram_total_mib} MiB VRAM) | RAM {mem.ram_total_gib:.1f} GiB",
            models_root=models_root,
            defaults=[
                ("Context", f"{ctx} tokens", "flag (--ctx)" if ctx_given else "ink default"),
                ("Reserve", f"{reserve_mib} MiB", "hardware-adaptive"),
                ("Pins", f"{len(payload['pins'])} pinned files", "inkling_family manifest"),
            ],
            writes=[f"Write setup state to {save_target}"],
            mode_label="plan" if args.plan else "apply",
        )
    if args.plan:
        if args.json:
            print(json.dumps(payload, indent=2))
        return 0
    if _can_prompt(args, input_fn) and input_fn is input and not _confirm_apply(args, input_fn):
        print("Aborted (no changes written).")
        return 1
    model_state.save_model_prefs("inkling2mini", payload, out_path=save_target)
    reproduce_cmd = _format_headless_command("inkling2mini", models_root=models_root, args=args, ctx=ctx)
    print(f"Saved setup state to {save_target}")
    hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
    offer_path_option(args, hint, input_fn)
    print(f"Reproduce: {reproduce_cmd}")
    print("ready: notstrata ink")
    return 0


def _family_models_root(explicit: str | None) -> Path:
    """The engine families' models root: --models / $MODELS_ROOT / $NOTENSOR_MODELS / the saved pointer (when it is a dir),
    else their default root (the layout the q40 and ink setups do not share: their default is ./models)."""
    if explicit:
        return Path(explicit).expanduser()
    for env_k in ("MODELS_ROOT", "NOTENSOR_MODELS"):
        if os.environ.get(env_k):
            return Path(os.environ[env_k]).expanduser()
    cfg = model_state.state_dir() / "models-dir"
    if cfg.is_file():
        p = Path(cfg.read_text(encoding="utf-8").strip()).expanduser()
        if p.is_dir():
            return p
    return Path(model_state.DEFAULT_MODELS_ROOT)


def _family_path(fam: str, key: str, models_root: Path) -> Path | None:
    """The family's file under the models root: at its known place, else anywhere under the root by its own name
    (a folder sorted differently); None when it is not there."""
    rel = model_state.ENGINE_FAMILIES[fam]["paths"][key][2]
    direct = models_root / rel
    if direct.is_file():
        return direct
    if models_root.is_dir():
        for hit in sorted(models_root.rglob(Path(rel).name)):
            if hit.is_file():
                return hit
    return None


def _family_hardware() -> dict:
    """The box as the q40 setup records it - read-only probes (the same ones), best effort: a probe that fails leaves
    the block empty, never the setup."""
    try:
        cpu, mem, gpu = q4_setup.detect_cpu(), q4_setup.detect_memory(), q4_setup.detect_gpu()
        return {
            "cpu_isa": cpu.isa_class,
            "gpu_backend": gpu.backend,
            "gpu_arch": gpu.arch,
            "gpu_family": gpu.family,
            "vram_total_mib": gpu.vram_total_mib,
            "ram_total_gib": mem.ram_total_gib,
        }
    except Exception:  # noqa: BLE001 - an unknown computer is an empty block
        return {}


def _setup_engine_family(fam: str, args: argparse.Namespace, input_fn: Callable[[str], str] = input) -> int:
    """`setup glimmer15` / `setup nemochonk`: the minimal payload (the ink model) - the family's files auto-detected under
    the models root, the context, the drafter and vision switches, the KV format where the engine has one, an empty env block
    for the person's own additions, the hardware.  Nothing is downloaded or built: the launch path reads this file, and a
    missing file means the template defaults."""
    spec = model_state.ENGINE_FAMILIES[fam]
    models_root = _family_models_root(args.models)
    print(f"=== {spec['label']} ({fam}) Setup ===")
    cpu, mem, gpu, rb_ver, hip_dir = _probe_family_stack()
    hw = model_profiles.hardware_summary(cpu, mem, gpu)
    if hw:
        print(f"  Hardware : {hw.get('gpu_family') or '?'} ({hw.get('gpu_backend')}:{hw.get('gpu_arch')}, "
              f"{hw.get('vram_total_mib', 0)} MiB VRAM) | RAM {float(hw.get('ram_total_gib') or 0):.1f} GiB")
    print(f"  Engine   : {spec['engine']} under terminal/ ({spec['build_hint']}); the launch reads {fam}-setup.json")

    files: dict[str, str] = {}
    for key, (_placeholder, flag, rel) in spec["paths"].items():
        found = _family_path(fam, key, models_root)
        files[key] = str(found or (models_root / rel))
        print(f"  {'[ok]  ' if found else '[MISS]'} {flag:<11} {files[key]}")
    if not all(_family_path(fam, k, models_root) for k in spec["paths"]):
        print(f"  -> a MISS is not under {models_root}: point --models at the root that holds it, or edit the saved paths - "
              f"'notstrata {fam}' refuses a missing file")

    default_ctx = spec["variants"][""]
    # --ctx given is --ctx given (even 262144, the argparse default the q40 setups read as "not given"): ctx_given says which
    ctx = args.ctx if getattr(args, "ctx_given", False) else default_ctx
    if not (0 < ctx <= max(spec["variants"].values())):
        ceiling = "every KV cell stays in VRAM (no RAM streaming); ~128K is the ceiling on a 16 GB card" if fam == "glimmer15" \
            else "the model's trained maximum"
        print(f"error: --ctx {ctx}: {fam} takes up to {max(spec['variants'].values())} ({ceiling})")
        return 2
    drafter = args.drafter != "none"
    vision = "off" if args.vision == "off" else "cpu"        # the encoder is the CPU's (0 VRAM): --vision gpu means the same here
    kv_selected = (args.kv or model_profiles.recommend_kv_format(fam, gpu) or spec["kv_default"]) if spec["kv_formats"] else None
    reserve_mib = args.reserve_mib if args.reserve_mib != q4_setup.DEFAULT_VRAM_RESERVE_MIB else model_profiles.recommend_vram_reserve_mib(gpu)
    env = model_profiles.recommend_family_env(
        fam, cpu=cpu, gpu=gpu, mem=mem, tools_hip_dir=hip_dir, rocblas_version=rb_ver, kv_format=kv_selected,
    )
    payload: dict = {
        "schema_version": config_migrate.SCHEMA_VERSION,
        "model": fam,
        "models_root": str(models_root),
        **files,
        "context": ctx,
        "reserve_mib": reserve_mib,
        "drafter": drafter,
        "vision": vision,
        **model_profiles.model_sampling_and_thinking(fam),
        "env": env,
        "hardware": hw,
    }
    if fam == "nemochonk":
        payload["cpu_experts"] = model_profiles.recommend_cpu_experts(cpu)
    if kv_selected is not None:
        payload["kv_format"] = kv_selected
    save_target = Path(args.save) if args.save else model_state.prefs_path(fam)
    if not (args.plan and args.json):
        hw_label = (f"{hw.get('gpu_family') or '?'} ({hw.get('gpu_backend')}:{hw.get('gpu_arch')}, "
                    f"{hw.get('vram_total_mib', 0)} MiB VRAM) | RAM {float(hw.get('ram_total_gib') or 0):.1f} GiB") if hw else "unknown"
        plan_defaults = [
            ("Context", f"{ctx} tokens", "flag (--ctx)" if getattr(args, "ctx_given", False) else f"{fam} default"),
            ("Drafter", "on" if drafter else "off", "flag/default"),
            ("Vision", vision, "flag/default"),
        ]
        if "kv_format" in payload:
            plan_defaults.append(("KV", payload["kv_format"], "flag (--kv)" if args.kv else f"{fam} default"))
        _print_pre_apply_plan(
            fam,
            gpu_label=hw_label,
            models_root=models_root,
            defaults=plan_defaults,
            writes=[f"Write setup state to {save_target}"],
            mode_label="plan" if args.plan else "apply",
        )
    if args.plan:
        if args.json:
            print(json.dumps(payload, indent=2))
        return 0
    if _can_prompt(args, input_fn) and input_fn is input and not _confirm_apply(args, input_fn):
        print("Aborted (no changes written).")
        return 1
    model_state.save_model_prefs(fam, payload, out_path=save_target)
    reproduce_cmd = _format_headless_command(
        fam,
        models_root=models_root,
        args=args,
        drafter=args.drafter if args.drafter != "dflash2" else None,
        vision=args.vision,
        kv=payload.get("kv_format"),
        ctx=ctx,
    )
    print(f"Saved setup state to {save_target}")
    print(f"  context {ctx}, drafter {'on' if drafter else 'off'}, vision {vision}"
          + (f", kv {payload['kv_format']}" if "kv_format" in payload else f" ({spec['kv_note']})"))
    hint = install_path_wrapper(Path(__file__).resolve().parent.parent.parent)
    offer_path_option(args, hint, input_fn)
    print(f"Reproduce: {reproduce_cmd}")
    print(f"ready: notstrata {fam}")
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
    value_flags = {"--family", "--path", "--models", "--quant", "--engram", "--drafter", "--vision", "--kv", "--ctx",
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
            if tok.strip().lower() == "all":
                model_name = "all"
                saw_model = True
                i += 1
                continue
            try:
                model_name = model_state.normalize_model(tok)
                saw_model = True
                i += 1
                continue
            except ValueError:
                if tok.lower().startswith("glimmer15-"):
                    print("error: Muse Glimmer 1.5 keeps all KV in VRAM and has no RAM streaming - on a 16 GB card ~128K is the ceiling: "
                          "setup glimmer15 (32K) or glimmer15-128k (128K), or --ctx up to 131072", file=sys.stderr)
                    return 2
                print(f"error: unknown model '{tok}' (expected {', '.join(model_state.SUPPORTED_MODELS)})", file=sys.stderr)
                return 2
        prev_takes_value = tok in value_flags
        filtered.append(tok)
        i += 1

    ap = argparse.ArgumentParser(prog="notstrata setup", description="Per-model setup for NoTensorStrata")
    # --path (the owner, 10.12.: "./setup.sh --interactive --offline --path <dir>" should just work) is the
    # spoken alias of --models and lands in the same place: a flag never dialogues, the folder browser only
    # opens when neither flag is given.
    ap.add_argument("--family", default=None,
                    help="Model family selector (same values as the positional model name, e.g. q40, glimmer15, nemochonk)")
    ap.add_argument("--path", "--models", dest="models", default=None, help="Models root directory")
    ap.add_argument("--quant", default=None, help="Quant tag (e.g. iq3_xxs, gsq3xxs)")
    ap.add_argument("--engram", default="auto", choices=("auto", "bundled", "q8", "bf16"),
                    help="The n-gram table: auto (the quant's own), bundled (comes with the model), or a separate q8 / bf16 table "
                         "- an existing one anywhere under the models folder is used")
    ap.add_argument("--drafter", default="dflash2", choices=("dflash2", "dflash2-q8", "mtp", "both", "none"),
                    help="Speculative drafter choice (default: dflash2)")
    ap.add_argument("--vision", default="gpu", choices=("cpu", "gpu", "off"),
                    help="Vision encoder placement (default: gpu - on the card while a picture or a video is read, the CPU otherwise)")
    ap.add_argument("--kv", default=None,
                    help="KV cache format (default: nvfp4 recommended on RDNA1/2/3/CUDA, fp8 on RDNA4). "
                         "nvfp4 cuts host KV RAM ~3.5x and is fastest on decode; int8 halves fp16; "
                         "q4_0 is rotated 4-bit; k8v4 int8 K with rotated q4_0 V; fp16 restores exact cache. "
                         "glimmer15: fp16 | q8_0 | q5_0 | q4_0; nemochonk: none (its engine default)")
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
    ap.add_argument("--skip-migrate", action="store_true",
                    help="Defer automatic backup-safe migration of legacy/pre-v2 setup configs")
    ap.add_argument("--save", default=None, help="Override setup state output JSON path")
    ap.add_argument("--add-path", action="store_true",
                    help="Put ~/.local/bin on PATH for good (append the export line to your shell rc; "
                         "default on non-interactive setup unless --no-path is passed)")
    ap.add_argument("--no-path", action="store_true",
                    help="Do not edit your shell rc to add ~/.local/bin to PATH")
    args = ap.parse_args(filtered)
    if not args.no_path and not args.interactive and not args.plan:
        args.add_path = True
    args.ctx_given = any(t == "--ctx" or t.startswith("--ctx=") for t in filtered)
    if args.family is not None:
        if args.family.strip().lower() == "all":
            fam_norm = "all"
        else:
            try:
                fam_norm = model_state.normalize_model(args.family)
            except ValueError:
                print(f"error: unknown family '{args.family}' (expected {', '.join(model_state.SUPPORTED_MODELS)}, all)", file=sys.stderr)
                return 2
        if saw_model and fam_norm != model_name:
            print(f"error: conflicting model '{model_name}' and --family '{args.family}'", file=sys.stderr)
            return 2
        model_name = fam_norm

    # --kv's accepted words are the model's own (checked here, not by argparse: the engine families' are not q40's)
    if args.kv is not None and model_name != "all":
        fam_spec = model_state.ENGINE_FAMILIES.get(model_name)
        allowed = fam_spec["kv_formats"] if fam_spec is not None else q4_setup.KV_FORMATS
        if fam_spec is not None and not allowed:
            ap.error(f"--kv {args.kv}: {model_name} takes no --kv ({fam_spec['kv_note']})")
        if args.kv not in allowed:
            ap.error(f"--kv {args.kv}: {model_name} takes {', '.join(allowed)}")

    can_prompt = _can_prompt(args, input_fn)
    if args.interactive and not can_prompt and not args.json:
        reason = "--yes" if getattr(args, "yes", False) else "non-TTY stdin"
        print(f"  [non-interactive] {reason} detected - using detected defaults without prompting")

    if not args.plan:
        _migrate_existing_install(
            model_state.state_dir(),
            Path(__file__).resolve().parents[1] / "tools" / "hip",
            yes=bool(getattr(args, "yes", False)),
            can_prompt=can_prompt,
            input_fn=input_fn,
            skip_migrate=bool(getattr(args, "skip_migrate", False)),
            quiet=bool(args.json),
        )

    if model_name == "all":
        print("=== All-Model Hardware-Adaptive Setup (q40, q38, ink, glimmer15, nemochonk) ===")
        results: list[tuple[str, int]] = []
        sub_base = argparse.Namespace(**vars(args))
        sub_base.save = None
        sub_base.yes = True
        sub_base.interactive = False
        sub_base.ctx_given = False
        for fam, fn in (
            ("q40", lambda ns: _setup_q40(ns, input_fn=input_fn)),
            ("q38", lambda ns: _setup_q38(ns, input_fn=input_fn)),
            ("inkling2mini", lambda ns: _setup_ink(ns, input_fn=input_fn)),
            ("glimmer15", lambda ns: _setup_engine_family("glimmer15", ns, input_fn=input_fn)),
            ("nemochonk", lambda ns: _setup_engine_family("nemochonk", ns, input_fn=input_fn)),
        ):
            print(f"\n--- [{fam}] ---")
            ns = argparse.Namespace(**vars(sub_base))
            if fam in model_state.ENGINE_FAMILIES:
                ns.kv = None
            try:
                rc = fn(ns)
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] {fam} setup skipped ({exc})")
                rc = 1
            results.append((fam, rc))
        print("\n=== Setup Summary ===")
        for fam, rc in results:
            tag = "ok" if rc == 0 else f"warn(rc={rc})"
            print(f"  [{tag:<10}] {fam} -> {model_state.prefs_path(fam)}")
        return 0 if any(rc == 0 for _, rc in results) else 1

    if model_name == "q40":
        return _setup_q40(args, input_fn=input_fn)
    if model_name == "q38":
        return _setup_q38(args, input_fn=input_fn)
    if model_name == "inkling2mini":
        return _setup_ink(args, input_fn=input_fn)
    return _setup_engine_family(model_name, args, input_fn=input_fn)


if __name__ == "__main__":
    raise SystemExit(main())
