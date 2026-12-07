"""Per-model `notstrata doctor [<model>]` inspection with actionable `next:` command."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from strata_control import model_state, rocm_check


def _scan_models_json(terminal_dir: Path, models_root: Path) -> dict[str, Any] | None:
    scanner = terminal_dir / "bin" / "shard_scan.py"
    if not scanner.is_file():
        return None
    env = dict(os.environ)
    env["MODELS_ROOT"] = str(models_root)
    proc = subprocess.run(
        [sys.executable, str(scanner), "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None


def _read_nr_hugepages() -> int:
    try:
        return int(Path("/proc/sys/vm/nr_hugepages").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _check_shared_runtime(repo_root: Path, terminal_dir: Path) -> tuple[list[str], list[str], int]:
    lines: list[str] = []
    next_cmds: list[str] = []
    failures = 0

    lines.append("rocm / hip:")
    rc = rocm_check.inspect_rocm(probe_rocminfo=False)
    if rc["runtime_ok"] and rc["build_ok"]:
        lines.append("  [ok] ROCm / HIP runtime and build packages present")
    else:
        failures += 1
        miss = rc["missing_runtime"] + rc["missing_build"]
        lines.append(f"  [MISS] ROCm/HIP incomplete ({', '.join(miss)})")
        if rc["install_hint_build"]:
            lines.append(f"         install ({rc['distro_family']}): {rc['install_hint_build']}")
        next_cmds.append("./setup.sh --check")

    wrapper = Path.home() / ".local" / "bin" / "notstrata"
    if wrapper.is_file() and str(wrapper.parent) in os.environ.get("PATH", "").split(os.pathsep):
        lines.append("  [ok] notstrata on PATH (~/.local/bin/notstrata)")
    elif wrapper.is_file():
        lines.append("  [warn] the notstrata wrapper exists but ~/.local/bin is off PATH")
        lines.append("         add it once:  export PATH=\"$HOME/.local/bin:$PATH\"")
    else:
        lines.append("  [warn] the notstrata wrapper is not installed - run ./setup.sh (or any notstrata setup <model>)")
        next_cmds.append("./setup.sh")

    lines.append("host memory:")
    hp = _read_nr_hugepages()
    if hp >= 15951:
        lines.append(f"  [ok] vm.nr_hugepages={hp} (covers 31 GiB Flash-Next and 13.2 GiB Qwen4 arenas)")
    elif hp >= 6761:
        lines.append(f"  [warn] vm.nr_hugepages={hp} (covers Qwen4 13.2 GiB arena; Flash-Next needs 15951)")
    else:
        lines.append(f"  [warn] vm.nr_hugepages={hp} (no hugepage pool — run: notstrata ram reserve)")

    vis = terminal_dir / "build-vision" / "bin" / "strata-vision"
    if vis.is_file() and os.access(vis, os.X_OK):
        lines.append(f"  [ok] vision helper: {vis}")
    else:
        lines.append(f"  [warn] vision helper not built ({vis}) — run: notstrata build-vision")
    return lines, next_cmds, failures


def inspect_model(
    model: str,
    models_root: Path,
    terminal_dir: Path,
    repo_root: Path,
    *,
    scan_data: dict[str, Any] | None = None,
) -> tuple[list[str], list[str], int]:
    """Inspect one model's binaries, state file, shards, and artifacts without cross-talk."""
    norm = model_state.normalize_model(model)
    lines: list[str] = [f"model [{norm}]:"]
    next_cmds: list[str] = []
    failures = 0

    if scan_data is None and models_root.is_dir():
        scan_data = _scan_models_json(terminal_dir, models_root)

    if norm == "q40":
        eng = terminal_dir / "build-x3d-q4" / "strata"
        if eng.is_file() and os.access(eng, os.X_OK):
            lines.append(f"  [ok] engine: {eng}")
        else:
            lines.append(f"  [MISS] q4_lite engine missing: {eng} — run: notstrata build-q4")
            next_cmds.append("notstrata build-q4")
            failures += 1

        prefs = model_state.load_model_prefs("q40")
        pfile = model_state.prefs_path("q40")
        if prefs:
            lines.append(f"  [ok] setup state: {pfile} (quant={prefs.get('quant_tag')}, drafter={prefs.get('drafter')}, ctx={prefs.get('context')})")
        else:
            lines.append(f"  [warn] setup state missing: {pfile} (run: notstrata setup q40)")

        fam = models_root / "qwen4-35b-a3b"
        packs = sorted((fam / "strata").glob("pack-*")) if (fam / "strata").is_dir() else []
        ok_pack = any((p / "native_experts.txt").is_file() and (p / "tokenizer").is_dir() for p in packs)
        if ok_pack:
            lines.append(f"  [ok] expert pack(s): {', '.join(p.name for p in packs)}")
        else:
            lines.append(f"  [MISS] Qwen4 artifacts missing under {fam / 'strata'}")
            next_cmds.append("notstrata setup q40")
            failures += 1

        has_df2 = bool(fam.is_dir() and list((fam / "strata").glob("dflash2*.pack")))
        has_mtp = (fam / "strata" / "mtp-q4-rt" / "dense.txt").is_file()
        if has_df2 or has_mtp:
            found_dr = []
            if has_df2:
                found_dr.append("dflash2")
            if has_mtp:
                found_dr.append("mtp-q4-rt")
            lines.append(f"  [ok] drafter(s): {', '.join(found_dr)}")
        else:
            lines.append("  [MISS] no Qwen4 drafter pack (dflash2 or mtp-q4-rt)")
            next_cmds.append("notstrata setup q40")
            failures += 1

    elif norm == "q38":
        eng = terminal_dir / "build-x3d" / "strata"
        if eng.is_file() and os.access(eng, os.X_OK):
            lines.append(f"  [ok] engine: {eng}")
        else:
            lines.append(f"  [MISS] engine missing: {eng} — run: notstrata build")
            next_cmds.append("notstrata build")
            failures += 1

        prefs = model_state.load_model_prefs("q38")
        pfile = model_state.prefs_path("q38")
        if prefs:
            lines.append(f"  [ok] setup state: {pfile} (ctx={prefs.get('context')}, vision={prefs.get('vision')})")
        else:
            lines.append(f"  [warn] setup state missing: {pfile} (run: notstrata setup q38)")

        # the pack lives at the REPO ROOT (pack -> the pack store), not under terminal/ - the launcher's
        # ./pack/<name> args resolve against the repo root, and so must this check
        pack_ok = (terminal_dir.parent / "pack" / "qwen38fn-ud31" / "native_experts.txt").is_file()
        if pack_ok:
            lines.append("  [ok] pack/qwen38fn-ud31 present")
        else:
            lines.append("  [MISS] pack/qwen38fn-ud31 missing — run: notstrata pack")
            next_cmds.append("notstrata pack")
            failures += 1

        cands = [
            c for c in (scan_data or {}).get("candidates", [])
            if c.get("complete") and c.get("serves_experts") and "flash" in (c.get("model_name") or "").lower()
        ]
        if cands:
            lines.append(f"  [ok] Flash-Next candidate: {cands[0]['dir']}")
            entry = cands[0].get("entry") or ""
            s2 = entry.replace("-00001-of-", "-00002-of-")
            if s2 != entry and Path(s2).is_file():
                sz = Path(s2).stat().st_size
                if sz == 37_620_524_512:
                    lines.append("  [ok] shard 2 is homogenized re-quant (37,620,524,512 B)")
                else:
                    lines.append(f"  [MISS] shard 2 is {sz} B (expected 37,620,524,512 B homogenized re-quant)")
                    failures += 1
        else:
            lines.append(f"  [MISS] no complete Flash-Next candidate under {models_root}")
            next_cmds.append("notstrata models")
            failures += 1

    elif norm == "ink":
        ink_up = terminal_dir / "build-x3d" / "src" / "inkling2" / "strata-inkling"
        eng = terminal_dir / "build-x3d" / "strata"
        if (ink_up.is_file() and os.access(ink_up, os.X_OK)) or (eng.is_file() and os.access(eng, os.X_OK)):
            lines.append(f"  [ok] ink engine: {ink_up if ink_up.is_file() else eng}")
        else:
            lines.append("  [MISS] ink engine missing — run: notstrata build")
            next_cmds.append("notstrata build")
            failures += 1

        prefs = model_state.load_model_prefs("ink")
        pfile = model_state.prefs_path("ink")
        if prefs:
            lines.append(f"  [ok] setup state: {pfile}")
        else:
            lines.append(f"  [warn] setup state missing: {pfile} (run: notstrata setup ink)")

        cands = [
            c for c in (scan_data or {}).get("candidates", [])
            if c.get("complete") and c.get("serves_experts") and str(c.get("arch", "")).startswith("inkling2")
        ]
        if cands:
            lines.append(f"  [ok] Inkling-2-Mini candidate: {cands[0]['dir']}")
        else:
            lines.append(f"  [warn] no Inkling-2-Mini candidate under {models_root} (optional)")

    if not next_cmds:
        next_cmds.append(f"notstrata {norm}")
    return lines, next_cmds, failures


def run_doctor(
    *,
    models_root: Path,
    terminal_dir: Path,
    repo_root: Path,
    model: str | None = None,
) -> tuple[str, int]:
    """Run shared + model-scoped checks and emit single actionable `next:` line."""
    all_lines: list[str] = [f"models root: {models_root}"]
    next_queue: list[str] = []
    failures = 0

    shared_lines, shared_next, shared_fail = _check_shared_runtime(repo_root, terminal_dir)
    all_lines.extend(shared_lines)
    next_queue.extend(shared_next)
    failures += shared_fail

    scan_data = _scan_models_json(terminal_dir, models_root) if models_root.is_dir() else None
    targets = [model_state.normalize_model(model)] if model else list(model_state.SUPPORTED_MODELS)
    for m in targets:
        ml, mn, mf = inspect_model(m, models_root, terminal_dir, repo_root, scan_data=scan_data)
        all_lines.extend(ml)
        if mf > 0:
            next_queue.extend(mn)
            failures += mf

    suggested_next = next_queue[0] if next_queue else (f"notstrata {targets[0]}" if len(targets) == 1 else "notstrata q40")
    all_lines.append("")
    all_lines.append(f"next: {suggested_next}")
    return "\n".join(all_lines), (1 if failures > 0 else 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-model readiness check for NoTensorStrata")
    ap.add_argument("--models", required=True, type=Path)
    ap.add_argument("--model", default=None, help="Model to check (q40, q38, ink); omit for all")
    ap.add_argument("--repo-root", default=None, type=Path)
    args = ap.parse_args(argv)

    terminal_dir = Path(__file__).resolve().parents[1]
    repo_root = args.repo_root or terminal_dir.parent
    try:
        report, rc = run_doctor(
            models_root=args.models.expanduser(),
            terminal_dir=terminal_dir,
            repo_root=repo_root,
            model=args.model,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
