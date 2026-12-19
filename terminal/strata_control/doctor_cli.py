"""Per-model `notstrata doctor [<model>]` inspection with actionable `next:` command."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from strata_control import model_state, rocm_check
from strata_control.manifests import q40 as q40_manifest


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


def _binary_has(path: Path, needle: bytes, chunk: int = 1 << 20) -> bool:
    """Whether a built binary carries a marker string (VIDEO_PAIR1, native_video) - the doctor's grep -aq in
    Python.  The tail keeps a needle straddling the chunk boundary from being missed."""
    tail = b""
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    return False
                if needle in tail + b:
                    return True
                tail = b[-(len(needle) - 1):] if len(needle) > 1 else b""
    except OSError:
        return False


def _check_shared_runtime(repo_root: Path, terminal_dir: Path) -> tuple[list[str], list[str], int]:
    lines: list[str] = []
    next_cmds: list[str] = []
    failures = 0

    lines.append("rocm / hip:")
    from strata_control import config_migrate, therock
    tr_stack = therock.discover_therock()
    rc = rocm_check.inspect_rocm(probe_rocminfo=False)
    if tr_stack is not None and tr_stack.kind != "system-rocm":
        ver = tr_stack.rocblas_version or "unknown"
        lines.append(f"  [ok] hermetic TheRock stack: {tr_stack.root} (rocBLAS {ver})")
    elif rc["runtime_ok"] and rc["build_ok"]:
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
    for shim_warn in config_migrate.check_stale_shims(repo_root):
        lines.append(f"  [warn] {shim_warn}")

    lines.append("host memory:")
    hp = _read_nr_hugepages()
    if hp >= 15951:
        lines.append(f"  [ok] vm.nr_hugepages={hp} (covers 31 GiB Flash-Next and 13.2 GiB Qwen4 arenas)")
    elif hp >= 6761:
        lines.append(f"  [warn] vm.nr_hugepages={hp} (covers Qwen4 13.2 GiB arena; Flash-Next needs 15951)")
    else:
        lines.append(f"  [warn] vm.nr_hugepages={hp} (no hugepage pool — run: notstrata ram reserve)")
    try:
        sw = int(Path("/proc/sys/vm/swappiness").read_text(encoding="utf-8").strip())
        if sw <= 60:
            lines.append(f"  [ok] vm.swappiness={sw}")
        else:
            lines.append(f"  [warn] vm.swappiness={sw} - with zram it churns the engine's pageable memory "
                         f"(60 measured better on this box)")
    except (OSError, ValueError):
        pass

    # the rocBLAS table resolved dynamically against the active TheRock/ROCm stack (prefers V2 5.10.0)
    hip_dir = terminal_dir / "tools" / "hip"
    tbl, tbl_mode = therock.resolve_rocblas_tuning(
        hip_dir, "gfx1030", geometry="q4_lite",
        rocblas_version=(tr_stack.rocblas_version if tr_stack else None),
    )
    if tbl and tbl_mode == "exact":
        lines.append(f"  [ok] rocBLAS table {tbl}")
    elif tbl and tbl_mode == "dir-auto-missing":
        lines.append(f"  [warn] no exact rocBLAS table for {tr_stack.rocblas_version if tr_stack else '?'} in {hip_dir} (engine will auto-scan/use defaults)")
    elif tbl:
        lines.append(f"  [ok] rocBLAS tuning dir {tbl} (auto-scan)")

    lines.append("config migration:")
    mig_reports = config_migrate.scan_state_dir(tools_hip_dir=hip_dir, apply=False)
    mig_pending = sum(len(r.changes) for r in mig_reports)
    mig_recs = sum(len(r.recommendations) for r in mig_reports)
    if not mig_reports:
        lines.append("  [ok] no saved configs to migrate")
    elif mig_pending > 0:
        lines.append(f"  [warn] {mig_pending} config migration(s) pending — run: notstrata migrate --apply")
        for r in mig_reports:
            for c in r.changes:
                lines.append(f"         {Path(r.path).name}: {c.field} ({c.old!r} -> {c.new!r})")
        next_cmds.append("notstrata migrate --apply")
    else:
        suffix = f" ({mig_recs} recommendation(s); see: notstrata migrate --check)" if mig_recs else ""
        lines.append(f"  [ok] all {len(mig_reports)} saved config file(s) at schema v{config_migrate.SCHEMA_VERSION}{suffix}")

    vis = terminal_dir / "build-vision" / "bin" / "strata-vision"
    if vis.is_file() and os.access(vis, os.X_OK):
        lines.append(f"  [ok] vision helper: {vis}")
    else:
        lines.append(f"  [warn] vision helper not built ({vis}) — run: notstrata build-vision")

    # video (the retired doctor's section, ported with it): the decode tools, the reader's temporal-pair mark and
    # the engine's native_video marker.  A binary that is not built is "unknown", never a failure of the doctor's
    # own: frames (v1) run without any of the three.
    lines.append("video:")
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        lines.append("  [ok] ffmpeg + ffprobe present")
    else:
        lines.append("  [MISS] ffmpeg/ffprobe missing - video input needs them (Arch: pacman -S ffmpeg)")
        failures += 1
    if vis.is_file() and os.access(vis, os.X_OK):
        if _binary_has(vis, b"VIDEO_PAIR1"):
            lines.append(f"  [ok] native video reader: VIDEO_PAIR1 ({vis})")
        else:
            lines.append(f"  [warn] native video reader: not in this build ({vis})")
    else:
        lines.append(f"  [warn] native video reader: unknown ({vis} not built - run: notstrata build-vision)")
    for eng in (terminal_dir / "qwen38-flash-next" / "strata", terminal_dir / "qwen4_lite" / "strata"):
        if eng.is_file() and os.access(eng, os.X_OK):
            if _binary_has(eng, b"native_video"):
                lines.append(f"  [ok] native video engine: INFO native_video ({eng})")
            else:
                lines.append(f"  [warn] native video engine: not in this build ({eng})")
        else:
            lines.append(f"  [warn] native video engine: unknown ({eng} missing)")

    lines.append("ledger:")
    hw = repo_root / "hardware"
    if not hw.is_dir():
        lines.append("  [ok] no hardware ledger in this tree (release-authored; nothing to check)")
    elif (hw / "wordlist.txt").is_file():
        lines.append("  [ok] hardware/wordlist.txt")
    else:
        lines.append("  [MISS] hardware/wordlist.txt missing")
        failures += 1
    return lines, next_cmds, failures


def _q40_pieces(fam: Path, prefs: dict | None) -> tuple[list[str], int]:
    """What the chosen quant's shard holds (trunk, the MTP block in-file, the n-gram table), whether each drafter that is
    built fits that model, where the MTP runtime came from and which n-gram table the `notstrata q40` launch reads (the
    owner, 08.12.: 'there must be automatic checks if a model shard contains multiple pieces. and if yes, then these must
    be satisfied [by] the doctor and setup process').  Every problem the inspection names counts."""
    try:
        from strata_control import pieces
    except ImportError:
        return [], 0
    tag = (prefs or {}).get("quant_tag") or q40_manifest.QWEN4_MANIFEST.default_quant
    qspec = q40_manifest.QWEN4_QUANTS.get(tag)
    if qspec is None:
        return [f"  [warn] the setup state names quant {tag}, which this build does not list"], 0
    out: list[str] = []
    failures = 0
    shard1 = fam / q40_manifest.QWEN4_FILES[qspec.file_ids[0]].local_rel
    if not shard1.is_file():
        # not at the layout's place: anywhere else under the family folder, said so (the layout keeps every install the same)
        elsewhere = sorted(p for p in fam.rglob(shard1.name) if p.is_file()) if fam.is_dir() else []
        if not elsewhere:
            return [f"  [MISS] the chosen quant's shard is neither at {shard1} nor anywhere under {fam} (run: notstrata setup q40)"], 1
        shard1 = elsewhere[0]
        out.append(f"  [warn] the chosen quant's shard is at {shard1}, not at the layout's place "
                   f"{fam / q40_manifest.QWEN4_FILES[qspec.file_ids[0]].local_rel}")
    table, table_line, table_fail = _q40_table(fam, prefs, pieces)
    failures += table_fail
    quant = pieces.inspect_quant([shard1] + ([table] if table is not None else []))
    out.append("  the chosen quant's shard holds:")
    holds = quant.summary_lines()
    out += ["    " + line.strip() for line in holds]
    failures += sum(1 for line in holds if line.strip().startswith("problem:"))     # the table's width among them
    if table_line is not None:
        out.append("    " + table_line)
    trunk = next((s for s in quant.shards if s.trunk_blocks), None)
    if trunk is not None:
        strata = fam / "strata"
        rt = strata / "mtp-q4-rt"
        cfg = fam / "DFlash2-HF" / "config.json"
        packs = sorted(strata.glob("dflash2*.pack")) if strata.is_dir() else []
        if not rt.is_dir() and not packs and not cfg.is_file():
            out.append("    drafters: none built yet")
        if rt.is_dir():                                   # a dir without dense.txt: said as unknown, never skipped
            for kind, fits, why in pieces.drafter_fits(trunk, mtp_rt_dir=rt):
                out.append(f"    {_mark(fits)} drafter {kind} ({rt.name}): {why}")
                failures += fits is False
        for path in ([cfg] if cfg.is_file() else []) + packs:
            for kind, fits, why in pieces.drafter_fits(trunk, dflash2_cfg=path):
                out.append(f"    {_mark(fits)} drafter {kind} ({path.name}): {why}")
                failures += fits is False
        for path in sorted(fam.glob("mtp-*.gguf")):
            try:
                m = pieces.inspect_shard(path)
            except (ValueError, OSError) as e:
                out.append(f"    [warn] drafter mtp ({path.name}): not readable ({e})")
                continue
            for kind, fits, why in pieces.drafter_fits(trunk, mtp_file=m):
                out.append(f"    {_mark(fits)} drafter {kind} ({path.name}): {why}")
                failures += fits is False
        source = rt / "source.txt"
        if source.is_file():
            said = source.read_text(encoding="utf-8").splitlines()
            out.append(f"    the MTP runtime: built from {Path(said[0]).name} - {said[1] if len(said) > 1 else ''}".rstrip())
        elif rt.is_dir():                              # a runtime that was never built: no provenance to warn about
            out.append("    [warn] the MTP runtime: built before provenance was recorded (no source.txt) - "
                       "rerun setup with --drafter mtp to record the source")
    return out, int(failures)


def _mark(fits: bool | None) -> str:
    return "[ok]" if fits else ("[MISS]" if fits is False else "[warn]")


def _q40_table(fam: Path, prefs: dict | None, pieces) -> tuple[Path | None, str | None, int]:
    """The n-gram table the `notstrata q40` launch reads, judged by its content: the one the setup linked
    (q40-setup.json .engram), else what the launch finds by its own search beside the model.  -> (the file, the line, the
    failures); (None, None, 0) when there is nothing to judge - the inspection then names a shard without a table itself."""
    link = (prefs or {}).get("engram") or {}
    seen: set[Path] = set()
    candidates: list[tuple[Path, str]] = []
    if link.get("path"):
        candidates.append((Path(link["path"]), f"linked by the setup ({link.get('choice')})"))
        seen.add(Path(link["path"]).resolve())
    # beside the quant in engram/, or flat in the family folder (strata_control/layout.py: every download by its own name)
    for pattern in ("*-Q8_0.pdl.gguf_file", "*-Q8_0.gguf_file", "*ngram*", "*engram*"):
        for base in (fam / "engram", fam):
            for p in sorted(base.glob(pattern)) if base.is_dir() else []:
                if p.is_file() and p.resolve() not in seen:
                    seen.add(p.resolve())
                    candidates.append((p, "found beside the model; not linked yet - notstrata setup q40 links it"))
    miss: str | None = None
    for path, how in candidates:
        if not path.is_file():
            return None, f"[MISS] the n-gram table the setup linked is gone: {path} (run: notstrata setup q40)", 1
        ok, why = pieces.engram_table_ok(path)
        if ok:
            return path, f"[ok] the n-gram table the launch reads ({how}): {path}", 0
        miss = f"[MISS] the n-gram table {path} - {why}"
    return None, miss, 1 if miss else 0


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
        eng = terminal_dir / "qwen4_lite" / "strata"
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

        conn = ((scan_data or {}).get("connectors") or [{}])[0].get("path")
        if conn:
            lines.append(f"  [ok] connector: {conn}")
        else:
            lines.append("  [warn] no connector (vision disabled)")

        piece_lines, piece_failures = _q40_pieces(fam, prefs)
        lines.extend(piece_lines)
        failures += piece_failures

    elif norm == "q38":
        eng = terminal_dir / "qwen38-flash-next" / "strata"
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
        ink_up = terminal_dir / "qwen38-flash-next" / "src" / "inkling2" / "strata-inkling"
        eng = terminal_dir / "qwen38-flash-next" / "strata"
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
