"""Idempotent local artifact DAG runner for NoTensorStrata model preparation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from strata_control import atomic
from strata_control.manifests.schema import ArtifactStep


class ArtifactError(RuntimeError):
    """Raised when a local model conversion/packing step fails."""


def _stamp_path(step: ArtifactStep, family_dir: Path) -> Path:
    return family_dir / "strata" / f".artifact-{step.id}.done"


def _inputs_signature(inputs: tuple[str, ...], resolved: dict[str, Path]) -> list[dict]:
    sig: list[dict] = []
    for key in inputs:
        p = resolved[key]
        st = p.stat()
        sig.append({"key": key, "path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    return sig


def step_is_done(step: ArtifactStep, family_dir: Path, resolved: dict[str, Path]) -> bool:
    """True when all declared outputs/check_paths exist and match input stamp (if present)."""
    out_paths = [family_dir / p for p in (*step.outputs, *step.check_paths)]
    if not out_paths or not all(p.exists() and (p.is_dir() or p.stat().st_size > 0) for p in out_paths):
        return False
    stamp = _stamp_path(step, family_dir)
    if not stamp.is_file():
        # Outputs may have been built manually beforehand — accept non-empty existing artifacts cleanly.
        return True
    try:
        recorded = json.loads(stamp.read_text(encoding="utf-8"))
        return recorded.get("inputs") == _inputs_signature(step.inputs, resolved)
    except (OSError, ValueError, KeyError):
        return True


def _write_step_stamp(step: ArtifactStep, family_dir: Path, resolved: dict[str, Path]) -> None:
    stamp = _stamp_path(step, family_dir)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    tmp = stamp.with_suffix(".done.tmp")
    tmp.write_text(json.dumps({"id": step.id, "inputs": _inputs_signature(step.inputs, resolved)}), encoding="utf-8")
    atomic.replace(tmp, stamp)


def run_artifact_steps(
    steps: list[ArtifactStep],
    family_dir: Path,
    terminal_dir: Path,
    variables: dict[str, str],
    resolved_inputs: dict[str, Path],
    *,
    python_exe: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Execute artifact build steps in order, skipping already-ready outputs unless `force=True`."""
    py = python_exe or sys.executable
    executed: list[str] = []
    env = dict(os.environ)
    # Locate bundled gguf-py if available so iq_pack / qwen4_split_gguf work cleanly offline
    gguf_candidates = (
        terminal_dir / "qwen38-flash-next" / "_deps" / "strata_llamacpp-src" / "gguf-py",
        terminal_dir.parent / "engine" / "third_party" / "strata-gguf-py",
    )
    if not env.get("STRATA_GGUF_PY"):
        for cand in gguf_candidates:
            if cand.is_dir():
                env["STRATA_GGUF_PY"] = str(cand)
                break

    fmt = dict(variables)
    for k, p in resolved_inputs.items():
        fmt[k] = str(p)
    fmt["family_dir"] = str(family_dir)
    fmt["terminal_dir"] = str(terminal_dir)

    for step in steps:
        # the done check FIRST (the outputs-first rule, 11.12.): a step whose outputs are all present has no
        # work left, so its inputs are never demanded - a finished install must not ask for the shard its
        # pack was built from.  A stamp whose recorded input went away reads as done (the signature check
        # tolerates the missing file), which is exactly what an outputs-first run wants.
        if not force and step_is_done(step, family_dir, resolved_inputs):
            log(f"  [ok] artifact {step.id} already present ({step.outputs[0]})")
            continue

        for inp in step.inputs:
            if inp not in resolved_inputs and inp not in fmt:
                raise ArtifactError(f"artifact step {step.id!r} missing required input {inp!r}")

        if step.kind == "copy_file":
            src = Path(step.runner.format(**fmt))
            dst = family_dir / step.outputs[0].format(**fmt)
            if not src.is_file():
                raise ArtifactError(f"artifact step {step.id!r}: source missing: {src}")
            if dry_run:
                log(f"  [plan] copy {src} -> {dst}")
                executed.append(step.id)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            _write_step_stamp(step, family_dir, resolved_inputs)
            executed.append(step.id)
            log(f"  [ok] artifact {step.id} -> {step.outputs[0]}")
            continue

        script_path = terminal_dir / step.runner
        if not script_path.is_file():
            raise ArtifactError(f"artifact step {step.id!r}: runner not found: {script_path}")
        cmd = [py, str(script_path), *[a.format(**fmt) for a in step.args]]
        if dry_run:
            log("  [plan] " + " ".join(cmd))
            executed.append(step.id)
            continue

        log(f"  [build] artifact {step.id} ...")
        for out_rel in step.outputs:
            (family_dir / out_rel.format(**fmt)).parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(cmd, env=env, cwd=str(terminal_dir.parent), check=False)
        if res.returncode != 0:
            raise ArtifactError(f"artifact step {step.id!r} failed with exit code {res.returncode}: {' '.join(cmd)}")
        _write_step_stamp(step, family_dir, resolved_inputs)
        executed.append(step.id)
        log(f"  [ok] artifact {step.id} ready")

    return executed

