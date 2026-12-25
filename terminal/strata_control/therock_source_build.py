"""Cross-platform minimal TheRock (ROCm/TheRock) source builder & parity verifier.

Configures and builds the stripped Strata-only ROCm distribution (`base`, `compiler`,
`core-runtime`, `hip-runtime`, `rocBLAS`, `hipBLAS`, plus Linux `rocprofv3`) identically
for Linux and Windows targeting RDNA1 + RDNA2 (`gfx1010..gfx1012;gfx1030..gfx1032`).
Supports incremental subproject rebuilds (`--subproject hip-clr|rocr-runtime|rocBLAS`),
SHA-256-pinned patch verification/application (`--verify-patches` / `--apply-patches`),
and clean dist staging (`--stage-dist`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from strata_control import therock

STRATA_RDNA12_TARGETS = ("gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032")
STRATA_BUNDLE_NAME = "rdna12-dgpu"

_OPERATOR_PATH_RE = re.compile(
    r"(?:/home/|/mnt/|/run/media/)[A-Za-z0-9_.-]+|[A-Za-z]:\\{1,2}Users\\",
    re.IGNORECASE,
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _norm_path(p: Path | str) -> str:
    return str(p).replace("\\", "/")


def find_repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for cand in (here, *here.parents):
        if (cand / "therock.lock.json").is_file():
            return cand
    return Path(__file__).resolve().parents[2]


def load_therock_patch_specs(repo_root: Path) -> list[dict[str, str]]:
    """Read `source.patches` from `<repo_root>/therock.lock.json` (empty list if absent)."""
    lock_path = repo_root / "therock.lock.json"
    if not lock_path.is_file():
        return []
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    raw = data.get("source", {}).get("patches", [])
    if not isinstance(raw, list):
        raise ValueError("therock.lock.json source.patches must be a list")
    specs: list[dict[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"therock.lock.json source.patches entry must be an object: {entry!r}")
        specs.append({
            "path": str(entry.get("path", "")),
            "target_repo": str(entry.get("target_repo", "")),
            "sha256": str(entry.get("sha256", "")).lower(),
            "reason": str(entry.get("reason", "")),
        })
    return specs


def verify_therock_patches(repo_root: Path) -> list[str]:
    """Validate pinned TheRock patch entries, LF line endings, operator-path hygiene, and SHA-256."""
    issues: list[str] = []
    lock_path = repo_root / "therock.lock.json"
    if not lock_path.is_file():
        return [f"missing lockfile: {lock_path}"]
    try:
        specs = load_therock_patch_specs(repo_root)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [f"failed to load source.patches from {lock_path}: {exc}"]

    for idx, spec in enumerate(specs):
        rel = spec["path"]
        target_repo = spec["target_repo"]
        expected_sha = spec["sha256"]
        if not rel:
            issues.append(f"source.patches[{idx}] missing 'path'")
            continue
        if not target_repo:
            issues.append(f"source.patches[{idx}] ({rel}) missing 'target_repo'")
        if not _SHA256_RE.match(expected_sha):
            issues.append(f"source.patches[{idx}] ({rel}) invalid sha256: {expected_sha!r}")
        patch_path = repo_root / rel
        if not patch_path.is_file():
            issues.append(f"missing patch file: {rel}")
            continue
        data = patch_path.read_bytes()
        if not data:
            issues.append(f"empty patch file: {rel}")
            continue
        if b"\r" in data:
            issues.append(f"patch file contains CRLF/CR bytes (must be LF-only): {rel}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            issues.append(f"patch file is not valid UTF-8 ({rel}): {exc}")
            continue
        hits = sorted(set(_OPERATOR_PATH_RE.findall(text)))
        if hits:
            issues.append(f"patch file contains operator-specific paths ({rel}): {', '.join(hits)}")
        actual_sha = hashlib.sha256(data).hexdigest()
        if _SHA256_RE.match(expected_sha) and actual_sha != expected_sha:
            issues.append(f"patch sha256 mismatch ({rel}): expected {expected_sha}, got {actual_sha}")

    return issues


def apply_therock_patches(
    source_dir: Path,
    repo_root: Path,
    *,
    check_only: bool = False,
) -> list[str]:
    """Verify and idempotently apply pinned TheRock patches to `source_dir`."""
    issues = verify_therock_patches(repo_root)
    if issues:
        return issues

    specs = load_therock_patch_specs(repo_root)
    for spec in specs:
        rel = spec["path"]
        target_repo = spec["target_repo"]
        patch_path = (repo_root / rel).resolve()
        target_dir = source_dir if target_repo in ("", ".") else (source_dir / target_repo)
        if not target_dir.is_dir():
            issues.append(f"patch target directory missing ({rel}): {target_dir}")
            continue

        rev = subprocess.run(
            ["git", "-C", str(target_dir), "apply", "--reverse", "--check", "--ignore-space-change", str(patch_path)],
            capture_output=True,
            text=True,
        )
        if rev.returncode == 0:
            print(f"[therock_source_build] patch already applied: {patch_path.name}")
            continue

        chk = subprocess.run(
            ["git", "-C", str(target_dir), "apply", "--check", "--ignore-space-change", str(patch_path)],
            capture_output=True,
            text=True,
        )
        if chk.returncode != 0:
            detail = (chk.stderr or chk.stdout).strip()
            issues.append(f"patch failed to apply cleanly ({rel} -> {target_dir}): {detail}")
            continue

        if not check_only:
            app = subprocess.run(
                ["git", "-C", str(target_dir), "apply", "--ignore-space-change", str(patch_path)],
                capture_output=True,
                text=True,
            )
            if app.returncode != 0:
                detail = (app.stderr or app.stdout).strip()
                issues.append(f"git apply failed ({rel} -> {target_dir}): {detail}")
                continue
            print(f"[therock_source_build] applied patch: {patch_path.name}")
        else:
            print(f"[therock_source_build] patch ready to apply: {patch_path.name}")

    return issues


def build_therock_source_configure_cmd(
    source_dir: Path,
    build_dir: Path,
    *,
    targets: Sequence[str] = STRATA_RDNA12_TARGETS,
    bundle_name: str = STRATA_BUNDLE_NAME,
    jobs: int = 8,
    link_jobs: int = 2,
    python_exe: Path | str | None = None,
    windows: bool | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    win = therock.is_windows() if windows is None else windows
    target_str = ";".join(t.strip() for t in targets if t.strip())
    if not target_str:
        raise ValueError("targets must not be empty")

    cmd = [
        "cmake",
        "-S", _norm_path(source_dir),
        "-B", _norm_path(build_dir),
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_SCAN_FOR_MODULES=OFF",
        "-DCMAKE_CXX_MODULE_STD=OFF",
        "-DTHEROCK_FLAG_STAMP_LIBRARY_GIT_VERSIONS=ON",
        "-DTHEROCK_ENABLE_ALL=OFF",
        "-DTHEROCK_ENABLE_CORE=ON",
        "-DTHEROCK_ENABLE_COMPILER=ON",
        "-DTHEROCK_ENABLE_COMPILER_FORTRAN_DISTRIBUTION=OFF",
        "-DTHEROCK_ENABLE_BLAS=ON",
        "-DTHEROCK_ENABLE_OCL_RUNTIME=OFF",
        "-DTHEROCK_ENABLE_OCL_ICD=OFF",
        "-DTHEROCK_ENABLE_HIPIFY=OFF",
        "-DTHEROCK_ENABLE_CORE_RUNTIME_TESTS=OFF",
        "-DTHEROCK_ENABLE_CORE_KFDTESTS=OFF",
        "-DTHEROCK_ENABLE_CORE_HIPTESTS=OFF",
        "-DTHEROCK_BUILD_TESTING=OFF",
        "-DTHEROCK_BUNDLE_SYSDEPS=ON",
        f"-DTHEROCK_AMDGPU_TARGETS={target_str}",
        f"-DTHEROCK_DIST_AMDGPU_TARGETS={target_str}",
        f"-DTHEROCK_AMDGPU_DIST_BUNDLE_NAME={bundle_name}",
        f"-DLLVM_PARALLEL_COMPILE_JOBS={jobs}",
        f"-DLLVM_PARALLEL_LINK_JOBS={link_jobs}",
        f"-DTHEROCK_BACKGROUND_BUILD_JOBS={jobs}",
    ]
    if win:
        cmd.extend([
            "-DTHEROCK_ENABLE_ROCPROFV3=OFF",
            "-DCMAKE_C_COMPILER=cl.exe",
            "-DCMAKE_CXX_COMPILER=cl.exe",
            "-DCMAKE_LINKER=link.exe",
        ])
    else:
        cmd.append("-DTHEROCK_ENABLE_ROCPROFV3=ON")

    if python_exe:
        p = Path(python_exe)
        if p.is_symlink():
            p = p.resolve()
        cmd.append(f"-DPython3_EXECUTABLE={_norm_path(p)}")

    cmd.extend(extra_args)
    return cmd


def subproject_build_target(subproject: str | None) -> str:
    if not subproject or not subproject.strip():
        return "therock-dist"
    clean = subproject.strip()
    return clean if clean.endswith("+dist") else f"{clean}+dist"


def verify_therock_source_parity() -> list[str]:
    """Assert Linux and Windows minimal TheRock source-build profiles match on shared flags."""
    issues: list[str] = []
    lin_cmd = build_therock_source_configure_cmd(
        Path("src"), Path("build-lin"), windows=False
    )
    win_cmd = build_therock_source_configure_cmd(
        Path("src"), Path("build-win"), windows=True
    )

    def _extract_shared(cmd: list[str]) -> list[str]:
        out: list[str] = []
        for a in cmd:
            if not a.startswith("-DTHEROCK_"):
                continue
            if a.startswith("-DTHEROCK_ENABLE_ROCPROFV3="):
                continue
            out.append(a)
        return sorted(out)

    lin_shared = _extract_shared(lin_cmd)
    win_shared = _extract_shared(win_cmd)
    if lin_shared != win_shared:
        issues.append(f"TheRock Linux/Windows source profile mismatch: {lin_shared} vs {win_shared}")

    if f"-DTHEROCK_AMDGPU_TARGETS={';'.join(STRATA_RDNA12_TARGETS)}" not in lin_cmd:
        issues.append("TheRock source profile missing full RDNA1+2 target list")
    if "-DTHEROCK_ENABLE_ROCPROFV3=ON" not in lin_cmd:
        issues.append("TheRock Linux source profile must enable THEROCK_ENABLE_ROCPROFV3=ON")
    if "-DTHEROCK_ENABLE_ROCPROFV3=OFF" not in win_cmd:
        issues.append("TheRock Windows source profile must disable THEROCK_ENABLE_ROCPROFV3=OFF")
    return issues


def stage_therock_dist(
    dist_src: Path,
    dest_dir: Path,
    *,
    expected_targets: Sequence[str] = STRATA_RDNA12_TARGETS,
    windows: bool | None = None,
) -> list[str]:
    """Copy `<build_dir>/dist/rocm` into `dest_dir` and validate targets + critical libs."""
    issues: list[str] = []
    if not dist_src.is_dir():
        return [f"TheRock dist source directory missing: {dist_src}"]

    dest_dir.mkdir(parents=True, exist_ok=True)
    rsync = shutil.which("rsync")
    if rsync and not therock.is_windows():
        res = subprocess.run([rsync, "-a", "--delete", f"{dist_src}/", f"{dest_dir}/"], capture_output=True, text=True)
        if res.returncode != 0:
            return [f"rsync failed: {res.stderr.strip()}"]
    else:
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(dist_src, dest_dir, symlinks=True)

    win = therock.is_windows() if windows is None else windows
    kpack_dir = dest_dir / ".kpack"
    rocblas_lib_dir = dest_dir / "lib" / "rocblas" / "library"
    found_targets: set[str] = set()
    for search_dir in (kpack_dir, rocblas_lib_dir):
        if search_dir.is_dir():
            for p in search_dir.iterdir():
                for m in re.finditer(r"gfx[0-9a-f]+", p.name, re.I):
                    found_targets.add(m.group(0).lower())
    for tgt in expected_targets:
        if tgt.lower() not in found_targets:
            issues.append(f"staged dist missing target '{tgt}' in .kpack or lib/rocblas/library (found: {sorted(found_targets)})")

    if win:
        req_globs = ("amdhip64*.dll", "rocblas.dll", "hipblas.dll", "amd_comgr*.dll")
        search_dirs = [dest_dir / "bin", dest_dir / "lib"]
    else:
        req_globs = ("libamdhip64.so*", "libhsa-runtime64.so*", "librocblas.so*", "libhipblas.so*", "libamd_comgr.so*")
        search_dirs = [dest_dir / "lib", dest_dir / "lib64"]
    for pat in req_globs:
        if not any(d.is_dir() and any(d.glob(pat)) for d in search_dirs):
            issues.append(f"staged dist missing required library '{pat}'")

    return issues


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Configure, build, and stage minimal RDNA1+2 TheRock dist.")
    ap.add_argument("--source-dir", default="", help="Path to TheRock source tree")
    ap.add_argument("--build-dir", default="", help="Path to TheRock build tree")
    ap.add_argument("--repo-root", default="", help="Repository root holding therock.lock.json")
    ap.add_argument("--python", default="", help="Python3 executable for TheRock superbuild")
    ap.add_argument("--targets", default=";".join(STRATA_RDNA12_TARGETS), help="Semicolon-separated AMDGPU targets")
    ap.add_argument("--bundle-name", default=STRATA_BUNDLE_NAME, help="Distribution bundle name")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel compile jobs (default 8)")
    ap.add_argument("--link-jobs", type=int, default=2, help="Parallel LLVM link jobs (default 2)")
    ap.add_argument("--subproject", default="", help="Incremental subproject rebuild (e.g. hip-clr, rocr-runtime, rocBLAS)")
    ap.add_argument("--stage-dist", default="", help="Copy dist/rocm to this destination directory after build")
    ap.add_argument("--configure-only", action="store_true", help="Run CMake configure only")
    ap.add_argument("--build-only", action="store_true", help="Run CMake build (+ optional stage) without reconfiguring")
    ap.add_argument("--verify-parity", action="store_true", help="Verify Linux/Windows TheRock source-build parity")
    ap.add_argument("--verify-patches", action="store_true", help="Verify pinned TheRock patches in therock.lock.json")
    ap.add_argument("--apply-patches", action="store_true", help="Idempotently apply pinned TheRock patches to --source-dir")
    ap.add_argument("--skip-patches", action="store_true", help="Skip auto-applying pinned patches before configure")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra CMake configure argument")
    args = ap.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else find_repo_root()

    if args.verify_parity or args.verify_patches:
        failed = False
        if args.verify_parity:
            issues = verify_therock_source_parity()
            for iss in issues:
                print(f"[therock_source_build] FAIL: {iss}", file=sys.stderr)
            if issues:
                failed = True
            else:
                print("[therock_source_build] OK: Linux + Windows minimal TheRock source profile parity verified")
        if args.verify_patches:
            issues = verify_therock_patches(repo_root)
            for iss in issues:
                print(f"[therock_source_build] PATCH FAIL: {iss}", file=sys.stderr)
            if issues:
                failed = True
            else:
                count = len(load_therock_patch_specs(repo_root))
                print(f"[therock_source_build] OK: {count} pinned TheRock patch(es) verified")
        return 2 if failed else 0

    if args.apply_patches:
        if not args.source_dir:
            print("[therock_source_build] ERROR: --source-dir is required for --apply-patches", file=sys.stderr)
            return 2
        issues = apply_therock_patches(Path(args.source_dir), repo_root)
        for iss in issues:
            print(f"[therock_source_build] PATCH FAIL: {iss}", file=sys.stderr)
        if issues:
            return 2
        if not args.build_dir:
            return 0

    if not args.build_dir:
        print("[therock_source_build] ERROR: --build-dir is required", file=sys.stderr)
        return 2
    build_dir = Path(args.build_dir)

    if not args.build_only:
        if not args.source_dir:
            print("[therock_source_build] ERROR: --source-dir is required to configure", file=sys.stderr)
            return 2
        if not args.skip_patches and not args.apply_patches:
            patch_issues = apply_therock_patches(Path(args.source_dir), repo_root)
            for iss in patch_issues:
                print(f"[therock_source_build] PATCH FAIL: {iss}", file=sys.stderr)
            if patch_issues:
                return 2
        targets = [t.strip() for t in re.split(r"[;, ]+", args.targets.strip()) if t.strip()]
        cfg_cmd = build_therock_source_configure_cmd(
            Path(args.source_dir),
            build_dir,
            targets=targets,
            bundle_name=args.bundle_name,
            jobs=args.jobs,
            link_jobs=args.link_jobs,
            python_exe=(
                args.python
                or (
                    Path(sys.executable).resolve()
                    if not therock.is_windows() and Path(sys.executable).is_symlink()
                    else None
                )
            ),
            extra_args=args.extra_arg,
        )
        print(f"[therock_source_build] configure: {' '.join(cfg_cmd)}")
        if subprocess.run(cfg_cmd).returncode != 0:
            return 1
        if args.configure_only:
            return 0

    tgt = subproject_build_target(args.subproject or None)
    bld_cmd = ["cmake", "--build", _norm_path(build_dir), "--target", tgt, "-j", str(args.jobs)]
    print(f"[therock_source_build] build: {' '.join(bld_cmd)}")
    if subprocess.run(bld_cmd).returncode != 0:
        return 1

    if args.stage_dist:
        targets = [t.strip() for t in re.split(r"[;, ]+", args.targets.strip()) if t.strip()]
        issues = stage_therock_dist(build_dir / "dist" / "rocm", Path(args.stage_dist), expected_targets=targets)
        for iss in issues:
            print(f"[therock_source_build] STAGE FAIL: {iss}", file=sys.stderr)
        if issues:
            return 3
        print(f"[therock_source_build] staged verified dist -> {args.stage_dist}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
