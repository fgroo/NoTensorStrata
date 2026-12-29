"""Unified cross-platform TheRock builder, lockfile resolver, and Tier-0 linkage/fatbin verifier.

Drives Linux (`therock_build.sh`), Windows (`build-windows.ps1`), CI, and midphase parity checks
from a single source of truth (`therock.lock.json`) without distro ROCm or AMD nightly wheel pulls.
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
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from strata_control import therock

_OPERATOR_PATH_RE = re.compile(
    r"(?:/" + "home" + r"/|/" + "mnt" + r"/|/run/media/)[A-Za-z0-9_.-]+|[A-Za-z]:\\{1,2}Users\\",
    re.IGNORECASE,
)

# The minimum every lock must carry; the VALIDATION walks every profile the lock defines (23.12.2026: glimmer and
# nemochonk were added to the lock + build-windows.ps1 but not here, so neither was ever validated - a wrong define
# would only have surfaced on a Windows box). _REQUIRED_PROFILES stays the floor the lock-check demands.
_REQUIRED_PROFILES = ("q4_lite", "flash_next", "vision_hip", "glimmer", "nemochonk")
_ENGINE_TEST_TARGETS = (
    "rocm_env_report_test",
    "kpack_path_test",
    "tuning_header_arch_family_test",
    "arch_defaults_test",
    "amd_community_test",
    "amd_community_test_dot_off",
    "strata-device",
    "hip_intrinsics",
    "hip_hermetic_stress",
)
_CRITICAL_LINUX_LIBS = ("libamdhip64", "libhsa-runtime64", "librocblas", "libhipblas", "libamd_comgr")
_ARCHIVE_CHUNK_BYTES = 4 * 1024 * 1024
_OFFLOAD_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
# Concrete engine binary names (18E) plus 1-release compat aliases/targets.
_CONCRETE_ENGINE_TARGETS = (
    "strata-qwen4",
    "strata-qwen38fn",
    "strata-glimmer15",
    "strata-inkling2mini",
    "strata-nemochonk",
)
_COMPAT_ENGINE_TARGETS = (
    "strata",
    "strata-glimmer",
    "strata-inkling",
)
_INKLING_TARGETS = frozenset(("strata-inkling2mini", "strata-inkling"))
_RDNA12_DOT_CHECK_NAMES = frozenset(
    name + ext
    for name in (*_CONCRETE_ENGINE_TARGETS, "strata", "strata-glimmer", "strata-inkling", "hip_intrinsics")
    for ext in ("", ".exe")
)
_FATBIN_VERIFY_TARGETS = frozenset(
    (*_CONCRETE_ENGINE_TARGETS, *_COMPAT_ENGINE_TARGETS, "strata-vision", "hip_intrinsics", "hip_hermetic_stress")
)
_PROFILE_CONCRETE_EXE: dict[tuple[str, str], str] = {
    ("vision_hip", "strata-vision"): "strata-vision-hip",
    ("q4_lite", "strata"): "strata-qwen4",
    ("flash_next", "strata"): "strata-qwen38fn",
    ("glimmer", "strata-glimmer"): "strata-glimmer15",
    ("flash_next", "strata-inkling"): "strata-inkling2mini",
    ("nemochonk", "nemochonk"): "strata-nemochonk",
}
_RDNA2_DOT4_RE = re.compile(r"\bv_dot4c?_i32_i8\b")
_RDNA2_DOT2_RE = re.compile(r"\bv_dot2c?_f32_f16\b")


def _norm_path(p: Path | str) -> str:
    return str(p).replace("\\", "/")


def find_repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for cand in (here, *here.parents):
        if (cand / "therock.lock.json").is_file() or (cand / "engine" / "CMakeLists.txt").is_file():
            return cand
    return Path.cwd().resolve()


def scan_operator_paths(text: str) -> list[str]:
    return sorted(set(_OPERATOR_PATH_RE.findall(text)))


def load_lockfile(repo_root: Path) -> dict[str, Any]:
    lock_path = repo_root / "therock.lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"missing lockfile: {lock_path}")
    raw = lock_path.read_text(encoding="utf-8")
    hits = scan_operator_paths(raw)
    if hits:
        raise ValueError(f"therock.lock.json contains operator-specific paths: {', '.join(hits)}")
    data = json.loads(raw)
    if data.get("schema_version") != 1:
        raise ValueError(f"unsupported therock.lock.json schema_version: {data.get('schema_version')!r}")
    for key in ("pin_id", "platforms", "build_profiles", "expected_arches", "expected_versions"):
        if key not in data:
            raise ValueError(f"therock.lock.json missing required key: {key}")
    for plat in ("linux", "windows"):
        if plat not in data["platforms"]:
            raise ValueError(f"therock.lock.json missing platforms.{plat}")
    return data


def _check_required_libs(root: Path, plat_cfg: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    search_dirs = [root / rel for rel in plat_cfg.get("lib_rel_dirs", [])]
    for pat in plat_cfg.get("required_libs", []):
        found = False
        for d in search_dirs:
            if d.is_dir() and any(d.glob(f"{pat}*") if "*" not in pat else d.glob(pat)):
                found = True
                break
        if not found:
            missing.append(pat)
    return missing


def resolve_locked_therock(
    lock: Mapping[str, Any],
    *,
    explicit_root: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    windows: bool | None = None,
) -> tuple[therock.TheRockStack | None, list[str]]:
    """Resolve TheRock matching `lock`, preferring explicit root -> env -> pinned subdir under base."""
    e = env if env is not None else os.environ
    win = therock.is_windows() if windows is None else windows
    plat_key = "windows" if win else "linux"
    plat_cfg = lock["platforms"][plat_key]
    pin_id = str(lock.get("pin_id") or "")

    candidate_root: str | Path | None = explicit_root
    if not candidate_root:
        base_var = plat_cfg.get("local_base_env_var", "NOTENSOR_THEROCK_BASE")
        root_var = plat_cfg.get("local_env_var", "NOTENSOR_THEROCK_ROOT")
        if not e.get(root_var) and not e.get("ROCM_HOME") and e.get(base_var) and pin_id:
            pinned_dir = Path(e[base_var]) / pin_id
            if pinned_dir.is_dir():
                candidate_root = pinned_dir

    base_dir = Path(e[plat_cfg.get("local_base_env_var", "NOTENSOR_THEROCK_BASE")]) if e.get(
        plat_cfg.get("local_base_env_var", "NOTENSOR_THEROCK_BASE")
    ) else None

    stack = therock.discover_therock(
        candidate_root,
        env=e,
        therock_base=base_dir,
        windows=win,
    )
    issues: list[str] = []
    if stack is None:
        issues.append(
            f"no TheRock tree found for pin {pin_id} (pass --root, set {plat_cfg.get('local_env_var')}, "
            f"or set {plat_cfg.get('local_base_env_var')})"
        )
        return None, issues

    if stack.kind == "system-rocm":
        issues.append(f"refusing system ROCm at {stack.root} in hermetic TheRock build mode")

    exp_rocm = str(lock.get("expected_versions", {}).get("rocm") or "").strip()
    if exp_rocm and stack.rocm_version and stack.rocm_version != exp_rocm:
        issues.append(f"ROCm version mismatch: expected {exp_rocm}, got {stack.rocm_version} at {stack.root}")

    exp_rocblas = str(lock.get("expected_versions", {}).get("rocblas") or "").strip()
    if exp_rocblas and stack.rocblas_version and stack.rocblas_version != exp_rocblas:
        issues.append(f"rocBLAS version mismatch: expected {exp_rocblas}, got {stack.rocblas_version} at {stack.root}")

    kpack_rel = str(plat_cfg.get("kpack_rel_dir") or ".kpack")
    if not (stack.root / kpack_rel).is_dir() and stack.kpack_dir is None:
        issues.append(f"missing {kpack_rel} directory under {stack.root}")

    missing_libs = _check_required_libs(stack.root, plat_cfg)
    if missing_libs:
        issues.append(f"missing required libraries under {stack.root}: {', '.join(missing_libs)}")

    return stack, issues


def lock_summary(lock: Mapping[str, Any]) -> dict[str, Any]:
    """Return lockfile metadata formatted for CI scripts with zero hardcoded pins."""
    arches = [str(a) for a in lock.get("expected_arches", [])]
    versions = lock.get("expected_versions", {})
    rocblas_ver = str(versions.get("rocblas") or "").strip()
    return {
        "pin_id": str(lock.get("pin_id") or ""),
        "expected_arches": arches,
        "arch_semicolon": ";".join(arches),
        "rocm": str(versions.get("rocm") or ""),
        "rocblas": rocblas_ver,
        "q4lite_tuning_file": f"terminal/tools/hip/gfx1030-rocblas-{rocblas_ver}-q4lite.txt" if rocblas_ver else "",
        "flash_next_tuning_file": f"terminal/tools/hip/gfx1030-rocblas-{rocblas_ver}.txt" if rocblas_ver else "",
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_ARCHIVE_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _safe_extract_archive(archive: Path, extract_dir: Path) -> Path:
    """Safely extract `.tar.zst`, `.tar.*`, or `.zip` into `extract_dir` with traversal checks."""
    import tarfile
    import zipfile

    extract_dir.mkdir(parents=True, exist_ok=True)
    dest_real = extract_dir.resolve()
    name = archive.name.lower()

    if name.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                target = (dest_real / info.filename).resolve()
                if target != dest_real and not str(target).startswith(str(dest_real) + os.sep):
                    raise ValueError(f"unsafe path in zip archive: {info.filename}")
            zf.extractall(dest_real)
    elif name.endswith(".tar.zst") or name.endswith(".tzst"):
        # Inspect archive entries before extraction so no member escapes extract_dir.
        lst = subprocess.run(["tar", "--zstd", "-tf", str(archive)], capture_output=True, text=True, timeout=120)
        if lst.returncode != 0:
            raise RuntimeError(f"failed to list {archive}: {lst.stderr.strip()}")
        for member in lst.stdout.splitlines():
            m = member.strip()
            if not m:
                continue
            if m.startswith("/") or ".." in Path(m).parts:
                raise ValueError(f"unsafe path in tar.zst archive: {m}")
        ext = subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(dest_real)], capture_output=True, text=True, timeout=600)
        if ext.returncode != 0:
            raise RuntimeError(f"failed to extract {archive}: {ext.stderr.strip()}")
    else:
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    raise ValueError(f"unsafe path in tar archive: {member.name}")
                if member.issym() or member.islnk():
                    # Allow relative intra-tree symlinks (e.g. amdgcn -> lib/llvm/amdgcn); reject absolute/escaping ones.
                    link_target = member.linkname
                    if link_target.startswith("/"):
                        raise ValueError(f"unsafe absolute link in tar archive: {member.name} -> {link_target}")
                    resolved_link = (dest_real / Path(member.name).parent / link_target).resolve()
                    if resolved_link != dest_real and not str(resolved_link).startswith(str(dest_real) + os.sep):
                        raise ValueError(f"unsafe escaping link in tar archive: {member.name} -> {link_target}")
            tf.extractall(dest_real)

    children = [p for p in dest_real.iterdir() if p.name != "__MACOSX"]
    if len(children) == 1 and children[0].is_dir():
        return children[0]
    return dest_real


def pack_dist_archive(
    dist_dir: Path,
    out_archive: Path,
    *,
    pin_id: str = "",
    platform_name: str = "",
) -> dict[str, Any]:
    """Package a staged TheRock dist tree into a deterministic private archive + `.sha256` sidecar."""
    dist_real = dist_dir.resolve()
    if not dist_real.is_dir():
        raise FileNotFoundError(f"dist directory does not exist: {dist_real}")
    out_archive.parent.mkdir(parents=True, exist_ok=True)
    top_name = dist_real.name
    low = out_archive.name.lower()

    if low.endswith(".tar.zst") or low.endswith(".tzst"):
        if shutil.which("tar") is None or shutil.which("zstd") is None:
            raise RuntimeError("packing .tar.zst requires both 'tar' and 'zstd' on PATH")
        cmd = [
            "tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner",
            "-C", str(dist_real.parent),
            "-I", "zstd -T0 -9",
            "-cf", str(out_archive),
            top_name,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if res.returncode != 0:
            raise RuntimeError(f"tar.zst pack failed: {res.stderr.strip()}")
    elif low.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(out_archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(dist_real.rglob("*")):
                if item.is_file():
                    arc = str(Path(top_name) / item.relative_to(dist_real)).replace("\\", "/")
                    zf.write(item, arcname=arc)
    else:
        import tarfile
        with tarfile.open(out_archive, "w:gz") as tf:
            tf.add(dist_real, arcname=top_name, recursive=True)

    digest = _sha256_file(out_archive)
    sidecar = out_archive.with_name(out_archive.name + ".sha256")
    sidecar.write_text(f"{digest}  {out_archive.name}\n", encoding="utf-8")
    return {
        "archive": str(out_archive),
        "sha256": digest,
        "sidecar": str(sidecar),
        "bytes": out_archive.stat().st_size,
        "pin_id": pin_id,
        "platform": platform_name or ("windows" if therock.is_windows() else "linux"),
        "top_dir": top_name,
    }


def fetch_locked_artifact(
    lock: Mapping[str, Any],
    dest_dir: Path,
    *,
    windows: bool | None = None,
    url_override: str = "",
    sha256_override: str = "",
    auth_token: str = "",
    extract_dir: Path | None = None,
) -> Path:
    """Verify/fetch locked dist archive from lockfile or private env override (optional Bearer token)."""
    import urllib.request

    win = therock.is_windows() if windows is None else windows
    plat_key = "windows" if win else "linux"
    plat_cfg = lock["platforms"][plat_key]
    env_prefix = "THEROCK_WINDOWS_ARCHIVE" if win else "THEROCK_LINUX_ARCHIVE"
    url = (url_override or os.environ.get(f"{env_prefix}_URL", "") or str(plat_cfg.get("artifact_url") or "")).strip()
    sha256 = (sha256_override or os.environ.get(f"{env_prefix}_SHA256", "") or str(plat_cfg.get("sha256") or "")).strip().lower()
    token = (auth_token or os.environ.get("THEROCK_ARTIFACT_TOKEN", "")).strip()
    if not url or not sha256:
        raise RuntimeError(
            f"therock.lock.json platforms.{plat_key} is in local-first mode (artifact_url/sha256 empty); "
            f"pass --root or set {plat_cfg.get('local_env_var')} / {plat_cfg.get('local_base_env_var')}, "
            f"set {env_prefix}_URL + {env_prefix}_SHA256 for private archive fetch, "
            "or populate artifact_url and sha256 once dists are published."
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = url.rsplit("/", 1)[-1].split("?", 1)[0] or f"therock-{lock['pin_id']}-{plat_key}.archive"
    out_file = dest_dir / filename
    if not out_file.is_file():
        if url.startswith("file://"):
            from urllib.parse import unquote, urlparse
            from urllib.request import url2pathname
            src_path = Path(url2pathname(unquote(urlparse(url).path)))
            if not src_path.is_file():
                raise FileNotFoundError(f"local archive URI does not exist: {src_path}")
            shutil.copyfile(src_path, out_file)
        else:
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as resp, out_file.open("wb") as fh:
                while True:
                    chunk = resp.read(_ARCHIVE_CHUNK_BYTES)
                    if not chunk:
                        break
                    fh.write(chunk)
    digest = _sha256_file(out_file)
    if digest != sha256:
        out_file.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {out_file}: expected {sha256}, got {digest}")
    if extract_dir is not None:
        return _safe_extract_archive(out_file, extract_dir)
    return out_file


def _resolve_compilers(stack: therock.TheRockStack, *, windows: bool) -> tuple[Path, Path]:
    llvm_bin = stack.llvm_bin or therock.find_llvm_bin(stack.root, windows=windows)
    if llvm_bin is None:
        llvm_bin = stack.root / ("llvm/bin" if (stack.root / "llvm" / "bin").is_dir() else "lib/llvm/bin")
    c_exe = llvm_bin / ("clang.exe" if windows else "clang")
    cxx_exe = llvm_bin / ("clang++.exe" if windows else "clang++")
    return c_exe, cxx_exe


def build_cmake_configure_cmd(
    repo_root: Path,
    lock: Mapping[str, Any],
    stack: therock.TheRockStack,
    *,
    profile: str,
    build_dir: Path,
    archs: Sequence[str] | str,
    build_tests: bool = False,
    bundle_rpath: bool = False,
    extra_args: Sequence[str] = (),
    windows: bool | None = None,
) -> list[str]:
    win = therock.is_windows() if windows is None else windows
    profiles = lock["build_profiles"]
    if profile not in profiles:
        raise ValueError(f"unknown build profile {profile!r}; expected one of {', '.join(sorted(profiles))}")
    prof = profiles[profile]
    src_dir = repo_root / str(prof.get("source_dir") or "engine")
    c_exe, cxx_exe = _resolve_compilers(stack, windows=win)
    cmake_dir = stack.cmake_dir or (stack.root / "lib" / "cmake")

    arch_str = ";".join(archs) if not isinstance(archs, str) else archs
    arch_str = arch_str.replace(",", ";").strip(";")

    cmd = [
        "cmake",
        "-S", _norm_path(src_dir),
        "-B", _norm_path(build_dir),
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_C_COMPILER={_norm_path(c_exe)}",
        f"-DCMAKE_CXX_COMPILER={_norm_path(cxx_exe)}",
        f"-DCMAKE_HIP_COMPILER={_norm_path(cxx_exe)}",
        f"-DROCM_HOME={_norm_path(stack.root)}",
        f"-DSTRATA_THEROCK_ROOT={_norm_path(stack.root)}",
        f"-DCMAKE_PREFIX_PATH={_norm_path(cmake_dir)}",
    ]
    if bundle_rpath:
        cmd.append("-DSTRATA_HERMETIC_BUNDLE_RPATH=ON")

    for k, v in sorted(prof.get("cmake_defines", {}).items()):
        cmd.append(f"-D{k}={v}")

    if profile == "vision_hip":
        if arch_str:
            cmd.append(f"-DSTRATA_VISION_HIP_ARCHS={arch_str}")
    elif profile == "nemochonk":
        if arch_str:
            cmd.append(f"-DNC_HIP_ARCH={arch_str}")
            cmd.append(f"-DGPU_TARGETS={arch_str}")
            cmd.append(f"-DCMAKE_HIP_ARCHITECTURES={arch_str}")
    else:
        if arch_str:
            cmd.append(f"-DCMAKE_HIP_ARCHITECTURES={arch_str}")
        cmd.append(f"-DSTRATA_BUILD_TESTS={'ON' if build_tests else 'OFF'}")

    cmd.extend(extra_args)
    return cmd


def parse_readelf_rpath(text: str) -> tuple[list[str], list[str]]:
    rpaths: list[str] = []
    runpaths: list[str] = []
    for line in text.splitlines():
        m_r = re.search(r"\(RPATH\)\s+Library rpath:\s*\[([^\]]*)\]", line)
        if m_r:
            rpaths.extend([p for p in m_r.group(1).split(":") if p])
        m_rp = re.search(r"\(RUNPATH\)\s+Library runpath:\s*\[([^\]]*)\]", line)
        if m_rp:
            runpaths.extend([p for p in m_rp.group(1).split(":") if p])
    return rpaths, runpaths


def parse_ldd_output(text: str) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if "=>" in line:
            left, _, right = line.partition("=>")
            soname = left.strip()
            target = right.strip().split(" (", 1)[0].strip()
            resolved[soname] = target
    return resolved


def verify_linux_linkage(
    binary: Path,
    therock_root: Path,
    *,
    bundle_rpath: bool = False,
) -> list[str]:
    issues: list[str] = []
    if not binary.is_file():
        return [f"binary does not exist: {binary}"]

    root_real = therock_root.resolve().as_posix()
    re_res = subprocess.run(["readelf", "-d", str(binary)], capture_output=True, text=True, timeout=15)
    if re_res.returncode != 0:
        issues.append(f"readelf -d failed on {binary}: {re_res.stderr.strip()}")
    else:
        rpaths, runpaths = parse_readelf_rpath(re_res.stdout)
        if runpaths:
            issues.append(f"{binary.name} uses DT_RUNPATH instead of DT_RPATH ({':'.join(runpaths)})")
        if not rpaths:
            issues.append(f"{binary.name} has no DT_RPATH entry")
        else:
            if any(p.startswith("/opt/rocm") for p in rpaths):
                issues.append(f"{binary.name} DT_RPATH leaks /opt/rocm: {':'.join(rpaths)}")
            if bundle_rpath:
                if not any(p.startswith("$ORIGIN/rocm") for p in rpaths):
                    issues.append(f"{binary.name} DT_RPATH missing $ORIGIN/rocm entry: {':'.join(rpaths)}")
            else:
                if not any(p == root_real or p.startswith(root_real + "/") for p in rpaths):
                    issues.append(f"{binary.name} DT_RPATH does not point inside {root_real}: {':'.join(rpaths)}")

    clean_env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "ROCM_PATH", "HSA_OVERRIDE_GFX_VERSION")}
    if bundle_rpath and not (binary.parent / "rocm").exists():
        # Stage a temporary sibling `rocm -> therock_root` so ld.so evaluates `$ORIGIN/rocm/lib`
        # instead of falling through to /etc/ld.so.cache (e.g. system /opt/rocm) on build hosts.
        with tempfile.TemporaryDirectory(prefix=".strata_ldd_", dir=str(binary.parent)) as stage_tmp:
            stage_dir = Path(stage_tmp)
            staged_bin = stage_dir / binary.name
            try:
                os.link(binary, staged_bin)
            except OSError:
                shutil.copy2(binary, staged_bin)
            (stage_dir / "rocm").symlink_to(therock_root.resolve())
            ldd_res = subprocess.run(["ldd", str(staged_bin)], env=clean_env, capture_output=True, text=True, timeout=15)
            stage_real = str(stage_dir.resolve())
    else:
        ldd_res = subprocess.run(["ldd", str(binary)], env=clean_env, capture_output=True, text=True, timeout=15)
        stage_real = str(binary.parent.resolve())
    if ldd_res.returncode != 0:
        issues.append(f"ldd failed on {binary}: {ldd_res.stderr.strip()}")
    else:
        deps = parse_ldd_output(ldd_res.stdout)
        for soname, target in deps.items():
            if target == "not found":
                issues.append(f"{binary.name}: missing shared library {soname}")
                continue
            if target.startswith("/opt/rocm"):
                issues.append(f"{binary.name}: {soname} resolved to system /opt/rocm ({target})")
                continue
            if any(soname.startswith(prefix) for prefix in _CRITICAL_LINUX_LIBS):
                if bundle_rpath:
                    if not (target.startswith(stage_real + "/rocm/") or target == root_real or target.startswith(root_real + "/")):
                        issues.append(f"{binary.name}: {soname} resolved outside $ORIGIN/rocm ({target})")
                elif not (target == root_real or target.startswith(root_real + "/")):
                    issues.append(f"{binary.name}: {soname} resolved outside pinned TheRock root ({target})")
    return issues


def verify_windows_linkage(
    binary: Path,
    therock_root: Path,
    *,
    run_version_probe: bool = True,
) -> list[str]:
    issues: list[str] = []
    if not binary.is_file():
        return [f"binary does not exist: {binary}"]
    exe_dir = binary.parent
    if not any(exe_dir.glob("amdhip64*.dll")):
        issues.append(f"{binary.name}: amdhip64*.dll not staged beside executable in {exe_dir}")
    has_kpack_in_root = any(
        (therock_root / sub).is_dir() and any((therock_root / sub).glob("rocm_kpack*.dll"))
        for sub in ("bin", "lib")
    )
    if has_kpack_in_root and not any(exe_dir.glob("rocm_kpack*.dll")):
        issues.append(f"{binary.name}: rocm_kpack*.dll not staged beside executable in {exe_dir}")
    if run_version_probe:
        sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        clean_env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"), "PATH": sys32}
        try:
            res = subprocess.run([str(binary), "--version"], env=clean_env, capture_output=True, text=True, timeout=15)
            if res.returncode != 0:
                issues.append(f"{binary.name} --version failed under isolated System32 PATH (rc={res.returncode}): {res.stderr.strip()}")
        except (OSError, subprocess.SubprocessError) as exc:
            issues.append(f"{binary.name} --version failed under isolated PATH: {exc}")
    return issues


def _tool_in_therock(therock_root: Path, name: str) -> str | None:
    win = therock.is_windows()
    exe = f"{name}.exe" if win else name
    for rel in (f"lib/llvm/bin/{exe}", f"llvm/bin/{exe}", f"bin/{exe}"):
        p = therock_root / rel
        if p.is_file():
            return str(p)
    return shutil.which(exe)


def verify_fatbin_arches(
    binary: Path,
    therock_root: Path,
    expected_arches: Sequence[str],
    *,
    check_isa: bool = True,
) -> list[str]:
    """Inspect embedded GPU code objects inside `binary` and assert expected arches + ISA constraints."""
    issues: list[str] = []
    if not binary.is_file():
        return [f"binary does not exist: {binary}"]

    objdump = _tool_in_therock(therock_root, "llvm-objdump")
    objcopy = _tool_in_therock(therock_root, "llvm-objcopy")
    bundler = _tool_in_therock(therock_root, "clang-offload-bundler")

    bundle_targets: list[str] = []
    chunk_files: list[tuple[Path, list[str]]] = []
    fatbin_bytes = False
    with tempfile.TemporaryDirectory(prefix="strata_fatbin_") as tmpdir:
        tmp = Path(tmpdir)
        hipfb = tmp / "bundle.hipfb"
        if objcopy:
            for sec_name in (".hip_fatbin", ".hip_fat"):
                oc = subprocess.run(
                    [objcopy, "--dump-section", f"{sec_name}={hipfb}", str(binary)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if oc.returncode == 0 and hipfb.is_file() and hipfb.stat().st_size > 0:
                    fatbin_bytes = True
                    break

        if fatbin_bytes:
            raw_fb = hipfb.read_bytes()
            parts = raw_fb.split(_OFFLOAD_MAGIC)
            chunks = [_OFFLOAD_MAGIC + p for p in parts[1:] if p]
            if not chunks:
                chunks = [raw_fb]
            for idx, chunk_data in enumerate(chunks):
                chunk_path = tmp / f"chunk_{idx}.hipfb"
                chunk_path.write_bytes(chunk_data)
                if bundler:
                    lst = subprocess.run(
                        [bundler, "--type=o", f"--input={chunk_path}", "--list"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if lst.returncode == 0:
                        tgts = [ln.strip() for ln in lst.stdout.splitlines() if ln.strip()]
                        chunk_files.append((chunk_path, tgts))
                        for t in tgts:
                            if t not in bundle_targets:
                                bundle_targets.append(t)

        if not bundle_targets and bundler and fatbin_bytes:
            lst = subprocess.run(
                [bundler, "--type=o", f"--input={hipfb}", "--list"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if lst.returncode == 0:
                bundle_targets = [ln.strip() for ln in lst.stdout.splitlines() if ln.strip()]
                chunk_files = [(hipfb, bundle_targets)]

        found_arches = set()
        for t in bundle_targets:
            m = re.search(r"(gfx[0-9a-f]+)", t)
            if m:
                found_arches.add(m.group(1))

        for arch in expected_arches:
            base = arch.split(":", 1)[0].strip().lower()
            if base and base not in found_arches:
                issues.append(f"{binary.name}: missing embedded code object for {base} (found: {sorted(found_arches)})")

        if check_isa and fatbin_bytes and bundler and objdump and not issues:
            for arch in expected_arches:
                base = arch.split(":", 1)[0].strip().lower()
                is_rdna12_dot_target = (
                    base in ("gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032")
                    and binary.name in _RDNA12_DOT_CHECK_NAMES
                )
                saw_rdna2_dot4 = False
                for idx, (chunk_path, tgts) in enumerate(chunk_files):
                    matching = [t for t in tgts if t.endswith(f"--{base}") or f"--{base}:" in t]
                    if not matching:
                        continue
                    co = tmp / f"{base}_{idx}.co"
                    unb = subprocess.run(
                        [bundler, "--unbundle", "--type=o", f"--input={chunk_path}", f"--targets={matching[0]}", f"--output={co}"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if unb.returncode != 0 or not co.is_file() or co.stat().st_size == 0:
                        continue
                    dis = subprocess.run(
                        [objdump, "-d", f"--mcpu={base}", str(co)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if dis.returncode != 0:
                        issues.append(f"{binary.name}: llvm-objdump failed for {base} (chunk {idx}): {dis.stderr.strip()}")
                        continue
                    asm = dis.stdout
                    if base == "gfx1010":
                        if _RDNA2_DOT4_RE.search(asm) or _RDNA2_DOT2_RE.search(asm):
                            issues.append(f"{binary.name} ({base}): forbidden RDNA2 dot instruction emitted in gfx1010 ISA")
                            break
                    elif is_rdna12_dot_target:
                        if _RDNA2_DOT4_RE.search(asm):
                            saw_rdna2_dot4 = True
                            break
                if is_rdna12_dot_target and not saw_rdna2_dot4:
                    issues.append(f"{binary.name} ({base}): expected native v_dot4_i32_i8 / v_dot4c_i32_i8 instruction missing from RDNA1.1+/RDNA2 ISA")
    return issues


def check_source_build_parity(repo_root: Path) -> list[str]:
    """Static Linux+Windows source-build parity check (used by pytest and midphase gate-v2.sh)."""
    issues: list[str] = []
    try:
        lock = load_lockfile(repo_root)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [f"lockfile error: {exc}"]

    profiles = lock.get("build_profiles", {})
    for prof_name in _REQUIRED_PROFILES:
        if prof_name not in profiles:
            issues.append(f"therock.lock.json missing required build_profile '{prof_name}'")
            continue
        defines = profiles[prof_name].get("cmake_defines", {})
        if defines.get("STRATA_HERMETIC_ROCM") != "ON":
            issues.append(f"build_profiles.{prof_name} must set STRATA_HERMETIC_ROCM=ON")

    hip_cmake = repo_root / "engine" / "cmake" / "hip_backend.cmake"
    win_stage_cmake = repo_root / "engine" / "cmake" / "stage_therock_win.cmake"
    inkling_hip_cmake = repo_root / "engine" / "src" / "inkling2mini" / "hip" / "CMakeLists.txt"
    if not win_stage_cmake.is_file():
        issues.append("missing engine/cmake/stage_therock_win.cmake")
    else:
        ws_text = win_stage_cmake.read_text(encoding="utf-8")
        if "rocm_kpack" not in ws_text:
            issues.append("engine/cmake/stage_therock_win.cmake must stage rocm_kpack*.dll beside amdhip64")
    if inkling_hip_cmake.is_file():
        ih_text = inkling_hip_cmake.read_text(encoding="utf-8")
        for token in ("--no-default-config", "LINKER:--disable-new-dtags", "-fPIC"):
            if token not in ih_text:
                issues.append(f"engine/src/inkling2mini/hip/CMakeLists.txt missing {token}")
    if not hip_cmake.is_file():
        issues.append("missing engine/cmake/hip_backend.cmake")
    else:
        hc_text = hip_cmake.read_text(encoding="utf-8")
        for token in (
            "STRATA_HERMETIC_ROCM",
            "--no-default-config",
            "LINKER:--disable-new-dtags",
            "$ORIGIN/rocm/lib/llvm/lib",
            "strata_stage_therock_windows_dlls",
        ):
            if token not in hc_text:
                issues.append(f"engine/cmake/hip_backend.cmake missing {token}")
    is_full_tree = (repo_root / "engine" / "CMakeLists.txt").is_file()
    for rel_cmake in ("engine/src/nemochonk/hip/CMakeLists.txt", "terminal/tools/vision/CMakeLists.txt"):
        cp = repo_root / rel_cmake
        if not cp.is_file():
            if is_full_tree:
                issues.append(f"missing {rel_cmake}")
            continue
        ct = cp.read_text(encoding="utf-8")
        for token in ("$ORIGIN/rocm/lib/llvm/lib", "--no-default-config", "LINKER:--disable-new-dtags"):
            if token not in ct:
                issues.append(f"{rel_cmake} missing {token}")

    sh_wrapper = repo_root / "terminal" / "tools" / "hip" / "therock_build.sh"
    ps_wrapper = repo_root / "terminal" / "tools" / "windows" / "build-windows.ps1"
    for wrapper in (sh_wrapper, ps_wrapper):
        if not wrapper.is_file():
            issues.append(f"missing build wrapper: {wrapper.relative_to(repo_root)}")
            continue
        text = wrapper.read_text(encoding="utf-8")
        if "strata_control.build_therock" not in text:
            issues.append(f"{wrapper.relative_to(repo_root)} does not delegate to strata_control.build_therock")
        hits = scan_operator_paths(text)
        if hits:
            issues.append(f"{wrapper.relative_to(repo_root)} contains operator paths: {', '.join(hits)}")

    # Verify simulated Linux vs Windows configure commands match on all STRATA_* feature flags.
    dummy_stack = therock.TheRockStack(
        kind="therock-tree",
        root=Path("/therock"),
        bin_dir=Path("/therock/bin"),
        cmake_dir=Path("/therock/lib/cmake"),
        llvm_bin=Path("/therock/lib/llvm/bin"),
        bitcode_dir=None,
        kpack_dir=Path("/therock/.kpack"),
        lib_dirs=[Path("/therock/lib")],
        rocm_version=str(lock["expected_versions"].get("rocm") or "10.4.0"),
        hip_version="7.19.26494",
        hip_lib_minor=19,
        rocblas_version=str(lock["expected_versions"].get("rocblas") or ""),
    )
    for prof_name in sorted(profiles):            # every profile the lock defines, not just the required floor
        if prof_name not in profiles:
            continue
        lin_cmd = build_cmake_configure_cmd(
            repo_root, lock, dummy_stack, profile=prof_name, build_dir=Path("build-lin"), archs=["gfx1030"], windows=False
        )
        win_cmd = build_cmake_configure_cmd(
            repo_root, lock, dummy_stack, profile=prof_name, build_dir=Path("build-win"), archs=["gfx1030"], windows=True
        )
        lin_flags = sorted(
            a for a in lin_cmd
            if (a.startswith("-DSTRATA_") or a.startswith("-DCMAKE_HIP_ARCHITECTURES="))
            and not a.startswith("-DSTRATA_THEROCK_ROOT=")
        )
        win_flags = sorted(
            a for a in win_cmd
            if (a.startswith("-DSTRATA_") or a.startswith("-DCMAKE_HIP_ARCHITECTURES="))
            and not a.startswith("-DSTRATA_THEROCK_ROOT=")
        )
        if lin_flags != win_flags:
            issues.append(f"Linux/Windows configure flag parity mismatch for profile {prof_name}: {lin_flags} vs {win_flags}")

    # Regression guard: ensure retired 7.2.4 fallback machinery stays out of launcher/control/engine telemetry.
    for rel_p in (
        "terminal/bin/notstrata",
        "terminal/strata_control/therock.py",
        "terminal/strata_control/rocm_check.py",
        "engine/include/strata/core/rocm_env_report.hpp",
    ):
        fp = repo_root / rel_p
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for forbidden in ("rocm-7.2.4", "rocm-user-space", "rocm_fallback_needed"):
                if forbidden in txt:
                    issues.append(f"{rel_p} still contains retired fallback token '{forbidden}'")

    # Minimal TheRock source-build parity (Linux + Windows).
    src_builder = repo_root / "terminal" / "strata_control" / "therock_source_build.py"
    if not src_builder.is_file():
        issues.append("missing terminal/strata_control/therock_source_build.py")
    else:
        sb_hits = scan_operator_paths(src_builder.read_text(encoding="utf-8"))
        if sb_hits:
            issues.append(f"terminal/strata_control/therock_source_build.py contains operator paths: {', '.join(sb_hits)}")
        from strata_control import therock_source_build
        issues.extend(therock_source_build.verify_therock_source_parity())

    # CI workflow guard (when present): enforce hermetic builder delegation and zero legacy nightly pulls.
    ci_wf = repo_root / ".github" / "workflows" / "strata-port-ci.yml"
    if ci_wf.is_file():
        wf_text = ci_wf.read_text(encoding="utf-8")
        for forbidden in ("whl-next", "nightly.repo.amd.com", "bbbcf44c3", "rocm-sdk"):
            if forbidden in wf_text:
                issues.append(f".github/workflows/strata-port-ci.yml contains retired legacy token '{forbidden}'")
        for required in ("strata_control.build_therock", "STRATA_HERMETIC_STRICT"):
            if required not in wf_text:
                issues.append(f".github/workflows/strata-port-ci.yml missing required token '{required}'")
        wf_hits = scan_operator_paths(wf_text)
        if wf_hits:
            issues.append(f".github/workflows/strata-port-ci.yml contains operator paths: {', '.join(wf_hits)}")

    return issues


def resolve_build_targets(
    lock: Mapping[str, Any],
    profile: str,
    *,
    targets: Sequence[str] | None = None,
    build_tests: bool = False,
) -> list[str]:
    if targets:
        return list(targets)
    prof_targets = list(lock["build_profiles"][profile].get("targets", ["strata"]))
    if build_tests and profile != "vision_hip":
        for test_tgt in _ENGINE_TEST_TARGETS:
            if test_tgt not in prof_targets:
                prof_targets.append(test_tgt)
    return prof_targets


def _resolve_target_binary(
    build_dir: Path,
    profile: str,
    tgt: str,
    *,
    windows: bool,
) -> Path | None:
    """Locate built executable for `tgt`, preferring 18E concrete names over compat aliases."""
    concrete = _PROFILE_CONCRETE_EXE.get((profile, tgt))
    names: list[str] = []
    for base in (concrete, tgt):
        if not base:
            continue
        exe = f"{base}.exe" if windows else base
        if exe not in names:
            names.append(exe)
    if profile == "vision_hip":
        dirs: tuple[Path, ...] = (build_dir / "bin", build_dir)
    elif tgt in _INKLING_TARGETS:
        dirs = (build_dir / "src" / "inkling2mini", build_dir / "src" / "inkling2", build_dir)
    else:
        dirs = (build_dir,)
    for d in dirs:
        for exe in names:
            cand = d / exe
            if cand.is_file():
                return cand
    return None


def run_build(
    repo_root: Path,
    *,
    profile: str,
    build_dir: Path,
    explicit_root: str | None = None,
    archs_arg: str = "",
    targets: Sequence[str] | None = None,
    build_tests: bool = False,
    bundle_rpath: bool = False,
    jobs: int = 8,
    verify: bool = False,
    extra_args: Sequence[str] = (),
) -> int:
    lock = load_lockfile(repo_root)
    stack, issues = resolve_locked_therock(lock, explicit_root=explicit_root)
    if stack is None or issues:
        for iss in issues:
            print(f"[build_therock] ERROR: {iss}", file=sys.stderr)
        return 2

    req = [a for a in re.split(r"[;, ]+", archs_arg.strip()) if a] if archs_arg.strip() else []
    host = therock.detect_host_amd_gpus()
    installed = therock.discover_installed_targets(stack)
    verdict = therock.validate_hip_targets(req, host, installed)
    for p in verdict["problems"]:
        print(f"[therock] REFUSED {p}", file=sys.stderr)
    for w in verdict["warnings"]:
        print(f"[therock] NOTE {w}", file=sys.stderr)
    if not verdict["selected"]:
        return 2
    selected_archs = verdict["selected"]

    cfg_cmd = build_cmake_configure_cmd(
        repo_root,
        lock,
        stack,
        profile=profile,
        build_dir=build_dir,
        archs=selected_archs,
        build_tests=build_tests,
        bundle_rpath=bundle_rpath,
        extra_args=extra_args,
    )
    print(f"[build_therock] pin={lock['pin_id']} root={stack.root} profile={profile} arch={';'.join(selected_archs)}")
    if subprocess.run(cfg_cmd).returncode != 0:
        return 1

    prof_targets = resolve_build_targets(lock, profile, targets=targets, build_tests=build_tests)
    build_cmd = ["cmake", "--build", _norm_path(build_dir), "--config", "Release", "--target", *prof_targets]
    if jobs > 0:
        build_cmd.extend(["-j", str(jobs)])
    if subprocess.run(build_cmd).returncode != 0:
        return 1

    if verify:
        all_issues: list[str] = []
        win = therock.is_windows()
        for tgt in prof_targets:
            cand = _resolve_target_binary(build_dir, profile, tgt, windows=win)
            if cand is None:
                continue
            if win:
                all_issues.extend(
                    verify_windows_linkage(
                        cand,
                        stack.root,
                        run_version_probe=(tgt in ("strata", "strata-qwen4", "strata-qwen38fn")),
                    )
                )
            else:
                all_issues.extend(verify_linux_linkage(cand, stack.root, bundle_rpath=bundle_rpath))
            if tgt in _FATBIN_VERIFY_TARGETS:
                all_issues.extend(verify_fatbin_arches(cand, stack.root, selected_archs, check_isa=True))
        if all_issues:
            for iss in all_issues:
                print(f"[build_therock] VERIFY FAIL: {iss}", file=sys.stderr)
            return 3
        print(f"[build_therock] Tier-0 verification PASSED ({len(prof_targets)} target(s))")
    return 0


def run_diag_rocm(
    binary: Path,
    out_dir: Path,
    therock_root: Path,
    *,
    full_diag: bool = False,
    extra_args: Sequence[str] = (),
) -> int:
    """Capture a structured ROCm/TheRock diagnostic bundle (env, linkage, rocminfo, clean run, blocking/SDMA/interrupt, dmesg)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    win = therock.is_windows()

    # 0. Sanitised ROCm/HIP/STRATA environment inventory
    env_prefixes = ("HSA_", "ROCM", "HIP", "GPU_", "STRATA_", "NOTENSOR_")
    env_lines = [
        f"{k}={v}"
        for k, v in sorted(os.environ.items())
        if k == "LD_LIBRARY_PATH" or k.startswith(env_prefixes)
    ]
    (out_dir / "00_env.txt").write_text(
        ("\n".join(env_lines) + "\n") if env_lines else "<no ROCm/HIP/STRATA env vars set>\n",
        encoding="utf-8",
    )

    # 1. Linkage check
    link_lines: list[str] = []
    if win:
        link_issues = verify_windows_linkage(binary, therock_root, run_version_probe=False)
    else:
        link_issues = verify_linux_linkage(binary, therock_root)
        for cmd in (["readelf", "-d", str(binary)], ["ldd", str(binary)]):
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            link_lines.append(f"$ {' '.join(cmd)} (rc={res.returncode})\n{res.stdout}{res.stderr}")
    (out_dir / "01_linkage.txt").write_text(
        ("ISSUES:\n" + "\n".join(link_issues) + "\n\n" if link_issues else "ISSUES: none\n\n") + "\n".join(link_lines),
        encoding="utf-8",
    )

    # 2. rocminfo with clean env
    clean_env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "ROCM_PATH", "HSA_OVERRIDE_GFX_VERSION")}
    rocminfo_exe = therock_root / "bin" / ("rocminfo.exe" if win else "rocminfo")
    if rocminfo_exe.is_file():
        ri = subprocess.run([str(rocminfo_exe)], env=clean_env, capture_output=True, text=True, timeout=30)
        (out_dir / "02_rocminfo.txt").write_text(f"rc={ri.returncode}\n{ri.stdout}\n{ri.stderr}", encoding="utf-8")
    else:
        (out_dir / "02_rocminfo.txt").write_text(f"missing {rocminfo_exe}\n", encoding="utf-8")

    # 3. Default clean run
    def _run_arm(filename: str, extra_env: Mapping[str, str]) -> int:
        env = dict(clean_env)
        env.update({"STRATA_ROCM_TRACE": "1", "STRATA_HERMETIC_STRICT": "1"})
        env.update(extra_env)
        try:
            res = subprocess.run([str(binary), *extra_args], env=env, capture_output=True, text=True, timeout=90)
            (out_dir / filename).write_text(f"rc={res.returncode}\n--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}", encoding="utf-8")
            return res.returncode
        except subprocess.TimeoutExpired as exc:
            (out_dir / filename).write_text(f"TIMEOUT\n{exc.stdout or ''}\n{exc.stderr or ''}", encoding="utf-8")
            return 124

    rc_default = _run_arm("03_default.txt", {})
    if rc_default != 0 or full_diag or "--full-diag" in extra_args:
        _run_arm("04_blocking_log.txt", {"HIP_LAUNCH_BLOCKING": "1", "AMD_LOG_LEVEL": "3"})
        _run_arm("05_sdma0.txt", {"HSA_ENABLE_SDMA": "0"})
        _run_arm("06_interrupt0.txt", {"HSA_ENABLE_INTERRUPT": "0"})
        if not win:
            try:
                dm = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, timeout=10)
                if dm.returncode == 0:
                    hits = [
                        ln for ln in dm.stdout.splitlines()
                        if re.search(r"amdgpu|kfd|fault|timeout|reset", ln, re.I)
                    ][-40:]
                    (out_dir / "07_dmesg.txt").write_text(
                        ("\n".join(hits) + "\n") if hits else "<no amdgpu/kfd matches in dmesg>\n",
                        encoding="utf-8",
                    )
                else:
                    (out_dir / "07_dmesg.txt").write_text(
                        f"rc={dm.returncode} (unprivileged dmesg unavailable: {dm.stderr.strip()})\n",
                        encoding="utf-8",
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                (out_dir / "07_dmesg.txt").write_text(f"dmesg error: {exc}\n", encoding="utf-8")
    return 0 if (rc_default == 0 and not link_issues) else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified cross-platform TheRock builder and hermetic verifier.")
    ap.add_argument("--repo-root", default="", help="NoTensorStrata repo root")
    ap.add_argument("--root", default="", help="Explicit TheRock root directory")
    ap.add_argument("--build", action="store_true", help="Configure and build a locked profile")
    ap.add_argument("--profile", default="q4_lite", help="Build profile from therock.lock.json")
    ap.add_argument("--build-dir", default="", help="CMake build output directory")
    ap.add_argument("--arch", default="", help="Target HIP arch(es) (comma or semicolon separated)")
    ap.add_argument("--targets", default="", help="Comma-separated override targets to build")
    ap.add_argument("--tests", action="store_true", help="Enable -DSTRATA_BUILD_TESTS=ON")
    ap.add_argument("--bundle-rpath", action="store_true", help="Build with relocatable $ORIGIN/rocm/lib RPATH")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel build jobs (default 8)")
    ap.add_argument("--verify", action="store_true", help="Run Tier-0 linkage + fatbin verification after build")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra CMake configure argument")
    ap.add_argument("--verify-linkage", default="", help="Verify hermetic linkage on a built binary")
    ap.add_argument("--verify-fatbin", default="", help="Verify embedded fatbin arches + ISA on a built binary")
    ap.add_argument("--arches", default="", help="Comma-separated expected arches for --verify-fatbin")
    ap.add_argument("--check-parity", action="store_true", help="Run static Linux/Windows source-build parity check")
    ap.add_argument("--diag-rocm", default="", help="Capture ROCm/TheRock diagnostic bundle for a binary")
    ap.add_argument("--full-diag", action="store_true", help="Force all 4 diagnostic arms even when clean run succeeds")
    ap.add_argument("--out-dir", default="", help="Output directory for --diag-rocm")
    ap.add_argument("--print-lock-info", action="store_true", help="Print JSON summary of therock.lock.json for CI")
    ap.add_argument("--pack-dist", default="", help="Package a staged TheRock dist directory into a private archive")
    ap.add_argument("--out-archive", default="", help="Output archive path for --pack-dist (.tar.zst, .tar.gz, or .zip)")
    ap.add_argument("--fetch-archive", action="store_true", help="Fetch and SHA-256 verify locked/private TheRock archive")
    ap.add_argument("--dest-dir", default="", help="Download destination directory for --fetch-archive")
    ap.add_argument("--extract-dir", default="", help="Optional safe extraction directory for --fetch-archive")
    args = ap.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else find_repo_root()

    if args.print_lock_info:
        lock = load_lockfile(repo_root)
        print(json.dumps(lock_summary(lock), indent=2))
        return 0

    if args.pack_dist:
        if not args.out_archive:
            print("[pack-dist] ERROR: --pack-dist requires --out-archive", file=sys.stderr)
            return 2
        lock = load_lockfile(repo_root)
        info = pack_dist_archive(Path(args.pack_dist), Path(args.out_archive), pin_id=str(lock.get("pin_id") or ""))
        print(json.dumps(info, indent=2))
        return 0

    if args.fetch_archive:
        if not args.dest_dir:
            print("[fetch-archive] ERROR: --fetch-archive requires --dest-dir", file=sys.stderr)
            return 2
        lock = load_lockfile(repo_root)
        try:
            res_path = fetch_locked_artifact(
                lock,
                Path(args.dest_dir),
                extract_dir=Path(args.extract_dir) if args.extract_dir else None,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[fetch-archive] ERROR: {exc}", file=sys.stderr)
            return 2
        print(str(res_path))
        return 0

    if args.check_parity:
        issues = check_source_build_parity(repo_root)
        for iss in issues:
            print(f"[parity] FAIL: {iss}", file=sys.stderr)
        if issues:
            return 2
        print("[parity] OK: Linux + Windows TheRock source-build parity verified")
        return 0

    if args.verify_linkage:
        root_p = Path(args.root) if args.root else None
        if root_p is None:
            lock = load_lockfile(repo_root)
            stack, issues = resolve_locked_therock(lock)
            if stack is None:
                for iss in issues:
                    print(f"[verify-linkage] ERROR: {iss}", file=sys.stderr)
                return 2
            root_p = stack.root
        bin_p = Path(args.verify_linkage)
        issues = (
            verify_windows_linkage(bin_p, root_p)
            if therock.is_windows()
            else verify_linux_linkage(bin_p, root_p, bundle_rpath=args.bundle_rpath)
        )
        for iss in issues:
            print(f"[verify-linkage] FAIL: {iss}", file=sys.stderr)
        if issues:
            return 2
        print(f"[verify-linkage] OK: {bin_p}")
        return 0

    if args.verify_fatbin:
        root_p = Path(args.root) if args.root else None
        if root_p is None:
            lock = load_lockfile(repo_root)
            stack, issues = resolve_locked_therock(lock)
            if stack is None:
                for iss in issues:
                    print(f"[verify-fatbin] ERROR: {iss}", file=sys.stderr)
                return 2
            root_p = stack.root
        arches = [a for a in re.split(r"[;, ]+", args.arches.strip()) if a]
        if not arches:
            lock = load_lockfile(repo_root)
            arches = list(lock.get("expected_arches", ["gfx1030"]))
        issues = verify_fatbin_arches(Path(args.verify_fatbin), root_p, arches, check_isa=True)
        for iss in issues:
            print(f"[verify-fatbin] FAIL: {iss}", file=sys.stderr)
        if issues:
            return 2
        print(f"[verify-fatbin] OK: {args.verify_fatbin} ({', '.join(arches)})")
        return 0

    if args.diag_rocm:
        if not args.out_dir:
            print("[diag-rocm] ERROR: --diag-rocm requires --out-dir", file=sys.stderr)
            return 2
        root_p = Path(args.root) if args.root else None
        if root_p is None:
            lock = load_lockfile(repo_root)
            stack, issues = resolve_locked_therock(lock)
            if stack is None:
                for iss in issues:
                    print(f"[diag-rocm] ERROR: {iss}", file=sys.stderr)
                return 2
            root_p = stack.root
        rc = run_diag_rocm(Path(args.diag_rocm), Path(args.out_dir), root_p, full_diag=args.full_diag)
        print(f"[diag-rocm] wrote bundle to {args.out_dir} (rc={rc})")
        return rc

    if args.build:
        if not args.build_dir:
            print("[build_therock] ERROR: --build requires --build-dir", file=sys.stderr)
            return 2
        targets = [t.strip() for t in args.targets.split(",") if t.strip()] or None
        return run_build(
            repo_root,
            profile=args.profile,
            build_dir=Path(args.build_dir),
            explicit_root=args.root or None,
            archs_arg=args.arch,
            targets=targets,
            build_tests=args.tests,
            bundle_rpath=args.bundle_rpath,
            jobs=args.jobs,
            verify=args.verify,
            extra_args=args.extra_arg,
        )

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
