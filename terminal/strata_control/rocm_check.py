"""Check ROCm and HIP runtime, compiler, headers, and CMake packages for NoTensorStrata."""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

ROCM_LIB_SUBDIRS = (
    "lib",
    "lib64",
    "lib/x86_64-linux-gnu",
    "lib/x86_64-unknown-linux-gnu",
    "lib/aarch64-linux-gnu",
)


@dataclasses.dataclass
class CheckItem:
    key: str
    label: str
    status: str  # "ok" | "missing" | "warn"
    required_for: str  # "runtime" | "build" | "optional"
    path: str = ""
    detail: str = ""


def parse_os_release(path: str | Path = "/etc/os-release") -> dict[str, str]:
    """Return lowercase key->value pairs from /etc/os-release."""
    data: dict[str, str] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return data
    for line in lines:
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        k, v = line.split("=", 1)
        data[k.strip()] = v.strip().strip('"').strip("'")
    return data


def detect_distro_family(os_release: dict[str, str] | None = None, which_fn: Callable[[str], str | None] = shutil.which) -> str:
    """Return 'arch', 'debian', 'fedora', or 'other'."""
    info = os_release if os_release is not None else parse_os_release()
    tokens = (info.get("ID", "") + " " + info.get("ID_LIKE", "")).lower().split()
    if any(t in ("arch", "cachyos", "manjaro", "endeavouros", "garuda") for t in tokens) or which_fn("pacman"):
        return "arch"
    if any(t in ("ubuntu", "debian", "linuxmint", "pop") for t in tokens) or which_fn("apt-get"):
        return "debian"
    if any(t in ("fedora", "rhel", "centos", "rocky", "almalinux") for t in tokens) or which_fn("dnf"):
        return "fedora"
    return "other"


def rocm_candidate_prefixes(
    rocm_path_env: str | None = None,
    hipcc_path: str | None = None,
) -> list[Path]:
    """Ordered candidate ROCm prefixes (handles /opt/rocm and split distro prefixes like /usr)."""
    env_val = rocm_path_env if rocm_path_env is not None else os.environ.get("ROCM_PATH")
    named = Path(env_val) if env_val else Path("/opt/rocm")
    out: list[Path] = []
    for p in (named, named.parent, named.parent.parent):
        if str(p) and p not in out:
            out.append(p)
    if hipcc_path:
        try:
            prefix = Path(hipcc_path).resolve().parent.parent
            if prefix not in out:
                out.append(prefix)
        except OSError:
            pass
    for extra in (Path("/opt/rocm"), Path("/usr")):
        if extra not in out:
            out.append(extra)
    return out


def _find_in_prefixes(prefixes: Iterable[Path], rel_paths: Iterable[str], *, want_dir: bool = False) -> Path | None:
    for prefix in prefixes:
        for rel in rel_paths:
            cand = prefix / rel
            if want_dir:
                if cand.is_dir():
                    return cand
            elif cand.is_file():
                return cand
    return None


def _find_glob_in_lib_dirs(prefixes: Iterable[Path], pattern: str) -> Path | None:
    for prefix in prefixes:
        for sub in ROCM_LIB_SUBDIRS:
            d = prefix / sub
            if not d.is_dir():
                continue
            hits = sorted(d.glob(pattern))
            if hits:
                return hits[0]
    return None


def _find_clang_pp(prefixes: Iterable[Path]) -> Path | None:
    rels = (
        "llvm/bin/clang++",
        "lib/llvm/bin/clang++",
        "lib64/llvm/bin/clang++",
        "lib64/rocm/llvm/bin/clang++",
    )
    return _find_in_prefixes(prefixes, rels)


def _find_bitcode(prefixes: Iterable[Path]) -> Path | None:
    rels = (
        "amdgcn/bitcode",
        "lib/llvm/amdgcn/bitcode",
        "lib64/llvm/amdgcn/bitcode",
        "lib/amdgcn/bitcode",
        "lib64/amdgcn/bitcode",
        "lib/x86_64-linux-gnu/amdgcn/bitcode",
    )
    for prefix in prefixes:
        for rel in rels:
            cand = prefix / rel
            if cand.is_dir() and any(cand.glob("*.bc")):
                return cand
    return None


def _detect_amdhip_minor(prefixes: Iterable[Path]) -> tuple[str | None, int | None]:
    for prefix in prefixes:
        for sub in ROCM_LIB_SUBDIRS:
            d = prefix / sub
            if not d.is_dir():
                continue
            for p in sorted(d.glob("libamdhip64.so.7.*")):
                try:
                    name = p.resolve().name
                except OSError:
                    name = p.name
                m = re.search(r"libamdhip64\.so\.7\.(\d+)", name)
                if m:
                    return str(p), int(m.group(1))
    return None, None


def _probe_amd_gfx(which_fn: Callable[[str], str | None], prefixes: Iterable[Path]) -> tuple[str | None, list[str], str]:
    rocminfo = which_fn("rocminfo")
    if not rocminfo:
        hit = _find_in_prefixes(prefixes, ("bin/rocminfo",))
        rocminfo = str(hit) if hit else None
    if not rocminfo:
        return None, [], "rocminfo not found"
    try:
        out = subprocess.check_output([rocminfo], text=True, stderr=subprocess.STDOUT, timeout=5)
        arches: list[str] = []
        for m in re.finditer(r"\bgfx[0-9a-z]+\b", out):
            g = m.group(0)
            if g not in arches:
                arches.append(g)
        return rocminfo, arches, ""
    except Exception as exc:  # noqa: BLE001
        return rocminfo, [], str(exc)


_PKG_MAP = {
    "arch": {
        "hip_runtime_lib": "hip-runtime-amd",
        "hipcc": "hip-runtime-amd",
        "hip_headers": "hip-runtime-amd",
        "cmake_hip": "hip-runtime-amd",
        "cmake_hip_lang": "hip-runtime-amd",
        "rocm_clang": "rocm-llvm",
        "rocm_device_libs": "rocm-device-libs",
        "hipblas": "hipblas",
        "cmake_hipblas": "hipblas",
        "rocblas": "rocblas",
        "cmake_rocblas": "rocblas",
        "rocminfo": "rocminfo",
        "cmake": "cmake",
        "cxx": "base-devel",
        "jq": "jq",
        "openssl": "openssl",
    },
    "debian": {
        "hip_runtime_lib": "libamdhip64-dev",
        "hipcc": "hipcc",
        "hip_headers": "libamdhip64-dev",
        "cmake_hip": "libamdhip64-dev",
        "cmake_hip_lang": "rocm-hip-sdk",
        "rocm_clang": "rocm-llvm",
        "rocm_device_libs": "rocm-device-libs",
        "hipblas": "libhipblas-dev",
        "cmake_hipblas": "libhipblas-dev",
        "rocblas": "rocblas-dev",
        "cmake_rocblas": "rocblas-dev",
        "rocminfo": "rocminfo",
        "cmake": "cmake",
        "cxx": "build-essential",
        "jq": "jq",
        "openssl": "openssl",
    },
    "fedora": {
        "hip_runtime_lib": "rocm-hip-devel",
        "hipcc": "rocm-hip-devel",
        "hip_headers": "rocm-hip-devel",
        "cmake_hip": "rocm-hip-devel",
        "cmake_hip_lang": "rocm-hip-devel",
        "rocm_clang": "rocm-llvm",
        "rocm_device_libs": "rocm-device-libs",
        "hipblas": "hipblas-devel",
        "cmake_hipblas": "hipblas-devel",
        "rocblas": "rocblas-devel",
        "cmake_rocblas": "rocblas-devel",
        "rocminfo": "rocminfo",
        "cmake": "cmake",
        "cxx": "gcc-c++",
        "jq": "jq",
        "openssl": "openssl",
    },
}


def install_hint_for_missing(missing_keys: list[str], family: str) -> str:
    """Return a concise distro-appropriate package install command for missing keys."""
    if not missing_keys:
        return ""
    mapping = _PKG_MAP.get(family, {})
    pkgs: list[str] = []
    for k in missing_keys:
        pkg = mapping.get(k)
        if pkg and pkg not in pkgs:
            pkgs.append(pkg)
    if family == "arch":
        if not pkgs:
            return "sudo pacman -S --needed hip-runtime-amd hipblas rocblas rocm-llvm rocm-device-libs rocminfo cmake base-devel"
        return f"sudo pacman -S --needed {' '.join(pkgs)}"
    if family == "debian":
        if not pkgs:
            return "sudo apt-get install -y rocm-hip-sdk rocminfo cmake build-essential"
        return f"sudo apt-get install -y {' '.join(pkgs)}"
    if family == "fedora":
        if not pkgs:
            return "sudo dnf install -y rocm-hip-devel hipblas-devel rocblas-devel rocminfo cmake gcc-c++"
        return f"sudo dnf install -y {' '.join(pkgs)}"
    return "Install the ROCm HIP SDK packages for your distribution (hipcc, hip, hip-lang, hipblas, rocblas, rocm-llvm, rocm-device-libs, rocminfo)."


def inspect_rocm(
    *,
    prefixes: list[Path] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    repo_root: Path | None = None,
    dev_root: Path = Path("/dev"),
    os_release: dict[str, str] | None = None,
    probe_rocminfo: bool = True,
) -> dict:
    """Inspect host ROCm runtime, HIP compiler, headers, CMake configs, and build tools."""
    hipcc_on_path = which_fn("hipcc")
    cand_prefixes = list(prefixes) if prefixes is not None else rocm_candidate_prefixes(hipcc_path=hipcc_on_path)
    family = detect_distro_family(os_release=os_release, which_fn=which_fn)

    items: list[CheckItem] = []

    # 1. Kernel KFD + DRI render nodes (runtime / GPU access)
    kfd = dev_root / "kfd"
    render_nodes = sorted(dev_root.glob("dri/renderD*"))
    if kfd.exists():
        rw = os.access(kfd, os.R_OK | os.W_OK)
        items.append(
            CheckItem(
                key="kfd",
                label="/dev/kfd",
                status="ok" if rw else "warn",
                required_for="optional",
                path=str(kfd),
                detail="accessible" if rw else "exists, missing read/write permission (add user to render/video group)",
            )
        )
    else:
        items.append(CheckItem("kfd", "/dev/kfd", "warn", "optional", str(kfd), "missing (no active amdgpu KFD node)"))

    if render_nodes:
        rw_nodes = [p for p in render_nodes if os.access(p, os.R_OK | os.W_OK)]
        items.append(
            CheckItem(
                key="dri_render",
                label="/dev/dri/renderD*",
                status="ok" if rw_nodes else "warn",
                required_for="optional",
                path=str(render_nodes[0]),
                detail="accessible" if rw_nodes else "missing read/write permission (add user to render group)",
            )
        )

    # 2. rocminfo + GPU target probe
    if probe_rocminfo:
        rocminfo_bin, gfx_arches, probe_err = _probe_amd_gfx(which_fn, cand_prefixes)
    else:
        hit = which_fn("rocminfo") or (_find_in_prefixes(cand_prefixes, ("bin/rocminfo",)) or "")
        rocminfo_bin = str(hit) if hit else None
        gfx_arches, probe_err = [], ""

    if rocminfo_bin:
        detail = ", ".join(gfx_arches) if gfx_arches else (probe_err or "present")
        items.append(CheckItem("rocminfo", "rocminfo", "ok", "runtime", rocminfo_bin, detail))
    else:
        items.append(CheckItem("rocminfo", "rocminfo", "missing", "runtime", detail="runtime GPU topology tool missing"))

    # 3. Runtime shared libraries (required for running + linking)
    hip_rt_lib = _find_glob_in_lib_dirs(cand_prefixes, "libamdhip64.so*")
    if hip_rt_lib:
        minor_path, minor_num = _detect_amdhip_minor(cand_prefixes)
        fallback_dir = (repo_root / "rocm-user-space" / "rocm-7.2.4" / "opt" / "rocm" / "lib") if repo_root else None
        is_rdna2 = any(g.startswith("gfx103") for g in gfx_arches)
        if minor_num is not None and minor_num >= 10 and is_rdna2 and not (fallback_dir and fallback_dir.is_dir()):
            items.append(
                CheckItem(
                    "hip_runtime_lib",
                    "libamdhip64.so",
                    "warn",
                    "runtime",
                    minor_path or str(hip_rt_lib),
                    f"ROCm 10.x (so.7.{minor_num}) on {gfx_arches[0]} without rocm-user-space/rocm-7.2.4 fallback",
                )
            )
        else:
            items.append(CheckItem("hip_runtime_lib", "libamdhip64.so", "ok", "runtime", str(hip_rt_lib), hip_rt_lib.resolve().name))
    else:
        items.append(CheckItem("hip_runtime_lib", "libamdhip64.so", "missing", "runtime", detail="HIP runtime library missing"))

    hipblas_lib = _find_glob_in_lib_dirs(cand_prefixes, "libhipblas.so*")
    items.append(
        CheckItem(
            "hipblas",
            "libhipblas.so",
            "ok" if hipblas_lib else "missing",
            "runtime",
            str(hipblas_lib or ""),
            hipblas_lib.resolve().name if hipblas_lib else "hipBLAS library missing",
        )
    )

    rocblas_lib = _find_glob_in_lib_dirs(cand_prefixes, "librocblas.so*")
    items.append(
        CheckItem(
            "rocblas",
            "librocblas.so",
            "ok" if rocblas_lib else "missing",
            "runtime",
            str(rocblas_lib or ""),
            rocblas_lib.resolve().name if rocblas_lib else "rocBLAS library missing (needed for RDNA2 tuning table)",
        )
    )

    # 4. HIP / ROCm compiler + CMake packages (required for building)
    hipcc_bin = Path(hipcc_on_path) if hipcc_on_path else _find_in_prefixes(cand_prefixes, ("bin/hipcc",))
    items.append(
        CheckItem(
            "hipcc",
            "hipcc",
            "ok" if hipcc_bin else "missing",
            "build",
            str(hipcc_bin or ""),
            "present" if hipcc_bin else "HIP compiler driver missing",
        )
    )

    clang_pp = _find_clang_pp(cand_prefixes)
    items.append(
        CheckItem(
            "rocm_clang",
            "ROCm clang++",
            "ok" if clang_pp else "missing",
            "build",
            str(clang_pp or ""),
            "present" if clang_pp else "ROCm LLVM clang++ missing",
        )
    )

    bitcode_dir = _find_bitcode(cand_prefixes)
    items.append(
        CheckItem(
            "rocm_device_libs",
            "AMDGCN bitcode",
            "ok" if bitcode_dir else "missing",
            "build",
            str(bitcode_dir or ""),
            "present" if bitcode_dir else "rocm-device-libs bitcode directory missing",
        )
    )

    hip_hdr = _find_in_prefixes(cand_prefixes, ("include/hip/hip_runtime.h",))
    items.append(
        CheckItem(
            "hip_headers",
            "include/hip/hip_runtime.h",
            "ok" if hip_hdr else "missing",
            "build",
            str(hip_hdr or ""),
            "present" if hip_hdr else "HIP development headers missing",
        )
    )

    cmake_hip = _find_glob_in_lib_dirs(cand_prefixes, "cmake/hip/hip-config.cmake")
    items.append(
        CheckItem(
            "cmake_hip",
            "CMake hip package",
            "ok" if cmake_hip else "missing",
            "build",
            str(cmake_hip or ""),
            "present" if cmake_hip else "hip-config.cmake missing (find_package(hip CONFIG REQUIRED))",
        )
    )

    cmake_hip_lang = _find_glob_in_lib_dirs(cand_prefixes, "cmake/hip-lang/hip-lang-config.cmake")
    items.append(
        CheckItem(
            "cmake_hip_lang",
            "CMake hip-lang package",
            "ok" if cmake_hip_lang else "missing",
            "build",
            str(cmake_hip_lang or ""),
            "present" if cmake_hip_lang else "hip-lang-config.cmake missing (required by enable_language(HIP))",
        )
    )

    cmake_hipblas = _find_glob_in_lib_dirs(cand_prefixes, "cmake/hipblas/hipblas-config.cmake")
    items.append(
        CheckItem(
            "cmake_hipblas",
            "CMake hipblas package",
            "ok" if cmake_hipblas else "missing",
            "build",
            str(cmake_hipblas or ""),
            "present" if cmake_hipblas else "hipblas-config.cmake missing",
        )
    )

    cmake_rocblas = _find_glob_in_lib_dirs(cand_prefixes, "cmake/rocblas/rocblas-config.cmake")
    items.append(
        CheckItem(
            "cmake_rocblas",
            "CMake rocblas package",
            "ok" if cmake_rocblas else "missing",
            "build",
            str(cmake_rocblas or ""),
            "present" if cmake_rocblas else "rocblas-config.cmake missing (needed for RDNA2 tuning table)",
        )
    )

    cmake_hipblaslt = _find_glob_in_lib_dirs(cand_prefixes, "cmake/hipblaslt/hipblaslt-config.cmake")
    items.append(
        CheckItem(
            "cmake_hipblaslt",
            "CMake hipblaslt package (optional)",
            "ok" if cmake_hipblaslt else "warn",
            "optional",
            str(cmake_hipblaslt or ""),
            "present" if cmake_hipblaslt else "not found (optional; RDNA2 uses rocBLAS/hipBLAS)",
        )
    )

    # 5. Native build & launcher utilities
    cmake_bin = which_fn("cmake")
    items.append(CheckItem("cmake", "cmake", "ok" if cmake_bin else "missing", "build", str(cmake_bin or ""), "present" if cmake_bin else "cmake missing"))
    cxx_bin = which_fn("g++") or which_fn("c++")
    items.append(CheckItem("cxx", "C++ compiler (g++/c++)", "ok" if cxx_bin else "missing", "build", str(cxx_bin or ""), "present" if cxx_bin else "g++/c++ missing"))
    jq_bin = which_fn("jq")
    items.append(CheckItem("jq", "jq", "ok" if jq_bin else "missing", "runtime", str(jq_bin or ""), "present" if jq_bin else "jq missing (required by notstrata launcher)"))
    openssl_bin = which_fn("openssl")
    items.append(CheckItem("openssl", "openssl", "ok" if openssl_bin else "missing", "runtime", str(openssl_bin or ""), "present" if openssl_bin else "openssl missing"))

    missing_runtime = [it.key for it in items if it.required_for == "runtime" and it.status == "missing"]
    missing_build = [it.key for it in items if it.required_for in ("runtime", "build") and it.status == "missing"]
    warnings = [f"{it.label}: {it.detail}" for it in items if it.status == "warn"]

    return {
        "distro_family": family,
        "prefixes": [str(p) for p in cand_prefixes],
        "gfx_arches": gfx_arches,
        "runtime_ok": not missing_runtime,
        "build_ok": not missing_build,
        "missing_runtime": missing_runtime,
        "missing_build": missing_build,
        "warnings": warnings,
        "install_hint_runtime": install_hint_for_missing(missing_runtime, family),
        "install_hint_build": install_hint_for_missing(missing_build, family),
        "items": [dataclasses.asdict(it) for it in items],
    }


def format_report(report: dict, *, mode: str = "all", quiet_ok: bool = False) -> str:
    """Render concise status report of ROCm/HIP checks."""
    want_req = {"runtime"} if mode == "runtime" else {"runtime", "build", "optional"}
    missing_keys = report["missing_runtime"] if mode == "runtime" else report["missing_build"]
    hint = report["install_hint_runtime"] if mode == "runtime" else report["install_hint_build"]
    if quiet_ok and not missing_keys and not report["warnings"]:
        return ""

    lines: list[str] = []
    if quiet_ok and not missing_keys:
        lines.append("ROCm / HIP warnings:")
    else:
        arches = ", ".join(report["gfx_arches"]) if report["gfx_arches"] else "none detected"
        lines.append(f"ROCm / HIP check (distro={report['distro_family']}, gpu={arches}):")

    for it in report["items"]:
        if it["required_for"] not in want_req:
            continue
        if quiet_ok and it["status"] == "ok":
            continue
        tag = {"ok": "  [OK]", "warn": "  [WARN]", "missing": "  [MISS]"}[it["status"]]
        loc = f" ({it['path']})" if it["path"] else ""
        det = f" — {it['detail']}" if it["detail"] and (it["status"] != "ok" or it["key"] in ("rocminfo", "hip_runtime_lib", "hipblas", "rocblas")) else ""
        lines.append(f"{tag:<9} {it['label']}{loc}{det}")

    if missing_keys:
        lines.append(f"  Install missing packages ({report['distro_family']}): {hint}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check ROCm / HIP runtime and build packages for NoTensorStrata.")
    ap.add_argument("--mode", choices=("all", "build", "runtime"), default="all", help="Check runtime packages, build+runtime packages, or all")
    ap.add_argument("--repo-root", default="", help="Repo root (for checking local ROCm fallback libs)")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    ap.add_argument("--quiet-ok", action="store_true", help="Suppress OK lines when checking pre-flight")
    ap.add_argument("--warn-only", action="store_true", help="Exit 0 even if packages are missing")
    args = ap.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else None
    rep = inspect_rocm(repo_root=repo_root)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        txt = format_report(rep, mode=args.mode, quiet_ok=args.quiet_ok)
        if txt:
            print(txt)

    if args.warn_only:
        return 0
    ok = rep["runtime_ok"] if args.mode == "runtime" else rep["build_ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
