"""Unified cross-platform TheRock / ROCm discovery, tuning lookup, and fallback auditing.

Works identically on Linux and Windows so launchers, setup, CMake helpers, and CI resolve
one TheRock tree (from explicit env, an active `rocm-sdk` venv, unpacked dist trees, or system ROCm)
and surface every active fallback or workaround instead of hiding stack drift.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


#: the base scanned for unpacked TheRock trees (step 3 of the precedence): env-only, never a baked-in
#  operator path. Set NOTENSOR_THEROCK_BASE (e.g. a mount with <base>/<version> trees) to enable that step.
DEFAULT_LINUX_THEROCK_BASE = Path(os.environ["NOTENSOR_THEROCK_BASE"]) if os.environ.get("NOTENSOR_THEROCK_BASE") else None


def is_windows(platform_name: str | None = None) -> bool:
    return (platform_name or sys.platform).startswith("win")


#: arches Strata has no engine or build for, with the reason a user can act on. Mirrors engine/cmake/hip_backend.cmake's
#: rejections and setup.py's AMD_UNSUPPORTED_REASONS (the build pre-flight refuses these before CMake runs, on both OSes).
UNSUPPORTED_ARCH_REASONS = {
    "gfx1034": "Navi 24 (RX 6300 / 6400 / 6500 / Pro W6300 / W6400 / W6500M): too small for the models",
    "gfx1036": "an integrated Radeon 610M (Mendocino / Raphael) - integrated Radeons are not supported (only Strix Halo is)",
    "gfx1037": "an integrated Radeon - integrated Radeons are not supported (only Strix Halo is)",
    "gfx1152": "an integrated Radeon 860M / 840M (Krackan Point) - unvalidated / unsupported (only Strix Halo gfx1151, Strix Point gfx1150, 780M gfx1103, and 680M gfx1035 are supported)",
}


def detect_host_amd_gpus(kfd_root: str | None = None) -> list[dict]:
    """The host's AMD GPUs by exact arch, both OSes: Linux reads the kernel's KFD topology directly (no ROCm needed);
    Windows falls back to strata_control.engine_component's PCI-id / name tables over the display-class registry (a
    lazy import so the module stays standalone-usable).  Returns [{"arch", "name", "discrete"}]; arch "" = unknown."""
    if kfd_root is not None or not is_windows():
        base = Path(kfd_root or "/sys/class/kfd/kfd/topology/nodes")
        out: list[dict] = []
        if not base.is_dir():
            return out
        try:
            nodes = sorted((p for p in base.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
        except OSError:
            return out
        for node in nodes:
            try:
                props = {}
                for line in (node / "properties").read_text().splitlines():
                    k, _, v = line.partition(" ")
                    props[k] = v.strip()
                ver = int(props.get("gfx_target_version") or 0)
                if ver == 0 or int(props.get("simd_count") or 0) == 0:
                    continue        # CPU nodes and driver-less entries
            except (OSError, ValueError):
                continue
            arch = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
            name = ""
            try:        # <sysfs>/class/kfd/kfd/topology/nodes -> <sysfs>: the card's product name sits beside kfd in class/drm
                sysfs = base.parents[4]
                name = (sysfs / "class" / "drm" / f"renderD{props.get('drm_render_minor', '')}" / "device" / "product_name").read_text().strip()
            except (OSError, IndexError):
                pass
            out.append({"arch": arch, "name": name or arch, "discrete": arch not in ("gfx1035", "gfx1036", "gfx1037", "gfx1150", "gfx1151", "gfx1152", "gfx1103")})
        return out
    try:
        from strata_control import engine_component as ec
    except ImportError:                       # noqa: BLE001 - standalone module: no tables, honest empty answer
        return []
    unsupported = getattr(ec, "WIN_AMD_UNSUPPORTED_ARCH", {})
    discrete_by_arch = set(ec.WIN_AMD_DEVICE_ARCH.values())
    out = []
    for card in ec.windows_amd_cards():
        if card.get("arch"):
            out.append({"arch": card["arch"], "name": card.get("name", ""), "discrete": card["arch"] in discrete_by_arch})
    for ad in ec.windows_display_adapters():
        did = getattr(ad, "get", None) and ad.get("device")
        arch = unsupported.get(did, "")
        if arch and all(c["arch"] != arch for c in out):
            out.append({"arch": arch, "name": ad.get("name", ""), "discrete": False})
    return out


def discover_installed_targets(stack: TheRockStack) -> list[str]:
    """The arches the active TheRock tree actually ships code objects for: the .kpack filenames and, when the tool is
    there, `rocm-sdk targets`.  Empty = it cannot say (a system ROCm usually carries everything it was built for)."""
    arches: set[str] = set()
    if stack.kpack_dir is not None:
        for p in stack.kpack_dir.glob("*.kpack"):
            for m in re.finditer(r"gfx[0-9a-f]+", p.name, re.I):
                arches.add(m.group(0).lower())
    exe = shutil.which("rocm-sdk") or (str((stack.bin_dir / ("rocm-sdk.exe" if is_windows() else "rocm-sdk"))) if stack.bin_dir else None)
    if exe:
        try:
            res = subprocess.run([exe, "targets"], capture_output=True, text=True, timeout=10)
            for m in re.finditer(r"gfx[0-9a-f]+", res.stdout or "", re.I):
                arches.add(m.group(0).lower())
        except (OSError, subprocess.SubprocessError):
            pass
    return sorted(arches)


def _clean_env_path(val: str | None) -> Path | None:
    if not val:
        return None
    p = Path(val.strip().strip('"'))
    return p if p.exists() else None


def find_llvm_bin(root: Path, *, windows: bool | None = None) -> Path | None:
    win = is_windows() if windows is None else windows
    exe = "clang++.exe" if win else "clang++"
    for rel in ("lib/llvm/bin", "llvm/bin", "lib64/llvm/bin", "lib64/rocm/llvm/bin"):
        cand = root / rel
        if (cand / exe).is_file():
            return cand
    return None


def find_cmake_dir(root: Path) -> Path | None:
    for rel in ("lib/cmake", "lib64/cmake", "lib/x86_64-linux-gnu/cmake", "lib/x86_64-unknown-linux-gnu/cmake"):
        cand = root / rel
        if (cand / "hip" / "hip-config.cmake").is_file():
            return cand
    return None


def find_bitcode_dir(root: Path) -> Path | None:
    for rel in (
        "lib/llvm/amdgcn/bitcode",
        "amdgcn/bitcode",
        "lib64/llvm/amdgcn/bitcode",
        "lib/amdgcn/bitcode",
        "lib64/amdgcn/bitcode",
        "lib/x86_64-linux-gnu/amdgcn/bitcode",
    ):
        cand = root / rel
        if cand.is_dir() and any(cand.glob("*.bc")):
            return cand
    return None


def find_kpack_dir(root: Path) -> Path | None:
    for cand in (root / ".kpack", root / "kpack", root.parent / ".kpack"):
        if cand.is_dir() and any(p.is_file() for p in cand.glob("*.kpack")):
            return cand
    return None


def read_rocm_core_version(root: Path) -> str | None:
    hdr = root / "include" / "rocm-core" / "rocm_version.h"
    if hdr.is_file():
        try:
            text = hdr.read_text(encoding="utf-8", errors="replace")
            nums = [re.search(rf"#define\s+ROCM_VERSION_{k}\s+(\d+)", text) for k in ("MAJOR", "MINOR", "PATCH")]
            if all(nums):
                return ".".join(m.group(1) for m in nums if m)
        except OSError:
            pass
    ver_file = root / ".info" / "version"
    if ver_file.is_file():
        try:
            v = ver_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()[0].strip()
            if v:
                return v
        except (OSError, IndexError):
            pass
    return None


def read_hip_version(root: Path) -> tuple[str | None, int | None]:
    """Return (full_hip_version, minor_int) parsed from hip_version.h when present."""
    hdr = root / "include" / "hip" / "hip_version.h"
    if not hdr.is_file():
        return None, None
    try:
        text = hdr.read_text(encoding="utf-8", errors="replace")
        maj = re.search(r"#define\s+HIP_VERSION_MAJOR\s+(\d+)", text)
        min_m = re.search(r"#define\s+HIP_VERSION_MINOR\s+(\d+)", text)
        pat = re.search(r"#define\s+HIP_VERSION_PATCH\s+(\d+)", text)
        if maj and min_m:
            minor = int(min_m.group(1))
            full = f"{maj.group(1)}.{minor}.{pat.group(1)}" if pat else f"{maj.group(1)}.{minor}"
            return full, minor
    except OSError:
        pass
    return None, None


def read_rocblas_version(root: Path) -> str | None:
    """Return ROCBLAS_VERSION_STRING (e.g. '5.10.0.bbbcf44c3') from rocblas headers."""
    for rel in ("include/rocblas/internal/rocblas-version.h", "include/rocblas/rocblas-version.h"):
        hdr = root / rel
        if not hdr.is_file():
            continue
        try:
            text = hdr.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = re.search(r'#define\s+ROCBLAS_VERSION_STRING\s+"([^"]+)"', text)
        if m:
            return m.group(1).strip().rstrip(".")
        nums = [re.search(rf"#define\s+ROCBLAS_VERSION_{k}\s+(\S+)", text) for k in ("MAJOR", "MINOR", "PATCH", "TWEAK")]
        if nums[0] and nums[1] and nums[2]:
            base = f"{nums[0].group(1)}.{nums[1].group(1)}.{nums[2].group(1)}"
            if nums[3]:
                base += f".{nums[3].group(1)}"
            return base.rstrip(".")
    return None


def read_hip_so_version(lib_dirs: Sequence[Path]) -> tuple[str | None, int | None, int | None]:
    """Return (path, major, minor) of the highest-versioned libamdhip64.so.<major>.<minor>[...] found."""
    best_ver: tuple[int, ...] = ()
    best_hit: tuple[str, int, int] | None = None
    for d in lib_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("libamdhip64.so.*")):
            try:
                name = p.resolve().name
            except OSError:
                name = p.name
            m = re.search(r"libamdhip64\.so\.(\d+)\.(\d+)((?:\.\d+)*)", name)
            if not m:
                continue
            major, minor = int(m.group(1)), int(m.group(2))
            tail = tuple(int(x) for x in m.group(3).split(".") if x)
            ver = (major, minor, *tail)
            if best_hit is None or ver > best_ver:
                best_ver = ver
                best_hit = (str(p), major, minor)
    return best_hit if best_hit is not None else (None, None, None)


def read_hip_so_minor(lib_dirs: Sequence[Path]) -> tuple[str | None, int | None]:
    path, _, minor = read_hip_so_version(lib_dirs)
    return path, minor


def _version_sort_key(name: str) -> tuple:
    parts = []
    for tok in re.split(r"([0-9]+)", name):
        if tok.isdigit():
            parts.append((0, int(tok)))
        elif tok:
            parts.append((1, tok))
    return tuple(parts)


def rocm_sdk_paths(
    rocm_sdk_bin: str | Path | None = None,
    python_exe: str | Path | None = None,
) -> dict[str, Path]:
    """Query `rocm-sdk path` if available in the active environment."""
    cmd_base: list[str] | None = None
    if rocm_sdk_bin:
        p = Path(rocm_sdk_bin)
        if p.exists():
            cmd_base = [str(p)]
    if cmd_base is None:
        found = shutil.which("rocm-sdk") or shutil.which("rocm-sdk.exe")
        if found:
            cmd_base = [found]
    if cmd_base is None:
        py = str(python_exe or sys.executable)
        try:
            probe = subprocess.run([py, "-c", "import rocm_sdk"], capture_output=True, timeout=5)
            if probe.returncode == 0:
                cmd_base = [py, "-m", "rocm_sdk"]
        except (OSError, subprocess.SubprocessError):
            pass
    if cmd_base is None:
        return {}
    out: dict[str, Path] = {}
    for flag, key in (("--root", "root"), ("--bin", "bin"), ("--cmake", "cmake")):
        try:
            res = subprocess.run([*cmd_base, "path", flag], capture_output=True, text=True, timeout=8)
        except (OSError, subprocess.SubprocessError):
            return {}
        if res.returncode == 0 and res.stdout.strip():
            cand = Path(res.stdout.strip().splitlines()[0].strip())
            if cand.exists():
                out[key] = cand
    return out


def _collect_lib_dirs(root: Path, site_packages_roots: Sequence[Path] = ()) -> list[Path]:
    dirs: list[Path] = []
    for rel in ("lib", "lib64", "lib/rocm_sysdeps", "bin", "lib/x86_64-linux-gnu", "lib/x86_64-unknown-linux-gnu"):
        d = root / rel
        if d.is_dir() and d not in dirs:
            dirs.append(d)
    for sp in site_packages_roots:
        if not sp.is_dir():
            continue
        for pat in ("_rocm_sdk_libraries_*", "_rocm_sdk_core"):
            for pkg in sorted(sp.glob(pat)):
                for sub in ("lib", "bin"):
                    d = pkg / sub
                    if d.is_dir() and d not in dirs:
                        dirs.append(d)
    return dirs


@dataclasses.dataclass
class TheRockStack:
    kind: str  # "therock-tree" | "rocm-sdk" | "system-rocm"
    root: Path
    bin_dir: Path | None
    cmake_dir: Path | None
    llvm_bin: Path | None
    bitcode_dir: Path | None
    kpack_dir: Path | None
    lib_dirs: list[Path]
    rocm_version: str | None
    hip_version: str | None
    hip_lib_minor: int | None
    rocblas_version: str | None
    sdk_version: str | None = None
    hip_lib_major: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "root": str(self.root),
            "bin_dir": str(self.bin_dir) if self.bin_dir else "",
            "cmake_dir": str(self.cmake_dir) if self.cmake_dir else "",
            "llvm_bin": str(self.llvm_bin) if self.llvm_bin else "",
            "bitcode_dir": str(self.bitcode_dir) if self.bitcode_dir else "",
            "kpack_dir": str(self.kpack_dir) if self.kpack_dir else "",
            "lib_dirs": [str(p) for p in self.lib_dirs],
            "rocm_version": self.rocm_version or "",
            "hip_version": self.hip_version or "",
            "hip_lib_major": self.hip_lib_major,
            "hip_lib_minor": self.hip_lib_minor,
            "rocblas_version": self.rocblas_version or "",
            "sdk_version": self.sdk_version or "",
        }


def _looks_like_rocm_root(root: Path, *, windows: bool | None = None) -> bool:
    win = is_windows() if windows is None else windows
    return (
        find_cmake_dir(root) is not None
        or find_llvm_bin(root, windows=windows) is not None
        or (root / "include" / "hip" / "hip_runtime.h").is_file()
        or (win and (root / "bin" / "amdhip64_7.dll").is_file() and (root / "bin" / "rocblas.dll").is_file())
    )


def discover_therock(
    explicit_root: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    therock_base: Path | None = DEFAULT_LINUX_THEROCK_BASE,
    repo_root: str | Path | None = None,
    rocm_sdk_bin: str | Path | None = None,
    site_packages: Sequence[Path] | None = None,
    windows: bool | None = None,
) -> TheRockStack | None:
    """Resolve the active TheRock / ROCm stack identically on Linux and Windows."""
    e = env if env is not None else os.environ
    win = is_windows() if windows is None else windows

    sp_dirs = list(site_packages) if site_packages is not None else [
        Path(p) for p in sys.path if p.endswith("site-packages")
    ]

    chosen_root: Path | None = None
    chosen_kind = "therock-tree"
    sdk_ver: str | None = None

    # 1. Explicit root or env override (explicit -> NOTENSOR_THEROCK_ROOT -> ROCM_HOME -> non-default ROCM_PATH)
    candidates: list[tuple[Path, str]] = []
    if explicit_root:
        candidates.append((Path(explicit_root), "explicit"))
    for var in ("NOTENSOR_THEROCK_ROOT", "ROCM_HOME", "ROCM_PATH"):
        p = _clean_env_path(e.get(var))
        if p is not None:
            if var == "ROCM_PATH" and str(p) == "/opt/rocm":
                continue   # Linux distro default; let active rocm-sdk / unpacked TheRock take priority unless requested
            candidates.append((p, var))

    # Prebuilt zero-compile runtime bundled inside <repo_root>/terminal/therock-runtime
    rt_term = (Path(repo_root) / "terminal") if repo_root else Path(__file__).resolve().parents[1]
    candidates.append((rt_term / "therock-runtime", "prebuilt-runtime"))
    if repo_root is not None:
        candidates.append((Path(repo_root) / "therock" / "current", "hub-runtime"))

    for cand, kind in candidates:
        if _looks_like_rocm_root(cand, windows=win):
            chosen_root = cand
            chosen_kind = "system-rocm" if str(cand) == "/opt/rocm" else ("prebuilt-runtime" if kind == "prebuilt-runtime" else ("engine-runtime" if kind == "engine-runtime" else "therock-tree"))
            break

    # 2. Active Python venv `rocm-sdk` (Linux or Windows wheels)
    sdk_info: dict[str, Path] = {}
    if chosen_root is None:
        sdk_info = rocm_sdk_paths(rocm_sdk_bin=rocm_sdk_bin)
        if "root" in sdk_info and _looks_like_rocm_root(sdk_info["root"], windows=win):
            chosen_root = sdk_info["root"]
            chosen_kind = "rocm-sdk"

    # 3. Unpacked local TheRock trees under therock_base (NOTENSOR_THEROCK_BASE/<ver>)
    if chosen_root is None and therock_base is not None and therock_base.is_dir():
        vers = [
            p for p in therock_base.iterdir()
            if p.is_dir() and re.match(r"^[0-9]", p.name) and _looks_like_rocm_root(p, windows=win)
        ]
        if vers:
            vers.sort(key=lambda p: _version_sort_key(p.name))
            chosen_root = vers[-1]
            chosen_kind = "therock-tree"

    # 4. System ROCm fallback (/opt/rocm on Linux)
    # 24.12. (lead): the engines' OWN runtime - the `rocm` symlink beside each built engine binary ($ORIGIN/rocm, the
    # DT_RPATH the engines load libamdhip64/librocblas from) - is the ground truth of what a serve will run against.
    # Before this, a dev/release tree with its runtime at that symlink fell through to /opt/rocm (system ROCm 7.17,
    # rocBLAS 5.8.0) and every family was handed a 5.8.0 tuning table the engine then rejected ("[nemochonk/hhs] tuning table
    # skipped: rocBLAS version mismatch") - the tuned GEMMs were silently OFF for nemochonk and glimmer. Checked in
    # per-engine order so the first engine whose runtime exists wins (they share one dist in practice).
    if chosen_root is None:
        for _eng in ("qwen4_lite", "qwen38-flash-next", "glimmer", "nemochonk"):
            _rt = rt_term / _eng / "rocm"
            if _rt.exists() and _looks_like_rocm_root(_rt, windows=win):
                chosen_root = _rt.resolve()
                chosen_kind = "engine-runtime"
                break
    if chosen_root is None and not win:
        sys_rocm = Path("/opt/rocm")
        if sys_rocm.is_dir() and _looks_like_rocm_root(sys_rocm, windows=False):
            chosen_root = sys_rocm
            chosen_kind = "system-rocm"

    if chosen_root is None:
        return None

    lib_dirs = _collect_lib_dirs(chosen_root, sp_dirs if chosen_kind == "rocm-sdk" else ())
    bin_dir = sdk_info.get("bin") or (chosen_root / "bin" if (chosen_root / "bin").is_dir() else None)
    cmake_dir = sdk_info.get("cmake") or find_cmake_dir(chosen_root)
    llvm_bin = find_llvm_bin(chosen_root, windows=win)
    bitcode_dir = find_bitcode_dir(chosen_root)
    kpack_dir = find_kpack_dir(chosen_root)
    rocm_ver = read_rocm_core_version(chosen_root)
    hip_ver, hip_minor_hdr = read_hip_version(chosen_root)
    _, hip_major_so, hip_minor_so = read_hip_so_version(lib_dirs)
    hip_major = hip_major_so if hip_major_so is not None else (int(hip_ver.split(".", 1)[0]) if hip_ver and hip_ver.split(".", 1)[0].isdigit() else None)
    hip_minor = hip_minor_so if hip_minor_so is not None else hip_minor_hdr
    rocblas_ver = read_rocblas_version(chosen_root)
    if chosen_kind == "therock-tree" and not sdk_ver and re.match(r"^[0-9]", chosen_root.name):
        sdk_ver = chosen_root.name

    return TheRockStack(
        kind=chosen_kind,
        root=chosen_root,
        bin_dir=bin_dir,
        cmake_dir=cmake_dir,
        llvm_bin=llvm_bin,
        bitcode_dir=bitcode_dir,
        kpack_dir=kpack_dir,
        lib_dirs=lib_dirs,
        rocm_version=rocm_ver,
        hip_version=hip_ver,
        hip_lib_minor=hip_minor,
        rocblas_version=rocblas_ver,
        sdk_version=sdk_ver,
        hip_lib_major=hip_major,
    )


def validate_hip_targets(
    requested: Sequence[str],
    host_gpus: Sequence[Mapping[str, Any]] | None,
    installed_targets: Sequence[str],
    *,
    gfx906_opt_in: bool = False,
) -> dict[str, Any]:
    """The build pre-flight: which HIP architectures to compile for, and every rejection or warning BEFORE CMake runs.

    requested: the caller's --arch / STRATA_HIP_ARCHS (possibly empty = auto-select from the host's cards);
    host_gpus: detect_host_amd_gpus() output; installed_targets: discover_installed_targets() output.
    Returns {"selected", "problems", "warnings"}: selected = the arch list to build (may be empty on refusal);
    problems = reason-specific refusals (unsupported arch, GCN/wave64, integrated-only host); warnings = things that
    build and run but degrade (a gfx1031 card on a gfx1030-only tree gets its two clean routes spelled out).
    """
    problems: list[str] = []
    warnings: list[str] = []
    req = [a.split(":", 1)[0].strip().lower() for a in requested if str(a).strip()]

    for arch in req:
        if arch in UNSUPPORTED_ARCH_REASONS:
            problems.append(f"{arch}: not supported - {UNSUPPORTED_ARCH_REASONS[arch]}")
        elif re.match(r"^gfx9", arch) and arch != "gfx906":
            problems.append(f"{arch}: wave64 GCN/CDNA - Strata's kernels need wave32 (RDNA2 and newer)")
        elif re.match(r"^(gfx7|gfx8)", arch):
            problems.append(f"{arch}: pre-RDNA GCN - Strata needs RDNA2 or newer wave32")
        elif arch == "gfx906" and not gfx906_opt_in:
            problems.append("gfx906: needs its own opt-in (-DSTRATA_HIP_GFX906=ON; docs/AMD_HIP.md)")
    if problems:
        return {"selected": [], "problems": problems, "warnings": warnings}

    selected = list(dict.fromkeys(req))
    if not selected:
        hosts = [g for g in (host_gpus or []) if g.get("arch")]
        usable = [g for g in hosts if g["arch"] not in UNSUPPORTED_ARCH_REASONS and not re.match(r"^(gfx7|gfx8|gfx9)", g["arch"])]
        discrete = [g for g in usable if g.get("discrete")]
        pick = discrete or usable
        if not pick:
            if hosts:
                for g in hosts:
                    problems.append(f"{g['arch']} ({g.get('name', '')}): not supported - {UNSUPPORTED_ARCH_REASONS.get(g['arch'], 'no wave32 RDNA2/RDNA3 build')}")
            else:
                problems.append("no AMD GPU detected - pass --arch explicitly to build anyway")
            return {"selected": [], "problems": problems, "warnings": warnings}
        selected = sorted({g["arch"] for g in pick})
        warnings.append("arch auto-selected from the host's card(s): " + ", ".join(selected))

    # tree coverage: the two clean routes when a discrete RDNA2 sibling meets a gfx1030-only TheRock tree.
    # In auto-detect mode (requested empty), fall back automatically to gfx1030 when installed_targets only ships gfx1030
    # so out-of-the-box builds (e.g. build-windows.ps1 on rocm[device-gfx1030]) succeed instead of building an absent target.
    if installed_targets:
        out_selected: list[str] = []
        for arch in selected:
            if arch in installed_targets or arch == "gfx906":
                out_selected.append(arch)
                continue
            base = arch.split(":", 1)[0]
            if base in ("gfx1031", "gfx1032") and "gfx1030" in installed_targets:
                if not req:
                    warnings.append(
                        f"the TheRock tree ships gfx1030 code objects only, not {base}: auto-selecting gfx1030 fallback "
                        f"(run with HSA_OVERRIDE_GFX_VERSION=10.3.0, or install device-{base} and pass --arch {base})")
                    if "gfx1030" not in out_selected:
                        out_selected.append("gfx1030")
                    continue
                warnings.append(
                    f"the TheRock tree ships gfx1030 code objects only, not {base}: either install its device-{base} package "
                    f"and build -DCMAKE_HIP_ARCHITECTURES={base}, or build for gfx1030 and run the card with "
                    "HSA_OVERRIDE_GFX_VERSION=10.3.0 (discrete RDNA2 fallback, untuned rocBLAS)")
            else:
                warnings.append(f"the active TheRock tree does not list code objects for {arch} - the build may fail or the engine may refuse the card")
            out_selected.append(arch)
        selected = out_selected
    return {"selected": selected, "problems": problems, "warnings": warnings}


def _normalize_geom_tag(geometry: str | None) -> str:
    if not geometry or geometry == "flash_next":
        return ""
    return geometry.replace("_", "")


def resolve_rocblas_tuning(
    tools_hip_dir: Path,
    arch: str = "gfx1030",
    *,
    geometry: str | None = "q4_lite",
    rocblas_version: str | None = None,
    os_tag: str | None = None,
) -> tuple[str | None, str]:
    """Return (path_for_STRATA_ROCBLAS_TUNING, mode) without hardcoding old library builds.

    When an exact `<arch>-rocblas-<rocblas_version>[-<geom>].txt` matches, return that file.
    Otherwise return `tools_hip_dir` itself (`mode='dir-auto'`), which the engine scans dynamically
    at runtime against the loaded library's `rocblas_get_version_string()`.
    """
    base_arch = arch.split(":", 1)[0]
    geom_tag = _normalize_geom_tag(geometry)
    if rocblas_version and tools_hip_dir.is_dir():
        clean_ver = rocblas_version.strip().rstrip(".")
        eff_os = (os_tag or ("windows" if is_windows() else "linux")).strip().lower()
        candidates: list[Path] = []
        if geom_tag:
            candidates.append(tools_hip_dir / f"{base_arch}-rocblas-{clean_ver}-{eff_os}-{geom_tag}.txt")
            if geometry and geometry != geom_tag:
                candidates.append(tools_hip_dir / f"{base_arch}-rocblas-{clean_ver}-{eff_os}-{geometry}.txt")
        candidates.append(tools_hip_dir / f"{base_arch}-rocblas-{clean_ver}-{eff_os}.txt")
        if geom_tag:
            candidates.append(tools_hip_dir / f"{base_arch}-rocblas-{clean_ver}-{geom_tag}.txt")
            if geometry and geometry != geom_tag:
                candidates.append(tools_hip_dir / f"{base_arch}-rocblas-{clean_ver}-{geometry}.txt")
        candidates.append(tools_hip_dir / f"{base_arch}-rocblas-{clean_ver}.txt")
        for cand in candidates:
            if cand.is_file():
                return str(cand), "exact"
        # Header commit hash length (e.g. cmake 11-char vs DLL 7-char) can differ; match by active sha16 dir + os + geom.
        if re.fullmatch(r"[0-9a-f]{16}", tools_hip_dir.name):
            suf = f"-{eff_os}-{geom_tag}.txt" if geom_tag else f"-{eff_os}.txt"
            prefix = f"{base_arch}-rocblas-"
            for cand in sorted(tools_hip_dir.glob(f"{prefix}*{suf}")):
                if not geom_tag:
                    mid = cand.name[len(prefix):-len(suf)]
                    if "-" in mid and not mid.endswith("-dirty"):
                        continue
                head = cand.read_text(encoding="utf-8", errors="replace")[:1024]
                if f"os={eff_os}" in head and f"lib={tools_hip_dir.name}" in head:
                    return str(cand), "exact"
        return str(tools_hip_dir), "dir-auto-missing"
    if tools_hip_dir.is_dir():
        return str(tools_hip_dir), "dir-auto"
    return None, "missing-dir"


def audit_fallbacks(
    stack: TheRockStack | None,
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    tools_hip_dir: Path | None = None,
    arch: str = "gfx1030",
    geometry: str | None = "q4_lite",
    windows: bool | None = None,
) -> list[dict[str, str]]:
    """List every active ROCm/TheRock fallback or workaround so upgrades never silently degrade."""
    e = env if env is not None else os.environ
    win = is_windows() if windows is None else windows
    items: list[dict[str, str]] = []

    if stack is None:
        items.append({"code": "no_rocm_stack", "severity": "warn", "detail": "No TheRock or system ROCm installation found"})
        return items

    if e.get("NOTENSOR_ROCM_FALLBACK"):
        items.append({
            "code": "retired_rocm_fallback_env",
            "severity": "warn",
            "detail": "NOTENSOR_ROCM_FALLBACK is retired; build against the pinned TheRock tree (therock.lock.json)",
        })

    is_broken_7x = (
        stack.hip_lib_major in (None, 7)
        and stack.hip_lib_minor is not None
        and 10 <= stack.hip_lib_minor <= 16
    )
    if not win and stack.kind == "system-rocm":
        if is_broken_7x:
            items.append({
                "code": "rocm_10_broken_system",
                "severity": "warn",
                "detail": (
                    f"System libamdhip64.so.7.{stack.hip_lib_minor} ({stack.root}) is in the known-broken "
                    "ROCm 10.0/10.1 range; use the pinned TheRock tree (therock.lock.json)"
                ),
            })
        else:
            items.append({
                "code": "system_rocm_active",
                "severity": "info",
                "detail": (
                    f"System ROCm ({stack.root}) active; hermetic builds bind directly to the pinned "
                    "TheRock tree (therock.lock.json)"
                ),
            })

    if tools_hip_dir is not None and not e.get("STRATA_ROCBLAS_TUNING"):
        _, mode = resolve_rocblas_tuning(
            tools_hip_dir, arch=arch, geometry=geometry, rocblas_version=stack.rocblas_version
        )
        if mode == "dir-auto-missing":
            items.append({
                "code": "rocblas_table_missing",
                "severity": "warn",
                "detail": (
                    f"No tuning table in {tools_hip_dir} for {arch} / rocBLAS {stack.rocblas_version}; "
                    "prefill falls back to untuned rocBLAS kernels until tune_rocblas_v2 re-tunes"
                ),
            })

    has_unpacked_rocblas = (
        stack.kind == "system-rocm"
        and (
            (stack.root / "lib" / "rocblas" / "library").is_dir()
            or (stack.root / "lib64" / "rocblas" / "library").is_dir()
        )
    )
    if (
        stack.kpack_dir is None
        and not has_unpacked_rocblas
        and stack.rocm_version
        and stack.rocm_version.startswith("10.")
    ):
        if not e.get("ROCM_KPACK_PATH"):
            items.append({
                "code": "kpack_missing",
                "severity": "warn",
                "detail": f"TheRock {stack.rocm_version} at {stack.root} has no .kpack archive dir and ROCM_KPACK_PATH is unset",
            })

    if e.get("HSA_ENABLE_SDMA") == "0":
        items.append({"code": "sdma_disabled", "severity": "info", "detail": "HSA_ENABLE_SDMA=0 workaround active"})
    if e.get("GPU_ENABLE_PAL_SDMA"):
        items.append({"code": "pal_sdma_override", "severity": "info", "detail": f"GPU_ENABLE_PAL_SDMA={e.get('GPU_ENABLE_PAL_SDMA')}"})
    if e.get("GPU_PINNED_MIN_XFER_SIZE"):
        items.append({
            "code": "pinned_xfer_override",
            "severity": "info",
            "detail": f"GPU_PINNED_MIN_XFER_SIZE={e.get('GPU_PINNED_MIN_XFER_SIZE')}",
        })
    if e.get("HSA_OVERRIDE_GFX_VERSION"):
        ov = e["HSA_OVERRIDE_GFX_VERSION"].strip()
        m_ov = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", ov)
        ov_gfx = f"gfx{int(m_ov.group(1))}{int(m_ov.group(2)):x}{int(m_ov.group(3)):x}" if m_ov else ov
        detail = f"HSA_OVERRIDE_GFX_VERSION={ov} active (discrete RDNA2 card fallback)"
        real = (arch or "").split(":", 1)[0]
        if real and real != ov and real != ov_gfx:
            detail += f" - the card reports {real}"
        elif real and real == ov_gfx:
            detail += f" - runtime presents device as {real}"
        items.append({"code": "hsa_gfx_override", "severity": "info", "detail": detail})
    if win and e.get("STRATA_WIN_HIP_RISKY", "0") not in ("", "0"):
        items.append({"code": "win_hip_risky_on", "severity": "warn", "detail": "STRATA_WIN_HIP_RISKY=1 enables risky async/overlap paths"})

    return items


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified cross-platform TheRock / ROCm resolver & fallback auditor.")
    ap.add_argument("--root", default="", help="Explicit TheRock / ROCm root directory")
    ap.add_argument("--repo-root", default="", help="NoTensorStrata repo root")
    ap.add_argument("--tools-hip", default="", help="terminal/tools/hip directory for rocBLAS table lookup")
    ap.add_argument("--arch", default="gfx1030", help="Target GPU arch (e.g. gfx1030)")
    ap.add_argument("--geometry", default="q4_lite", help="Compiled engine geometry (e.g. q4_lite, flash_next)")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    ap.add_argument("--audit", action="store_true", help="Print active fallback/workaround audit lines to stderr")
    ap.add_argument("--host-gpus", action="store_true", help="Print the host's AMD GPUs by exact arch and exit")
    ap.add_argument("--check-build", action="store_true",
                    help="Build pre-flight: validate --arch against the host's cards and the tree's targets; exit 2 on refusal")
    args = ap.parse_args(argv)

    if args.host_gpus:
        print(json.dumps(detect_host_amd_gpus(), indent=2))
        return 0
    if args.check_build:
        req = [a for a in re.split("[;, ]+", args.arch.strip()) if a] if args.arch.strip() else []
        host = detect_host_amd_gpus()
        stack = discover_therock(args.root or None)
        installed = discover_installed_targets(stack) if stack else []
        verdict = validate_hip_targets(req, host, installed)
        for p in verdict["problems"]:
            print(f"[therock] REFUSED {p}", file=sys.stderr)
        for w in verdict["warnings"]:
            print(f"[therock] NOTE {w}", file=sys.stderr)
        if verdict["selected"]:
            print(" ".join(verdict["selected"]))
            return 0
        return 2

    repo_root = Path(args.repo_root).resolve() if args.repo_root else None
    tools_hip = Path(args.tools_hip).resolve() if args.tools_hip else (
        (repo_root / "terminal" / "tools" / "hip") if repo_root else None
    )
    stack = discover_therock(args.root or None)
    tuning_path, tuning_mode = (
        resolve_rocblas_tuning(tools_hip, arch=args.arch, geometry=args.geometry,
                               rocblas_version=stack.rocblas_version if stack else None)
        if tools_hip else (None, "no-dir")
    )
    fallbacks = audit_fallbacks(stack, repo_root=repo_root, tools_hip_dir=tools_hip,
                                arch=args.arch, geometry=args.geometry)
    payload = {
        "os": "windows" if is_windows() else "linux",
        "stack": stack.to_dict() if stack else None,
        "rocblas_tuning": tuning_path or "",
        "rocblas_tuning_mode": tuning_mode,
        "fallbacks": fallbacks,
    }
    if args.audit:
        if stack is None:
            print("[therock] WARN: no ROCm/TheRock stack discovered", file=sys.stderr)
        else:
            print(
                f"[therock] kind={stack.kind} root={stack.root} rocm={stack.rocm_version or '?'} "
                f"hip={stack.hip_version or '?'} rocblas={stack.rocblas_version or '?'} "
                f"kpack={'yes' if stack.kpack_dir else 'no'} tuning={tuning_mode}",
                file=sys.stderr,
            )
        for fb in fallbacks:
            print(f"[therock] {fb['severity'].upper()} {fb['code']}: {fb['detail']}", file=sys.stderr)
    if args.json:
        print(json.dumps(payload, indent=2))
    elif not args.audit:
        print(json.dumps(payload))
    return 0 if stack is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
