"""Hardware- and quant-aware setup advisor and CLI for Qwen4-35B-A3B (`q4_lite`).

Inspects:
- CPU ISA (`AVX-512` full/basic vs `AVX2`) and core/L3 topology (reusing `doctor.AVX512_FULL`),
- System RAM (`MemTotal` / `MemAvailable`),
- GPU backend & architecture (`RDNA2 gfx103x`, `RDNA3 gfx110x`, `RDNA3.5/APU UMA gfx115x`,
  `RDNA4 gfx120x`, `CDNA gfx9xx`, CUDA `sm_*`), discrete vs unified memory, VRAM capacity
  while preserving a `>= 1024 MiB` (1 GiB) reserve,
- Local selected quant packs (`pack-*`, `trunk40-*.gguf`, `engram/*`) and drafters
  (`dflash2-q4-*.pack`, `mtp-q4-rt`),

then computes resident expert headroom for full KV vs RAM KV streaming (`--kv-resident N`) and
`DFlash2` vs `MTP`, explains why each option fits or helps, and interactively asks the user before
saving default preferences (`--plan` is strictly read-only).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import platform
import re
import shutil
import ctypes
import struct
import subprocess
import sys
import time
from typing import Any, Callable

from . import doctor, drafting, layout, model_profiles, model_state, therock
from . import vision_reader
from .manifests import q40 as q40_manifest

MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

DEFAULT_VRAM_RESERVE_MIB = 2048   # 06.12.: raised from 1024 - on a card that also drives the desktop, other applications
# took ~640 MiB of a 1 GiB load-time reserve within an hour of live use, and the engine does not re-read free VRAM
# after the load: past the reserve the driver evicts live buffers (KFD eviction stalls)
DEFAULT_CONTEXT = 262_144
DEFAULT_KV_RESIDENT = 32_768
HOST_RAM_SAFETY_GIB = 4.0

# q4_lite measured geometry constants (engine/include/strata/core/geometries/q4_lite.hpp)
Q4_N_LAYERS = 40
Q4_N_QSA_LAYERS = 10
Q4_EXPERT_SLOTS_TOTAL = 10_240          # 40 layers * 256 experts
Q4_KV_HEADS = 2
Q4_HEAD_DIM = 256
# 2 (K+V) * 10 QSA layers * 2 kv_heads * 256 head_dim * bytes_per_elem
Q4_KV_BYTES_PER_TOKEN = {
    "fp16": Q4_N_QSA_LAYERS * 2 * Q4_KV_HEADS * Q4_HEAD_DIM * 2,   # 20,480 B/tok (2.67 GiB @ 140K)
    "int8": Q4_N_QSA_LAYERS * 2 * Q4_KV_HEADS * Q4_HEAD_DIM * 1,   # 10,240 B/tok (roughly 1:1)
    "fp8": Q4_N_QSA_LAYERS * 2 * Q4_KV_HEADS * Q4_HEAD_DIM * 1,    # 10,240 B/tok (RDNA4 hardware FP8)
    # the two other cells the engine takes (generate.cpp --kv): 576 and 816 bytes per 1,024 values against int8's 1,056 -
    # priced against the table's "roughly 1:1" int8 (the owner, 08.12.: int8 is the baseline on RDNA2, q4_0 the fork's
    # rotated 4-bit, k8v4 int8 K with rotated q4_0 V)
    "q4_0": Q4_N_QSA_LAYERS * 2 * Q4_KV_HEADS * Q4_HEAD_DIM * 9 // 16,   # 5,760 B/tok
    "k8v4": Q4_N_QSA_LAYERS * 2 * Q4_KV_HEADS * Q4_HEAD_DIM * 51 // 64,  # 8,160 B/tok
    # the model's own 4-bit cache (kv_nvfp4.hpp): 128 B of E2M1 + 16 B of UE4M3FN scales a (cell, head) - q4_0's row size
    "nvfp4": Q4_N_QSA_LAYERS * 2 * Q4_KV_HEADS * (Q4_HEAD_DIM // 2 + Q4_HEAD_DIM // 16),   # 5,760 B/tok
}
KV_FORMATS = ("fp16", "int8", "q4_0", "k8v4", "nvfp4")                       # what a person may choose (fp8 is RDNA4's own rule)

# Measured non-expert VRAM base on RX 6800 16 GiB (with trunk + dense + prompt borrow + buffers, excl. drafter weights & KV)
# Derived from standing/kv-followup measurements:
#   16 GiB card (16,368 MiB), base140 (2.67 GiB KV, ~2,131 MiB MTP) -> 5,224 slots @ ~1.32 MiB/slot -> ~1,186 MiB free
#   kvr32k_140 (0.63 GiB KV, ~2,131 MiB MTP) -> 6,986 slots
#   df2q4_100  (1.91 GiB KV, ~449 MiB DF2)   -> 7,099 slots
Q4_TRUNK_BASE_MIB = 3_650.0             # dense + shared + embed/head + prompt borrow + graph/runtime overhead (MiB)
Q4_MTP_VRAM_MIB = 2_131.0               # mtp-q4-rt Q8_0 measured in logs (experts 816 + dense 580 + ring/buffers)
Q4_DF2_OVERHEAD_MIB = 62.0              # DFlash2 KV ring + draft-head/scratch buffers above pack file size


@dataclass
class CpuProfile:
    model_name: str
    physical_cores: int
    logical_cores: int
    l3_mib: float | None
    isa_class: str                      # "avx512_full" | "avx512_basic" | "avx2" | "other"
    flags: list[str] = field(default_factory=list)


@dataclass
class GpuProfile:
    backend: str                        # "hip" | "cuda" | "cpu"
    arch: str                           # e.g. "gfx1030", "gfx1100", "gfx1151", "gfx1201", "sm_120", "cpu"
    family: str                         # "rdna2" | "rdna3" | "rdna35_apu" | "rdna4" | "cdna" | "cuda" | "other"
    name: str
    vram_total_mib: int
    vram_free_mib: int
    is_uma: bool
    has_wmma: bool
    supports_fp8_kv: bool
    sh_stream_safe: bool
    dflash2_max_spec: int
    rocblas_version: str | None = None


@dataclass
class MemoryProfile:
    ram_total_gib: float
    ram_avail_gib: float


@dataclass
class QuantAsset:
    name: str
    tag: str
    pack_dir: Path
    trunk_gguf: Path | None
    native_experts: bool
    experts_mib: float
    slot_mib: float
    total_disk_gib: float


@dataclass
class DrafterAsset:
    kind: str                           # "dflash2" | "mtp"
    name: str
    path: Path
    vram_est_mib: float
    vocab_path: Path | None = None
    pack_quant: str | None = None       # "q4_0" | "q8_0" | "q8_0_mtp"
    valid: bool = True


@dataclass
class ScenarioEstimate:
    label: str
    drafter: str                        # "dflash2" | "mtp"
    drafter_name: str
    kv_format: str                      # "nvfp4" | "fp16" | "int8" | "q4_0" | "k8v4" | "fp8"
    kv_resident: int                    # 0 = full context in VRAM; N > 0 = N cells resident in VRAM, rest in host RAM
    kv_vram_mib: float
    kv_host_ram_gib: float
    resident_slots: int
    resident_pct: float
    vram_free_est_mib: float
    fits_vram: bool
    fits_ram: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class SetupPlan:
    cpu: CpuProfile
    gpu: GpuProfile
    memory: MemoryProfile
    quant: QuantAsset
    all_quants: list[QuantAsset]
    drafters: list[DrafterAsset]
    context: int
    reserve_mib: int
    kv_format: str
    scenarios: list[ScenarioEstimate]
    recommend_kv_resident: int          # 0 or 32768
    kv_reason: str
    recommend_drafter: str              # "dflash2" | "mtp"
    recommend_drafter_path: Path | None
    recommend_vocab_path: Path | None
    drafter_reason: str
    recommended_env: dict[str, str]
    recommended_args: list[str]
    warnings: list[str] = field(default_factory=list)


def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _win_detect_cpu() -> CpuProfile:
    """Detect CPU model, core counts, and AVX-512 / AVX2 flags on Windows."""
    model_name = platform.processor() or "Unknown CPU"
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
            if isinstance(val, str) and val.strip():
                model_name = val.strip()
    except OSError:
        pass
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2)
    try:
        import psutil  # type: ignore
        pc = psutil.cpu_count(logical=False)
        if pc and pc > 0:
            physical = int(pc)
    except Exception:
        pass
    flags: list[str] = []
    isa_class = "other"
    try:
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        has_avx2 = bool(k32.IsProcessorFeaturePresent(40))   # PF_AVX2_INSTRUCTIONS_AVAILABLE
        has_avx512f = bool(k32.IsProcessorFeaturePresent(41))  # PF_AVX512F_INSTRUCTIONS_AVAILABLE
        if has_avx512f:
            flags.extend(["avx2", "avx512f"])
            isa_class = "avx512_full"
        elif has_avx2:
            flags.extend(["avx2", "fma"])
            isa_class = "avx2"
    except Exception:
        pass
    return CpuProfile(
        model_name=model_name,
        physical_cores=physical,
        logical_cores=logical,
        l3_mib=None,
        isa_class=isa_class,
        flags=sorted(set(flags)),
    )


def _win_detect_memory() -> MemoryProfile:
    """Read total and available host RAM in GiB via GlobalMemoryStatusEx on Windows."""
    class _MemStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    try:
        ms = _MemStatusEx()
        ms.dwLength = ctypes.sizeof(_MemStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
            return MemoryProfile(
                ram_total_gib=round(ms.ullTotalPhys / GiB, 2),
                ram_avail_gib=round(ms.ullAvailPhys / GiB, 2),
            )
    except Exception:
        pass
    return MemoryProfile(ram_total_gib=0.0, ram_avail_gib=0.0)


def _win_amd_gpu_info() -> tuple[str | None, int, int]:
    """Read AMD adapter marketing name and dedicated VRAM (MiB) from Windows display registry."""
    try:
        import winreg
        base_key = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_key) as root:
            idx = 0
            best: tuple[str | None, int, int] = (None, 0, 0)
            while True:
                try:
                    sub = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as sk:
                        desc, _ = winreg.QueryValueEx(sk, "DriverDesc")
                        if not isinstance(desc, str) or not re.search(r"AMD|Radeon", desc, re.I):
                            continue
                        vram_b = 0
                        for vname in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                            try:
                                raw, _ = winreg.QueryValueEx(sk, vname)
                                if isinstance(raw, int) and raw > 0:
                                    vram_b = raw
                                    break
                                if isinstance(raw, (bytes, bytearray)) and len(raw) >= 4:
                                    vram_b = int.from_bytes(raw[:8].ljust(8, b"\x00"), "little")
                                    if vram_b > 0:
                                        break
                            except OSError:
                                pass
                        t_mib = vram_b // MiB if vram_b > 0 else 0
                        if t_mib >= best[1]:
                            best = (desc.strip(), t_mib, t_mib)
                except OSError:
                    continue
            return best
    except Exception:
        return (None, 0, 0)


def detect_cpu(cpuinfo_path: str = "/proc/cpuinfo") -> CpuProfile:
    """Detect CPU model, core counts, L3 size, and AVX-512 vs AVX2 capability."""
    if os.name == "nt" and cpuinfo_path == "/proc/cpuinfo":
        return _win_detect_cpu()
    text = _read_text(cpuinfo_path) or ""
    model_name = platform.processor() or "Unknown CPU"
    flags: set[str] = set()
    phys_ids: set[tuple[str, str]] = set()
    logical = 0
    cur_phys = "0"
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k = k.strip().lower()
        v = v.strip()
        if k == "processor":
            logical += 1
        elif k == "model name" and model_name in ("", "Unknown CPU", platform.processor()):
            model_name = v
        elif k == "physical id":
            cur_phys = v
        elif k == "core id":
            phys_ids.add((cur_phys, v))
        elif k == "flags" and not flags:
            flags = set(v.split())
    logical = logical or (os.cpu_count() or 1)
    physical = len(phys_ids) if phys_ids else max(1, logical // 2)

    if doctor.AVX512_FULL <= flags:
        isa_class = "avx512_full"
    elif {"avx512f", "avx512bw"} <= flags:
        isa_class = "avx512_basic"
    elif {"avx2", "fma"} <= flags:
        isa_class = "avx2"
    else:
        isa_class = "other"

    l3_mib: float | None = None
    l3_txt = _read_text("/sys/devices/system/cpu/cpu0/cache/index3/size")
    if l3_txt:
        m = re.match(r"^(\d+)([KM])$", l3_txt.strip(), re.I)
        if m:
            val = int(m.group(1))
            l3_mib = val / 1024.0 if m.group(2).upper() == "K" else float(val)

    return CpuProfile(
        model_name=model_name,
        physical_cores=physical,
        logical_cores=logical,
        l3_mib=l3_mib,
        isa_class=isa_class,
        flags=sorted(f for f in flags if f.startswith(("avx", "fma"))),
    )


def detect_memory(meminfo_path: str = "/proc/meminfo") -> MemoryProfile:
    """Read total and available host RAM in GiB from /proc/meminfo (or GlobalMemoryStatusEx on Windows)."""
    if os.name == "nt" and meminfo_path == "/proc/meminfo":
        return _win_detect_memory()
    text = _read_text(meminfo_path) or ""
    total_kb = 0
    avail_kb = 0
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = int(line.split()[1])
    if total_kb == 0:
        return MemoryProfile(ram_total_gib=0.0, ram_avail_gib=0.0)
    return MemoryProfile(
        ram_total_gib=round(total_kb / MiB, 2),
        ram_avail_gib=round((avail_kb or total_kb) / MiB, 2),
    )


def classify_gpu(
    backend: str,
    arch: str,
    name: str,
    vram_total_mib: int,
    vram_free_mib: int | None = None,
    rocblas_version: str | None = None,
) -> GpuProfile:
    """Classify RDNA / CDNA / CUDA GPU capabilities accurately."""
    arch_l = (arch or "").split(":")[0].strip().lower()
    back_l = (backend or "cpu").strip().lower()
    free_mib = vram_total_mib if vram_free_mib is None else vram_free_mib
    is_uma = arch_l in drafting.IGPU_ARCHS

    if back_l == "hip":
        if is_uma:
            family = "rdna35_apu" if arch_l.startswith("gfx115") else ("rdna3_apu" if arch_l.startswith("gfx11") else "rdna2_apu")
            has_wmma = arch_l.startswith(("gfx11", "gfx12"))
            supports_fp8 = arch_l.startswith("gfx12")
            sh_stream_safe = False
            max_spec = 8 if arch_l == "gfx1151" else 6
        elif arch_l.startswith("gfx103"):
            family = "rdna2"
            has_wmma = False
            supports_fp8 = False
            sh_stream_safe = (os.name != "nt")   # Windows WDDM: SH_STREAM=1 regresses decode & bloats graph capture
            max_spec = 6
        elif arch_l.startswith("gfx11"):
            family = "rdna3"
            has_wmma = True
            supports_fp8 = False
            sh_stream_safe = False
            max_spec = 6
        elif arch_l.startswith("gfx12"):
            family = "rdna4"
            has_wmma = True
            supports_fp8 = True
            sh_stream_safe = False   # tune_knobs.py: STRATA_SH_STREAM=1 halves decode on gfx12!
            max_spec = 6
        elif arch_l.startswith("gfx9"):
            family = "cdna"
            has_wmma = False
            supports_fp8 = False
            sh_stream_safe = False
            max_spec = 6
        else:
            family = "other"
            has_wmma = False
            supports_fp8 = False
            sh_stream_safe = False
            max_spec = 6
    elif back_l == "cuda":
        family = "cuda"
        has_wmma = True
        m_cc = re.match(r"sm_(\d+)", arch_l)
        cc_num = int(m_cc.group(1)) if m_cc else 80
        supports_fp8 = cc_num >= 89
        sh_stream_safe = False
        max_spec = 8 if (cc_num >= 120 and vram_total_mib >= 40_000) else 6
    else:
        family = "other"
        has_wmma = False
        supports_fp8 = False
        sh_stream_safe = False
        max_spec = 6

    return GpuProfile(
        backend=back_l,
        arch=arch_l or "unknown",
        family=family,
        name=name or arch_l or back_l,
        vram_total_mib=vram_total_mib,
        vram_free_mib=free_mib,
        is_uma=is_uma,
        has_wmma=has_wmma,
        supports_fp8_kv=supports_fp8,
        sh_stream_safe=sh_stream_safe,
        dflash2_max_spec=max_spec,
        rocblas_version=rocblas_version,
    )


def _sysfs_amd_vram_mib() -> tuple[int, int]:
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        tot = _read_text(card / "mem_info_vram_total")
        used = _read_text(card / "mem_info_vram_used")
        if tot and tot.strip().isdigit():
            t_mib = int(tot.strip()) // MiB
            u_mib = int(used.strip()) // MiB if used and used.strip().isdigit() else 0
            return t_mib, max(0, t_mib - u_mib)
    return 0, 0


def _detect_rocblas_version(lib_dir: Path | None = None) -> str | None:
    if lib_dir is None:
        from strata_control import therock
        repo_root = Path(__file__).resolve().parents[2]
        stack = therock.discover_therock(explicit_root=os.environ.get('NOTENSOR_THEROCK_ROOT') or None)
        if stack and stack.rocblas_version:
            return stack.rocblas_version
        for env_k in ("NOTENSOR_THEROCK_ROOT", "ROCM_HOME", "HIP_PATH"):
            root_v = os.environ.get(env_k)
            if root_v:
                dll = Path(root_v) / "bin" / "rocblas.dll"
                if dll.is_file():
                    try:
                        stack2 = therock.discover_therock(explicit_root=Path(root_v))
                        if stack2 and stack2.rocblas_version:
                            return stack2.rocblas_version
                    except Exception:
                        pass
                meta = Path(root_v) / "share" / "rocblas" / "rocblas_version.txt"
                if meta.is_file():
                    return meta.read_text(encoding="utf-8", errors="replace").strip() or None
        lib_dir = Path("/opt/rocm/lib")
    if not lib_dir.is_dir():
        return None
    for p in sorted(lib_dir.glob("librocblas.so.*")):
        m = re.search(r"librocblas\.so\.(\d+(?:\.\d+){1,2})$", str(p.resolve()))
        if m:
            return m.group(1)
    return None


def _rocminfo_gpu_name() -> str | None:
    if not shutil.which("rocminfo"):
        return None
    try:
        out = subprocess.check_output(["rocminfo"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        for line in out.splitlines():
            if "Marketing Name:" in line:
                val = line.partition(":")[2].strip()
                if "radeon" in val.lower() or "instinct" in val.lower() or "gfx" in val.lower():
                    return val
    except Exception:
        pass
    return None


def detect_gpu() -> GpuProfile:
    """Probe the local GPU backend, architecture, VRAM, and rocBLAS version."""
    backend, archs = drafting.hardware_for(None)
    arch = archs[0] if archs else ""
    if backend == "hip":
        if os.name == "nt":
            win_name, tot_mib, free_mib = _win_amd_gpu_info()
            name = win_name or f"AMD {arch or 'HIP GPU'}"
        else:
            tot_mib, free_mib = _sysfs_amd_vram_mib()
            name = _rocminfo_gpu_name() or f"AMD {arch or 'HIP GPU'}"
        return classify_gpu("hip", arch, name, tot_mib, free_mib, _detect_rocblas_version())
    if backend == "cuda":
        tot_mib, free_mib = 0, 0
        name = f"NVIDIA {arch}"
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).splitlines()[0]
                parts = [x.strip() for x in out.split(",")]
                if len(parts) == 3:
                    name, tot_mib, free_mib = parts[0], int(parts[1]), int(parts[2])
            except Exception:
                pass
        return classify_gpu("cuda", arch, name, tot_mib, free_mib)
    return classify_gpu("cpu", "cpu", "CPU-only", 0, 0)


def _validate_df2p_header(path: Path) -> tuple[bool, dict[str, Any]]:
    try:
        with path.open("rb") as f:
            head = f.read(8192)
    except OSError:
        return False, {}
    if len(head) < 12 or head[:4] != b"DF2P":
        return False, {}
    (idx_len,) = struct.unpack_from("<I", head, 8)
    txt = head[12:12 + idx_len].decode("utf-8", "replace")
    cfg: dict[str, Any] = {}
    q4_cnt, q8_cnt = 0, 0
    for ln in txt.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0] == "cfg":
            cfg[parts[1]] = parts[2]
        elif len(parts) >= 4 and parts[0] == "t":
            if parts[2] == "q4_0":
                q4_cnt += 1
            elif parts[2] == "q8_0":
                q8_cnt += 1
    cfg["quant"] = "q4_0" if q4_cnt > q8_cnt else "q8_0"
    is_q4lite = cfg.get("hidden") == "2048" and cfg.get("heads") == "16" and cfg.get("kv_heads") == "2"
    return is_q4lite, cfg


def _read_native_experts_stats(pack_dir: Path) -> tuple[int, int]:
    """Return (total_expert_bytes, total_slots) from native_experts.txt or experts.bin."""
    nat = pack_dir / "native_experts.txt"
    if nat.is_file():
        n_expert = 256
        total_bytes = 0
        layers = 0
        row_sum = 0
        for line in nat.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                m_ne = re.search(r"n_expert\s+(\d+)", line)
                m_tot = re.search(r"total\s+(\d+)", line)
                if m_ne:
                    n_expert = int(m_ne.group(1))
                if m_tot:
                    total_bytes = int(m_tot.group(1))
                continue
            parts = line.split()
            if len(parts) >= 5 and parts[4].isdigit():
                row_sum += n_expert * int(parts[4])
                layers += 1
        if total_bytes > 0:
            # When the header specifies total bytes, it covers the full 40-layer pack unless row_sum matches
            slots = layers * n_expert if (row_sum == total_bytes and layers > 0) else Q4_EXPERT_SLOTS_TOTAL
            return total_bytes, slots
        slots = layers * n_expert if layers > 0 else Q4_EXPERT_SLOTS_TOTAL
        return row_sum, slots
    exp_bin = pack_dir / "experts.bin"
    if exp_bin.is_file():
        return exp_bin.stat().st_size, Q4_EXPERT_SLOTS_TOTAL
    return 0, Q4_EXPERT_SLOTS_TOTAL


def scan_q4_assets(models_root: Path) -> tuple[list[QuantAsset], list[DrafterAsset]]:
    """Discover Qwen4 quant packs (`strata/pack-*`) and compatible drafters (`dflash2` / `mtp`)."""
    quants: list[QuantAsset] = []
    drafters: list[DrafterAsset] = []

    q4_roots: list[Path] = []
    for p in [models_root] + sorted(models_root.iterdir() if models_root.is_dir() else []):
        if p.is_dir() and (p / "strata").is_dir():
            q4_roots.append(p)

    seen_packs: set[Path] = set()
    for qroot in q4_roots:
        sdir = qroot / "strata"
        for pack_dir in sorted(sdir.glob("pack-*")):
            try:
                if not pack_dir.is_dir() or not (pack_dir / "index.txt").is_file():
                    continue
                rp = pack_dir.resolve()
            except OSError as e:
                print(f"setup: skipping unreadable pack dir {pack_dir.name}: {e}", file=sys.stderr)
                continue
            if rp in seen_packs:
                continue
            seen_packs.add(rp)
            tag = pack_dir.name[len("pack-"):]
            trunk = sdir / f"trunk40-{tag}.gguf"
            exp_bytes, total_slots = _read_native_experts_stats(pack_dir)
            exp_mib = exp_bytes / MiB
            slot_mib = exp_mib / total_slots if (exp_mib > 0 and total_slots > 0) else 1.32
            dense_bin = pack_dir / "dense.bin"
            try:  # an unreadable file (flaky ntfs3 stat: EINVAL) counts as absent, like a skipped pack
                disk_bytes = (trunk.stat().st_size if trunk.is_file() else exp_bytes) + (
                    dense_bin.stat().st_size if dense_bin.is_file() else 0
                )
            except OSError:
                disk_bytes = exp_bytes
            quants.append(QuantAsset(
                name=pack_dir.name,
                tag=tag,
                pack_dir=pack_dir,
                trunk_gguf=trunk if trunk.is_file() else None,
                native_experts=(pack_dir / "native_experts.txt").is_file(),
                experts_mib=round(exp_mib, 1),
                slot_mib=round(slot_mib, 4),
                total_disk_gib=round(disk_bytes / GiB, 2),
            ))

        # Drafters in strata/
        mtp_dir = sdir / "mtp-q4-rt"
        vocab = mtp_dir / "draft_vocab.bin"
        if (mtp_dir / "dense.txt").is_file():
            m_bytes = sum(f.stat().st_size for f in mtp_dir.glob("*.bin") if f.is_file())
            drafters.append(DrafterAsset(
                kind="mtp",
                name="mtp-q4-rt",
                path=mtp_dir,
                vram_est_mib=round(max(Q4_MTP_VRAM_MIB, m_bytes / MiB + 120.0), 1),
                vocab_path=vocab if vocab.is_file() else None,
                pack_quant="q8_0_mtp",
                valid=True,
            ))
        for df2_p in sorted(sdir.glob("dflash2*.pack")):
            ok, meta = _validate_df2p_header(df2_p)
            if not ok:
                continue
            f_mib = df2_p.stat().st_size / MiB
            drafters.append(DrafterAsset(
                kind="dflash2",
                name=df2_p.name,
                path=df2_p,
                vram_est_mib=round(f_mib + Q4_DF2_OVERHEAD_MIB, 1),
                vocab_path=vocab if vocab.is_file() else None,
                pack_quant=meta.get("quant", "q4_0"),
                valid=True,
            ))

    # Prefer served quant order: iq3_xxs first, then gsq3xxs, then iq4_xs, then alphabetical
    order = {"iq3_xxs": 0, "gsq3xxs": 1, "iq4_xs": 2}
    quants.sort(key=lambda q: (order.get(q.tag, 99), q.tag))
    # Prefer Q4_0 DFlash2 over Q8_0 DFlash2 over MTP when valid
    drafters.sort(key=lambda d: (0 if d.kind == "dflash2" else 1, 0 if d.pack_quant == "q4_0" else 1, d.name))
    return quants, drafters


def estimate_scenario(
    cpu: CpuProfile,
    gpu: GpuProfile,
    mem: MemoryProfile,
    quant: QuantAsset,
    drafter: DrafterAsset,
    context: int,
    reserve_mib: int,
    kv_format: str,
    kv_resident: int,
) -> ScenarioEstimate:
    """Estimate expert residency, VRAM headroom, and host RAM demand for one configuration."""
    bpt = Q4_KV_BYTES_PER_TOKEN.get(kv_format, Q4_KV_BYTES_PER_TOKEN["fp16"])
    full_kv_mib = (context * bpt) / MiB

    effective_kvr = 0 if (kv_resident <= 0 or kv_resident >= context) else max(4096, kv_resident)
    if effective_kvr > 0:
        kv_vram_mib = (effective_kvr * bpt) / MiB
        # Engine keeps whole-context host copy in pinned/mapped RAM + per-cell metadata (~32 B/cell)
        kv_host_ram_gib = round((context * bpt) / GiB, 2)
    else:
        kv_vram_mib = full_kv_mib
        kv_host_ram_gib = 0.0

    if gpu.is_uma:
        # On APUs / UMA (e.g. Strix Halo gfx1151), VRAM and RAM share one pool; streaming saves nothing
        kv_host_ram_gib = 0.0

    # Usable VRAM budget on card before expert cache
    budget_mib = gpu.vram_total_mib - reserve_mib
    fixed_mib = Q4_TRUNK_BASE_MIB + drafter.vram_est_mib + kv_vram_mib
    avail_for_experts_mib = budget_mib - fixed_mib

    slot_mib = quant.slot_mib if quant.slot_mib > 0 else 1.32
    raw_slots = int(max(0.0, avail_for_experts_mib) / slot_mib)
    resident_slots = min(Q4_EXPERT_SLOTS_TOTAL, raw_slots)
    resident_pct = round(100.0 * resident_slots / Q4_EXPERT_SLOTS_TOTAL, 1)

    used_mib = fixed_mib + resident_slots * slot_mib
    vram_free_est_mib = round(gpu.vram_total_mib - used_mib, 0)
    fits_vram = (gpu.vram_total_mib - used_mib) >= reserve_mib and resident_slots >= 256

    # Approximate host RAM: non-resident experts + engram + host KV + safety floor
    # Note: --ple-io direct avoids pinning engram table in RAM; OS needs workspace + conv cache headroom
    non_res_exp_gib = max(0.0, (Q4_EXPERT_SLOTS_TOTAL - resident_slots) * slot_mib / 1024.0)
    needed_ram_gib = non_res_exp_gib + kv_host_ram_gib + HOST_RAM_SAFETY_GIB
    fits_ram = mem.ram_avail_gib <= 0 or mem.ram_avail_gib >= needed_ram_gib

    notes: list[str] = []
    if resident_slots == Q4_EXPERT_SLOTS_TOTAL:
        notes.append("100% experts resident (no CPU miss pool)")
    if cpu.isa_class == "avx512_full" and resident_slots < Q4_EXPERT_SLOTS_TOTAL:
        notes.append("AVX-512 faster CPU miss kernels")
    if not quant.native_experts and cpu.isa_class != "avx512_full":
        notes.append("BLOCKED: pack lacks native_experts.txt and CPU lacks AVX-512")

    tag = f"{drafter.kind} ({drafter.pack_quant}) + {'stream KV ' + str(effective_kvr) if effective_kvr else 'full KV VRAM'}"
    return ScenarioEstimate(
        label=tag,
        drafter=drafter.kind,
        drafter_name=drafter.name,
        kv_format=kv_format,
        kv_resident=effective_kvr,
        kv_vram_mib=round(kv_vram_mib, 0),
        kv_host_ram_gib=kv_host_ram_gib,
        resident_slots=resident_slots,
        resident_pct=resident_pct,
        vram_free_est_mib=vram_free_est_mib,
        fits_vram=fits_vram,
        fits_ram=fits_ram,
        notes=notes,
    )


def plan_q4_setup(
    cpu: CpuProfile,
    gpu: GpuProfile,
    mem: MemoryProfile,
    quants: list[QuantAsset],
    drafters: list[DrafterAsset],
    selected_quant_tag: str | None = None,
    context: int = DEFAULT_CONTEXT,
    reserve_mib: int = DEFAULT_VRAM_RESERVE_MIB,
    rocblas_table_dir: Path | None = None,
    kv_format: str | None = None,
) -> SetupPlan:
    """Build hardware- and quant-tailored recommendation plan for Qwen4-35B-A3B.

    `kv_format`: what the person asked for (KV_FORMATS); None is the card's rule (fp8 on RDNA4, nvfp4 elsewhere — recommended)."""
    if not quants:
        raise ValueError("No Qwen4 pack-* directories found under models root.")
    quant = next((q for q in quants if q.tag == selected_quant_tag), None) or quants[0]
    reserve_mib = max(DEFAULT_VRAM_RESERVE_MIB, reserve_mib)

    warnings: list[str] = []
    if not quant.native_experts and cpu.isa_class != "avx512_full":
        warnings.append(
            f"{quant.name} has no native_experts.txt (requires full AVX-512), but CPU is {cpu.isa_class} ({cpu.model_name}). "
            "Rebuild pack with `--native` / iq_pack.py or choose a native quant."
        )

    # the card's rule: hardware FP8 on RDNA4; elsewhere what the shipped q40 config serves since 08.12. - nvfp4 (the owner:
    # "i will do nvfp4 as kv cache"), fp16 only when asked for
    kv_format = kv_format if kv_format in KV_FORMATS else ("fp8" if (gpu.supports_fp8_kv and gpu.family == "rdna4") else "nvfp4")

    df2_best = next((d for d in drafters if d.kind == "dflash2" and d.vocab_path is not None), None)
    mtp_best = next((d for d in drafters if d.kind == "mtp"), None)
    if df2_best is None and mtp_best is None:
        raise ValueError("Neither a DFlash2 pack (+ draft_vocab.bin) nor mtp-q4-rt was found.")

    scenarios: list[ScenarioEstimate] = []
    for d in [x for x in (mtp_best, df2_best) if x is not None]:
        scenarios.append(estimate_scenario(cpu, gpu, mem, quant, d, context, reserve_mib, kv_format, 0))
        if not gpu.is_uma and context > DEFAULT_KV_RESIDENT:
            scenarios.append(estimate_scenario(cpu, gpu, mem, quant, d, context, reserve_mib, kv_format, DEFAULT_KV_RESIDENT))

    # Decide KV streaming recommendation
    df2_usable = df2_best is not None and gpu.backend in ("cuda", "hip") and gpu.family != "cdna"
    primary_d = df2_best if df2_usable else (mtp_best or df2_best)
    assert primary_d is not None

    base_sc = estimate_scenario(cpu, gpu, mem, quant, primary_d, context, reserve_mib, kv_format, 0)
    stream_sc = estimate_scenario(cpu, gpu, mem, quant, primary_d, context, reserve_mib, kv_format, DEFAULT_KV_RESIDENT)

    if gpu.is_uma:
        rec_kvr = 0
        kv_reason = f"APU/UMA ({gpu.arch}) shares unified RAM+VRAM: host KV streaming saves 0 memory, keeping KV unified."
    elif gpu.vram_total_mib <= 0:
        rec_kvr = 0
        kv_reason = "No discrete GPU VRAM detected: host KV streaming applies only to discrete GPU VRAM offload."
    elif context <= DEFAULT_KV_RESIDENT:
        rec_kvr = 0
        kv_reason = f"Target context {context} <= {DEFAULT_KV_RESIDENT}: entire KV stays resident in VRAM without streaming."
    elif base_sc.resident_slots >= Q4_EXPERT_SLOTS_TOTAL and base_sc.fits_vram:
        rec_kvr = 0
        kv_reason = f"All {Q4_EXPERT_SLOTS_TOTAL} experts already fit in VRAM ({gpu.vram_total_mib} MiB) with {reserve_mib} MiB reserve."
    elif not stream_sc.fits_ram:
        rec_kvr = 0
        kv_reason = (
            f"Available system RAM ({mem.ram_avail_gib:.1f} GiB) is too tight for safe host KV streaming "
            f"(needs {stream_sc.kv_host_ram_gib:.2f} GiB + {HOST_RAM_SAFETY_GIB:.0f} GiB margin)."
        )
        warnings.append(kv_reason)
    else:
        gained = stream_sc.resident_slots - base_sc.resident_slots
        rec_kvr = DEFAULT_KV_RESIDENT
        kv_reason = (
            f"Discrete {gpu.vram_total_mib / 1024:.0f} GiB {gpu.family.upper()} ({gpu.arch}) with {mem.ram_avail_gib:.1f} GiB free RAM: "
            f"--kv-resident {DEFAULT_KV_RESIDENT} frees ~{(base_sc.kv_vram_mib - stream_sc.kv_vram_mib)/1024:.2f} GiB VRAM "
            f"(+{gained} resident experts: {base_sc.resident_slots}->{stream_sc.resident_slots}, "
            f"{base_sc.resident_pct}%->{stream_sc.resident_pct}%) for {stream_sc.kv_host_ram_gib:.2f} GiB host RAM."
        )

    # Decide drafter recommendation: DFlash2 vs MTP
    if df2_usable and df2_best is not None:
        rec_df_sc = estimate_scenario(cpu, gpu, mem, quant, df2_best, context, reserve_mib, kv_format, rec_kvr)
        if mtp_best is not None:
            rec_mtp_sc = estimate_scenario(cpu, gpu, mem, quant, mtp_best, context, reserve_mib, kv_format, rec_kvr)
            slot_gain = rec_df_sc.resident_slots - rec_mtp_sc.resident_slots
            vram_gain = mtp_best.vram_est_mib - df2_best.vram_est_mib
            rec_drafter = "dflash2"
            rec_d_path = df2_best.path
            rec_vocab = df2_best.vocab_path
            drafter_reason = (
                f"DFlash2 ({df2_best.name}, ~{df2_best.vram_est_mib:.0f} MiB) saves ~{vram_gain:.0f} MiB VRAM vs MTP "
                f"(+{slot_gain} resident experts -> {rec_df_sc.resident_slots}/{Q4_EXPERT_SLOTS_TOTAL} = {rec_df_sc.resident_pct}%) "
                f"and runs parallel 1-pass draft verification (measured +4..+10% faster on RX 6800 gfx1030)."
            )
        else:
            rec_drafter = "dflash2"
            rec_d_path = df2_best.path
            rec_vocab = df2_best.vocab_path
            drafter_reason = f"DFlash2 ({df2_best.name}) ready (~{df2_best.vram_est_mib:.0f} MiB VRAM)."
    else:
        assert mtp_best is not None
        rec_drafter = "mtp"
        rec_d_path = mtp_best.path
        rec_vocab = mtp_best.vocab_path
        drafter_reason = "MTP sidecar (mtp-q4-rt) selected (no compatible Qwen4 DFlash2 pack + draft_vocab.bin active for this backend)."

    # Hardware- and OS-adaptive env defaults (single source of truth in model_profiles)
    rb_ver: str | None = gpu.rocblas_version
    if rocblas_table_dir and rocblas_table_dir.is_dir() and gpu.backend == "hip":
        stack = therock.discover_therock(explicit_root=os.environ.get("NOTENSOR_THEROCK_ROOT") or None)
        rb_ver = (stack.rocblas_version if stack else None) or gpu.rocblas_version
    env = model_profiles.recommend_family_env(
        "q40",
        cpu=cpu,
        gpu=gpu,
        mem=mem,
        os_tag="windows" if os.name == "nt" else "linux",
        tools_hip_dir=rocblas_table_dir,
        rocblas_version=rb_ver,
        kv_format=kv_format,
    )

    args = [
        "--vram-reserve-mib", str(reserve_mib),
        "--kv", kv_format,
        "--max-context", str(context),
        "--ple-io", "mmap" if os.name == "nt" else "direct",
    ]
    if rec_kvr > 0:
        args.extend(["--kv-resident", str(rec_kvr)])
    if rec_drafter == "dflash2" and rec_d_path is not None:
        args.extend(["--draft", "dflash2", "--draft-model", str(rec_d_path), "--draft-tap", "block-input", "--draft-fallback", "none"])
        if rec_vocab is not None:
            args.extend(["--mtp-draft-vocab", str(rec_vocab)])
        args.extend(["--spec", str(gpu.dflash2_max_spec), "--draft-conf", "0.35"])
    elif rec_d_path is not None:
        args.extend(["--mtp", str(rec_d_path), "--spec", "6", "--spec-min-p", "0.4"])

    return SetupPlan(
        cpu=cpu,
        gpu=gpu,
        memory=mem,
        quant=quant,
        all_quants=quants,
        drafters=drafters,
        context=context,
        reserve_mib=reserve_mib,
        kv_format=kv_format,
        scenarios=scenarios,
        recommend_kv_resident=rec_kvr,
        kv_reason=kv_reason,
        recommend_drafter=rec_drafter,
        recommend_drafter_path=rec_d_path,
        recommend_vocab_path=rec_vocab,
        drafter_reason=drafter_reason,
        recommended_env=env,
        recommended_args=args,
        warnings=warnings,
    )


def format_plan_human(plan: SetupPlan) -> str:
    """Render a concise, structured human-readable hardware/quant report and comparison table."""
    lines: list[str] = []
    l3_s = f", L3 {plan.cpu.l3_mib:.0f} MiB" if plan.cpu.l3_mib else ""
    lines.append("=== System Hardware ===")
    lines.append(f"  CPU   : {plan.cpu.model_name} ({plan.cpu.physical_cores}C/{plan.cpu.logical_cores}T{l3_s}) | ISA: {plan.cpu.isa_class}")
    lines.append(f"  RAM   : {plan.memory.ram_total_gib:.1f} GiB total, {plan.memory.ram_avail_gib:.1f} GiB available")
    lines.append(
        f"  GPU   : {plan.gpu.name} ({plan.gpu.backend}:{plan.gpu.arch}, family={plan.gpu.family}, "
        f"{'UMA' if plan.gpu.is_uma else 'discrete'}) | VRAM {plan.gpu.vram_total_mib} MiB "
        f"(reserve {plan.reserve_mib} MiB) | WMMA={plan.gpu.has_wmma} FP8_KV={plan.gpu.supports_fp8_kv}"
        + (f" | rocBLAS {plan.gpu.rocblas_version}" if plan.gpu.rocblas_version else "")
    )
    lines.append("")
    lines.append(f"=== Selected Quant: {plan.quant.name} ({plan.quant.experts_mib:.0f} MiB experts, {plan.quant.slot_mib:.3f} MiB/slot, total {plan.quant.total_disk_gib:.2f} GiB) ===")
    if len(plan.all_quants) > 1:
        others = ", ".join(f"{q.tag} ({q.experts_mib:.0f} MiB)" for q in plan.all_quants)
        lines.append(f"  Available quants on disk: {others}")
    lines.append(f"  Context: {plan.context} tokens | KV format: {plan.kv_format}")
    lines.append("")
    lines.append("  Configuration Matrix:")
    lines.append(f"  {'Option':<34} {'Experts':>14} {'KV VRAM':>9} {'KV Host':>9} {'VRAM Free':>10} {'Fit'}")
    for sc in plan.scenarios:
        exp_s = f"{sc.resident_slots}/{Q4_EXPERT_SLOTS_TOTAL} ({sc.resident_pct:.1f}%)"
        fit_s = "OK" if (sc.fits_vram and sc.fits_ram) else ("LOW-RAM" if not sc.fits_ram else "TIGHT-VRAM")
        lines.append(
            f"  {sc.label:<34} {exp_s:>14} {sc.kv_vram_mib:>7.0f} M {sc.kv_host_ram_gib:>6.2f} G {sc.vram_free_est_mib:>8.0f} M  {fit_s}"
        )
    lines.append("")
    lines.append("=== Recommendations ===")
    lines.append(f"  1. RAM KV Streaming : {'ENABLE --kv-resident ' + str(plan.recommend_kv_resident) if plan.recommend_kv_resident else 'OFF'}")
    lines.append(f"     Why: {plan.kv_reason}")
    lines.append(f"  2. Drafter          : {plan.recommend_drafter.upper()} ({plan.recommend_drafter_path.name if plan.recommend_drafter_path else 'none'})")
    lines.append(f"     Why: {plan.drafter_reason}")
    if plan.warnings:
        lines.append("  Warnings:")
        for w in plan.warnings:
            lines.append(f"    ! {w}")
    return "\n".join(lines)


def resolve_models_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    for env_k in ("MODELS_ROOT", "NOTENSOR_MODELS"):
        if os.environ.get(env_k):
            return Path(os.environ[env_k]).expanduser()
    # the saved pointer lives in the state dir (model_state.state_dir honors NOTENSOR_STATE_DIR - the dev
    # box's own config folder, the 10.12. split: testing never touches the live install's state)
    cfg = model_state.state_dir() / "models-dir"
    if cfg.is_file():
        return Path(cfg.read_text(encoding="utf-8").strip()).expanduser()
    return Path("./models")


def default_prefs_path() -> Path:
    return model_state.prefs_path("q40")


def describe_q40_disk(models_root: Path) -> tuple[list[str], dict]:
    """The scan-first look at the folder (the owner, 10.12.: "we start by looking at the directory and then
    auto detect what is already there ... then we dont have the issue anymore, that engram q8 is hardcoded,
    although in the folder there is bf16").  Built artifacts first (packs, trunks, drafters), then the raw
    shards by their own headers (bin/shard_scan.py: the file says what it is, never the name), then the
    n-gram tables with the precision their tensors carry, then the vision reader.  Returns the human lines
    and the disk dict the wizard's defaults come from."""
    models_root = Path(models_root)
    quants, drafters = scan_q4_assets(models_root)
    lines: list[str] = []
    if quants:
        for q in quants:
            trunk = " + trunk" if q.trunk_gguf else ", no trunk gguf"
            native = ", native experts" if q.native_experts else ""
            lines.append(f"  built:   {q.pack_dir.name}{trunk}{native}")
    else:
        lines.append("  built:   nothing yet (no pack-*/trunk40 under the family folder)")
    for d in drafters:
        lines.append(f"  drafter: {d.name} ({d.kind}, ~{d.vram_est_mib:.0f} MiB VRAM)")

    scan = layout._scanner().scan(str(models_root))
    built_tags = {q.tag for q in quants}
    raw_tags: set[str] = set()
    for c in scan.get("candidates", []):
        if not c.get("complete") or not c.get("serves_experts"):
            continue
        tag = c.get("quant_tag") or ""
        if tag in q40_manifest.QWEN4_QUANTS and tag not in built_tags:
            raw_tags.add(tag)
            qspec = q40_manifest.QWEN4_QUANTS[tag]
            lines.append(f"  shard:   {qspec.display_name} complete on disk (not built yet - the setup builds trunk + pack from it)")

    engrams: list[tuple[str, Path, int]] = []
    seen: set[str] = set()
    for c in scan.get("candidates", []):
        for e in c.get("engrams", []):
            p = Path(e["path"])
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            engrams.append((e.get("qtype", "?"), p, e.get("bytes", 0)))
    for f in scan.get("other", []):
        if f.get("role") == "engram":
            p = Path(f["path"])
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                engrams.append((f.get("engram_qtype", "?"), p, f.get("bytes", 0)))
    for qtype, p, nbytes in engrams:
        lines.append(f"  table:   n-gram ({qtype}, {nbytes / GiB:.1f} GiB): {p.name}")

    connectors = scan.get("connectors", [])
    if connectors:
        lines.append(f"  vision:  mmproj reader on disk ({Path(connectors[0]['path']).name})")
    mtps = scan.get("mtp", [])
    if mtps:
        lines.append(f"  mtp:     {len(mtps)} sidecar block(s) on disk")
    if not lines:
        lines.append("  (the folder holds no Qwen4 files)")
    # complete = the launch reads everything: pack + trunk + native experts.  A pack without its trunk is a
    # half-built quant (the 10.12. review wound: the picker called it built, an offline setup demanded the
    # consumed shard); the scan line above already says "no trunk gguf" for it.
    complete_tags = {}
    for q in quants:
        complete_tags[q.tag] = bool(q.trunk_gguf and q.trunk_gguf.is_file() and q.native_experts)
    disk = {
        "quants": quants,
        "drafters": drafters,
        "built_tags": built_tags,
        "complete_tags": complete_tags,
        "raw_tags": raw_tags,
        "engrams": engrams,
        "engram_flavors": {qtype for qtype, _p, _b in engrams},
        "connectors": connectors,
        "mtp": mtps,
    }
    return lines, disk


def default_quant_from_disk(disk: dict, wanted: str | None) -> str:
    """The quant the disk asks for: the saved/flagged choice when the disk actually holds it COMPLETE, else
    the first complete pack (the serve order), else a complete raw shard's quant, else the manifest default.
    COMPLETE = the pack AND its trunk gguf (the 10.12. review wound: pack-iq3_xxs sat there without its
    trunk, the picker called it built, and an offline setup died demanding the consumed input shard - the
    one thing the outputs-first verify was supposed to never do).  An incomplete pack is said by the scan;
    a wanted choice that is only half-built keeps its say (the setup builds the missing trunk), it just
    does not win the default over a fully built quant."""
    if wanted and wanted in q40_manifest.QWEN4_QUANTS and (wanted in disk["built_tags"] or wanted in disk["raw_tags"]):
        return wanted
    for tag in q40_manifest.QWEN4_QUANTS:            # dict order = the serve order
        if tag in disk["built_tags"] and disk["complete_tags"].get(tag):
            return tag
    for tag in q40_manifest.QWEN4_QUANTS:
        if tag in disk["raw_tags"]:
            return tag
    for tag in q40_manifest.QWEN4_QUANTS:            # half-built beats nothing: the setup can finish it
        if tag in disk["built_tags"]:
            return tag
    return wanted or "iq3_xxs"


def disk_covers_q40(disk: dict, quant_tag: str, drafter_choice: str, vision_choice: str) -> bool:
    """Could an offline setup succeed with these choices on this disk: the quant COMPLETELY built (pack +
    trunk - the trunk is what the offline verify reads and what its absence demanded a consumed shard),
    a drafter present when one is wanted, a table of the quant's own precision found (whatever name it
    carries), the vision reader there when vision is on.  The download-mode default and the wizard's ask
    come from this."""
    if quant_tag not in disk["built_tags"] or not disk["complete_tags"].get(quant_tag):
        return False
    kinds = {d.kind for d in disk["drafters"]}
    if drafter_choice in ("dflash2", "dflash2-q8", "both") and "dflash2" not in kinds:
        return False
    if drafter_choice in ("mtp", "both") and "mtp" not in kinds:
        return False
    if vision_choice not in ("off", "no", "none") and not disk["connectors"]:
        return False
    qspec = q40_manifest.QWEN4_QUANTS.get(quant_tag)
    if qspec is None:
        return False
    want_id = qspec.default_ple_id or qspec.bundled_ple_id
    want_prec = q40_manifest.ENGRAM_PRECISION.get(want_id, "")
    return any(prec.upper() == want_prec.upper() for prec in disk["engram_flavors"])


def synthesize_manifest_quants(
    models_root: Path,
    drafter_kind: str = "dflash2",
) -> tuple[list[QuantAsset], list[DrafterAsset]]:
    """Build synthetic QuantAsset and DrafterAsset lists from `manifests.q40` when packs are not on disk yet."""
    fam = Path(models_root) / q40_manifest.QWEN4_MANIFEST.family_dir_name
    quants: list[QuantAsset] = []
    for qs_spec in q40_manifest.QWEN4_QUANTS.values():
        experts_mib = qs_spec.experts_gib * 1024.0
        quants.append(
            QuantAsset(
                name=qs_spec.display_name,
                tag=qs_spec.tag,
                pack_dir=fam / qs_spec.pack_subdir,
                trunk_gguf=(fam / qs_spec.trunk_rel) if qs_spec.trunk_rel else None,
                native_experts=True,
                experts_mib=round(experts_mib, 1),
                slot_mib=experts_mib / Q4_EXPERT_SLOTS_TOTAL,
                total_disk_gib=round(qs_spec.experts_gib * 2.0, 2),
            )
        )
    drafters: list[DrafterAsset] = []
    if drafter_kind in ("dflash2", "both"):
        drafters.append(
            DrafterAsset(
                kind="dflash2",
                name="dflash2-q4-q4.pack",
                path=fam / "strata" / "dflash2-q4-q4.pack",
                vram_est_mib=449.0 + Q4_DF2_OVERHEAD_MIB,
                vocab_path=fam / "strata" / "mtp-q4-rt" / "draft_vocab.bin",
                pack_quant="q4_0",
                valid=True,
            )
        )
    drafters.append(
        DrafterAsset(
            kind="mtp",
            name="mtp-q4-rt",
            path=fam / "strata" / "mtp-q4-rt",
            vram_est_mib=Q4_MTP_VRAM_MIB,
            vocab_path=fam / "strata" / "mtp-q4-rt" / "draft_vocab.bin",
            pack_quant="q8_0_mtp",
            valid=True,
        )
    )
    return quants, drafters


QUANT_LAB = {"unsloth": "Unsloth", "ista-daslab": "ISTA-DASLab"}


def quant_name(q: q40_manifest.QuantSpec) -> str:
    """The quantization's own name out of the display name: IQ3_XXS for "Unsloth UD-IQ3_XXS" and for "ISTA-DASLab GSQ-RCO IQ3_XXS"."""
    name = q.display_name.split()[-1]
    return name[3:] if name.upper().startswith("UD-") else name


def quant_option(q: q40_manifest.QuantSpec) -> str:
    """One line of the wizard's quant choice list."""
    return (f"{quant_name(q)} by {QUANT_LAB.get(q.vendor, q.vendor)} - {q.approx_download_gb:.1f} GB download, "
            f"{q.experts_gib:.1f} GB of experts; {q.plain_state}")


def format_quant_picker_table(
    gpu: GpuProfile,
    context: int,
    reserve_mib: int,
    kv_format: str = "fp16",
    kv_resident: int = DEFAULT_KV_RESIDENT,
) -> list[str]:
    """The wizard's quant table in plain words (the owner, 08.12., on the first feedback: the Unsloth / GSQ-RCO distinction
    "is way to complicated and confusing"): what each one costs on disk, how much of it lives in VRAM on this card, and its
    state here.  The kernel coverage and the gate a quant was scored in stay in the manifest (QWEN4_QUANTS)."""
    bpt = Q4_KV_BYTES_PER_TOKEN.get(kv_format, Q4_KV_BYTES_PER_TOKEN["fp16"])
    eff_kvr = 0 if (kv_resident <= 0 or kv_resident >= context) else max(4096, kv_resident)
    kv_mib = ((eff_kvr or context) * bpt) / MiB
    # secure elastic (total-cap rule): --vram-reserve-mib is the TOTAL headroom cap, so the engine carves the
    # elastic GPU reader's pad (vision_reader.HIP_ELASTIC_MIB) out of it instead of stacking it on top (keeping a
    # 512 MiB desktop safety floor when reserve < pad + 512).
    eff_reserve_mib = max(DEFAULT_VRAM_RESERVE_MIB, reserve_mib)
    total_held_mib = max(eff_reserve_mib, vision_reader.HIP_ELASTIC_MIB + 512.0)
    budget_mib = (gpu.vram_total_mib - total_held_mib
                  - Q4_TRUNK_BASE_MIB - 511.0 - kv_mib)

    lines = [
        "  Two labs publish this model at similar sizes: Unsloth (files named UD-...) and ISTA-DASLab (GSQ-RCO). Either works, and the",
        "  drafter, the n-gram table and the vision file are the same for all of them.  Smaller experts (IQ2) read faster and lose",
        "  more quality; IQ4 keeps the most.  \"In VRAM\" is the share of the experts that lives on the card with KV streaming; the",
        "  rest streams from RAM.",
        "",
        f"  {'#':>2}  {'Quant':<14} {'By':<12} {'Download':>10} {'Experts':>9} {'In VRAM':>9}  State here",
    ]
    for idx, q in enumerate(q40_manifest.QWEN4_QUANTS.values(), 1):
        slot_mib = (q.experts_gib * 1024.0) / Q4_EXPERT_SLOTS_TOTAL
        slots = min(Q4_EXPERT_SLOTS_TOTAL, int(max(0.0, budget_mib) / max(slot_mib, 0.1)))
        res_pct = 100.0 * slots / Q4_EXPERT_SLOTS_TOTAL
        lines.append(
            f"  {idx:>2}  {quant_name(q):<14} {QUANT_LAB.get(q.vendor, q.vendor):<12} {q.approx_download_gb:>7.1f} GB "
            f"{q.experts_gib:>5.1f} GB {res_pct:>7.1f}%   {q.plain_state}"
        )
    return lines


def save_prefs(
    plan: SetupPlan,
    enable_kv_streaming: bool,
    use_dflash2: bool,
    out_path: Path,
    *,
    kv_resident_override: int | None = None,
    reserve_mib_override: int | None = None,
    context_override: int | None = None,
    engram: dict[str, Any] | None = None,
    vision: str = "gpu",
) -> dict[str, Any]:
    """Persist user-chosen defaults to JSON without touching repo configs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = context_override if context_override is not None else plan.context
    res_mib = max(DEFAULT_VRAM_RESERVE_MIB, reserve_mib_override) if reserve_mib_override is not None else plan.reserve_mib
    if enable_kv_streaming:
        kvr_val = kv_resident_override if kv_resident_override is not None else plan.recommend_kv_resident
        kvr = 0 if (kvr_val <= 0 or kvr_val >= ctx) else max(4096, kvr_val)
    else:
        kvr = 0
    payload = {
        "schema_version": 2,
        "quant_tag": plan.quant.tag,
        "pack_dir": str(plan.quant.pack_dir),
        "trunk_gguf": str(plan.quant.trunk_gguf) if plan.quant.trunk_gguf else None,
        "context": ctx,
        "reserve_mib": res_mib,
        "kv_format": plan.kv_format,
        "kv_resident": kvr,
        "vision": vision,
        # the n-gram table the person chose and where it was found: the launch reads this path (the link)
        "engram": engram,
        "drafter": "dflash2" if (use_dflash2 and plan.recommend_drafter == "dflash2") else "mtp",
        "draft_model": str(plan.recommend_drafter_path) if (use_dflash2 and plan.recommend_drafter == "dflash2" and plan.recommend_drafter_path) else None,
        "draft_vocab": str(plan.recommend_vocab_path) if plan.recommend_vocab_path else None,
        "draft_spec": plan.gpu.dflash2_max_spec,
        "draft_conf": 0.35,
        **model_profiles.model_sampling_and_thinking("q40"),
        "env": plan.recommended_env,
        "hardware": model_profiles.hardware_summary(plan.cpu, plan.memory, plan.gpu),
    }
    model_state.save_model_prefs("q40", payload, out_path=out_path)
    return payload


def _ask_yes_no(prompt: str, default: bool, input_fn: Callable[[str], str] = input) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    try:
        ans = input_fn(prompt + suffix).strip().lower()
    except EOFError:
        return default
    if not ans:
        return default
    return ans in ("y", "yes", "1", "true")


def _ask_int(prompt: str, default: int, minimum: int, input_fn: Callable[[str], str] = input) -> int:
    try:
        ans = input_fn(f"{prompt} [{default}]: ").strip()
    except EOFError:
        return default
    if not ans:
        return default
    try:
        val = int(ans)
        return max(minimum, val)
    except ValueError:
        print(f"  Invalid integer '{ans}', keeping {default}.")
        return default




DEFAULT_WIN_RESERVE_MIB = 2048  # Full 2048 MiB reserve (paired with STRATA_WDDM_BUDGET=0 on >=12 GiB discrete cards)


def _is_valid_nonempty_file(path: Path | None) -> bool:
    """Return True if path exists as a readable non-empty regular file (skips broken Linux symlinks)."""
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _find_q4_engram_file(fam_dir: Path, prefer: str = "auto") -> Path | None:
    engram_dir = fam_dir / "engram"
    candidates: list[Path] = []
    if engram_dir.is_dir():
        for p in sorted(engram_dir.glob("*.gguf")):
            if _is_valid_nonempty_file(p):
                candidates.append(p)
    for p in sorted(fam_dir.glob("*engram*.gguf")) + sorted(fam_dir.glob("*ngram*.gguf")):
        if _is_valid_nonempty_file(p) and p not in candidates:
            candidates.append(p)
    if not candidates:
        return None
    pl = (prefer or "auto").lower()
    if pl in ("q8", "q8_0"):
        for p in candidates:
            if "q8" in p.name.lower():
                return p
    elif pl == "bf16":
        for p in candidates:
            if "bf16" in p.name.lower():
                return p
    for p in candidates:
        if "bf16" in p.name.lower():
            return p
    return candidates[0]


def _backup_if_diff(target: Path, new_text: str) -> Path | None:
    if not target.is_file():
        return None
    try:
        if target.read_text(encoding="utf-8", errors="replace") == new_text:
            return None
    except OSError:
        return None
    ts = time.strftime("%Y%m%d-%H%M%S")
    bak = target.with_name(f"{target.name}.bak-setup-{ts}")
    shutil.copy2(target, bak)
    return bak


def _build_serve_v2_block(profile: dict[str, Any]) -> dict[str, Any]:
    """Map model_sampling_and_thinking() fields into Serve Config v2's exact 13-key `serve` block."""
    return {
        "sampling": dict(profile["sampling"]),
        "sampling_off": dict(profile["sampling_off"]) if profile.get("sampling_off") is not None else None,
        "reasoning_effort": profile.get("reasoning_effort"),
        "reasoning_effort_map": (
            dict(profile["reasoning_effort_map"]) if profile.get("reasoning_effort_map") is not None else None
        ),
        "reasoning_budget_tokens": profile.get("reasoning_budget_tokens"),
        "reasoning_loop_recovery": profile.get("reasoning_loop_recovery"),
        "reasoning_close_retry": profile.get("reasoning_close_retry"),
        "content_loop_recovery": profile.get("content_loop_recovery"),
        "no_think_switch": profile.get("no_think_switch"),
        "think_end": profile.get("think_end"),
        "effort_position": profile.get("effort_position"),
        "fit_max_tokens": profile.get("fit_max_tokens"),
        "answer_room": profile.get("answer_room"),
    }


def _validate_serve_v2_or_raise(doc: dict[str, Any], label: str) -> dict[str, Any]:
    """Validate a Serve Config Schema v2 document strictly before writing it."""
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.append(repo_root)
    from runtime.config_gen.serve_schema import validate_serve_v2
    errs = validate_serve_v2(doc)
    if errs:
        raise ValueError(f"{label}: invalid serve config v2: " + "; ".join(errs))
    return doc


def generate_windows_serve_configs(
    *,
    models_root: Path,
    repo_root: Path,
    out_dir: Path | None = None,
    quant_tag: str | None = None,
    reserve_mib: int | None = None,
    vision: str = "gpu",
    engram: str = "auto",
    drafter: str = "dflash2",
) -> dict[str, Any]:
    """Generate optimal runnable Windows serve JSONs (q40-windows.json, q40-512k-windows.json, q40-1m-windows.json).

    Always emits Serve Config Schema v2 (`schema_version: 2`, validated via `validate_serve_v2()`),
    including when `paths.ple_gguf` is absent or external vision runs on CPU (`external_cpu`).
    """
    from strata_control import therock

    target_dir = Path(out_dir) if out_dir else Path(os.environ.get("NOTENSOR_STATE_DIR") or os.environ.get("NOTENSOR_WIN") or (Path.home() / ".notensor"))
    fam_dir = Path(models_root) / q40_manifest.QWEN4_MANIFEST.family_dir_name
    strata_dir = fam_dir / "strata"

    cpu = detect_cpu()
    mem = detect_memory()
    gpu = detect_gpu()
    quants, drafters = scan_q4_assets(Path(models_root))
    valid_quants = [q for q in quants if _is_valid_nonempty_file(q.trunk_gguf)]
    if not valid_quants:
        raise FileNotFoundError(
            f"No valid non-empty Qwen4 trunk/pack pairs found under {strata_dir} "
            "(broken Linux symlinks are skipped automatically)."
        )
    chosen_q = None
    if quant_tag:
        chosen_q = next((q for q in valid_quants if q.tag == quant_tag), None)
    if chosen_q is None:
        chosen_q = next((q for q in valid_quants if q.tag == "gsq3xxs"), valid_quants[0])

    ple_path = _find_q4_engram_file(fam_dir, engram)
    prof_path = strata_dir / "expert-profile-q4.bin"
    tok_dir = chosen_q.pack_dir / "tokenizer"
    if not tok_dir.is_dir():
        tok_dir = fam_dir / "tokenizer"

    if reserve_mib is None:
        eff_reserve = model_profiles.recommend_vram_reserve_mib(gpu, os_tag="windows")
    else:
        eff_reserve = max(1024, int(reserve_mib))

    explicit_tr = os.environ.get("NOTENSOR_THEROCK_ROOT") or None
    hip_dir = model_profiles.resolve_active_tuning_dir(Path(repo_root), explicit_tr)
    stack = therock.discover_therock(explicit_root=explicit_tr, repo_root=repo_root)
    rb_ver = (stack.rocblas_version if stack else None) or gpu.rocblas_version
    rec_kv = model_profiles.recommend_kv_format("q40", gpu)
    plan = plan_q4_setup(
        cpu, gpu, mem, valid_quants, drafters,
        selected_quant_tag=chosen_q.tag, context=DEFAULT_CONTEXT,
        reserve_mib=eff_reserve, kv_format=rec_kv, rocblas_table_dir=hip_dir,
    )
    win_env = model_profiles.recommend_family_env(
        "q40",
        cpu=cpu,
        gpu=gpu,
        mem=mem,
        os_tag="windows",
        tools_hip_dir=hip_dir,
        rocblas_version=rb_ver,
        kv_format=plan.kv_format,
    )

    q4_dir = Path(repo_root) / "terminal" / "qwen4_lite_windows_build"
    exe_path = q4_dir / "strata-qwen4.exe"
    if not exe_path.is_file() and (q4_dir / "strata.exe").is_file():
        exe_path = q4_dir / "strata.exe"
    vis_exe = Path(repo_root) / "terminal" / "vision_hip_windows_build" / "bin" / "strata-vision-hip.exe"
    mmproj_path = fam_dir / "mmproj-F16.gguf"
    lib_dirs: list[str] = []
    if stack and stack.bin_dir:
        lib_dirs.append(str(stack.bin_dir))
    elif os.environ.get("NOTENSOR_THEROCK_ROOT"):
        lib_dirs.append(str(Path(os.environ["NOTENSOR_THEROCK_ROOT"]) / "bin"))

    df2_pack = next((d.path for d in drafters if d.kind == "dflash2" and _is_valid_nonempty_file(d.path)), None)
    df2_vocab = next((d.vocab_path for d in drafters if d.kind == "dflash2" and _is_valid_nonempty_file(d.vocab_path)), None)
    if df2_vocab is None and _is_valid_nonempty_file(strata_dir / "mtp-q4-rt" / "draft_vocab.bin"):
        df2_vocab = strata_dir / "mtp-q4-rt" / "draft_vocab.bin"

    backend = gpu.backend if gpu.backend in ("hip", "cuda") else "hip"
    pcie_frac_s = model_profiles.recommend_q40_pcie_frac(gpu)
    q40_st = model_profiles.model_sampling_and_thinking("q40")

    def _make_cfg(fname: str, variant: str, model_name: str, max_ctx: int, conv_slots: int, log_name: str) -> dict[str, Any]:
        use_vis = vision != "off" and _is_valid_nonempty_file(mmproj_path) and _is_valid_nonempty_file(vis_exe)
        use_df2 = drafter != "none" and df2_pack is not None
        media_obj: dict[str, Any]
        if use_vis:
            media_obj = {
                "vision_mode": "external_cpu" if vision == "cpu" else "external_gpu",
                "mmproj": str(mmproj_path),
                "pack": None,
                "exe": str(vis_exe),
                "cpu_exe": None,
                "elastic": True,
                "elastic_mib": 1024,
                "elastic_idle_s": 180,
                "max_tokens": 300,
                "threads": "auto",
                "video": {
                    "enabled": True,
                    "mode": "auto",
                    "fps": 2.0,
                    "long_edge": 768,
                    "max_frames": 24,
                    "max_pairs": 64,
                    "tokens_per_pair": 256,
                },
            }
        else:
            media_obj = {
                "vision_mode": "off",
                "mmproj": None,
                "pack": None,
                "exe": None,
                "cpu_exe": None,
                "elastic": None,
                "elastic_mib": None,
                "elastic_idle_s": None,
                "max_tokens": None,
                "threads": None,
                "video": None,
            }
        doc: dict[str, Any] = {
            "schema_version": 2,
            "identity": {
                "family": "qwen4",
                "architecture": "moe_ple_gdn_qsa",
                "variant": variant,
                "model_name": model_name,
                "description": f"Qwen4 35B-A3B MoE (PLE + GDN + QSA), Windows {variant.upper()} context preset",
                "exe": str(exe_path),
                "cwd": str(exe_path.parent),
                "tokenizer": str(tok_dir),
                "log": str(target_dir / "logs" / log_name),
                "backend": backend,
                "port": 23420,
                "lib_dirs": lib_dirs,
            },
            "paths": {
                "model": str(chosen_q.trunk_gguf),
                "pack": str(chosen_q.pack_dir),
                "ple_gguf": str(ple_path) if ple_path is not None else None,
                "expert_profile": str(prof_path) if _is_valid_nonempty_file(prof_path) else None,
            },
            "context": {
                "max_tokens": max_ctx,
                "kv_format": plan.kv_format,
                "kv_resident_tokens": 32768,
                "elastic": None,
                "kv_init_tokens": None,
                "vram_reserve_mib": eff_reserve,
                "prompt_cache": {
                    "every_tokens": 1024,
                    "tail": True,
                    "conversation_min_tokens": 1024,
                    "conversation_slots": conv_slots,
                    "conversation_mib": None,
                    "conversation_spill_persist": False,
                },
            },
            "arch_options": {
                "kind": "moe_ple_gdn_qsa",
                "ple_io": "mmap" if ple_path is not None else None,
                "expert_cache": "auto",
                "expert_cache_per_layer": False,
                "prefill": (
                    "auto:16384"
                    if (
                        str(getattr(gpu, "family", "") or "").lower() == "rdna2"
                        and not bool(getattr(gpu, "is_uma", False))
                        and int(getattr(gpu, "vram_total_mib", 0) or 0) >= 15_360
                        and float(getattr(mem, "ram_total_gib", 0.0) or 0.0) >= 56.0
                    )
                    else "auto"
                ),
                "pcie_frac": float(pcie_frac_s),
                "loop": None,
            },
            "draft": (
                {
                    "mode": "dflash2",
                    "enabled": True,
                    "model": str(df2_pack),
                    "tap": "block-input",
                    "fallback": "none",
                    "vocab": str(df2_vocab) if df2_vocab is not None else None,
                    "spec_len": 6,
                    "spec_min_p": 0.4,
                    "confidence": 0.35,
                    "temp": None,
                    "survival_thresh": None,
                    "auto_solo": None,
                }
                if use_df2
                else {
                    "mode": "none",
                    "enabled": True,
                    "model": None,
                    "tap": None,
                    "fallback": None,
                    "vocab": None,
                    "spec_len": 6,
                    "spec_min_p": 0.4,
                    "confidence": None,
                    "temp": None,
                    "survival_thresh": None,
                    "auto_solo": None,
                }
            ),
            "media": media_obj,
            "serve": _build_serve_v2_block(q40_st),
            "env": dict(win_env),
        }
        return _validate_serve_v2_or_raise(doc, fname)

    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    backups: list[str] = []
    for fname, variant, mname, mctx, cslots, lname in (
        ("q40-windows.json", "256k", "qwen4-35b-a3b", 262144, 4, "strata-qwen4-serve.log"),
        ("q40-512k-windows.json", "512k", "qwen4-35b-a3b-512k", 524288, 3, "strata-qwen4-512k-serve.log"),
        ("q40-1m-windows.json", "1m", "qwen4-35b-a3b-1m", 1048576, 2, "strata-qwen4-1m-serve.log"),
    ):
        obj = _make_cfg(fname, variant, mname, mctx, cslots, lname)
        body = json.dumps(obj, indent=2) + "\n"
        out_p = target_dir / fname
        bak = _backup_if_diff(out_p, body)
        if bak is not None:
            backups.append(str(bak))
        out_p.write_text(body, encoding="utf-8")
        written.append(str(out_p))
    return {"written": written, "backups": backups, "quant": chosen_q.tag, "reserve_mib": eff_reserve, "rocblas_tuning": win_env.get("STRATA_ROCBLAS_TUNING")}


def main(argv: list[str] | None = None, input_fn: Callable[[str], str] = input) -> int:
    ap = argparse.ArgumentParser(description="Hardware- and quant-aware setup advisor for Qwen4-35B-A3B")
    ap.add_argument("--models", default=None, help="Models root directory")
    ap.add_argument("--quant", default=None, help="Quant tag to evaluate (e.g. iq3_xxs, gsq3xxs)")
    ap.add_argument("--ctx", type=int, default=DEFAULT_CONTEXT, help=f"Target max context (default {DEFAULT_CONTEXT})")
    ap.add_argument("--reserve-mib", type=int, default=DEFAULT_VRAM_RESERVE_MIB, help="Minimum GPU VRAM reserve in MiB (min 1024)")
    ap.add_argument("--kv-resident", type=int, default=None, help="Explicit VRAM-resident KV cell window (0 = full KV in VRAM)")
    ap.add_argument("--plan", action="store_true", help="Print plan without prompting or saving")
    ap.add_argument("--yes", action="store_true", help="Accept recommended defaults non-interactively")
    ap.add_argument("--json", action="store_true", help="Emit JSON plan")
    ap.add_argument("--save", type=Path, default=default_prefs_path(), help="Output preferences JSON path")
    ap.add_argument("--emit-windows-configs", action="store_true", help="Generate optimal q40-windows.json and q40-1m-windows.json")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for --emit-windows-configs (default NOTENSOR_STATE_DIR, legacy NOTENSOR_WIN)")
    ap.add_argument("--win-reserve-mib", type=int, default=None, help="Override --vram-reserve-mib for Windows configs (default 2048)")
    ap.add_argument("--vision", default="gpu", choices=("gpu", "cpu", "off"), help="Vision mode for --emit-windows-configs")
    ap.add_argument("--engram", default="auto", choices=("auto", "q8", "bf16"), help="Engram preference for --emit-windows-configs")
    ap.add_argument("--drafter", default="dflash2", choices=("dflash2", "none"), help="Drafter mode for --emit-windows-configs")
    args = ap.parse_args(argv)

    root = resolve_models_root(args.models)
    if args.emit_windows_configs:
        res = generate_windows_serve_configs(
            models_root=root,
            repo_root=Path(__file__).resolve().parents[2],
            out_dir=args.out_dir,
            quant_tag=args.quant,
            reserve_mib=args.win_reserve_mib,
            vision=args.vision,
            engram=args.engram,
            drafter=args.drafter,
        )
        print(json.dumps(res, indent=2))
        return 0
    cpu = detect_cpu()
    mem = detect_memory()
    gpu = detect_gpu()
    quants, drafters = scan_q4_assets(root)
    if not quants:
        if args.plan:
            quants, drafters = synthesize_manifest_quants(root)
        else:
            print(
                f"notstrata setup: no Qwen4 artifacts under {root} yet "
                f"(expected strata/pack-*, dflash2*.pack or mtp-q4-rt). "
                f"Run 'notstrata setup q40' to download & build everything.",
                file=sys.stderr,
            )
            return 2

    hip_dir = Path(__file__).resolve().parents[1] / "tools" / "hip"
    # The saved setup state is the default quant (08.12. trap: a plain `setup q40` on an existing install planned
    # the manifest's first tag and would have flipped the served quant gsq3xxs -> iq3_xxs).  --quant wins; an
    # explicit --save doubles as the state file to read (the tests' redirection).
    state_path = args.save if args.save else default_prefs_path()
    saved_quant = None
    try:
        saved_quant = json.loads(state_path.read_text(encoding="utf-8-sig")).get("quant_tag") or None
    except (OSError, ValueError):
        pass
    default_quant = args.quant or saved_quant or "iq3_xxs"
    if saved_quant and not args.quant:
        print(f"  Installed quant from the saved setup state: {saved_quant}", file=sys.stderr)
    plan = plan_q4_setup(cpu, gpu, mem, quants, drafters, selected_quant_tag=default_quant,
                         context=args.ctx, reserve_mib=args.reserve_mib, rocblas_table_dir=hip_dir)

    if args.json:
        obj = asdict(plan)
        print(json.dumps(obj, indent=2, default=str))
        if args.plan:
            return 0
    else:
        print(format_plan_human(plan))
        if gpu.backend == "hip":
            try:
                from strata_control import rocm_check
                rc_rep = rocm_check.inspect_rocm(probe_rocminfo=False)
                if not rc_rep["build_ok"]:
                    miss = ", ".join(rc_rep["missing_build"])
                    print(f"\n  ROCm / HIP check: missing packages ({miss})")
                    print(f"    Install ({rc_rep['distro_family']}): {rc_rep['install_hint_build']}")
                else:
                    print("\n  ROCm / HIP check: runtime + build packages present")
            except Exception:
                pass

    if args.plan:
        return 0

    chosen_reserve = plan.reserve_mib
    chosen_ctx = plan.context
    chosen_kvr = args.kv_resident

    if args.yes:
        use_kvr = (chosen_kvr > 0) if chosen_kvr is not None else (plan.recommend_kv_resident > 0)
        if use_kvr and chosen_kvr is not None and chosen_kvr < 20480:
            print("  Note: small resident KV (< 20480) lowers KV VRAM hit rate and may slow 72K prompts.")
        use_df2 = plan.recommend_drafter == "dflash2"
    else:
        chosen_quant_tag = args.quant
        if chosen_quant_tag is None and len(quants) > 1:
            print("\nAvailable Qwen4 quant packs:")
            for idx, q in enumerate(quants, 1):
                rec_lbl = " (recommended)" if idx == 1 else ""
                print(f"  {idx}. {q.tag:<10} ({q.experts_mib:.0f} MiB experts, {q.total_disk_gib:.2f} GiB disk){rec_lbl}")
            default_lbl = default_quant if any(q.tag == default_quant for q in quants) else quants[0].tag
            try:
                q_ans = input_fn(f"Select default quant tag or number [{default_lbl}]: ").strip()
            except EOFError:
                q_ans = ""
            if q_ans:
                if q_ans.isdigit() and 1 <= int(q_ans) <= len(quants):
                    chosen_quant_tag = quants[int(q_ans) - 1].tag
                elif any(q.tag == q_ans for q in quants):
                    chosen_quant_tag = q_ans
                else:
                    print(f"  Unknown quant '{q_ans}', keeping {default_lbl}.")
            elif default_quant in {q.tag for q in quants}:
                chosen_quant_tag = default_quant          # enter = the saved state's quant
            if chosen_quant_tag and chosen_quant_tag != plan.quant.tag:
                plan = plan_q4_setup(cpu, gpu, mem, quants, drafters, selected_quant_tag=chosen_quant_tag,
                                     context=plan.context, reserve_mib=plan.reserve_mib, rocblas_table_dir=hip_dir)
                print("\n" + format_plan_human(plan))

        chosen_reserve = _ask_int(
            "\nGPU VRAM reserve in MiB (>= 1024 recommended for desktop/KFD stability)",
            plan.reserve_mib,
            DEFAULT_VRAM_RESERVE_MIB,
            input_fn=input_fn,
        )
        chosen_ctx = _ask_int(
            "Total max context window (tokens, streamed to RAM above --kv-resident)",
            plan.context,
            8192,
            input_fn=input_fn,
        )
        if chosen_reserve != plan.reserve_mib or chosen_ctx != plan.context:
            plan = plan_q4_setup(cpu, gpu, mem, quants, drafters, selected_quant_tag=chosen_quant_tag,
                                 context=chosen_ctx, reserve_mib=chosen_reserve, rocblas_table_dir=hip_dir)
            print("\n" + format_plan_human(plan))

        if plan.recommend_kv_resident > 0 or (chosen_kvr is not None and chosen_kvr > 0):
            rec_k = chosen_kvr if chosen_kvr is not None else plan.recommend_kv_resident
            use_kvr = _ask_yes_no(
                f"Enable RAM KV streaming by default (--kv-resident {rec_k})?",
                default=True,
                input_fn=input_fn,
            )
            if use_kvr:
                chosen_kvr = _ask_int(
                    "VRAM-resident KV window size in tokens (32768 recommended; 8192 hurts 72K speed; min 4096)",
                    rec_k,
                    4096,
                    input_fn=input_fn,
                )
                if chosen_kvr < 20480:
                    print("  Note: values below 20480 (e.g. 8192) lower KV VRAM hit rate on 72K prompts.")
        else:
            use_kvr = False

        if plan.recommend_drafter == "dflash2" and plan.recommend_drafter_path is not None:
            use_df2 = _ask_yes_no(
                f"Use DFlash2 ({plan.recommend_drafter_path.name}) instead of MTP as default drafter?",
                default=True,
                input_fn=input_fn,
            )
        else:
            use_df2 = False

    saved = save_prefs(
        plan,
        use_kvr,
        use_df2,
        args.save,
        kv_resident_override=chosen_kvr,
        reserve_mib_override=chosen_reserve,
        context_override=chosen_ctx,
    )
    print(
        f"\nSaved setup defaults to {args.save}: reserve_mib={saved['reserve_mib']}, "
        f"context={saved['context']}, kv_resident={saved['kv_resident']}, drafter={saved['drafter']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
