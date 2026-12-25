"""Hardware, OS, ROCm/rocBLAS, and model-quant fingerprinting + V2 tuning table helpers.

Keeps tuning provenance resilient when hardware changes slightly (GPU SKU swap, CU count change,
monitor/WDDM budget shift, RAM/disk move), OS/driver/TheRock updates, or model quant changes.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


def current_os_tag() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def file_sha256_16(path: Path | str | None) -> str:
    if not path:
        return "unknown"
    p = Path(path)
    if not p.is_file():
        return "unknown"
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def find_rocblas_binary(therock_root: Path | None, *, windows: bool | None = None) -> Path | None:
    if therock_root is None:
        return None
    win = (sys.platform == "win32") if windows is None else windows
    pats = ("rocblas*.dll",) if win else ("librocblas.so*",)
    for sub in ("bin", "lib", "lib64"):
        d = therock_root / sub
        if not d.is_dir():
            continue
        matches = sorted(p for p in d.glob(pats[0]) if p.is_file())
        if matches:
            return matches[-1].resolve()
    return None


def find_tensile_lazy(therock_root: Path | None, arch: str) -> Path | None:
    if therock_root is None or not arch:
        return None
    base_arch = arch.split(":", 1)[0]
    for sub in ("bin/rocblas/library", "lib/rocblas/library", "rocblas/library"):
        cand = therock_root / sub / f"TensileLibrary_lazy_{base_arch}.dat"
        if cand.is_file():
            return cand
    return None


def arch_family(arch: str) -> str:
    a = (arch or "").split(":", 1)[0].lower()
    if a.startswith("gfx101"):
        return "rdna1"
    if a.startswith("gfx103"):
        return "rdna2"
    if a.startswith(("gfx110", "gfx115")):
        return "rdna3"
    if a.startswith("gfx120"):
        return "rdna4"
    return a or "unknown"


def _bucket_int(val: int, step: int) -> int:
    if val <= 0 or step <= 0:
        return 0
    return ((val + step // 2) // step) * step


def detect_power_plan() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powercfg", "/getactivescheme"], text=True, errors="replace", timeout=5
            )
            m = re.search(r"\(([^)]+)\)", out)
            return m.group(1).strip() if m else out.strip()[:64]
        except Exception:
            return "unknown"
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov.is_file():
        try:
            return gov.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass
    return "unknown"


def _probe_win_drive_media(drive: str) -> str:
    if len(drive) != 1 or not drive.isascii() or not drive.isalpha():
        return "unknown"
    letter = drive.upper()
    ps = (
        f"$n=(Get-Partition -DriveLetter '{letter}' -ErrorAction Stop).DiskNumber; "
        f"(Get-PhysicalDisk -DeviceNumber $n).MediaType"
    )
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        text=True,
        errors="replace",
        timeout=8,
    ).strip().lower()
    if "ssd" in out:
        return "ssd"
    if "hdd" in out:
        return "hdd"
    return "unknown"


def _probe_linux_storage_kind(p: Path) -> str:
    try:
        st = os.stat(p)
        maj, min_ = os.major(st.st_dev), os.minor(st.st_dev)
        dev_dir = Path(f"/sys/dev/block/{maj}:{min_}").resolve()
        for cand in (dev_dir / "queue" / "rotational", dev_dir.parent / "queue" / "rotational"):
            if cand.is_file():
                val = cand.read_text(encoding="utf-8", errors="replace").strip()
                if val == "0":
                    return "ssd"
                if val == "1":
                    return "hdd"
    except Exception:
        return "unknown"
    return "unknown"


def detect_storage_kind(path: Path | str | None) -> str:
    if not path:
        return "unknown"
    p = Path(path)
    if sys.platform == "win32":
        drive = p.drive.rstrip(":")
        if len(drive) != 1 or not drive.isascii() or not drive.isalpha():
            return "unknown"
        try:
            return _probe_win_drive_media(drive)
        except Exception:
            return "unknown"
    if sys.platform.startswith("linux"):
        return _probe_linux_storage_kind(p)
    return "unknown"


def normalize_quant_profile(
    *,
    model_name: str = "",
    args: Sequence[str] = (),
    geometry: str = "",
) -> dict[str, Any]:
    """Derive a portable model/quant signature from launcher args without storing operator paths."""
    arg_list = list(args)

    def _opt(flag: str, default: str = "") -> str:
        for i, tok in enumerate(arg_list):
            if tok == flag and i + 1 < len(arg_list):
                return arg_list[i + 1]
        return default

    pack_name = Path(_opt("--pack")).name.lower() if _opt("--pack") else ""
    native_name = Path(_opt("--native")).name.lower() if _opt("--native") else ""
    blob = " ".join((model_name.lower(), pack_name, native_name))

    quant_family = "unknown"
    quant_pats = (
        (r"iq1_[sx]", "iq1"),
        (r"gsq3xxs|iq3_xxs|q3_k", "q3"),
        (r"ud-?q2_k|q2_0|iq2_", "q2"),
        (r"iq4_xs|q4_k|nvfp4|ud31", "q4"),
        (r"q5_k|q6_k|q8_0", "q5_8"),
    )
    for source in (pack_name, model_name.lower(), native_name):
        if not source:
            continue
        for pat, fam in quant_pats:
            if re.search(pat, source):
                quant_family = fam
                break
        if quant_family != "unknown":
            break

    kv_fmt = (_opt("--kv") or "fp16").lower()
    draft = (_opt("--draft") or ("mtp" if _opt("--mtp") else "none")).lower()
    has_ple = bool(_opt("--ple-gguf")) or ("qwen4" in blob) or (geometry == "q4_lite")
    max_ctx_raw = _opt("--max-context", "0")
    try:
        max_ctx = int(max_ctx_raw)
    except ValueError:
        max_ctx = 0
    chunk_raw = _opt("--chunk", "0")
    try:
        chunk = int(chunk_raw)
    except ValueError:
        chunk = 0

    if "qwen4" in blob or geometry == "q4_lite":
        model_family = "qwen4"
    elif "flash-next" in blob or "qwen38fn" in blob or geometry == "flash_next":
        model_family = "qwen38fn"
    elif "inkling" in blob or geometry == "inkling2":
        model_family = "inkling2"
    elif "glimmer15" in blob or "glimmer" in blob or geometry in ("glimmer15", "glimmer"):
        model_family = "glimmer15"
    elif "nemochonk" in blob or re.search(r"(^|[^a-z0-9])ncx([^a-z0-9]|$)", blob) or geometry in ("nemochonk", "ncx"):
        model_family = "nemochonk"
    else:
        model_family = model_name.lower().split("-", 1)[0] or "unknown"

    return {
        "model_family": model_family,
        "geometry": geometry or model_family,
        "quant_family": quant_family,
        "pack_tag": pack_name,
        "kv_format": kv_fmt,
        "drafter": draft,
        "has_ple": has_ple,
        "max_context_bucket": _bucket_int(max_ctx, 32768) if max_ctx else 0,
        "explicit_chunk": chunk,
        "storage_kind": detect_storage_kind(_opt("--pack") or _opt("--native")),
    }


@dataclasses.dataclass
class TuningHeader:
    header_version: int
    arch: str
    rocblas_version: str
    os_tag: str = ""
    lib_hash: str = ""
    mp: int = 0


def parse_tuning_header(path: Path | str) -> TuningHeader:
    p = Path(path)
    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3 or parts[0] not in ("STRATA_ROCBLAS_TUNING_V1", "STRATA_ROCBLAS_TUNING_V2"):
            raise ValueError(f"invalid rocBLAS tuning header: {line!r}")
        hdr_ver = 2 if parts[0] == "STRATA_ROCBLAS_TUNING_V2" else 1
        os_tag = ""
        lib_hash = ""
        mp = 0
        for tok in parts[3:]:
            if tok.startswith("os=") and not os_tag:
                os_tag = tok[3:]
            elif tok.startswith("lib=") and not lib_hash:
                lib_hash = tok[4:]
            elif tok.startswith("mp=") and mp == 0:
                mp = int(tok[3:])
            else:
                raise ValueError(f"unexpected header token: {tok!r}")
        if hdr_ver == 2 and (not os_tag or not lib_hash):
            raise ValueError(f"V2 tuning header missing os= or lib=: {line!r}")
        return TuningHeader(
            header_version=hdr_ver,
            arch=parts[1],
            rocblas_version=parts[2],
            os_tag=os_tag,
            lib_hash=lib_hash,
            mp=mp,
        )
    raise ValueError(f"empty rocBLAS tuning file: {p}")


def validate_tuning_header(
    hdr: TuningHeader,
    *,
    expected_arch: str,
    expected_version: str,
    expected_os: str,
    expected_lib_hash: str = "",
    expected_mp: int = 0,
    allow_v1_windows: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Return (ok, errors, warnings). Minor CU-count (`mp`) shifts warn instead of hard-failing."""
    errors: list[str] = []
    warnings: list[str] = []
    if hdr.header_version == 1 and expected_os == "windows" and not allow_v1_windows:
        errors.append(
            "V1 tuning table lacks os=/lib= fingerprint (Windows rocBLAS IDs shift vs Linux "
            "even at the same version); recalibrate to V2 or opt in with STRATA_ALLOW_V1_TUNING_WINDOWS=1"
        )
    if hdr.arch != expected_arch:
        errors.append(f"arch mismatch: file={hdr.arch} runtime={expected_arch}")
    if hdr.rocblas_version != expected_version:
        errors.append(f"rocblas_version mismatch: file={hdr.rocblas_version} runtime={expected_version}")
    if hdr.header_version == 2:
        if expected_os and hdr.os_tag != expected_os:
            errors.append(f"os mismatch: file={hdr.os_tag} runtime={expected_os}")
        if expected_lib_hash and expected_lib_hash != "unknown" and hdr.lib_hash != "unknown":
            allowed_hashes = {h.strip() for h in hdr.lib_hash.split(",") if h.strip()}
            if expected_lib_hash not in allowed_hashes:
                errors.append(f"lib_hash mismatch: file={hdr.lib_hash} runtime={expected_lib_hash}")
    if hdr.mp > 0 and expected_mp > 0 and hdr.mp != expected_mp:
        warnings.append(f"CU/WGP count changed (tuned mp={hdr.mp}, runtime mp={expected_mp}); consider re-tuning")
    return (not errors), errors, warnings


def upgrade_v1_to_v2_file(
    src: Path,
    dst: Path,
    *,
    os_tag: str,
    lib_hash: str,
    mp: int = 0,
) -> TuningHeader:
    """Copy a calibrated V1 tuning table into V2 format with verified os=/lib=/mp= metadata."""
    lines = src.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    replaced = False
    for line in lines:
        if not replaced and line.lstrip().startswith("STRATA_ROCBLAS_TUNING_V1 "):
            parts = line.split("#", 1)[0].split()
            mp_eff = mp
            if mp_eff == 0:
                for tok in parts[3:]:
                    if tok.startswith("mp="):
                        mp_eff = int(tok[3:])
            hdr_line = f"STRATA_ROCBLAS_TUNING_V2 {parts[1]} {parts[2]} os={os_tag} lib={lib_hash}"
            if mp_eff > 0:
                hdr_line += f" mp={mp_eff}"
            out.append(hdr_line)
            replaced = True
        else:
            out.append(line)
    if not replaced:
        raise ValueError(f"no STRATA_ROCBLAS_TUNING_V1 header found in {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return parse_tuning_header(dst)


def build_fingerprint(
    *,
    os_tag: str | None = None,
    os_build: str = "",
    driver_version: str = "",
    gpu_arch: str = "",
    gpu_name: str = "",
    cu_count: int = 0,
    vram_total_mib: int = 0,
    vram_usable_mib: int = 0,
    display_active: bool = True,
    cpu_cores: int = 0,
    ram_gib: float = 0.0,
    power_plan: str = "",
    rocm_version: str = "",
    rocblas_version: str = "",
    rocblas_lib_hash: str = "unknown",
    tensile_hash: str = "unknown",
    engine_sha: str = "",
    compiler_id: str = "",
    model_quant: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    eff_os = (os_tag or current_os_tag()).lower()
    mq = dict(model_quant or {})
    hw_key = {
        "os": eff_os,
        "os_build": os_build or platform.version(),
        "driver_version": driver_version,
        "gpu_arch": gpu_arch.split(":", 1)[0].lower(),
        "arch_family": arch_family(gpu_arch),
        "gpu_name": gpu_name,
        "cu_count": int(cu_count),
        "vram_total_mib": int(vram_total_mib),
        "vram_usable_bucket_mib": _bucket_int(int(vram_usable_mib), 512),
        "display_active": bool(display_active),
        "cpu_cores": int(cpu_cores or (os.cpu_count() or 0)),
        "ram_bucket_gib": _bucket_int(int(round(ram_gib)), 8),
        "power_plan": power_plan or detect_power_plan(),
    }
    sw_key = {
        "rocm_version": rocm_version,
        "rocblas_version": rocblas_version,
        "rocblas_lib_hash": rocblas_lib_hash or "unknown",
        "tensile_hash": tensile_hash or "unknown",
        "engine_sha": engine_sha,
        "compiler_id": compiler_id,
    }
    canonical = repr((sorted(hw_key.items()), sorted(sw_key.items()), sorted(mq.items()))).encode("utf-8")
    fp_id = hashlib.sha256(canonical).hexdigest()[:16]
    return {
        "fingerprint_id": fp_id,
        "hardware": hw_key,
        "software": sw_key,
        "model_quant": mq,
    }


def similarity_score(current: Mapping[str, Any], saved: Mapping[str, Any]) -> tuple[float, list[str]]:
    """Weighted similarity in [0, 100] so slight hardware/driver/quant changes inherit the best prior."""
    ch, cs, cm = current.get("hardware", {}), current.get("software", {}), current.get("model_quant", {})
    sh, ss, sm = saved.get("hardware", {}), saved.get("software", {}), saved.get("model_quant", {})

    score = 0.0
    reasons: list[str] = []

    if ch.get("os") == sh.get("os"):
        score += 24.0
        reasons.append("same-os")
    if ch.get("gpu_arch") == sh.get("gpu_arch") and ch.get("gpu_arch"):
        score += 20.0
        reasons.append("same-arch")
    elif ch.get("arch_family") == sh.get("arch_family") and ch.get("arch_family") not in ("", "unknown"):
        score += 10.0
        reasons.append("same-arch-family")

    if cs.get("rocblas_lib_hash") == ss.get("rocblas_lib_hash") and cs.get("rocblas_lib_hash") not in ("", "unknown"):
        score += 14.0
        reasons.append("same-rocblas-hash")
    elif cs.get("rocblas_version") == ss.get("rocblas_version") and cs.get("rocblas_version"):
        score += 6.0
        reasons.append("same-rocblas-ver")

    if cm.get("model_family") == sm.get("model_family") and cm.get("model_family"):
        score += 12.0
        reasons.append("same-model")
    if cm.get("geometry") == sm.get("geometry") and cm.get("geometry"):
        score += 8.0
        reasons.append("same-geom")
    if cm.get("quant_family") == sm.get("quant_family") and cm.get("quant_family") not in ("", "unknown"):
        score += 6.0
        reasons.append("same-quant-family")
    if cm.get("kv_format") == sm.get("kv_format") and cm.get("kv_format"):
        score += 3.0
    if cm.get("drafter") == sm.get("drafter") and cm.get("drafter"):
        score += 3.0

    # Slight hardware shifts degrade score smoothly rather than resetting to zero.
    cc, sc = int(ch.get("cu_count") or 0), int(sh.get("cu_count") or 0)
    if cc > 0 and sc > 0:
        ratio = min(cc, sc) / max(cc, sc)
        score += 4.0 * ratio
        if cc == sc:
            reasons.append("same-cu")
    cv, sv = int(ch.get("vram_usable_bucket_mib") or 0), int(sh.get("vram_usable_bucket_mib") or 0)
    if cv > 0 and sv > 0:
        score += 4.0 * (min(cv, sv) / max(cv, sv))
    if ch.get("driver_version") and ch.get("driver_version") == sh.get("driver_version"):
        score += 2.0
        reasons.append("same-driver")

    return round(score, 2), reasons


def find_nearest_prior(
    current: Mapping[str, Any],
    saved_records: Sequence[Mapping[str, Any]],
    *,
    min_score: float = 35.0,
) -> tuple[Mapping[str, Any] | None, float, list[str]]:
    best_rec: Mapping[str, Any] | None = None
    best_score = -1.0
    best_reasons: list[str] = []
    for rec in saved_records:
        fp = rec.get("fingerprint")
        if not isinstance(fp, Mapping):
            continue
        sc, reasons = similarity_score(current, fp)
        if sc > best_score:
            best_score = sc
            best_rec = rec
            best_reasons = reasons
    if best_rec is None or best_score < min_score:
        return None, 0.0, []
    return best_rec, best_score, best_reasons


def extract_gemm_shapes_from_log(log_text: str) -> list[tuple[int, int, int, int]]:
    """Extract unique (T, N, K, ldy) shapes mentioned in engine/tune logs for demand-driven tuning."""
    shapes: set[tuple[int, int, int, int]] = set()
    for m in re.finditer(r"T=(\d+)\s+N=(\d+)\s+K=(\d+)\s+ldy=(\d+)", log_text):
        shapes.add((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    for m in re.finditer(r"f16o\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", log_text):
        n, k, ldy, t = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        shapes.add((t, n, k, ldy))
    return sorted(shapes)
