"""Read-only inventory of the components a saved run config needs."""

from __future__ import annotations

import csv
import io
import json
import os
import platform
from strata_control import sysinfo
import re
import shutil
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path

from strata_control.profiles import read_run_config


PATH_FLAGS = {
    "--pack": "directory",
    "--native": "file",
    "--ple-gguf": "file",
    "--expert-profile": "file",
    "--mtp": "directory",
    "--control-vector-scaled": "file_with_scale",
    "--loop-adapter": "file",
}
MONITOR_TEXTUAL_VERSION = "8.2.8"


_COMPONENT_PATH_RE = (
    re.compile(r"^(?P<root>.+?[/\\]components[/\\]shapes[/\\](?P<shape>[^/\\]+)[/\\]engine)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$", re.I),
    re.compile(r"^(?P<root>.+?[/\\]components[/\\]engine)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$", re.I),
    re.compile(r"^(?P<root>.+?[/\\]components[/\\]control)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$", re.I),
)


def _active_component_folder(root: Path) -> Path | None:
    try:
        data = json.loads((root / "active.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        for key in ("version", "active", "current", "primary"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                cand = root / val.strip()
                if cand.is_dir():
                    return cand
    return None


def _newest_component_folders(root: Path, *, prefer_backend: str | None = None) -> list[Path]:
    if not root.is_dir():
        return []
    try:
        from strata_control import engine_component
        ver_key = engine_component._version_key
    except Exception:                                    # noqa: BLE001
        ver_key = lambda s: (s,)                         # noqa: E731
    dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    backend = (prefer_backend or "").strip().lower()
    dirs.sort(key=lambda p: (bool(backend and backend in p.name.lower()), ver_key(p.name)), reverse=True)
    return dirs


def _rebase_component_path(raw: str, cfg: dict, active_engine_dir: Path | None = None) -> Path | None:
    """Resolve a path pointing into a pruned `components/engine/<ver>`, `components/shapes/<shape>/engine/<ver>`,
    or `components/control/<ver>` folder against the currently installed active component (#4891)."""
    if not isinstance(raw, str) or not raw:
        return None
    for idx, pattern in enumerate(_COMPONENT_PATH_RE):
        match = pattern.match(raw)
        if not match:
            continue
        root = Path(match.group("root"))
        rest = (match.group("rest") or "").lstrip("/\\")
        candidates: list[Path] = []
        if idx in (0, 1):                                # engine or shape engine
            if active_engine_dir is not None and active_engine_dir.is_dir():
                candidates.append(active_engine_dir)
            exe_raw = cfg.get("exe")
            if isinstance(exe_raw, str) and exe_raw:
                try:
                    from strata_control import engine_component
                    if engine_component.is_reference(exe_raw):
                        expanded = Path(engine_component.expand(exe_raw, cfg, full=False))
                        if expanded.parent.is_dir():
                            candidates.append(expanded.parent)
                except Exception:                        # noqa: BLE001
                    pass
            active = _active_component_folder(root)
            if active is not None:
                candidates.append(active)
            candidates.extend(_newest_component_folders(root, prefer_backend=cfg.get("backend")))
        else:                                            # control
            active = _active_component_folder(root)
            if active is not None:
                candidates.append(active)
            candidates.extend(_newest_component_folders(root))
            env_ctl = os.environ.get("STRATA_CONTROL_DIR")
            if env_ctl:
                p = Path(env_ctl)
                if p.is_dir():
                    candidates.append(p)
            here = Path(__file__).resolve().parents[1]
            if here.is_dir():
                candidates.append(here)
        seen: set[Path] = set()
        for base in candidates:
            if base in seen:
                continue
            seen.add(base)
            target = (base / rest) if rest else base
            if target.exists():
                return target
    return None


def _location(raw: str, cfg: dict, config_path: Path, *, active_engine_dir: Path | None = None) -> Path:
    from strata_control import engine_component
    if engine_component.is_reference(raw):
        try:
            return Path(engine_component.expand(raw, cfg, full=False))
        except engine_component.EngineMissing:
            return engine_component.engine_dir() / "(no engine for this PC)"     # reported as missing
    value = Path(raw).expanduser()
    if value.is_absolute():
        if not value.exists():
            rebased = _rebase_component_path(raw, cfg, active_engine_dir)
            if rebased is not None:
                return rebased
        return value
    cwd = cfg.get("cwd")
    if isinstance(cwd, str) and cwd:
        base = Path(cwd)
        if not base.exists():
            rebased_cwd = _rebase_component_path(cwd, cfg, active_engine_dir)
            if rebased_cwd is not None:
                base = rebased_cwd
    else:
        base = config_path.parent
    joined = base / value
    if not joined.exists():
        rebased = _rebase_component_path(str(joined), cfg, active_engine_dir)
        if rebased is not None:
            return rebased
    return joined


def _engine_integrity_failure(raw: str, cfg: dict) -> tuple[Path | None, str | None]:
    """(the installed engine's folder, the sentence `strata components engine` says) when the run config names the engine by reference and an installed package
    failed its integrity check (a changed file, a signature by a key this PC does not trust); (None, None) otherwise. Never raises."""
    try:
        from strata_control import engine_component
        if not engine_component.is_reference(raw):
            return None, None
        try:
            engine_component.expand(raw, cfg, full=False)
        except engine_component.EngineIntegrityError as exc:
            found, _ = engine_component.scan(exc.root)
            folder = max(found, key=lambda item: engine_component._version_key(item.version)).root if found else None
            return folder, str(exc)
    except Exception:                                    # noqa: BLE001 - the plain "missing" row stays
        pass
    return None, None


def _drafter_is_dflash2(cfg: dict) -> bool:
    """Does this run config's drafting choice mean DFlash2 on this computer (Auto included)? Never raises."""
    try:
        from strata_control import drafting
        backend, archs = drafting.hardware_for(cfg.get("backend"))   # #5109: the config's card family on a mixed NVIDIA + AMD computer
        return cfg.get("mtp") is not False and drafting.choice_of(cfg.get("drafting"), model_name=cfg.get("model_name"), backend=backend, archs=archs,
                                                                  pack=drafting.custom_pack(cfg)) == "dflash2"
    except Exception:                                    # noqa: BLE001 - unknown means the MTP, which stays required
        return False


def _drafter_needs_mtp(cfg: dict) -> bool:
    """Will a start of this run config load the MTP layer? Not when the saved Drafting choice is Off, and not when the choice means DFlash2 (Auto
    included). Only then is the --mtp folder a required file (0.2.15 release test: an app model saved with Off and no MTP folder was reported as missing
    "rt" after a restart and could not load). A config that switched the layer off by hand ("mtp": false) is unchanged. Never raises; unknown keeps it
    required."""
    try:
        from strata_control import drafting
        if drafting.normalize(cfg.get("drafting")) == "off":
            return False
    except Exception:                                    # noqa: BLE001 - unknown: decided below
        pass
    return not _drafter_is_dflash2(cfg)


def _item(name: str, path: Path, kind: str, *, required: bool = True) -> dict:
    try:
        if kind == "file":
            valid = path.is_file() and path.stat().st_size > 0
        else:
            valid = path.is_dir()
    except OSError:
        valid = False
    return {"name": name, "status": "ok" if valid else ("missing" if required else "optional_missing"),
            "path": str(path), "kind": kind, "required": required}


def _selected_indices(value: object) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts: object = value.split(",")
    elif isinstance(value, list):
        parts = value
    else:
        parts = [value]
    if not isinstance(parts, list) or not 1 <= len(parts) <= 64:
        raise ValueError("GPU selection must contain 1..64 numeric device indices")
    result = []
    for part in parts:
        if type(part) is int and 0 <= part <= 1023:
            result.append(part)
        elif isinstance(part, str) and re.fullmatch(r"[0-9]{1,4}", part.strip()) and int(part) <= 1023:
            result.append(int(part))
        else:
            raise ValueError("GPU selection must contain numeric device indices")
    if len(set(result)) != len(result):
        raise ValueError("GPU selection repeats a device index")
    return result


def _nvidia_cards() -> tuple[list[dict] | None, str | None]:
    """One bounded, read-only host query. It does not establish engine compatibility."""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return None, "nvidia-smi is not installed or is not on PATH"
    try:
        result = subprocess.run(
            [tool, "--query-gpu=index,name,uuid,memory.total,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, errors="replace", timeout=5, check=False,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None, "nvidia-smi could not complete within five seconds"
    if result.returncode != 0:
        return None, "nvidia-smi returned an error"
    if len(result.stdout) > 65536:
        return None, "nvidia-smi output exceeded the size limit"
    cards = []
    try:
        for row in csv.reader(io.StringIO(result.stdout)):
            if len(row) != 5 or len(cards) >= 64:
                raise ValueError("invalid field count")
            index_raw, name, uuid, memory_raw, driver = [part.strip() for part in row]
            unified = memory_raw == "[N/A]" and sysinfo.machine().lower() in ("aarch64", "arm64")   # a DGX Spark's GB10: no separate graphics memory
            if not (re.fullmatch(r"[0-9]{1,4}", index_raw)
                    and (unified or re.fullmatch(r"[0-9]{1,9}", memory_raw))
                    and 0 <= int(index_raw) <= 1023 and (unified or int(memory_raw) > 0)
                    and 1 <= len(name) <= 128 and 1 <= len(uuid) <= 128
                    and 1 <= len(driver) <= 64
                    and all(part.isprintable() for part in (name, uuid, driver))):
                raise ValueError("invalid card fields")
            cards.append({"index": int(index_raw), "name": name, "uuid": uuid,
                          "memory_mib": None if unified else int(memory_raw), "driver_version": driver})
    except (csv.Error, ValueError):
        return None, "nvidia-smi returned an unrecognized card list"
    if not cards or len({card["index"] for card in cards}) != len(cards):
        return None, "nvidia-smi returned no cards or duplicate device indices"
    return cards, None


def _live_probe(cfg: dict, backend: str) -> tuple[dict, list[dict]]:
    try:
        selected = _selected_indices(cfg.get("gpu"))
    except ValueError as exc:
        return ({"status": "invalid_selection", "selected_indices": None, "cards": []},
                [{"code": "GPU_SELECTION_INVALID", "severity": "error", "message": str(exc)}])
    if backend == "cpu" and selected is None:
        return {"status": "not_applicable", "selected_indices": None, "cards": []}, []
    if backend not in ("cuda", "cuda_or_cpu_unverified", "cpu"):
        return ({"status": "unverified", "selected_indices": selected, "cards": [],
                 "reason": f"{backend} device numbering needs a qualified live probe"},
                [{"code": "LIVE_GPU_PROBE_UNAVAILABLE", "severity": "error", "message":
                  f"{backend} device/driver verification is not implemented for this command"}])
    cards, reason = _nvidia_cards()
    if cards is None:
        severity = "error" if selected is not None or backend == "cuda" else "warning"
        return ({"status": "unavailable", "selected_indices": selected, "cards": [], "reason": reason},
                [{"code": "LIVE_GPU_PROBE_UNAVAILABLE", "severity": severity, "message": reason}])
    available = {card["index"] for card in cards}
    missing = [index for index in selected or [] if index not in available]
    issues = ([{"code": "GPU_NOT_VISIBLE", "severity": "error", "message":
                "selected NVIDIA device indices are not visible: " + ", ".join(map(str, missing))}]
              if missing else [])
    return ({"status": "missing_selected" if missing else ("ok" if selected is not None else "selection_unverified"),
             "selected_indices": selected, "cards": cards,
             "scope": "host card inventory only; engine execution, CUDA compatibility and topology unverified"}, issues)


def inspect(config_path: Path | None, *, profile_id: str | None = None, live: bool = False) -> dict:
    report = {"schema_version": 1, "profile": profile_id, "source_config": str(config_path) if config_path else None,
              "components": [], "issues": [], "backend": None, "devices_selected": None,
              "live_gpu_probe": None}
    components: list[dict] = report["components"]
    if config_path is None:
        report["issues"].append({"code": "PROFILE_NOT_SELECTED", "severity": "info",
                                 "message": "select a run config or saved profile for model-specific checks"})
        components.append({"name": "terminal_cli", "status": "ok", "kind": "python_module", "required": True})
        components.append(_monitor_component())
        if live:
            report["issues"].append({"code": "PROFILE_NOT_SELECTED_FOR_LIVE_PROBE", "severity": "error",
                                     "message": "select a profile to compare its chosen devices with the host"})
        report["ok"] = not live
        return report

    cfg = read_run_config(config_path)
    report["backend"] = cfg.get("backend") or "cuda_or_cpu_unverified"
    report["devices_selected"] = cfg.get("gpu")
    exe = _location(cfg["exe"], cfg, config_path)
    active_engine_dir = exe.parent if exe.is_file() else None
    components.append(_item("engine", exe, "file"))
    if components[-1]["status"] != "ok":                 # an installed engine that failed its integrity check is not "no engine for this PC": the same sentence and reason as `strata components engine`
        folder, why = _engine_integrity_failure(cfg["exe"], cfg)
        if why:
            components[-1]["reason"] = why
            if folder is not None:
                components[-1]["path"] = str(folder)
    if components[-1]["status"] == "ok" and os.name != "nt" and not os.access(exe, os.X_OK):
        components[-1]["status"] = "invalid"
        components[-1]["reason"] = "engine file is not executable"
    try:                                                 # (#5114) a local build added with `strata components add-build`: said, never hidden
        from strata_control import engine_component as _ec
        if _ec.read_manifest(exe.parent).local:
            components[-1]["local_build"] = True
            report["issues"].append({"code": "LOCAL_ENGINE_BUILD", "severity": "info",
                                     "message": "the engine is a local build from this computer, not signed by Strata "
                                                "(`strata components use newest` goes back to the released engines)"})
    except (_ec.ComponentProblem, OSError):
        pass
    build = exe.parent / "BUILD.json"
    if build.is_file():
        try:
            value = json.loads(build.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                components[-1]["version"] = value.get("version")
        except (OSError, ValueError):
            components[-1]["build_metadata"] = "invalid"
    else:
        components[-1]["build_metadata"] = "unavailable"

    tokenizer = _location(cfg["tokenizer"], cfg, config_path, active_engine_dir=active_engine_dir)
    for child in ("vocab.json", "merges.txt", "token_type.json"):
        components.append(_item(f"tokenizer/{child}", tokenizer / child, "file"))

    args = cfg["args"]
    for index, arg in enumerate(args):
        kind = PATH_FLAGS.get(arg)
        if kind is None:
            continue
        if index + 1 >= len(args):
            components.append({"name": arg, "status": "invalid", "kind": kind,
                               "required": True, "reason": "missing argument value"})
            continue
        raw = args[index + 1]
        if arg == "--mtp" and str(raw).isdigit():
            continue                                    # Qwen3.6: --mtp 2 is the draft depth, not a folder (#3298)
        if kind == "file_with_scale":
            candidate, separator, scale = raw.rpartition(":")
            if separator:
                try:
                    float(scale)
                    raw = candidate
                except ValueError:
                    pass
            kind = "file"
        # The MTP layer is one of two drafters, never both: a model whose drafter is DFlash2, or Off, has no layer on disk, and the run config keeps `--mtp <folder>`
        # for a later switch to the MTP. Its absence then does not make the model unusable (strata_control/drafting.py loads the drafter that is there).
        components.append(_item(arg.lstrip("-"), _location(raw, cfg, config_path, active_engine_dir=active_engine_dir), kind, required=not (arg == "--mtp" and not _drafter_needs_mtp(cfg))))

    vision = cfg.get("vision")
    if isinstance(vision, dict):
        for key in ("exe", "mmproj", "model"):
            raw = vision.get(key)
            if isinstance(raw, str) and raw:
                components.append(_item(f"vision/{key}", _location(raw, cfg, config_path, active_engine_dir=active_engine_dir), "file"))
            else:
                components.append({"name": f"vision/{key}", "status": "invalid", "kind": "file",
                                   "required": True, "reason": "missing path"})
    elif str(cfg.get("arch") or "").lower() in ("hy4flash", "inkling2_loop") and "--vision" in args:
        vi = args.index("--vision")
        if vi + 1 < len(args) and isinstance(args[vi + 1], str) and args[vi + 1] and not args[vi + 1].startswith("--"):
            components.append(_item("vision/mmproj", _location(args[vi + 1], cfg, config_path, active_engine_dir=active_engine_dir), "file"))

    components.append(_monitor_component())
    driver_name = "rocminfo" if cfg.get("backend") == "hip" else "nvidia-smi"
    components.append({"name": "gpu_driver_probe", "status": "unverified", "kind": "external_tool",
                       "required": False, "tool": shutil.which(driver_name),
                       "reason": "device/driver compatibility needs a live probe on the target host"})
    for item in components:
        if item["status"] in ("missing", "invalid") and item["required"]:
            report["issues"].append({"code": "COMPONENT_" + item["status"].upper(), "severity": "error",
                                     "component": item["name"], "message": item.get("reason") or "required component unavailable"})
    access = _device_access_issue(cfg.get("backend"))
    if access:
        report["issues"].append(access)
    cpu_pack = _cpu_pack_issue(cfg, config_path)
    if cpu_pack:
        report["issues"].append(cpu_pack)
    report["issues"].extend(silicon_preflight(cfg, exe=exe, config_path=config_path))
    if live:
        report["live_gpu_probe"], live_issues = _live_probe(cfg, report["backend"])
        report["issues"].extend(live_issues)
    report["ok"] = not any(issue["severity"] == "error" for issue in report["issues"])
    report["integrity"] = "unverified_no_manifest_hashes"
    return report


def _device_access_issue(backend: str | None, dev_root: str = "/dev") -> dict | None:
    """Linux Intel (SYCL) and AMD (HIP) open the card through /dev/dri/renderD* (and /dev/kfd): a user outside the `render`
    group gets "No device of requested type available" from the engine, which names nothing to fix. None when it is fine,
    cannot apply (other OS, other backend) or there is no such device node at all."""
    if backend not in ("sycl", "hip") or not sys.platform.startswith("linux"):
        return None
    nodes = sorted(Path(dev_root, "dri").glob("renderD*"))
    if backend == "hip" and Path(dev_root, "kfd").exists():
        nodes.append(Path(dev_root, "kfd"))
    if not nodes or any(os.access(node, os.R_OK | os.W_OK) for node in nodes):
        return None
    return {"code": "GPU_DEVICE_ACCESS", "severity": "warning",
            "message": f"this user cannot open {', '.join(str(n) for n in nodes)}; the {backend} engine will not see the card. "
                       "Add the user to the `render` group (and `video` for some distributions), then log in again"}


AVX512_FULL = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vbmi"}   # what the Q2_0 pack's CPU kernel uses


def _cpu_flags(cpuinfo: str = "/proc/cpuinfo") -> set[str] | None:
    """The CPU feature flags on Linux; None where they cannot be read (other OS, no /proc)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        for line in Path(cpuinfo).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("flags"):
                return set(line.partition(":")[2].split())
    except OSError:
        return None
    return None


def _cpu_pack_issue(cfg: dict, config_path: Path, cpuinfo: str = "/proc/cpuinfo") -> dict | None:
    """The canonical Q2_0 pack (a --pack folder with index.txt and no native_experts.txt) has an AVX-512 CPU kernel; the engine stops at
    start on any other CPU with "this CPU cannot run the expert kernel". An i-quant, NVFP4 or Unsloth pack (native_experts.txt) runs on AVX2
    CPUs. None when it is fine, cannot apply (a pack of another engine, a CPU whose flags cannot be read) or there is no such pack."""
    args = cfg.get("args") or []
    if "--pack" not in args or args.index("--pack") + 1 >= len(args):
        return None
    pack = _location(args[args.index("--pack") + 1], cfg, config_path)
    if not (pack / "index.txt").is_file() or (pack / "native_experts.txt").exists() or (pack / "ds4.txt").exists():
        return None
    flags = _cpu_flags(cpuinfo)
    if flags is None or AVX512_FULL <= flags:
        return None
    return {"code": "CPU_PACK_NEEDS_AVX512", "severity": "warning",
            "message": f"{pack} is the pack for CPUs with AVX-512 (it has no native_experts.txt), and this CPU has no AVX-512 (Ryzen 3000-5000 and "
                       "Intel Core 12th-14th generation do not): the engine will stop at start. Run `strata setup` again; on this CPU it builds "
                       "the pack that runs on AVX2"}


def _monitor_component() -> dict:
    component = {"name": "monitor_tui", "kind": "python_module", "required": False,
                 "expected_version": MONITOR_TEXTUAL_VERSION}
    try:
        found = util.find_spec("textual")
    except (ImportError, ValueError):
        found = None
    if found is None:
        return {**component, "status": "optional_missing",
                "reason": "install the optional monitor dependency from requirements-monitor.txt"}
    try:
        version = metadata.version("textual")
    except metadata.PackageNotFoundError:
        return {**component, "status": "unverified",
                "reason": "Textual module is present but its installed version is unavailable"}
    if version != MONITOR_TEXTUAL_VERSION:
        return {**component, "status": "unverified", "version": version,
                "reason": f"interactive monitor was qualified with Textual {MONITOR_TEXTUAL_VERSION}"}
    return {**component, "status": "ok", "version": version,
            "check": "package_version_only"}


_RPATH_RE = re.compile(r"\(RPATH\)\s+Library rpath:\s*\[(?P<val>[^\]]*)\]")
_RUNPATH_RE = re.compile(r"\(RUNPATH\)\s+Library runpath:\s*\[(?P<val>[^\]]*)\]")
_NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s*\[(?P<val>[^\]]*)\]")


def _default_readelf_dynamic(exe: Path) -> str | None:
    tool = shutil.which("readelf")
    if tool is None:
        return None
    try:
        res = subprocess.run(
            [tool, "-d", str(exe)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0 or not res.stdout:
        return None
    return res.stdout


def _elf_preflight_issues(
    exe: Path | None,
    backend: str | None = None,
    *,
    readelf_fn=None,
    is_linux: bool | None = None,
) -> list[dict]:
    """Zero-GPU Linux `readelf -d` pre-flight on a built engine binary.

    Checks:
      - DT_RUNPATH vs DT_RPATH (RUNPATH is ignored for transitive shared libs)
      - `/opt/rocm` leak in RPATH/RUNPATH
      - Missing sibling `rocm` directory/symlink next to the engine binary
      - `libgomp.so` linkage in DT_NEEDED
    """
    linux = sys.platform.startswith("linux") if is_linux is None else bool(is_linux)
    if not linux or exe is None or not exe.is_file():
        return []
    raw = (readelf_fn or _default_readelf_dynamic)(exe)
    if not raw:
        return []

    rpath_vals: list[str] = []
    runpath_vals: list[str] = []
    needed_vals: list[str] = []
    for line in raw.splitlines():
        m = _RPATH_RE.search(line)
        if m:
            rpath_vals.append(m.group("val"))
            continue
        m = _RUNPATH_RE.search(line)
        if m:
            runpath_vals.append(m.group("val"))
            continue
        m = _NEEDED_RE.search(line)
        if m:
            needed_vals.append(m.group("val"))

    issues: list[dict] = []
    all_paths = ":".join(rpath_vals + runpath_vals)

    if runpath_vals and not rpath_vals:
        issues.append({
            "code": "ELF_USES_RUNPATH",
            "severity": "warning",
            "component": str(exe.name),
            "message": (
                f"{exe} uses DT_RUNPATH ({'; '.join(runpath_vals)}) instead of DT_RPATH; "
                "DT_RUNPATH does not apply to transitive shared-library dependencies "
                "(relink with -Wl,--disable-new-dtags)"
            ),
        })

    if "/opt/rocm" in all_paths:
        issues.append({
            "code": "ELF_OPT_ROCM_LEAK",
            "severity": "warning",
            "component": str(exe.name),
            "message": (
                f"{exe} embeds /opt/rocm in its RPATH/RUNPATH ({all_paths}); "
                "system ROCm libraries risk ABI mismatch with the bundled TheRock runtime"
            ),
        })

    uses_origin_rocm = "$ORIGIN/rocm" in all_paths
    if uses_origin_rocm or (backend == "hip" and any("libamdhip64" in n or "librocblas" in n for n in needed_vals)):
        sibling_rocm = exe.parent / "rocm"
        if not sibling_rocm.exists():
            issues.append({
                "code": "ROCM_SIBLING_LINK_MISSING",
                "severity": "warning",
                "component": str(exe.name),
                "message": (
                    f"{exe} expects a sibling runtime at {sibling_rocm}, which is missing or broken"
                ),
            })

    libgomp = [n for n in needed_vals if n.startswith("libgomp.so")]
    if libgomp:
        issues.append({
            "code": "ELF_LINKS_LIBGOMP",
            "severity": "warning",
            "component": str(exe.name),
            "message": (
                f"{exe} links {', '.join(libgomp)}; check for OpenMP runtime conflicts "
                "with bundled LLVM/ROCm libraries"
            ),
        })

    return issues


def _resolved_os_tag(os_tag: str | None) -> str:
    if os_tag:
        return os_tag.strip().lower()
    if os.name == "nt" or sys.platform.startswith("win"):
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "darwin"
    return sys.platform.lower()


def _windows_sh_stream_issue(cfg: dict, *, os_tag: str | None = None) -> dict | None:
    """Flag Windows `STRATA_SH_STREAM=1`, which regresses RDNA2 decode throughput by ~47%."""
    if _resolved_os_tag(os_tag) != "windows":
        return None
    env = cfg.get("env")
    if not isinstance(env, dict):
        return None
    if str(env.get("STRATA_SH_STREAM", "")).strip() != "1":
        return None
    arch_candidates = [str(cfg.get("gpu_arch") or ""), str(cfg.get("gpu_family") or "")]
    raw_arch = str(cfg.get("arch") or "")
    if raw_arch.lower().startswith(("gfx", "rdna")):
        arch_candidates.append(raw_arch)
    arch_blob = " ".join(arch_candidates).lower()
    if arch_blob.strip() and not any(tok in arch_blob for tok in ("gfx103", "rdna2")):
        return None
    return {
        "code": "WINDOWS_RDNA2_SH_STREAM_REGRESSION",
        "severity": "warning",
        "message": (
            "Windows config sets STRATA_SH_STREAM=1, which regresses RDNA2 decode (-47%) "
            "(and can bloat graph memory); set STRATA_SH_STREAM=0"
        ),
    }


def _rocblas_tuning_issues(
    cfg: dict,
    config_path: Path | None = None,
    *,
    os_tag: str | None = None,
    expected_arch: str | None = None,
    expected_version: str | None = None,
    expected_lib_hash: str | None = None,
) -> list[dict]:
    """Read-only validation of rocBLAS V2 tuning table headers referenced by `env.STRATA_ROCBLAS_TUNING`."""
    env = cfg.get("env")
    if not isinstance(env, dict):
        return []
    raw_target = env.get("STRATA_ROCBLAS_TUNING")
    if not isinstance(raw_target, str) or not raw_target.strip():
        return []

    target = Path(raw_target.strip()).expanduser()
    if not target.is_absolute():
        cwd = cfg.get("cwd")
        base = Path(cwd) if isinstance(cwd, str) and cwd else (config_path.parent if config_path else Path.cwd())
        target = base / target

    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = sorted(p for p in target.glob("*rocblas*.txt") if p.is_file())
    else:
        return [{
            "code": "ROCBLAS_TUNING_MISSING",
            "severity": "warning",
            "message": f"STRATA_ROCBLAS_TUNING target does not exist: {target}",
        }]

    from strata_control import tuning_fingerprint

    exp_os = _resolved_os_tag(os_tag)
    raw_cfg_arch = str(cfg.get("gpu_arch") or "").strip()
    if not raw_cfg_arch:
        cand_arch = str(cfg.get("arch") or "").strip()
        if cand_arch.lower().startswith("gfx"):
            raw_cfg_arch = cand_arch
    exp_arch = expected_arch or (raw_cfg_arch or None)
    issues: list[dict] = []

    for fpath in files:
        try:
            hdr = tuning_fingerprint.parse_tuning_header(fpath)
        except (OSError, ValueError) as exc:
            issues.append({
                "code": "ROCBLAS_TUNING_HEADER_INVALID",
                "severity": "warning",
                "component": fpath.name,
                "message": f"rocBLAS tuning table {fpath} lacks a valid V2 header: {exc}",
            })
            continue

        if hdr.header_version == 1:
            issues.append({
                "code": "ROCBLAS_TUNING_HEADER_V1",
                "severity": "warning",
                "component": fpath.name,
                "message": (
                    f"rocBLAS tuning table {fpath} uses legacy V1 header (no os=/lib= fingerprint); "
                    "recalibrate or upgrade to STRATA_ROCBLAS_TUNING_V2"
                ),
            })

        # Validate OS tag and any caller-known arch/version/lib_hash fields.
        if hdr.header_version == 2 and exp_os and hdr.os_tag != exp_os:
            issues.append({
                "code": "ROCBLAS_TUNING_OS_MISMATCH",
                "severity": "warning",
                "component": fpath.name,
                "message": f"rocBLAS tuning table {fpath} targets os={hdr.os_tag}, expected os={exp_os}",
            })

        if exp_arch or expected_version or expected_lib_hash:
            _ok, errs, _warns = tuning_fingerprint.validate_tuning_header(
                hdr,
                expected_arch=exp_arch or hdr.arch,
                expected_version=expected_version or hdr.rocblas_version,
                expected_os=exp_os,
                expected_lib_hash=expected_lib_hash or "",
                allow_v1_windows=False,
            )
            for err in errs:
                if "os mismatch" in err or "V1 tuning table lacks" in err:
                    continue
                issues.append({
                    "code": "ROCBLAS_TUNING_MISMATCH",
                    "severity": "warning",
                    "component": fpath.name,
                    "message": f"rocBLAS tuning table {fpath}: {err}",
                })

    return issues


def silicon_preflight(
    cfg: dict,
    exe: Path | None = None,
    config_path: Path | None = None,
    *,
    readelf_fn=None,
    is_linux: bool | None = None,
    os_tag: str | None = None,
) -> list[dict]:
    """Run all zero-GPU silicon pre-flight checks and return issue dicts."""
    issues: list[dict] = []
    issues.extend(_elf_preflight_issues(exe, backend=cfg.get("backend"), readelf_fn=readelf_fn, is_linux=is_linux))
    sh_issue = _windows_sh_stream_issue(cfg, os_tag=os_tag)
    if sh_issue:
        issues.append(sh_issue)
    issues.extend(_rocblas_tuning_issues(cfg, config_path=config_path, os_tag=os_tag))
    return issues
