"""Unit tests for ROCm/HIP package inspection (`strata_control.rocm_check`) and fork setup integration."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from strata_control import rocm_check as rc


def _touch(path: Path, content: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_full_rocm(prefix: Path, *, lib_sub: str = "lib", clang_rel: str = "llvm/bin/clang++", bc_rel: str = "amdgcn/bitcode", hip_minor: int = 2) -> None:
    _touch(prefix / "bin" / "hipcc")
    _touch(prefix / "bin" / "rocminfo")
    _touch(prefix / clang_rel)
    _touch(prefix / bc_rel / "ocml.bc")
    _touch(prefix / "include" / "hip" / "hip_runtime.h")
    for pkg in ("hip", "hip-lang", "hipblas", "rocblas"):
        _touch(prefix / lib_sub / "cmake" / pkg / f"{pkg}-config.cmake")
    _touch(prefix / lib_sub / f"libamdhip64.so.7.{hip_minor}")
    _touch(prefix / lib_sub / "libhipblas.so.3")
    _touch(prefix / lib_sub / "librocblas.so.5.8")


def _all_tools_which(prefix: Path):
    tools = {
        "hipcc": str(prefix / "bin" / "hipcc"),
        "rocminfo": str(prefix / "bin" / "rocminfo"),
        "cmake": "/usr/bin/cmake",
        "g++": "/usr/bin/g++",
        "jq": "/usr/bin/jq",
        "openssl": "/usr/bin/openssl",
        "pacman": "/usr/bin/pacman",
    }
    return lambda name: tools.get(name)


def test_full_opt_rocm_layout_passes(tmp_path: Path):
    rocm = tmp_path / "opt" / "rocm"
    dev = tmp_path / "dev"
    _make_full_rocm(rocm)
    _touch(dev / "kfd")
    _touch(dev / "dri" / "renderD128")

    rep = rc.inspect_rocm(
        prefixes=[rocm],
        which_fn=_all_tools_which(rocm),
        dev_root=dev,
        os_release={"ID": "cachyos", "ID_LIKE": "arch"},
        probe_rocminfo=False,
    )
    assert rep["distro_family"] == "arch"
    assert rep["runtime_ok"] is True
    assert rep["build_ok"] is True
    assert rep["missing_build"] == []
    txt = rc.format_report(rep)
    assert "CMake hip-lang package" in txt
    assert "CMake rocblas package" in txt


def test_split_fedora_layout_passes(tmp_path: Path):
    usr = tmp_path / "usr"
    dev = tmp_path / "dev"
    _make_full_rocm(usr, lib_sub="lib64", clang_rel="lib64/rocm/llvm/bin/clang++", bc_rel="lib64/amdgcn/bitcode")
    _touch(dev / "kfd")
    tools = {
        "hipcc": str(usr / "bin" / "hipcc"),
        "rocminfo": str(usr / "bin" / "rocminfo"),
        "cmake": "/usr/bin/cmake",
        "c++": "/usr/bin/c++",
        "jq": "/usr/bin/jq",
        "openssl": "/usr/bin/openssl",
        "dnf": "/usr/bin/dnf",
    }
    rep = rc.inspect_rocm(
        prefixes=[usr],
        which_fn=lambda n: tools.get(n),
        dev_root=dev,
        os_release={"ID": "fedora"},
        probe_rocminfo=False,
    )
    assert rep["distro_family"] == "fedora"
    assert rep["build_ok"] is True
    assert rep["runtime_ok"] is True


def test_missing_hip_dev_and_rocblas_reports_exact_packages(tmp_path: Path):
    rocm = tmp_path / "opt" / "rocm"
    dev = tmp_path / "dev"
    _touch(rocm / "bin" / "rocminfo")
    _touch(rocm / "lib" / "libamdhip64.so.7.2")
    _touch(rocm / "lib" / "libhipblas.so.3")
    # Missing: hipcc, clang++, bitcode, hip_runtime.h, cmake/hip*, cmake/hip-lang*, rocblas

    rep_arch = rc.inspect_rocm(
        prefixes=[rocm],
        which_fn=_all_tools_which(rocm),
        dev_root=dev,
        os_release={"ID": "arch"},
        probe_rocminfo=False,
    )
    assert rep_arch["runtime_ok"] is False
    assert rep_arch["build_ok"] is False
    for k in ("rocblas", "cmake_hip_lang", "hip_headers", "rocm_clang", "rocm_device_libs"):
        assert k in rep_arch["missing_build"]
    assert "pacman -S --needed" in rep_arch["install_hint_build"]
    for pkg in ("rocblas", "hip-runtime-amd", "rocm-llvm", "rocm-device-libs"):
        assert pkg in rep_arch["install_hint_build"]

    rep_deb = rc.inspect_rocm(
        prefixes=[rocm],
        which_fn=lambda n: {"cmake": "/usr/bin/cmake", "g++": "/usr/bin/g++", "jq": "/usr/bin/jq", "openssl": "/usr/bin/openssl", "apt-get": "/usr/bin/apt-get"}.get(n),
        dev_root=dev,
        os_release={"ID": "ubuntu", "ID_LIKE": "debian"},
        probe_rocminfo=False,
    )
    assert "apt-get install -y" in rep_deb["install_hint_build"]
    assert "rocblas-dev" in rep_deb["install_hint_build"]
    assert "rocm-hip-sdk" in rep_deb["install_hint_build"]


def test_setup_sh_syntax_help_and_check():
    repo_root = Path(__file__).resolve().parents[3]
    setup_sh = repo_root / "setup.sh"
    assert os.access(setup_sh, os.X_OK)
    res_syntax = subprocess.run(["sh", "-n", str(setup_sh)], capture_output=True, text=True, check=False)
    assert res_syntax.returncode == 0, res_syntax.stderr

    text = setup_sh.read_text(encoding="utf-8")
    assert "NoTensorStrata fork setup" in text
    assert "strata_control.rocm_check" in text
    assert 'exec "$NOTSTRATA"' in text

    notstrata = repo_root / "terminal" / "bin" / "notstrata"
    res_bash = subprocess.run(["bash", "-n", str(notstrata)], capture_output=True, text=True, check=False)
    assert res_bash.returncode == 0, res_bash.stderr
