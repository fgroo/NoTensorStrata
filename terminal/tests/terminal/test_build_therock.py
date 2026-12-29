from __future__ import annotations

import sys
import pytest

import json
import subprocess
from pathlib import Path
from unittest import mock


from strata_control import build_therock, therock, therock_source_build


def _make_locked_tree(root: Path, *, rocm_ver: str = "10.4.0", rocblas_ver: str = "5.10.0.cd3e9b12c61-dirty", windows: bool = False) -> Path:
    (root / "include" / "hip").mkdir(parents=True, exist_ok=True)
    (root / "include" / "hip" / "hip_version.h").write_text(
        "#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 19\n#define HIP_VERSION_PATCH 26494\n"
    )
    (root / "include" / "rocm-core").mkdir(parents=True, exist_ok=True)
    (root / "include" / "rocm-core" / "rocm_version.h").write_text(
        "\n".join(f"#define ROCM_VERSION_{k} {v}" for k, v in zip(("MAJOR", "MINOR", "PATCH"), rocm_ver.split("."))) + "\n"
    )
    (root / "include" / "rocblas" / "internal").mkdir(parents=True, exist_ok=True)
    (root / "include" / "rocblas" / "internal" / "rocblas-version.h").write_text(
        f'#define ROCBLAS_VERSION_STRING "{rocblas_ver}."\n'
    )
    (root / "lib" / "cmake" / "hip").mkdir(parents=True, exist_ok=True)
    (root / "lib" / "cmake" / "hip" / "hip-config.cmake").write_text("# dummy\n")
    (root / "lib" / "llvm" / "bin").mkdir(parents=True, exist_ok=True)
    exe = ".exe" if windows else ""
    (root / "lib" / "llvm" / "bin" / f"clang{exe}").write_text("")
    (root / "lib" / "llvm" / "bin" / f"clang++{exe}").write_text("")
    (root / ".kpack").mkdir(parents=True, exist_ok=True)
    (root / ".kpack" / "blas_lib_gfx1030.kpack").write_text("")
    if windows:
        (root / "bin").mkdir(parents=True, exist_ok=True)
        for dll in ("amdhip64_7.dll", "rocblas.dll", "hipblas.dll", "amd_comgr_3.dll"):
            (root / "bin" / dll).write_text("")
    else:
        for so in ("libamdhip64.so.7.19", "libhsa-runtime64.so.1", "librocblas.so.5", "libhipblas.so.3", "libamd_comgr.so.3"):
            (root / "lib" / so).write_text("")
    return root


def test_load_lockfile_rejects_operator_paths(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    bad_lock = {
        "schema_version": 1,
        "pin_id": "10.4.0a20261212",
        "expected_arches": ["gfx1030"],
        "expected_versions": {"rocm": "10.4.0", "rocblas": "5.10.0.bbbcf44c3"},
        "platforms": {"linux": {"local_env_var": "/" + "home" + "/operator/secret"}, "windows": {}},
        "build_profiles": {},
    }
    (repo / "therock.lock.json").write_text(json.dumps(bad_lock))
    with pytest.raises(ValueError, match="operator-specific paths"):
        build_therock.load_lockfile(repo)


def test_resolve_locked_therock_validates_versions_and_libs(tmp_path: Path):
    repo_root = build_therock.find_repo_root(Path(__file__))
    lock = build_therock.load_lockfile(repo_root)

    good = _make_locked_tree(tmp_path / "good")
    stack, issues = build_therock.resolve_locked_therock(lock, explicit_root=good, env={}, windows=False)
    assert stack is not None
    assert issues == []

    bad_ver = _make_locked_tree(tmp_path / "bad_ver", rocblas_ver="5.8.0")
    _, issues2 = build_therock.resolve_locked_therock(lock, explicit_root=bad_ver, env={}, windows=False)
    assert any("rocBLAS version mismatch" in i for i in issues2)

    missing_lib = _make_locked_tree(tmp_path / "missing_lib")
    (missing_lib / "lib" / "librocblas.so.5").unlink()
    _, issues3 = build_therock.resolve_locked_therock(lock, explicit_root=missing_lib, env={}, windows=False)
    assert any("librocblas.so" in i for i in issues3)


def test_fetch_locked_artifact_local_first_message(tmp_path: Path):
    repo_root = build_therock.find_repo_root(Path(__file__))
    lock = json.loads(json.dumps(build_therock.load_lockfile(repo_root)))
    lock["platforms"]["linux"]["artifact_url"] = ""
    lock["platforms"]["linux"]["sha256"] = ""
    with pytest.raises(RuntimeError, match="local-first mode"):
        build_therock.fetch_locked_artifact(lock, tmp_path / "dl", windows=False)


def test_linux_windows_cmake_configure_parity(tmp_path: Path):
    repo_root = build_therock.find_repo_root(Path(__file__))
    lock = build_therock.load_lockfile(repo_root)
    lin_tree = _make_locked_tree(tmp_path / "lin", windows=False)
    win_tree = _make_locked_tree(tmp_path / "win", windows=True)
    lin_stack, _ = build_therock.resolve_locked_therock(lock, explicit_root=lin_tree, env={}, windows=False)
    win_stack, _ = build_therock.resolve_locked_therock(lock, explicit_root=win_tree, env={}, windows=True)
    assert lin_stack and win_stack

    for prof in ("q4_lite", "flash_next", "vision_hip"):
        lin_cmd = build_therock.build_cmake_configure_cmd(
            repo_root, lock, lin_stack, profile=prof, build_dir=tmp_path / "b-lin", archs=["gfx1030"], build_tests=True, windows=False
        )
        win_cmd = build_therock.build_cmake_configure_cmd(
            repo_root, lock, win_stack, profile=prof, build_dir=tmp_path / "b-win", archs=["gfx1030"], build_tests=True, windows=True
        )
        assert "-DSTRATA_HERMETIC_ROCM=ON" in lin_cmd
        assert "-DSTRATA_HERMETIC_ROCM=ON" in win_cmd
        assert any(a.startswith("-DSTRATA_THEROCK_ROOT=") for a in lin_cmd)
        assert any(a.startswith("-DSTRATA_THEROCK_ROOT=") for a in win_cmd)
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
        assert lin_flags == win_flags


@pytest.mark.skipif(sys.platform == "win32", reason="Linux ELF DT_RPATH uses ':' separator; Windows drive letters collide")
def test_parse_readelf_and_verify_linux_linkage(tmp_path: Path):
    therock_root = tmp_path / "therock" / "10.4.0a20261212"
    therock_root.mkdir(parents=True)
    binary = tmp_path / "strata"
    binary.write_text("")

    rr = therock_root.resolve().as_posix()
    good_readelf = f" 0x000000000000000f (RPATH) Library rpath: [{rr}/lib:{rr}/lib/rocm_sysdeps]\n"
    good_ldd = (
        f"\tlibamdhip64.so.7 => {rr}/lib/libamdhip64.so.7 (0x0)\n"
        f"\tlibrocblas.so.5 => {rr}/lib/librocblas.so.5 (0x0)\n"
        "\tlibc.so.6 => /usr/lib/libc.so.6 (0x0)\n"
    )
    with mock.patch("subprocess.run") as mrun:
        mrun.side_effect = [
            subprocess.CompletedProcess(["readelf"], 0, good_readelf, ""),
            subprocess.CompletedProcess(["ldd"], 0, good_ldd, ""),
        ]
        assert build_therock.verify_linux_linkage(binary, therock_root) == []

    bad_runpath = f" 0x000000000000001d (RUNPATH) Library runpath: [{therock_root.resolve()}/lib]\n"
    bad_ldd = "\tlibamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x0)\n"
    with mock.patch("subprocess.run") as mrun:
        mrun.side_effect = [
            subprocess.CompletedProcess(["readelf"], 0, bad_runpath, ""),
            subprocess.CompletedProcess(["ldd"], 0, bad_ldd, ""),
        ]
        issues = build_therock.verify_linux_linkage(binary, therock_root)
        assert any("DT_RUNPATH" in i for i in issues)
        assert any("/opt/rocm" in i for i in issues)


def test_verify_windows_linkage(tmp_path: Path):
    exe_dir = tmp_path / "winbuild"
    exe_dir.mkdir()
    exe = exe_dir / "strata.exe"
    exe.write_text("")
    root = tmp_path / "therock"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "rocm_kpack.dll").write_text("")
    issues_missing = build_therock.verify_windows_linkage(exe, root, run_version_probe=False)
    assert any("amdhip64*.dll not staged" in i for i in issues_missing)
    assert any("rocm_kpack*.dll not staged" in i for i in issues_missing)

    (exe_dir / "amdhip64_7.dll").write_text("")
    (exe_dir / "rocm_kpack.dll").write_text("")
    with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess(["strata.exe"], 0, "strata 0.1.70", "")):
        assert build_therock.verify_windows_linkage(exe, root, run_version_probe=True) == []


def test_rdna2_isa_regex_matches_compact_and_vop3p():
    assert build_therock._RDNA2_DOT4_RE.search("\tv_dot4c_i32_i8 v1, 0x80ff017f, v5\n")
    assert build_therock._RDNA2_DOT4_RE.search("\tv_dot4_i32_i8 v1, v2, v3, v4\n")
    assert not build_therock._RDNA2_DOT4_RE.search("\tv_mul_i32_i24 v1, v2, v3\n")
    assert build_therock._RDNA2_DOT2_RE.search("\tv_dot2c_f32_f16 v0, v1, v2\n")
    assert build_therock._RDNA2_DOT2_RE.search("\tv_dot2_f32_f16 v0, v1, v2, v3\n")


def test_repo_source_build_parity():
    repo_root = build_therock.find_repo_root(Path(__file__))
    assert build_therock.check_source_build_parity(repo_root) == []


def test_parity_rejects_reintroduced_724_fallback(tmp_path: Path):
    repo = tmp_path / "repo"
    src_repo = build_therock.find_repo_root(Path(__file__))
    for rel in (
        "therock.lock.json",
        "engine/cmake/hip_backend.cmake",
        "engine/cmake/stage_therock_win.cmake",
        "engine/src/inkling2mini/hip/CMakeLists.txt",
        "engine/src/nemochonk/hip/CMakeLists.txt",
        "terminal/tools/vision/CMakeLists.txt",
        "terminal/tools/hip/therock_build.sh",
        "terminal/tools/windows/build-windows.ps1",
        "terminal/bin/notstrata",
        "terminal/strata_control/therock_source_build.py",
    ):
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((src_repo / rel).read_text(encoding="utf-8"), encoding="utf-8")
    assert build_therock.check_source_build_parity(repo) == []
    ns = repo / "terminal" / "bin" / "notstrata"
    ns.write_text(ns.read_text(encoding="utf-8") + "\n# rocm_fallback_needed\n", encoding="utf-8")
    issues = build_therock.check_source_build_parity(repo)
    assert any("rocm_fallback_needed" in i for i in issues)


def test_therock_source_build_parity_and_subproject():
    assert therock_source_build.verify_therock_source_parity() == []
    assert set(therock_source_build.STRATA_RDNA12_TARGETS) == {
        "gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032",
    }
    assert therock_source_build.subproject_build_target(None) == "therock-dist"
    assert therock_source_build.subproject_build_target("hip-clr") == "hip-clr+dist"
    assert therock_source_build.subproject_build_target("rocBLAS+dist") == "rocBLAS+dist"
    lin_cmd = therock_source_build.build_therock_source_configure_cmd(Path("src"), Path("b-lin"), windows=False)
    win_cmd = therock_source_build.build_therock_source_configure_cmd(Path("src"), Path("b-win"), windows=True)
    assert "-DTHEROCK_ENABLE_ALL=OFF" in lin_cmd
    assert "-DTHEROCK_ENABLE_BLAS=ON" in lin_cmd
    assert "-DTHEROCK_ENABLE_ROCPROFV3=ON" in lin_cmd
    assert "-DTHEROCK_ENABLE_ROCPROFV3=OFF" in win_cmd
    assert "-DCMAKE_C_COMPILER=cl.exe" in win_cmd


def test_resolve_build_targets_includes_hermetic_tests():
    repo_root = build_therock.find_repo_root(Path(__file__))
    lock = build_therock.load_lockfile(repo_root)
    base = build_therock.resolve_build_targets(lock, "q4_lite", build_tests=False)
    assert base == ["strata", "tune_rocblas"]
    with_tests = build_therock.resolve_build_targets(lock, "q4_lite", build_tests=True)
    for required in (
        "strata",
        "tune_rocblas",
        "rocm_env_report_test",
        "kpack_path_test",
        "tuning_header_arch_family_test",
        "arch_defaults_test",
        "amd_community_test",
        "amd_community_test_dot_off",
        "strata-device",
        "hip_intrinsics",
        "hip_hermetic_stress",
    ):
        assert required in with_tests
    assert build_therock.resolve_build_targets(lock, "vision_hip", build_tests=True) == ["strata-vision"]
    assert build_therock.resolve_build_targets(lock, "q4_lite", targets=["strata"], build_tests=True) == ["strata"]


def test_parity_catches_missing_rocm_kpack_and_inkling_flags(tmp_path: Path):
    repo = tmp_path / "repo"
    src_repo = build_therock.find_repo_root(Path(__file__))
    for rel in (
        "therock.lock.json",
        "engine/cmake/hip_backend.cmake",
        "engine/cmake/stage_therock_win.cmake",
        "engine/src/inkling2mini/hip/CMakeLists.txt",
        "engine/src/nemochonk/hip/CMakeLists.txt",
        "terminal/tools/vision/CMakeLists.txt",
        "terminal/tools/hip/therock_build.sh",
        "terminal/tools/windows/build-windows.ps1",
        "terminal/bin/notstrata",
        "terminal/strata_control/therock_source_build.py",
    ):
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((src_repo / rel).read_text(encoding="utf-8"), encoding="utf-8")

    ws = repo / "engine" / "cmake" / "stage_therock_win.cmake"
    ws.write_text(ws.read_text(encoding="utf-8").replace("rocm_kpack", "removed_token"), encoding="utf-8")
    ih = repo / "engine" / "src" / "inkling2mini" / "hip" / "CMakeLists.txt"
    ih.write_text(ih.read_text(encoding="utf-8").replace("--no-default-config", "--removed"), encoding="utf-8")
    issues = build_therock.check_source_build_parity(repo)
    assert any("rocm_kpack" in i for i in issues)
    assert any("--no-default-config" in i for i in issues)


def test_run_diag_rocm_full_diag_writes_bundle(tmp_path: Path):
    root = tmp_path / "therock"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "rocminfo").write_text("")
    binary = tmp_path / "hip_hermetic_stress"
    binary.write_text("")
    out_dir = tmp_path / "diag"

    with (
        mock.patch.object(build_therock.therock, "is_windows", return_value=False),
        mock.patch.object(build_therock, "verify_linux_linkage", return_value=[]),
        mock.patch("subprocess.run") as mrun,
    ):
        mrun.side_effect = [
            subprocess.CompletedProcess(["readelf"], 0, "RPATH\n", ""),
            subprocess.CompletedProcess(["ldd"], 0, "ok\n", ""),
            subprocess.CompletedProcess(["rocminfo"], 0, "Name: gfx1030\n", ""),
            subprocess.CompletedProcess(["hip_hermetic_stress"], 0, "HIP hermetic stress OK\n", ""),
            subprocess.CompletedProcess(["hip_hermetic_stress"], 0, "blocking ok\n", ""),
            subprocess.CompletedProcess(["hip_hermetic_stress"], 0, "sdma0 ok\n", ""),
            subprocess.CompletedProcess(["hip_hermetic_stress"], 0, "int0 ok\n", ""),
            subprocess.CompletedProcess(["dmesg"], 1, "", "Operation not permitted"),
        ]
        rc = build_therock.run_diag_rocm(binary, out_dir, root, full_diag=True)

    assert rc == 0
    for expected in (
        "00_env.txt",
        "01_linkage.txt",
        "02_rocminfo.txt",
        "03_default.txt",
        "04_blocking_log.txt",
        "05_sdma0.txt",
        "06_interrupt0.txt",
        "07_dmesg.txt",
    ):
        assert (out_dir / expected).is_file(), f"missing {expected}"
    assert "Operation not permitted" in (out_dir / "07_dmesg.txt").read_text(encoding="utf-8")


def test_verify_fatbin_arches_6arch_rdna12_isa(tmp_path: Path):
    root = tmp_path / "therock"
    llvm_bin = root / "lib" / "llvm" / "bin"
    llvm_bin.mkdir(parents=True)
    suffix = ".exe" if therock.is_windows() else ""
    for tool in ("llvm-objcopy", "clang-offload-bundler", "llvm-objdump"):
        (llvm_bin / f"{tool}{suffix}").write_text("")
    binary = tmp_path / "strata-inkling2mini"
    binary.write_text("")
    arches = ("gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032")
    targets = [f"hipv4-amdgcn-amd-amdhsa--{a}" for a in arches]

    def _fake_run(good_1010: bool, has_dot4_1011: bool):
        def runner(cmd, **_kw):
            if "llvm-objcopy" in cmd[0]:
                out = Path(cmd[2].split("=", 1)[1])
                out.write_bytes(build_therock._OFFLOAD_MAGIC + b"dummy")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if "clang-offload-bundler" in cmd[0]:
                if "--list" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "\n".join(targets) + "\n", "")
                out = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--output=")))
                out.write_bytes(b"ELF")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if "llvm-objdump" in cmd[0]:
                mcpu = next(a.split("=", 1)[1] for a in cmd if a.startswith("--mcpu="))
                if mcpu == "gfx1010":
                    asm = "\tv_mul_i32_i24 v0, v1, v2\n" if good_1010 else "\tv_dot2c_f32_f16 v0, v1, v2\n"
                elif mcpu == "gfx1011" and not has_dot4_1011:
                    asm = "\tv_mul_i32_i24 v0, v1, v2\n"
                else:
                    asm = "\tv_dot4c_i32_i8 v0, v1, v2\n"
                return subprocess.CompletedProcess(cmd, 0, asm, "")
            raise AssertionError(cmd)
        return runner

    with mock.patch("subprocess.run", side_effect=_fake_run(True, True)):
        assert build_therock.verify_fatbin_arches(binary, root, arches, check_isa=True) == []
    with mock.patch("subprocess.run", side_effect=_fake_run(False, True)):
        issues = build_therock.verify_fatbin_arches(binary, root, arches, check_isa=True)
        assert any("gfx1010" in i and "forbidden" in i for i in issues)
    with mock.patch("subprocess.run", side_effect=_fake_run(True, False)):
        issues = build_therock.verify_fatbin_arches(binary, root, arches, check_isa=True)
        assert any("gfx1011" in i and "v_dot4_i32_i8" in i for i in issues)
    # Verify concrete 18E names and compat aliases are all covered by RDNA1/2 dot & fatbin checks.
    for name in ("strata-qwen4", "strata-qwen38fn", "strata-glimmer15", "strata-inkling2mini", "strata-nemochonk", "strata-inkling", "strata"):
        assert name in build_therock._RDNA12_DOT_CHECK_NAMES
        assert f"{name}.exe" in build_therock._RDNA12_DOT_CHECK_NAMES
        assert name in build_therock._FATBIN_VERIFY_TARGETS
    for compat in ("strata-glimmer",):
        assert compat in build_therock._FATBIN_VERIFY_TARGETS


def test_resolve_target_binary_concrete_and_compat(tmp_path: Path):
    bd = tmp_path / "build"
    legacy_ink_dir = bd / "src" / "inkling2"
    legacy_ink_dir.mkdir(parents=True)
    ink_dir = bd / "src" / "inkling2mini"
    ink_dir.mkdir(parents=True)
    # Compat fallback when only old name exists
    (bd / "strata").write_text("")
    assert build_therock._resolve_target_binary(bd, "q4_lite", "strata", windows=False) == bd / "strata"
    # Concrete name preferred over compat name once present
    (bd / "strata-qwen4").write_text("")
    assert build_therock._resolve_target_binary(bd, "q4_lite", "strata", windows=False) == bd / "strata-qwen4"
    assert build_therock._resolve_target_binary(bd, "q4_lite", "strata-qwen4", windows=False) == bd / "strata-qwen4"
    (bd / "strata-qwen38fn").write_text("")
    assert build_therock._resolve_target_binary(bd, "flash_next", "strata", windows=False) == bd / "strata-qwen38fn"
    (bd / "strata-glimmer15").write_text("")
    assert build_therock._resolve_target_binary(bd, "glimmer", "strata-glimmer", windows=False) == bd / "strata-glimmer15"
    (bd / "strata-nemochonk").write_text("")
    assert build_therock._resolve_target_binary(bd, "nemochonk", "nemochonk", windows=False) == bd / "strata-nemochonk"
    # Legacy src/inkling2 fallback when only old build subdir exists
    (legacy_ink_dir / "strata-inkling").write_text("")
    assert build_therock._resolve_target_binary(bd, "flash_next", "strata-inkling", windows=False) == legacy_ink_dir / "strata-inkling"
    # Concrete src/inkling2mini preferred over legacy src/inkling2
    (ink_dir / "strata-inkling").write_text("")
    assert build_therock._resolve_target_binary(bd, "flash_next", "strata-inkling", windows=False) == ink_dir / "strata-inkling"
    (ink_dir / "strata-inkling2mini").write_text("")
    assert build_therock._resolve_target_binary(bd, "flash_next", "strata-inkling", windows=False) == ink_dir / "strata-inkling2mini"
    assert build_therock._resolve_target_binary(bd, "flash_next", "strata-inkling2mini", windows=False) == ink_dir / "strata-inkling2mini"
    (bd / "strata-qwen4.exe").write_text("")
    assert build_therock._resolve_target_binary(bd, "q4_lite", "strata", windows=True) == bd / "strata-qwen4.exe"
    assert build_therock._resolve_target_binary(bd, "q4_lite", "missing", windows=False) is None


def test_lock_summary_and_ci_workflow_yaml_parity():
    import yaml

    repo_root = build_therock.find_repo_root(Path(__file__))
    lock = build_therock.load_lockfile(repo_root)
    info = build_therock.lock_summary(lock)
    assert info["pin_id"] == lock["pin_id"]
    assert info["arch_semicolon"] == "gfx1010;gfx1011;gfx1012;gfx1030;gfx1031;gfx1032"
    assert info["q4lite_tuning_file"].endswith(f"-{info['rocblas']}-q4lite.txt")

    wf_path = repo_root / ".github" / "workflows" / "strata-port-ci.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert set(wf["jobs"]) == {
        "parity-and-tests",
        "linux-build",
        "windows-build",
        "rx6800-linux-gate",
        "rx6800-windows-gate",
    }
    assert wf["permissions"] == {"contents": "read"}


def test_parity_rejects_legacy_ci_workflow_tokens(tmp_path: Path):
    repo = tmp_path / "repo"
    src_repo = build_therock.find_repo_root(Path(__file__))
    for rel in (
        "therock.lock.json",
        "engine/cmake/hip_backend.cmake",
        "engine/cmake/stage_therock_win.cmake",
        "engine/src/inkling2mini/hip/CMakeLists.txt",
        "engine/src/nemochonk/hip/CMakeLists.txt",
        "terminal/tools/vision/CMakeLists.txt",
        "terminal/tools/hip/therock_build.sh",
        "terminal/tools/windows/build-windows.ps1",
        "terminal/bin/notstrata",
        "terminal/strata_control/therock_source_build.py",
        ".github/workflows/strata-port-ci.yml",
    ):
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((src_repo / rel).read_text(encoding="utf-8"), encoding="utf-8")
    assert build_therock.check_source_build_parity(repo) == []
    wf = repo / ".github" / "workflows" / "strata-port-ci.yml"
    wf.write_text(wf.read_text(encoding="utf-8") + "\n# whl-next\n", encoding="utf-8")
    issues = build_therock.check_source_build_parity(repo)
    assert any("whl-next" in i for i in issues)


def test_bundle_rpath_verify_linux_linkage(tmp_path: Path):
    therock_root = tmp_path / "therock"
    (therock_root / "lib").mkdir(parents=True)
    (therock_root / "lib" / "libamdhip64.so.7").write_text("")
    binary = tmp_path / "strata"
    binary.write_text("")

    readelf_out = " 0x000000000000000f (RPATH) Library rpath: [$ORIGIN:$ORIGIN/rocm/lib:$ORIGIN/rocm/lib/rocm_sysdeps/lib]\n"

    def _run_ok(cmd, **_kw):
        if cmd[0] == "readelf":
            return subprocess.CompletedProcess(cmd, 0, readelf_out, "")
        stage_dir = Path(cmd[1]).parent
        assert (stage_dir / "rocm").is_symlink()
        return subprocess.CompletedProcess(
            cmd, 0, f"\tlibamdhip64.so.7 => {stage_dir.resolve()}/rocm/lib/libamdhip64.so.7 (0x0)\n\tlibc.so.6 => /usr/lib/libc.so.6 (0x0)\n", ""
        )

    def _run_leak(cmd, **_kw):
        if cmd[0] == "readelf":
            return subprocess.CompletedProcess(cmd, 0, readelf_out, "")
        return subprocess.CompletedProcess(cmd, 0, "\tlibamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x0)\n", "")

    with mock.patch("subprocess.run", side_effect=_run_ok):
        assert build_therock.verify_linux_linkage(binary, therock_root, bundle_rpath=True) == []
    with mock.patch("subprocess.run", side_effect=_run_leak):
        issues = build_therock.verify_linux_linkage(binary, therock_root, bundle_rpath=True)
        assert any("/opt/rocm" in i for i in issues)


def test_pack_and_fetch_private_archive_roundtrip(tmp_path: Path):
    import zipfile

    dist = tmp_path / "10.4.0-strata-rdna12-test"
    (dist / "lib").mkdir(parents=True)
    (dist / "lib" / "libamdhip64.so.7").write_text("dummy-hip")
    archive = tmp_path / "archives" / "dist.tar.gz"
    info = build_therock.pack_dist_archive(dist, archive, pin_id="10.4.0-strata-rdna12-test")
    assert Path(info["sidecar"]).is_file()
    assert info["sha256"] in Path(info["sidecar"]).read_text(encoding="utf-8")

    lock = {"pin_id": "10.4.0-strata-rdna12-test", "platforms": {"linux": {"local_env_var": "NOTENSOR_THEROCK_ROOT"}, "windows": {}}}
    ext_dir = tmp_path / "extracted"
    root = build_therock.fetch_locked_artifact(
        lock,
        tmp_path / "dl",
        windows=False,
        url_override=archive.as_uri(),
        sha256_override=info["sha256"],
        extract_dir=ext_dir,
    )
    assert (root / "lib" / "libamdhip64.so.7").read_text() == "dummy-hip"

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        build_therock.fetch_locked_artifact(
            lock,
            tmp_path / "dl-bad",
            windows=False,
            url_override=archive.as_uri(),
            sha256_override="0" * 64,
        )

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    evil_sha = build_therock._sha256_file(evil_zip)
    with pytest.raises(ValueError, match="unsafe path"):
        build_therock.fetch_locked_artifact(
            lock,
            tmp_path / "dl-evil",
            windows=False,
            url_override=evil_zip.as_uri(),
            sha256_override=evil_sha,
            extract_dir=tmp_path / "evil-out",
        )


def test_therock_patches_pinned_and_verified():
    repo_root = build_therock.find_repo_root(Path(__file__))
    specs = therock_source_build.load_therock_patch_specs(repo_root)
    assert len(specs) == 8
    assert therock_source_build.verify_therock_patches(repo_root) == []


def test_therock_patches_detect_sha_mismatch_and_crlf(tmp_path: Path):
    src_repo = build_therock.find_repo_root(Path(__file__))
    lock = json.loads((src_repo / "therock.lock.json").read_text(encoding="utf-8"))
    first = dict(lock["source"]["patches"][0])
    repo = tmp_path / "repo"
    patch_dst = repo / first["path"]
    patch_dst.parent.mkdir(parents=True, exist_ok=True)
    orig_bytes = (src_repo / first["path"]).read_bytes()
    patch_dst.write_bytes(orig_bytes)
    lock["source"]["patches"] = [first]
    (repo / "therock.lock.json").write_text(json.dumps(lock), encoding="utf-8")
    assert therock_source_build.verify_therock_patches(repo) == []

    # Mutate content -> SHA mismatch
    patch_dst.write_bytes(orig_bytes + b"# extra\n")
    issues_sha = therock_source_build.verify_therock_patches(repo)
    assert any("sha256 mismatch" in i for i in issues_sha)

    # CRLF bytes -> caught both as CRLF and SHA mismatch
    patch_dst.write_bytes(orig_bytes.replace(b"\n", b"\r\n"))
    issues_crlf = therock_source_build.verify_therock_patches(repo)
    assert any("CRLF/CR" in i for i in issues_crlf)
    assert any("sha256 mismatch" in i for i in issues_crlf)


def test_apply_therock_patches_idempotent(tmp_path: Path):
    src_repo = build_therock.find_repo_root(Path(__file__))
    lock = json.loads((src_repo / "therock.lock.json").read_text(encoding="utf-8"))
    first = dict(lock["source"]["patches"][0])
    repo = tmp_path / "repo"
    patch_dst = repo / first["path"]
    patch_dst.parent.mkdir(parents=True, exist_ok=True)
    patch_dst.write_bytes((src_repo / first["path"]).read_bytes())
    lock["source"]["patches"] = [first]
    (repo / "therock.lock.json").write_text(json.dumps(lock), encoding="utf-8")

    # Build a minimal git repo matching the context of 01-therock-hipblaslt-client-flag.patch
    fake_src = tmp_path / "therock-src"
    target_file = fake_src / "math-libs" / "BLAS" / "CMakeLists.txt"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [""] * 178 + [
        "therock_cmake_subproject_declare(hipBLASLt",
        "    -DHIPBLASLT_ENABLE_BLIS=OFF  # TODO: Evaluate",
        '    "-DTENSILELITE_BUILD_TESTING=${_tensilelite_build_testing}"',
        '    "-DTENSILELITE_ENABLE_CLIENT=${_tensilelite_build_testing}"',
        "    -DHIPBLASLT_BUILD_TESTING=${THEROCK_BUILD_TESTING}",
        "    -DHIPBLASLT_INSTALL_TENSILELITE_TEST_ARTIFACTS=${THEROCK_BUILD_TESTING}",
        "    -DROCISA_USE_STABLE_ABI=ON",
    ]
    target_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(fake_src), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(fake_src), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(fake_src), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(fake_src), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(fake_src), "commit", "-q", "-m", "base"], check=True)

    # First apply succeeds and inserts the line once
    assert therock_source_build.apply_therock_patches(fake_src, repo) == []
    content = target_file.read_text(encoding="utf-8")
    assert content.count("-DHIPBLASLT_ENABLE_CLIENT=${THEROCK_BUILD_TESTING}") == 1

    # Second apply is idempotent (already applied)
    assert therock_source_build.apply_therock_patches(fake_src, repo) == []
    content2 = target_file.read_text(encoding="utf-8")
    assert content2.count("-DHIPBLASLT_ENABLE_CLIENT=${THEROCK_BUILD_TESTING}") == 1


def test_canonical_rpath_consistency_across_cmake_and_notstrata():
    repo = Path(__file__).resolve().parents[3]
    canonical = (
        "$ORIGIN/rocm/lib",
        "$ORIGIN/rocm/lib/rocm_sysdeps/lib",
        "$ORIGIN/rocm/lib/rocm_sysdeps",
        "$ORIGIN/rocm/lib/llvm/lib",
    )
    for rel in (
        "engine/cmake/hip_backend.cmake",
        "engine/src/nemochonk/hip/CMakeLists.txt",
        "terminal/tools/vision/CMakeLists.txt",
    ):
        txt = (repo / rel).read_text(encoding="utf-8")
        for entry in canonical:
            assert entry in txt, f"{rel} missing {entry}"
        assert "--no-default-config" in txt, f"{rel} missing --no-default-config"
        assert "LINKER:--disable-new-dtags" in txt, f"{rel} missing LINKER:--disable-new-dtags"
    ns = (repo / "terminal/bin/notstrata").read_text(encoding="utf-8")
    assert 'nemochonk) printf \'%s\\n\' "${_cc[@]}" -DSTRATA_HERMETIC_ROCM=ON "-DSTRATA_THEROCK_ROOT=$2" "-DSTRATA_HERMETIC_ROCM_DIR=$2" -DSTRATA_HERMETIC_BUNDLE_RPATH=ON;;' in ns


def test_therock_source_configure_resolves_symlink_python(tmp_path: Path):
    from strata_control.therock_source_build import build_therock_source_configure_cmd

    real_py = tmp_path / "real" / "python3.12"
    real_py.parent.mkdir(parents=True)
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")
    link_py = tmp_path / "link" / "python3.12"
    link_py.parent.mkdir(parents=True)
    link_py.symlink_to(real_py)

    cmd = build_therock_source_configure_cmd(
        tmp_path / "src", tmp_path / "build", python_exe=link_py, windows=False
    )
    py_flags = [a for a in cmd if a.startswith("-DPython3_EXECUTABLE=")]
    assert py_flags == [f"-DPython3_EXECUTABLE={real_py.resolve().as_posix()}"]


def test_notstrata_hermetic_cmake_flags_binds_therock_clang(tmp_path: Path):
    import subprocess

    fake_tr = tmp_path / "therock"
    clang = fake_tr / "lib" / "llvm" / "bin" / "clang"
    clangxx = fake_tr / "lib" / "llvm" / "bin" / "clang++"
    clang.parent.mkdir(parents=True)
    for exe in (clang, clangxx):
        exe.write_text("#!/bin/sh\n", encoding="utf-8")
        exe.chmod(0o755)

    ns = Path(__file__).resolve().parents[2] / "bin" / "notstrata"
    txt = ns.read_text(encoding="utf-8")
    start = txt.index("hermetic_cmake_flags() {")
    end = txt.index("\n}\n", start) + 3
    func_def = txt[start:end]

    script = f"set -euo pipefail\ndie() {{ echo \"$*\" >&2; exit 1; }}\n{func_def}\nhermetic_cmake_flags engine \"$1\"\n"
    proc = subprocess.run(["bash", "-c", script, "_", str(fake_tr)], capture_output=True, text=True, check=True)
    lines = proc.stdout.splitlines()
    assert f"-DCMAKE_C_COMPILER={clang}" in lines
    assert f"-DCMAKE_CXX_COMPILER={clangxx}" in lines
    assert f"-DCMAKE_HIP_COMPILER={clangxx}" in lines
    assert f"-DROCM_HOME={fake_tr}" in lines
    assert f"-DCMAKE_PREFIX_PATH={fake_tr}/lib/cmake" in lines
    assert "-DSTRATA_HERMETIC_BUNDLE_RPATH=ON" in lines


def test_build_cmake_configure_cmd_passes_nc_hip_arch_for_nemochonk(tmp_path: Path):
    repo_root = build_therock.find_repo_root(Path(__file__))
    lock = build_therock.load_lockfile(repo_root)
    lin_tree = _make_locked_tree(tmp_path / "lin", windows=False)
    lin_stack, _ = build_therock.resolve_locked_therock(lock, explicit_root=lin_tree, env={}, windows=False)
    assert lin_stack
    cmd = build_therock.build_cmake_configure_cmd(
        repo_root, lock, lin_stack, profile="nemochonk", build_dir=tmp_path / "build", archs=["gfx1030"], windows=False
    )
    assert "-DNC_HIP_ARCH=gfx1030" in cmd
    assert "-DGPU_TARGETS=gfx1030" in cmd
    assert "-DCMAKE_HIP_ARCHITECTURES=gfx1030" in cmd


def test_check_source_build_parity_partial_archive_vs_full_tree(tmp_path: Path):
    repo_root = build_therock.find_repo_root(Path(__file__))
    files = (
        "therock.lock.json",
        "engine/cmake/hip_backend.cmake",
        "engine/cmake/stage_therock_win.cmake",
        "engine/src/inkling2mini/hip/CMakeLists.txt",
        "engine/include/strata/core/rocm_env_report.hpp",
        "terminal/bin/notstrata",
        "terminal/tools/hip/therock_build.sh",
        "terminal/tools/windows/build-windows.ps1",
        "terminal/strata_control/therock.py",
        "terminal/strata_control/rocm_check.py",
        "terminal/strata_control/build_therock.py",
        "terminal/strata_control/therock_source_build.py",
    )
    for rel in files:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((repo_root / rel).read_bytes())

    # Minimal git-archive extract (no engine/CMakeLists.txt) must pass
    assert build_therock.check_source_build_parity(tmp_path) == []

    # Full tree (engine/CMakeLists.txt present) must still flag missing nemochonk/vision CMakeLists
    (tmp_path / "engine" / "CMakeLists.txt").write_text("# full tree\n", encoding="utf-8")
    issues = build_therock.check_source_build_parity(tmp_path)
    assert any("engine/src/nemochonk/hip/CMakeLists.txt" in i for i in issues)
    assert any("terminal/tools/vision/CMakeLists.txt" in i for i in issues)
