"""Unit tests for hardware- and quant-aware Qwen4 setup advisor (`strata_control.q4_setup`)."""

from __future__ import annotations

import json
from pathlib import Path

from strata_control import q4_setup as qs


def _make_assets(tmp_path: Path, *, with_df2: bool = True, native_experts: bool = True) -> Path:
    qdir = tmp_path / "qwen4-35b-a3b" / "strata"
    pdir = qdir / "pack-iq3_xxs"
    pdir.mkdir(parents=True)
    (pdir / "index.txt").write_text("# strata pack index v3\n", encoding="utf-8")
    if native_experts:
        (pdir / "native_experts.txt").write_text(
            "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
            "(n_expert 256, total 14176747520)\n"
            "0 18 21 0 1253376 0 0 0\n",
            encoding="utf-8",
        )
    else:
        (pdir / "experts.bin").write_bytes(b"\x00" * 1024)

    mtp_dir = qdir / "mtp-q4-rt"
    mtp_dir.mkdir()
    (mtp_dir / "dense.txt").write_text("# mtp\n", encoding="utf-8")
    (mtp_dir / "draft_vocab.bin").write_bytes(b"\x00" * 4096)

    if with_df2:
        idx = (
            "cfg hidden 2048\ncfg layers 5\ncfg heads 16\ncfg kv_heads 2\n"
            "t blk.0.attn_qkv.weight q4_0 2048 2048 0 64\nend\n"
        ).encode()
        import struct
        hdr = struct.pack("<4sII", b"DF2P", 1, len(idx)) + idx
        (qdir / "dflash2-q4-q4.pack").write_bytes(hdr + b"\x00" * (449 * 1024))
    return tmp_path


def test_rx6800_avx2_recommends_kv_streaming_and_dflash2(tmp_path: Path):
    root = _make_assets(tmp_path, with_df2=True, native_experts=True)
    quants, drafters = qs.scan_q4_assets(root)
    cpu = qs.CpuProfile("Ryzen 7 5800X3D", 8, 16, 96.0, "avx2", ["avx2", "fma"])
    gpu = qs.classify_gpu("hip", "gfx1030", "RX 6800", 16368, 15800, "5.8.0")
    mem = qs.MemoryProfile(62.7, 40.0)

    plan = qs.plan_q4_setup(cpu, gpu, mem, quants, drafters, context=140_000, reserve_mib=1024)
    assert plan.reserve_mib == 2048   # raised to the floor (06.12.: 2048)
    assert plan.kv_format == "fp16"
    assert plan.recommend_kv_resident == 32_768
    assert plan.recommend_drafter == "dflash2"
    assert plan.recommended_env["STRATA_SH_STREAM"] == "1"
    assert plan.recommended_env["STRATA_EXPDEC"] == "1"
    assert plan.recommended_env["STRATA_EXPDEC_DOWN"] == "1"
    assert "--vram-reserve-mib" in plan.recommended_args
    assert plan.recommended_args[plan.recommended_args.index("--vram-reserve-mib") + 1] == "2048"
    assert "--kv-resident" in plan.recommended_args
    assert "--draft" in plan.recommended_args and "dflash2" in plan.recommended_args
    assert not plan.warnings


def test_avx512_vs_avx2_canonical_pack_check(tmp_path: Path):
    root = _make_assets(tmp_path, with_df2=False, native_experts=False)
    quants, drafters = qs.scan_q4_assets(root)

    avx2_cpu = qs.CpuProfile("Ryzen 7 5800X3D", 8, 16, 96.0, "avx2")
    avx512_cpu = qs.CpuProfile("EPYC 9654", 96, 192, 384.0, "avx512_full", sorted(qs.doctor.AVX512_FULL))
    gpu = qs.classify_gpu("hip", "gfx1030", "RX 6800", 16368)
    mem = qs.MemoryProfile(64.0, 50.0)

    p_avx2 = qs.plan_q4_setup(avx2_cpu, gpu, mem, quants, drafters)
    assert any("no native_experts.txt" in w for w in p_avx2.warnings)

    p_avx512 = qs.plan_q4_setup(avx512_cpu, gpu, mem, quants, drafters)
    assert not any("no native_experts.txt" in w for w in p_avx512.warnings)
    assert any("AVX-512 faster CPU miss kernels" in sc.notes for sc in p_avx512.scenarios)


def test_rdna4_gfx1201_uses_fp8_kv_and_disables_sh_stream(tmp_path: Path):
    root = _make_assets(tmp_path, with_df2=True, native_experts=True)
    quants, drafters = qs.scan_q4_assets(root)
    cpu = qs.CpuProfile("Ryzen 9 9950X", 16, 32, 64.0, "avx512_full")
    gpu = qs.classify_gpu("hip", "gfx1201", "Radeon AI PRO R9700", 32768)
    mem = qs.MemoryProfile(64.0, 48.0)

    plan = qs.plan_q4_setup(cpu, gpu, mem, quants, drafters, context=140_000)
    assert gpu.family == "rdna4"
    assert gpu.has_wmma is True
    assert gpu.supports_fp8_kv is True
    assert plan.kv_format == "fp8"
    assert plan.recommended_env.get("STRATA_SH_STREAM") == "0"
    assert plan.recommended_env.get("STRATA_DFLASH_WMMA") == "1"
    # 32 GiB card fits all 10,240 experts cleanly without host KV streaming
    assert plan.recommend_kv_resident == 0


def test_rdna35_apu_strix_halo_skips_kv_streaming_and_uses_spec8(tmp_path: Path):
    root = _make_assets(tmp_path, with_df2=True, native_experts=True)
    quants, drafters = qs.scan_q4_assets(root)
    cpu = qs.CpuProfile("Ryzen AI Max+ 395", 16, 32, 64.0, "avx512_full")
    gpu = qs.classify_gpu("hip", "gfx1151", "Radeon 8060S", 65536)
    mem = qs.MemoryProfile(128.0, 96.0)

    plan = qs.plan_q4_setup(cpu, gpu, mem, quants, drafters, context=140_000)
    assert gpu.is_uma is True
    assert gpu.dflash2_max_spec == 8
    assert plan.recommend_kv_resident == 0
    assert "unified" in plan.kv_reason.lower()
    assert "--spec" in plan.recommended_args and plan.recommended_args[plan.recommended_args.index("--spec") + 1] == "8"


def test_low_ram_refuses_kv_streaming_and_interactive_save(tmp_path: Path):
    root = _make_assets(tmp_path, with_df2=True, native_experts=True)
    save_file = tmp_path / "q4-setup.json"
    quants, drafters = qs.scan_q4_assets(root)
    cpu = qs.CpuProfile("Ryzen 5 5600", 6, 12, 32.0, "avx2")
    gpu = qs.classify_gpu("hip", "gfx1101", "RX 7800 XT", 16384)
    low_mem = qs.MemoryProfile(16.0, 7.0)

    low_plan = qs.plan_q4_setup(cpu, gpu, low_mem, quants, drafters, context=140_000)
    assert gpu.family == "rdna3"
    assert low_plan.recommend_kv_resident == 0
    assert low_plan.warnings

    # Now test interactive CLI saving on sufficient RAM (answering 'n' to KV streaming, 'y' to DFlash2)
    answers = iter(["n", "y"])
    good_mem = qs.MemoryProfile(64.0, 40.0)
    good_plan = qs.plan_q4_setup(cpu, gpu, good_mem, quants, drafters, context=140_000)
    assert good_plan.recommend_kv_resident == 32_768
    saved = qs.save_prefs(good_plan, enable_kv_streaming=next(answers) == "y", use_dflash2=next(answers) == "y", out_path=save_file)
    loaded = json.loads(save_file.read_text(encoding="utf-8"))
    assert loaded["kv_resident"] == 0
    assert loaded["drafter"] == "dflash2"
    assert saved["reserve_mib"] == 2048


def test_main_interactive_overrides_and_plan_mode(tmp_path: Path, capsys):
    root = _make_assets(tmp_path, with_df2=True, native_experts=True)
    save_file = tmp_path / "q4-setup.json"
    cpu_text = "model name\t: AMD Ryzen 7 5800X3D\nflags\t\t: avx2 fma\n"
    mem_text = "MemTotal:       67108864 kB\nMemAvailable:   33554432 kB\n"
    cpu_file = tmp_path / "cpuinfo"
    mem_file = tmp_path / "meminfo"
    cpu_file.write_text(cpu_text, encoding="utf-8")
    mem_file.write_text(mem_text, encoding="utf-8")

    from unittest.mock import patch
    mock_cpu = qs.detect_cpu(str(cpu_file))
    mock_mem = qs.detect_memory(str(mem_file))
    mock_gpu = qs.classify_gpu("hip", "gfx1030", "RX 6800", 16368)

    with patch.object(qs, "detect_cpu", return_value=mock_cpu), \
         patch.object(qs, "detect_memory", return_value=mock_mem), \
         patch.object(qs, "detect_gpu", return_value=mock_gpu):
        # Test --plan does not write save_file
        rc = qs.main(["--models", str(root), "--quant", "iq3_xxs", "--plan", "--save", str(save_file)])
        assert rc == 0
        assert not save_file.exists()

        # Test interactive CLI overrides: reserve 2560 (above the 2048 floor), ctx 200000, kv-resident 20480 (enable=y, dflash2=y)
        answers = iter(["2560", "200000", "y", "20480", "y"])
        rc = qs.main(["--models", str(root), "--save", str(save_file)], input_fn=lambda _p: next(answers))
        assert rc == 0
        assert save_file.exists()
        data = json.loads(save_file.read_text(encoding="utf-8"))
        assert data["reserve_mib"] == 2560
        assert data["context"] == 200000
        assert data["kv_resident"] == 20480
        assert data["drafter"] == "dflash2"
        assert data["quant_tag"] == "iq3_xxs"

        # Low kv_resident (< 20480) prints notice cleanly in --yes mode
        out_file = tmp_path / "q4-yes.json"
        rc2 = qs.main(["--models", str(root), "--kv-resident", "8192", "--yes", "--save", str(out_file)])
        assert rc2 == 0
        captured = capsys.readouterr().out
        assert "small resident KV" in captured or "lowers KV VRAM hit rate" in captured
        assert json.loads(out_file.read_text(encoding="utf-8"))["kv_resident"] == 8192


def test_detect_rocblas_two_part_and_multi_quant_choice(tmp_path: Path):
    lib = tmp_path / "rocm_lib"
    lib.mkdir()
    real_so = lib / "librocblas.so.5.8"
    real_so.write_text("", encoding="utf-8")
    (lib / "librocblas.so").symlink_to(real_so)
    assert qs._detect_rocblas_version(lib) == "5.8"

    root = _make_assets(tmp_path, with_df2=True, native_experts=True)
    gsq = root / "qwen4-35b-a3b" / "strata" / "pack-gsq3xxs"
    gsq.mkdir()
    (gsq / "index.txt").write_text("# strata pack index v3\n", encoding="utf-8")
    (gsq / "native_experts.txt").write_text(
        "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
        "(n_expert 256, total 12109000000)\n0 18 29 0 1100000 0 0 0\n",
        encoding="utf-8",
    )
    quants, drafters = qs.scan_q4_assets(root)
    assert [q.tag for q in quants] == ["iq3_xxs", "gsq3xxs"]
    from unittest.mock import patch
    cpu = qs.CpuProfile("Ryzen 7 5800X3D", 8, 16, 96.0, "avx2")
    gpu = qs.classify_gpu("hip", "gfx1030", "RX 6800", 16368, rocblas_version="5.8")
    mem = qs.MemoryProfile(64.0, 48.0)
    save_file = tmp_path / "q4-gsq.json"
    answers = iter(["gsq3xxs", "", "", "", "", ""])
    with patch.object(qs, "detect_cpu", return_value=cpu), \
         patch.object(qs, "detect_memory", return_value=mem), \
         patch.object(qs, "detect_gpu", return_value=gpu):
        rc = qs.main(["--models", str(root), "--save", str(save_file)], input_fn=lambda _p: next(answers))
    assert rc == 0
    saved = json.loads(save_file.read_text(encoding="utf-8"))
    assert saved["quant_tag"] == "gsq3xxs"
    assert saved["env"]["STRATA_EXPDEC"] == "1"
