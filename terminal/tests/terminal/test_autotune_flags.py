from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from strata_control import autotune_flags, therock, tuning_fingerprint as tf


def test_v2_tuning_header_validation_and_v1_windows_guard(tmp_path: Path):
    v2 = tmp_path / "gfx1030-rocblas-5.10.0-windows-q4lite.txt"
    v2.write_text(
        "# test\n"
        "STRATA_ROCBLAS_TUNING_V2 gfx1030 5.10.0.cd3e9b12c61-dirty os=windows lib=abcdef0123456789 mp=30\n"
        "f16o 4096 2048 4096 8192 -1086328245\n",
        encoding="utf-8",
    )
    hdr = tf.parse_tuning_header(v2)
    assert hdr.header_version == 2
    assert hdr.os_tag == "windows"
    assert hdr.lib_hash == "abcdef0123456789"
    assert hdr.mp == 30

    ok, errs, warns = tf.validate_tuning_header(
        hdr,
        expected_arch="gfx1030",
        expected_version="5.10.0.cd3e9b12c61-dirty",
        expected_os="windows",
        expected_lib_hash="abcdef0123456789",
        expected_mp=30,
    )
    assert ok and not errs and not warns

    # Slight CU shift (e.g. RX 6800 -> RX 6800 XT) warns instead of hard-failing.
    ok_mp, errs_mp, warns_mp = tf.validate_tuning_header(
        hdr,
        expected_arch="gfx1030",
        expected_version="5.10.0.cd3e9b12c61-dirty",
        expected_os="windows",
        expected_lib_hash="abcdef0123456789",
        expected_mp=36,
    )
    assert ok_mp and not errs_mp and len(warns_mp) == 1

    # OS mismatch hard-fails even with identical version string.
    ok_os, errs_os, _ = tf.validate_tuning_header(
        hdr,
        expected_arch="gfx1030",
        expected_version="5.10.0.cd3e9b12c61-dirty",
        expected_os="linux",
        expected_lib_hash="abcdef0123456789",
    )
    assert not ok_os and any("os mismatch" in e for e in errs_os)

    # Library hash mismatch hard-fails even on same OS & version string.
    ok_hash, errs_hash, _ = tf.validate_tuning_header(
        hdr,
        expected_arch="gfx1030",
        expected_version="5.10.0.cd3e9b12c61-dirty",
        expected_os="windows",
        expected_lib_hash="0000000000000000",
    )
    assert not ok_hash and any("lib_hash mismatch" in e for e in errs_hash)

    # V1 refused on Windows by default, allowed with opt-in or on Linux.
    v1 = tmp_path / "v1.txt"
    v1.write_text("STRATA_ROCBLAS_TUNING_V1 gfx1030 5.10.0.cd3e9b12c61-dirty\nf16o 4096 2048 4096 8192 -1086326283\n", encoding="utf-8")
    v1_hdr = tf.parse_tuning_header(v1)
    assert not tf.validate_tuning_header(v1_hdr, expected_arch="gfx1030", expected_version="5.10.0.cd3e9b12c61-dirty", expected_os="windows")[0]
    assert tf.validate_tuning_header(v1_hdr, expected_arch="gfx1030", expected_version="5.10.0.cd3e9b12c61-dirty", expected_os="windows", allow_v1_windows=True)[0]
    assert tf.validate_tuning_header(v1_hdr, expected_arch="gfx1030", expected_version="5.10.0.cd3e9b12c61-dirty", expected_os="linux")[0]

    upgraded = tmp_path / "v2_up.txt"
    up_hdr = tf.upgrade_v1_to_v2_file(v1, upgraded, os_tag="windows", lib_hash="1234567890abcdef", mp=30)
    assert up_hdr.header_version == 2 and up_hdr.os_tag == "windows" and up_hdr.lib_hash == "1234567890abcdef"


def test_resolve_rocblas_tuning_prefers_os_qualified_table(tmp_path: Path):
    legacy = tmp_path / "gfx1030-rocblas-5.10.0-q4lite.txt"
    win_tbl = tmp_path / "gfx1030-rocblas-5.10.0-windows-q4lite.txt"
    legacy.write_text("legacy", encoding="utf-8")
    win_tbl.write_text("win", encoding="utf-8")
    got_win, mode_win = therock.resolve_rocblas_tuning(tmp_path, "gfx1030", geometry="q4_lite", rocblas_version="5.10.0", os_tag="windows")
    got_lin, mode_lin = therock.resolve_rocblas_tuning(tmp_path, "gfx1030", geometry="q4_lite", rocblas_version="5.10.0", os_tag="linux")
    assert Path(got_win) == win_tbl and mode_win == "exact"
    assert Path(got_lin) == legacy and mode_lin == "exact"


def test_nearest_prior_inheritance_on_slight_hardware_and_quant_shifts():
    base_mq = tf.normalize_quant_profile(
        model_name="qwen4-35b-a3b-q4lite",
        args=["--pack", "pack-gsq3xxs", "--kv", "nvfp4", "--draft", "dflash2", "--ple-gguf", "engram.gguf", "--max-context", "262144"],
        geometry="q4_lite",
    )
    win_fp = tf.build_fingerprint(
        os_tag="windows", gpu_arch="gfx1030", cu_count=30, vram_total_mib=16368, vram_usable_mib=15569,
        driver_version="32.0.21045", rocblas_version="5.10.0", rocblas_lib_hash="aaaa1111bbbb2222",
        model_quant=base_mq,
    )
    lin_fp = tf.build_fingerprint(
        os_tag="linux", gpu_arch="gfx1030", cu_count=30, vram_total_mib=16368, vram_usable_mib=16368,
        driver_version="6.12", rocblas_version="5.10.0", rocblas_lib_hash="cccc3333dddd4444",
        model_quant=base_mq,
    )
    records = [
        {"fingerprint": lin_fp, "winning_env": {"STRATA_SH_STREAM": "1"}},
        {"fingerprint": win_fp, "winning_env": {"STRATA_SH_STREAM": "0", "STRATA_PLE_BATCH": "1"}},
    ]
    # Simulate RX 6800 XT + driver bump + slightly different q3 quant on Windows.
    shifted_mq = tf.normalize_quant_profile(
        model_name="qwen4-35b-a3b-q4lite",
        args=["--pack", "pack-iq3_xxs", "--kv", "nvfp4", "--draft", "dflash2", "--ple-gguf", "engram.gguf", "--max-context", "262144"],
        geometry="q4_lite",
    )
    shifted_fp = tf.build_fingerprint(
        os_tag="windows", gpu_arch="gfx1030", cu_count=36, vram_total_mib=16368, vram_usable_mib=15100,
        driver_version="32.0.21050", rocblas_version="5.10.0", rocblas_lib_hash="aaaa1111bbbb2222",
        model_quant=shifted_mq,
    )
    prior, score, reasons = tf.find_nearest_prior(shifted_fp, records)
    assert prior is not None and prior["fingerprint"]["hardware"]["os"] == "windows"
    assert score > 80.0 and "same-os" in reasons and "same-rocblas-hash" in reasons

    plan = autotune_flags.build_tuning_plan(
        shifted_fp,
        prior_record=prior,
        prior_score=score,
        prior_reasons=reasons,
        policy=autotune_flags.SafetyPolicy(clang_version="Clang 24.0.0", display_active=True, elastic_mib=1344),
        base_env={"STRATA_HC_PERSIST_FORCE": "1"},
    )
    assert plan["candidates"][0]["name"] == "inherit_prior"
    assert plan["candidates"][0]["env"]["STRATA_SH_STREAM"] == "0"
    assert "STRATA_HC_PERSIST_FORCE" in plan["blocked_flags"]
    assert "STRATA_VRAM_ELASTIC_HIP" in plan["blocked_flags"]
    assert "STRATA_HC_PERSIST_FORCE" in plan["base_env_violations"]


def test_noise_resistant_trial_decision_and_atomic_cache(tmp_path: Path):
    pol = autotune_flags.SafetyPolicy(min_free_vram_mib=1536, elastic_mib=1344, min_decode_gain_pct=1.5, max_prefill_regression_pct=3.0)
    # 1344 + 256 = 1600 MiB effective floor.
    assert pol.effective_vram_floor_mib == 1600

    base = {"quality_ok": True, "free_vram_mib": 2100, "decode_tps": [124.0, 124.5, 123.8], "prefill_tps": [1700.0, 1698.0, 1100.0], "warmup_ms": 225}
    # Median prefill ignores the single 1100 spike.
    assert autotune_flags.robust_median_mad(base["prefill_tps"])[0] == pytest.approx(1698.0)

    good = {"quality_ok": True, "free_vram_mib": 2050, "decode_tps": [135.7, 136.2, 134.9], "prefill_tps": [1695.0, 1699.0, 1702.0], "warmup_ms": 219}
    ok, _, deltas = autotune_flags.evaluate_trial(base, good, pol)
    assert ok and deltas["decode_gain_pct"] > 8.0

    # Reject prefill regression (like STRATA_MMQ_DIRECT=1).
    bad_pf = {"quality_ok": True, "free_vram_mib": 2100, "decode_tps": [128.0, 129.0], "prefill_tps": [1568.0, 1569.0], "warmup_ms": 219}
    ok_pf, reason_pf, _ = autotune_flags.evaluate_trial(base, bad_pf, pol)
    assert not ok_pf and "prefill regressed" in reason_pf

    # Reject VRAM floor breach.
    bad_vram = {"quality_ok": True, "free_vram_mib": 1400, "decode_tps": [140.0], "prefill_tps": [1800.0], "warmup_ms": 200}
    ok_v, reason_v, _ = autotune_flags.evaluate_trial(base, bad_vram, pol)
    assert not ok_v and "VRAM" in reason_v

    # Atomic save + reload + diff.
    fp_a = tf.build_fingerprint(os_tag="linux", gpu_arch="gfx1030", model_quant={"model_family": "qwen4"})
    fp_b = tf.build_fingerprint(os_tag="windows", gpu_arch="gfx1030", model_quant={"model_family": "qwen4"})
    rec_a = {"fingerprint": fp_a, "winning_env": {"STRATA_SH_STREAM": "1"}, "best_metrics": {"decode_tps": [115.1], "prefill_tps": [1720.0], "warmup_ms": 415}}
    rec_b = {"fingerprint": fp_b, "winning_env": {"STRATA_SH_STREAM": "0"}, "best_metrics": {"decode_tps": [136.4], "prefill_tps": [1699.0], "warmup_ms": 220}}
    autotune_flags.save_record_atomic(rec_a, tmp_path)
    autotune_flags.save_record_atomic(rec_b, tmp_path)
    loaded = autotune_flags.load_saved_records(tmp_path)
    assert len(loaded) == 2
    diff = autotune_flags.diff_records(rec_a, rec_b)
    assert diff["env_diff"]["STRATA_SH_STREAM"] == {"a": "1", "b": "0"}
    assert diff["metric_diff"]["decode_tps"]["delta_pct"] > 15.0


def test_extract_gemm_shapes_from_log():
    log = (
        "case T=1024 N=8192 K=2048 ldy=8192 default_ms=1.31\n"
        "f16o 4096 2048 4096 8192 -1086328245\n"
    )
    assert tf.extract_gemm_shapes_from_log(log) == [(1024, 8192, 2048, 8192), (8192, 4096, 2048, 4096)]


def test_detect_storage_kind_rejects_unsafe_windows_drive(monkeypatch):
    called = []

    def fake_check_output(*args, **kwargs):
        called.append(args)
        return "SSD"

    monkeypatch.setattr(tf.subprocess, "check_output", fake_check_output)
    assert tf._probe_win_drive_media("C'; calc; #") == "unknown"
    assert tf._probe_win_drive_media("12") == "unknown"
    assert tf._probe_win_drive_media("") == "unknown"
    assert not called


def test_default_gpu_arch_is_empty_and_cli_autodetects(tmp_path: Path, monkeypatch, capsys):
    assert tf.build_fingerprint()["hardware"]["gpu_arch"] == ""
    monkeypatch.setenv("NOTENSOR_THEROCK_ROOT", str(tmp_path))
    monkeypatch.setattr(
        therock,
        "detect_host_amd_gpus",
        lambda: [{"arch": "gfx1100", "name": "Test RDNA3", "discrete": True}],
    )
    rc = autotune_flags.main(["--plan", "--cache-dir", str(tmp_path / "cache")])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["fingerprint"]["hardware"]["gpu_arch"] == "gfx1100"
    assert plan["fingerprint"]["hardware"]["gpu_name"] == "Test RDNA3"


def test_cli_run_refuses_hard_blocked_base_env(tmp_path: Path, capsys):
    cfg = tmp_path / "cfg.json"
    srv = tmp_path / "server.py"
    cfg.write_text(json.dumps({"env": {"STRATA_HC_PERSIST_FORCE": "1"}}), encoding="utf-8")
    srv.write_text("", encoding="utf-8")
    rc = autotune_flags.main([
        "--run", "--config", str(cfg), "--server-py", str(srv),
        "--compiler-id", "clang 24", "--cache-dir", str(tmp_path / "cache"),
    ])
    assert rc == 2
    assert "STRATA_HC_PERSIST_FORCE" in capsys.readouterr().err
