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


def test_resolve_winning_env_and_print_cli(tmp_path: Path, capsys):
    cache = tmp_path / "cache"
    # Missing cache dir -> empty dict and exit 0 with empty stdout.
    assert autotune_flags.resolve_winning_env(cache) == {}
    assert autotune_flags.main(["--print-winning-env", "--cache-dir", str(cache)]) == 0
    assert capsys.readouterr().out == ""

    fp_lin = tf.build_fingerprint(
        os_tag="linux", gpu_arch="gfx1030",
        model_quant={"model_family": "qwen4", "geometry": "q4_lite"},
    )
    fp_win_glimmer = tf.build_fingerprint(
        os_tag="windows", gpu_arch="gfx1030",
        model_quant={"model_family": "glimmer15", "geometry": "glimmer15"},
    )
    rec_lin = {
        "timestamp": "2026-12-23T10:00:00Z",
        "fingerprint": fp_lin,
        "winning_env": {
            "STRATA_EXPDEC": "1",
            "STRATA_FUSE_WAIT": "1",
            "STRATA_RDNA2_SDOT8_FQ4": "1",
            "bad-key": "1",
            "lowercase": "1",
            "1BAD": "1",
            "STRATA_INT_VAL": 123,
            "STRATA_NEWLINE": "1\nEVIL=1",
            "STRATA_ADAPT_OVERLAP": "1",
        },
    }
    rec_win = {
        "timestamp": "2026-12-23T11:00:00Z",
        "fingerprint": fp_win_glimmer,
        "winning_env": {
            "STRATA_SH_STREAM": "0",
            "STRATA_GLIMMER_BF16_MMVF": "1",
            "STRATA_DOORBELL_STORE": "1",
        },
    }
    rec_win_bad = {
        "timestamp": "2026-12-23T12:00:00Z",
        "fingerprint": tf.build_fingerprint(
            os_tag="windows", gpu_arch="gfx1030",
            model_quant={"model_family": "nemochonk", "geometry": "nemochonk"},
        ),
        "winning_env": {
            "STRATA_SH_STREAM": "1",
            "STRATA_EXPDEC_MINB": "2",
        },
    }
    autotune_flags.save_record_atomic(rec_lin, cache)
    autotune_flags.save_record_atomic(rec_win, cache)
    autotune_flags.save_record_atomic(rec_win_bad, cache)

    # Linux qwen4 strips convicted & invalid keys, keeps valid ones.
    got_q4 = autotune_flags.resolve_winning_env(cache, mode="qwen4")
    assert got_q4 == {"STRATA_ADAPT_OVERLAP": "1", "STRATA_EXPDEC": "1"}

    # Mode alias "glimmer" resolves glimmer15, preserves SH_STREAM=0 on Windows, strips DOORBELL_STORE.
    assert autotune_flags.main(["--print-winning-env", "--cache-dir", str(cache), "--mode", "glimmer"]) == 0
    out = capsys.readouterr().out
    assert out == "STRATA_GLIMMER_BF16_MMVF=1\nSTRATA_SH_STREAM=0\n"

    # Mode alias "ncx" resolves nemochonk, strips SH_STREAM=1 on Windows.
    got_ncx = autotune_flags.resolve_winning_env(cache, mode="ncx")
    assert got_ncx == {"STRATA_EXPDEC_MINB": "2"}

    # Fingerprint-based selection picks matching OS/arch even without --mode.
    assert autotune_flags.resolve_winning_env(cache, fingerprint=fp_lin) == {
        "STRATA_ADAPT_OVERLAP": "1",
        "STRATA_EXPDEC": "1",
    }

    # Unmatched mode -> exit 0, empty stdout.
    assert autotune_flags.main(["--print-winning-env", "--cache-dir", str(cache), "--mode", "nonexistent"]) == 0
    assert capsys.readouterr().out == ""


def test_apply_to_config_and_rollback_roundtrip(tmp_path: Path, capsys):
    cache = tmp_path / "cache"
    cfg = tmp_path / "serve.json"
    orig_data = {"model_name": "qwen4-test", "env": {"EXISTING_KEY": "keep"}}
    orig_text = json.dumps(orig_data, indent=2)
    cfg.write_text(orig_text, encoding="utf-8")

    # Empty cache leaves config untouched and creates no backup.
    rc_empty = autotune_flags.main(["--apply-to-config", str(cfg), "--cache-dir", str(cache)])
    assert rc_empty == 0
    assert json.loads(capsys.readouterr().out)["applied"] is False
    assert cfg.read_text(encoding="utf-8") == orig_text
    assert list(tmp_path.glob("serve.json.bak-autotune-*")) == []

    fp = tf.build_fingerprint(os_tag="linux", gpu_arch="gfx1030", model_quant={"model_family": "qwen4"})
    autotune_flags.save_record_atomic(
        {"timestamp": "2026-12-23T12:00:00Z", "fingerprint": fp, "winning_env": {"STRATA_EXPDEC": "1"}},
        cache,
    )
    rc_apply = autotune_flags.main(["--apply-to-config", str(cfg), "--cache-dir", str(cache), "--mode", "qwen4"])
    assert rc_apply == 0
    res = json.loads(capsys.readouterr().out)
    assert res["applied"] is True
    bak = Path(res["backup"])
    assert bak.is_file() and ".bak-autotune-" in bak.name
    updated = json.loads(cfg.read_text(encoding="utf-8"))
    assert updated["env"] == {"EXISTING_KEY": "keep", "STRATA_EXPDEC": "1"}

    # Rollback restores exact original bytes.
    rc_rb = autotune_flags.main(["--rollback", str(bak)])
    assert rc_rb == 0
    rb_res = json.loads(capsys.readouterr().out)
    assert rb_res["rolled_back"] is True and Path(rb_res["config"]) == cfg
    assert cfg.read_text(encoding="utf-8") == orig_text


def test_convicted_hard_blocks_and_windows_sh_stream_semantics():
    pol = autotune_flags.SafetyPolicy(display_active=False)
    for arch in ("gfx1010", "gfx1030"):
        fp = tf.build_fingerprint(os_tag="linux", gpu_arch=arch)
        blocked = autotune_flags.evaluate_hard_blocks(fp, pol)
        for key in (
            "STRATA_RDNA2_SDOT8_FQ4",
            "STRATA_FUSE_WAIT",
            "STRATA_DOORBELL_STORE",
        ):
            assert key in blocked
        assert "STRATA_SH_STREAM" not in blocked
        assert "STRATA_RDNA2_SDOT4_DENSE" not in blocked

    win_fp = tf.build_fingerprint(os_tag="windows", gpu_arch="gfx1030")
    win_blocked = autotune_flags.evaluate_hard_blocks(win_fp, pol)
    assert "STRATA_SH_STREAM" in win_blocked

    # SH_STREAM=0 is ALLOWED on Windows (neither violation nor skipped candidate).
    plan_ok = autotune_flags.build_tuning_plan(
        win_fp,
        policy=pol,
        base_env={"STRATA_SH_STREAM": "0"},
        prior_record={"fingerprint": win_fp, "winning_env": {"STRATA_SH_STREAM": "0", "STRATA_FUSE_WAIT": "1"}},
    )
    assert plan_ok["base_env_violations"] == {}
    cand_names = {c["name"] for c in plan_ok["candidates"]}
    assert "sh_stream_off" in cand_names
    assert plan_ok["prior"]["inherited_env"] == {"STRATA_SH_STREAM": "0"}

    # SH_STREAM=1 is BLOCKED on Windows (violation + stripped from inherited_env).
    plan_bad = autotune_flags.build_tuning_plan(
        win_fp,
        policy=pol,
        base_env={"STRATA_SH_STREAM": "1"},
        prior_record={"fingerprint": win_fp, "winning_env": {"STRATA_SH_STREAM": "1", "STRATA_EXPDEC": "1"}},
    )
    assert "STRATA_SH_STREAM" in plan_bad["base_env_violations"]
    assert plan_bad["prior"]["inherited_env"] == {"STRATA_EXPDEC": "1"}


def test_glimmer15_nemochonk_normalization_and_rdna12_candidates():
    assert tf.normalize_quant_profile(model_name="glimmer15-iq3_xxs")["model_family"] == "glimmer15"
    assert tf.normalize_quant_profile(model_name="my-model", geometry="glimmer")["model_family"] == "glimmer15"
    assert tf.normalize_quant_profile(model_name="NemoChonk-Nano-95B-A7B")["model_family"] == "nemochonk"
    assert tf.normalize_quant_profile(model_name="ncx-95b")["model_family"] == "nemochonk"
    assert tf.normalize_quant_profile(model_name="concxyz-7b")["model_family"] == "concxyz"

    for arch in ("gfx1010", "gfx1030"):
        fp_glimmer = tf.build_fingerprint(
            os_tag="linux",
            gpu_arch=arch,
            model_quant=tf.normalize_quant_profile(model_name="glimmer15-q4"),
        )
        plan = autotune_flags.build_tuning_plan(fp_glimmer)
        all_env = {k: v for c in plan["candidates"] for k, v in c["env"].items()}
        assert all_env.get("STRATA_GLIMMER_BF16_MMVF") == "1"
        assert all_env.get("STRATA_EXPDEC_MINB") == "2"
        assert all_env.get("STRATA_EXPDEC_GSW_KQ") == "1"

    fp_rdna3 = tf.build_fingerprint(
        os_tag="linux",
        gpu_arch="gfx1100",
        model_quant=tf.normalize_quant_profile(model_name="glimmer15-q4"),
    )
    plan_rdna3 = autotune_flags.build_tuning_plan(fp_rdna3)
    env_rdna3 = {k: v for c in plan_rdna3["candidates"] for k, v in c["env"].items()}
    assert "STRATA_GLIMMER_BF16_MMVF" not in env_rdna3
    assert "STRATA_EXPDEC_MINB" not in env_rdna3
    assert "STRATA_EXPDEC_GSW_KQ" not in env_rdna3


def test_gpu_lock_guard_force_bypass_scratch_dir_and_interleaved(tmp_path: Path, monkeypatch, capsys):
    cfg = tmp_path / "cfg.json"
    srv = tmp_path / "server.py"
    cache = tmp_path / "cache"
    lock_file = tmp_path / "GPU-LOCK"
    cfg.write_text(json.dumps({"model_name": "qwen4-test", "env": {}}), encoding="utf-8")
    srv.write_text("", encoding="utf-8")
    lock_file.write_text("held by abrel\n", encoding="utf-8")

    monkeypatch.setenv("STRATA_GPU_LOCK", str(lock_file))
    monkeypatch.delenv("STRATA_AUTOTUNE_SCRATCH", raising=False)
    monkeypatch.setattr(autotune_flags, "_find_active_serve_processes", lambda: [])

    # Refuses --run when GPU-LOCK exists.
    rc_lock = autotune_flags.main([
        "--run", "--config", str(cfg), "--server-py", str(srv),
        "--gpu-arch", "gfx1030", "--cache-dir", str(cache),
    ])
    assert rc_lock == 2
    assert "GPU lock active" in capsys.readouterr().err

    # Also refuses when an active serve process is detected (even with no lock file).
    lock_file.unlink()
    monkeypatch.setattr(autotune_flags, "_find_active_serve_processes", lambda: [(4242, "python -m serve.server")])
    rc_proc = autotune_flags.main([
        "--run", "--config", str(cfg), "--server-py", str(srv),
        "--gpu-arch", "gfx1030", "--cache-dir", str(cache),
    ])
    assert rc_proc == 2
    assert "4242" in capsys.readouterr().err

    # --force bypasses GPU guard, uses cache_dir/scratch (not /tmp), and honors --interleaved.
    seen_log_dirs: list[Path] = []
    call_idx = 0

    def fake_probe(server_py, cfg_path, port, reps=2, *, log_dir=None, expected_output_sha256_16=""):
        nonlocal call_idx
        call_idx += 1
        assert log_dir is not None
        seen_log_dirs.append(Path(log_dir))
        return {
            "quality_ok": True,
            "output_sha256_16": "0123456789abcdef",
            "free_vram_mib": 4096.0,
            "warmup_ms": 200.0,
            "decode_tps": [100.0 + (call_idx % 2) * 0.1],
            "prefill_tps": [1500.0],
        }

    monkeypatch.setattr(autotune_flags, "_probe_server", fake_probe)
    rc_force = autotune_flags.main([
        "--run", "--force", "--interleaved", "--config", str(cfg), "--server-py", str(srv),
        "--gpu-arch", "gfx1030", "--cache-dir", str(cache),
    ])
    assert rc_force == 0
    captured = capsys.readouterr()
    assert "WARNING: --force specified" in captured.err
    assert seen_log_dirs
    expected_scratch = (cache / "scratch").resolve()
    for d in seen_log_dirs:
        assert d.resolve().is_relative_to(expected_scratch)
    # Also ensure _resolve_scratch_dir stays under cache_dir/scratch (not system tempdir).
    fake_cache = tmp_path / "custom-home-cache"
    assert autotune_flags._resolve_scratch_dir(fake_cache) == fake_cache / "scratch"
    saved_recs = autotune_flags.load_saved_records(cache)
    assert len(saved_recs) == 1
    trials = saved_recs[0]["trials"]
    assert len(trials) >= 2
    assert trials[0]["interleaved"] is True and trials[0]["order"] == ["baseline", "candidate"]
    assert trials[1]["interleaved"] is True and trials[1]["order"] == ["candidate", "baseline"]
    assert trials[0]["output_hash_match"] is True


def test_evaluate_trial_output_hash_match_and_tune_lock(tmp_path: Path):
    base = {"quality_ok": True, "free_vram_mib": 2048, "decode_tps": [100.0], "prefill_tps": [1000.0], "output_sha256_16": "aaaa1111bbbb2222"}
    cand_diff = {"quality_ok": True, "free_vram_mib": 2048, "decode_tps": [110.0], "prefill_tps": [1000.0], "output_sha256_16": "cccc3333dddd4444"}

    ok_loose, _, deltas_loose = autotune_flags.evaluate_trial(base, cand_diff, autotune_flags.SafetyPolicy())
    assert ok_loose and deltas_loose["output_hash_match"] == 0.0

    ok_strict, reason_strict, deltas_strict = autotune_flags.evaluate_trial(
        base, cand_diff, autotune_flags.SafetyPolicy(require_output_hash_match=True)
    )
    assert not ok_strict and "output hash mismatch" in reason_strict and deltas_strict["output_hash_match"] == 0.0

    if autotune_flags.fcntl is not None:
        with autotune_flags._TuneLock(tmp_path):
            with pytest.raises(RuntimeError, match="another autotune run holds"):
                with autotune_flags._TuneLock(tmp_path):
                    pass


def test_leaderboard_load_and_show_cli_ascii(capsys):
    lb = autotune_flags.load_leaderboard()
    assert lb["schema_version"] == 1
    buckets = {e["bucket"] for e in lb["entries"]}
    assert "gfx1030|linux|qwen4|q3" in buckets
    assert "gfx1030|linux|glimmer15|q4" in buckets
    assert "gfx1030|linux|inkling2|iq1" in buckets
    assert all(e["source"] == "verified-baseline" for e in lb["entries"])

    rc = autotune_flags.main(["--show-leaderboard"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "gfx1030|linux|qwen4|q3" in out
    assert "118.10" in out
    assert "2296.0" in out
    assert "47.50" in out
    assert "34.70" in out
    assert all(ord(ch) < 128 for ch in out)


def test_check_high_score_gates_and_buckets():
    lb = autotune_flags.load_leaderboard()

    # First entry in a new bucket qualifies as new record.
    fp_new = tf.build_fingerprint(
        os_tag="linux", gpu_arch="gfx1100",
        model_quant={"model_family": "qwen4", "quant_family": "q3"},
    )
    rec_first = {
        "fingerprint": fp_new,
        "winning_env": {"STRATA_EXPDEC": "1"},
        "best_metrics": {"quality_ok": True, "decode_tps": [140.0, 141.0], "prefill_tps": [2500.0]},
    }
    hs_first = autotune_flags.check_high_score(rec_first, lb)
    assert hs_first["qualified"] is True
    assert hs_first["is_first_in_bucket"] is True
    assert hs_first["is_new_record"] is True
    assert hs_first["bucket"] == "gfx1100|linux|qwen4|q3"

    # Beating existing RX 6800 qwen4|q3 record (118.1 tok/s).
    fp_6800 = tf.build_fingerprint(
        os_tag="linux", gpu_arch="gfx1030",
        model_quant={"model_family": "qwen4", "quant_family": "q3"},
    )
    rec_win = {
        "fingerprint": fp_6800,
        "winning_env": {"STRATA_EXPDEC": "1"},
        "best_metrics": {"quality_ok": True, "decode_tps": [125.0, 126.0, 124.0], "prefill_tps": [2350.0]},
    }
    hs_win = autotune_flags.check_high_score(rec_win, lb)
    assert hs_win["qualified"] is True
    assert hs_win["is_first_in_bucket"] is False
    assert hs_win["is_new_record"] is True
    assert hs_win["prev_decode_tps"] == pytest.approx(118.1)
    assert hs_win["decode_delta_pct"] > 5.0
    assert hs_win["prev_contributor"] == "abrel"

    # Not beating existing record.
    rec_low = {
        "fingerprint": fp_6800,
        "winning_env": {},
        "best_metrics": {"quality_ok": True, "decode_tps": [110.0], "prefill_tps": [2200.0]},
    }
    hs_low = autotune_flags.check_high_score(rec_low, lb)
    assert hs_low["qualified"] is True
    assert hs_low["is_new_record"] is False
    assert hs_low["decode_delta_pct"] < 0.0

    # quality_ok=False MUST disqualify even if TPS is huge.
    rec_badq = {
        "fingerprint": fp_6800,
        "winning_env": {},
        "best_metrics": {"quality_ok": False, "decode_tps": [999.0], "prefill_tps": [9999.0]},
    }
    hs_badq = autotune_flags.check_high_score(rec_badq, lb)
    assert hs_badq["qualified"] is False
    assert hs_badq["is_new_record"] is False
    assert "quality" in hs_badq["disqualify_reason"]

    # Hard-blocked env violation MUST disqualify.
    rec_blk = {
        "fingerprint": fp_6800,
        "winning_env": {"STRATA_FUSE_WAIT": "1"},
        "best_metrics": {"quality_ok": True, "decode_tps": [999.0], "prefill_tps": [9999.0]},
    }
    hs_blk = autotune_flags.check_high_score(rec_blk, lb)
    assert hs_blk["qualified"] is False
    assert hs_blk["is_new_record"] is False
    assert "STRATA_FUSE_WAIT" in hs_blk["disqualify_reason"]


def test_sanitized_contribution_bundle_and_cli(tmp_path: Path, capsys):
    import socket

    hostname = socket.gethostname()
    fp = tf.build_fingerprint(
        os_tag="windows", gpu_arch="gfx1030", gpu_name="AMD Radeon RX 6800",
        cu_count=30, vram_total_mib=16368, engine_sha="deadbeef1234",
        model_quant={"model_family": "qwen4", "geometry": "q4_lite", "quant_family": "q3", "pack_tag": "/home/secret/pack"},
    )
    rec = {
        "timestamp": "2026-12-23T23:00:00Z",
        "fingerprint": fp,
        "winning_env": {
            "STRATA_SH_STREAM": "0",
            "STRATA_EXPDEC_MINB": "2",
            "STRATA_BAD_PATH": "/home/alice/models/foo.gguf",
            "STRATA_BAD_WIN": "C:\\" + "Users\\alice\\model",
            "STRATA_BAD_SECRET": "sk-1234567890abcdef",
            "STRATA_FUSE_WAIT": "1",
            "STRATA_RDNA2_SDOT8_FQ4": "1",
            "STRATA_SH_STREAM_OK": "1",
            "OPENAI_API_KEY": "sk-secret9999999999",
            "HOME": "/home/alice",
        },
        "best_metrics": {
            "quality_ok": True,
            "decode_tps": [132.4],
            "prefill_tps": [2400.0],
            "output_sha256_16": "aabbccddeeff0011",
        },
    }
    lb = {"schema_version": 1, "entries": []}
    hs = autotune_flags.check_high_score(rec, lb)
    # Disqualified because STRATA_FUSE_WAIT is in winning_env, so strip for qualified export test too.
    assert hs["qualified"] is False
    rec["winning_env"].pop("STRATA_FUSE_WAIT")
    rec["winning_env"].pop("STRATA_RDNA2_SDOT8_FQ4")
    hs = autotune_flags.check_high_score(rec, lb)
    assert hs["qualified"] is True and hs["is_new_record"] is True

    out_dir = tmp_path / "contrib"
    jp, mp = autotune_flags.export_contribution_bundle(
        rec, hs, out_dir,
        contributor="alice_dev",
        notes=f"Ran on {hostname} from /home/alice/work with sk-abcdefgh123456",
    )
    assert jp.is_file() and mp.is_file()
    assert jp.name.startswith("contribution-gfx1030-windows-qwen4-q3-") and jp.suffix == ".json"
    assert mp.name.startswith("contribution-gfx1030-windows-qwen4-q3-") and mp.suffix == ".md"

    jtxt = jp.read_text(encoding="utf-8")
    mtxt = mp.read_text(encoding="utf-8")
    data = json.loads(jtxt)
    assert data["winning_env"] == {
        "STRATA_EXPDEC_MINB": "2",
        "STRATA_SH_STREAM": "0",
        "STRATA_SH_STREAM_OK": "1",
    }
    for forbidden in ("/home/alice", "/home/secret", "C:\\" + "Users\\alice", "sk-1234567890abcdef", "sk-abcdefgh123456", "OPENAI_API_KEY", "STRATA_FUSE_WAIT"):
        assert forbidden not in jtxt
        assert forbidden not in mtxt
    if len(hostname) >= 3:
        assert hostname.lower() not in jtxt.lower()
    assert "No network calls" in mtxt or "never pushes commits" in mtxt

    # Standalone --contribute CLI works with 0 GPU.
    cache = tmp_path / "cache"
    autotune_flags.save_record_atomic(rec, cache)
    rc = autotune_flags.main([
        "--export-contribution", str(tmp_path / "cli_contrib"),
        "--cache-dir", str(cache),
        "--contributor", "cli_user",
        "--leaderboard", str(tmp_path / "empty_lb.json"),
    ])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert Path(res["json"]).is_file() and Path(res["markdown"]).is_file()


def test_interactive_flow_progress_apply_highscore_and_nontty(tmp_path: Path, monkeypatch, capsys):
    cfg = tmp_path / "serve.json"
    srv = tmp_path / "server.py"
    cache = tmp_path / "cache"
    lb_path = tmp_path / "lb.json"
    orig_cfg = {"model_name": "qwen4-35b-a3b-q4lite", "args": ["--pack", "pack-gsq3xxs"], "env": {"KEEP_ME": "1"}}
    cfg.write_text(json.dumps(orig_cfg, indent=2), encoding="utf-8")
    srv.write_text("", encoding="utf-8")
    lb_path.write_text(
        json.dumps({
            "schema_version": 1,
            "entries": [{
                "bucket": "gfx1030|linux|qwen4|q3",
                "decode_tps": 118.1,
                "prefill_tps": 2296.0,
                "contributor": "abrel",
                "source": "verified-baseline",
            }],
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(autotune_flags, "check_gpu_busy", lambda *a, **k: [])

    # Pure-ASCII check on progress & high-score renderers.
    prog = autotune_flags.render_tune_progress_ascii("TRIALS", 2, 4, "Testing qfuse_on", detail="STRATA_QFUSE=1", best_tg=125.0, record_tg=118.1, elapsed_s=3.2)
    assert "[TRIALS]" in prog and "[##########----------]" in prog and all(ord(c) < 128 for c in prog)

    # Non-TTY without --yes never blocks and returns plan only.
    class _FakeStdin:
        def isatty(self):
            return False

    monkeypatch.setattr(autotune_flags.sys, "stdin", _FakeStdin())
    rc_nt = autotune_flags.main([
        "--interactive", "--config", str(cfg), "--server-py", str(srv),
        "--gpu-arch", "gfx1030", "--geometry", "q4_lite",
        "--cache-dir", str(cache), "--leaderboard", str(lb_path),
    ])
    assert rc_nt == 0
    cap_nt = capsys.readouterr()
    assert json.loads(cap_nt.out)["candidates"]
    assert "non-TTY detected" in cap_nt.err

    # Interactive pick candidates -> run -> apply -> high-score banner -> export contribution.
    probe_calls: list[dict] = []

    def fake_probe(server_py, cfg_path, port, reps=2, *, log_dir=None, expected_output_sha256_16=""):
        loaded = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        probe_calls.append(loaded["env"])
        is_baseline = len(probe_calls) == 1
        return {
            "quality_ok": True,
            "output_sha256_16": "1122334455667788",
            "free_vram_mib": 4096.0,
            "warmup_ms": 200.0,
            "decode_tps": [118.0] if is_baseline else [128.5, 129.0],
            "prefill_tps": [2300.0] if is_baseline else [2350.0],
        }

    monkeypatch.setattr(autotune_flags, "_probe_server", fake_probe)
    answers = iter(["2", "1", "y", "y", "pilot_user"])
    rc_i = autotune_flags.main(
        [
            "--interactive", "--config", str(cfg), "--server-py", str(srv),
            "--gpu-arch", "gfx1030", "--geometry", "q4_lite",
            "--cache-dir", str(cache), "--leaderboard", str(lb_path),
        ],
        input_fn=lambda prompt: next(answers),
    )
    assert rc_i == 0
    cap = capsys.readouterr()
    out_json = json.loads(cap.out)
    assert out_json["trials"] == 1
    assert out_json["highscore"]["is_new_record"] is True
    assert out_json["highscore"]["qualified"] is True
    assert "NEW" not in cap.err or "N E W   H I G H   S C O R E" in cap.err
    assert "N E W   H I G H   S C O R E" in cap.err
    assert "[ACCEPT]" in cap.err
    assert "[TRIALS]" in cap.err and "[SUMMARY]" in cap.err
    assert all(ord(c) < 128 for c in cap.err)
    assert len(probe_calls) == 2

    # Config was updated with winning_env and backup exists.
    updated_cfg = json.loads(cfg.read_text(encoding="utf-8"))
    assert updated_cfg["env"]["KEEP_ME"] == "1"
    assert len(updated_cfg["env"]) >= 2
    assert list(tmp_path.glob("serve.json.bak-autotune-*"))

    # Contribution bundle written under cache_dir/contributions.
    contrib_files = list((cache / "contributions").glob("contribution-*.json"))
    assert len(contrib_files) == 1
    assert json.loads(contrib_files[0].read_text(encoding="utf-8"))["contributor"] == "pilot_user"

    # --interactive --yes runs non-interactively without invoking input_fn.
    def fail_input(_prompt):
        raise AssertionError("input_fn must not be called with --yes")

    probe_calls.clear()
    rc_yes = autotune_flags.main(
        [
            "--interactive", "--yes", "--config", str(cfg), "--server-py", str(srv),
            "--gpu-arch", "gfx1030", "--geometry", "q4_lite",
            "--cache-dir", str(cache), "--leaderboard", str(lb_path),
        ],
        input_fn=fail_input,
    )
    assert rc_yes == 0
    cap_yes = capsys.readouterr()
    assert json.loads(cap_yes.out)["trials"] >= 2
    assert "N E W   H I G H   S C O R E" in cap_yes.err
