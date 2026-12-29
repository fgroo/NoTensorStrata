"""Unit tests for backup-safe config migration (`strata_control.config_migrate`)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

from strata_control import config_migrate as cm
from strata_control import doctor_cli, q4_setup, setup_cli


def _make_hip_dir(tmp_path: Path) -> Path:
    hip = tmp_path / "terminal" / "tools" / "hip"
    hip.mkdir(parents=True)
    (hip / "gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-q4lite.txt").write_text(
        "STRATA_ROCBLAS_TUNING_V2 gfx1030 5.10.0.cd3e9b12c61-dirty os=linux lib=5b94a883ea0a6069 mp=30\n",
        encoding="utf-8",
    )
    (hip / "gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-windows-q4lite.txt").write_text(
        "STRATA_ROCBLAS_TUNING_V2 gfx1030 5.10.0.cd3e9b12c61-dirty os=windows lib=1b5926c5e7aaf848 mp=30\n",
        encoding="utf-8",
    )
    (hip / "gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty.txt").write_text(
        "STRATA_ROCBLAS_TUNING_V2 gfx1030 5.10.0.cd3e9b12c61-dirty os=linux lib=5b94a883ea0a6069 mp=30\n",
        encoding="utf-8",
    )
    return hip


def test_q40_setup_migration_is_idempotent_and_backs_up(tmp_path: Path):
    hip = _make_hip_dir(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    cfg_path = state / "q40-setup.json"
    cfg_path.write_text(
        json.dumps(
            {
                "quant_tag": "gsq3xxs",
                "context": 262144,
                "reserve_mib": 2048,
                "kv_format": "fp16",
                "kv_resident": 0,
                "env": {
                    "STRATA_ROCBLAS_TUNING": "/other/checkout/terminal/tools/hip/gfx1030-rocblas-5.8.0-q4lite.txt",
                    "NOTENSOR_ROCM_FALLBACK": "1",
                    "STRATA_SH_STREAM": "1",
                },
                "hardware": {"gpu_arch": "gfx1030", "gpu_family": "rdna2"},
            }
        ),
        encoding="utf-8",
    )

    # Check mode makes no changes and writes no backup
    check_reps = cm.migrate_paths([cfg_path], tools_hip_dir=hip, apply=False, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="linux")
    assert len(check_reps) == 1
    assert not check_reps[0].applied
    assert check_reps[0].backup_path is None
    fields = {c.field for c in check_reps[0].changes}
    assert "schema_version" in fields
    assert "vision" in fields
    assert "env.NOTENSOR_ROCM_FALLBACK" in fields
    assert "env.STRATA_ROCBLAS_TUNING" in fields
    # Intentional fp16 / kv_resident=0 are recommended, not clobbered
    rec_fields = {c.field for c in check_reps[0].recommendations}
    assert "kv_format" in rec_fields
    assert "kv_resident" in rec_fields
    assert not list(state.glob("*.bak*"))

    # Apply mode creates backup and updates atomically
    apply_reps = cm.migrate_paths([cfg_path], tools_hip_dir=hip, apply=True, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="linux")
    assert apply_reps[0].applied
    assert apply_reps[0].backup_path and Path(apply_reps[0].backup_path).is_file()
    updated = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert updated["schema_version"] == cm.SCHEMA_VERSION
    assert updated["vision"] == "gpu"
    assert updated["kv_format"] == "fp16"  # preserved without --apply-recommended
    assert updated["kv_resident"] == 0
    assert "NOTENSOR_ROCM_FALLBACK" not in updated["env"]
    assert updated["env"]["STRATA_SH_STREAM"] == "1"  # Linux keeps 1
    assert updated["env"]["STRATA_ROCBLAS_TUNING"].endswith("gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-q4lite.txt")

    # Second apply is a strict no-op (no new backup)
    baks_before = list(state.glob("*.bak*"))
    rep2 = cm.migrate_paths([cfg_path], tools_hip_dir=hip, apply=True, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="linux")
    assert not rep2[0].changes
    assert not rep2[0].applied
    assert list(state.glob("*.bak*")) == baks_before

    # Explicit --apply-recommended promotes fp16 -> nvfp4 and kv_resident -> 32768
    rep3 = cm.migrate_paths(
        [cfg_path], tools_hip_dir=hip, apply=True, apply_recommended=True, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="linux"
    )
    assert rep3[0].applied
    promoted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert promoted["kv_format"] == "nvfp4"
    assert promoted["kv_resident"] == 32768


def test_windows_sh_stream_and_hsa_override_migration(tmp_path: Path):
    hip = _make_hip_dir(tmp_path)
    cfg = tmp_path / "q40-setup.json"
    cfg.write_text(
        json.dumps(
            {
                "context": 262144,
                "reserve_mib": 2048,
                "env": {
                    "STRATA_SH_STREAM": "1",
                    "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
                },
                "hardware": {"gpu_arch": "gfx1031", "gpu_family": "rdna2"},
            }
        ),
        encoding="utf-8",
    )
    cm.migrate_paths([cfg], tools_hip_dir=hip, apply=True, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="windows")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["env"]["STRATA_SH_STREAM"] == "0"
    assert "HSA_OVERRIDE_GFX_VERSION" not in data["env"]
    assert data["kv_format"] == "nvfp4"
    assert data["kv_resident"] == 32768
    assert data["vision"] == "gpu"


def test_serve_config_migration_elastic_lib_dirs_and_inkling(tmp_path: Path):
    hip = _make_hip_dir(tmp_path)
    q4_srv = tmp_path / "q4.json"
    q4_srv.write_text(
        json.dumps(
            {
                "exe": "qwen4_lite/strata",
                "model_name": "qwen4-35b-a3b",
                "args": ["--max-context", "262144"],
                "lib_dirs": ["/opt/rocm/lib", "/custom/lib"],
                "vision": {"elastic": True, "elastic_mib": 1024},
                "env": {"STRATA_ROCBLAS_TUNING": str(hip / "gfx1030-rocblas-5.8.0-q4lite.txt")},
            }
        ),
        encoding="utf-8",
    )
    ink_srv = tmp_path / "ink.json"
    ink_srv.write_text(
        json.dumps(
            {
                "exe": "./qwen38-flash-next/strata",
                "model_name": "inkling-2-mini",
                "args": ["--max-context", "65536"],
                "lib_dirs": ["/opt/rocm/lib/"],
                "vram_elastic": True,
            }
        ),
        encoding="utf-8",
    )
    reps = cm.migrate_paths([q4_srv, ink_srv], tools_hip_dir=hip, apply=True, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="linux")
    assert all(r.applied for r in reps)
    q4_out = json.loads(q4_srv.read_text(encoding="utf-8"))
    assert q4_out["lib_dirs"] == ["/custom/lib"]
    assert q4_out["vision"]["elastic_mib"] == 1344
    assert q4_out["env"]["STRATA_ROCBLAS_TUNING"].endswith("5.10.0.cd3e9b12c61-dirty-q4lite.txt")
    # Recommendations surfaced for missing --kv / --kv-resident
    assert {r.field for r in reps[0].recommendations} == {"args.--kv", "args.--kv-resident"}

    ink_out = json.loads(ink_srv.read_text(encoding="utf-8"))
    assert ink_out["lib_dirs"] == []
    assert "vram_elastic" not in ink_out


def test_cli_check_exit_codes_and_json_output(tmp_path: Path, capsys):
    hip = _make_hip_dir(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    cfg = state / "q38-setup.json"
    cfg.write_text(json.dumps({"model": "q38", "context": 140000}), encoding="utf-8")

    with mock.patch("strata_control.therock.discover_therock", return_value=None):
        rc = cm.main(["--state-dir", str(state), "--tools-hip-dir", str(hip), "--check", "--json"])
        assert rc == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["pending"] >= 2

        rc2 = cm.main(["--state-dir", str(state), "--tools-hip-dir", str(hip), "--apply"])
        assert rc2 == 0
        capsys.readouterr()

        rc3 = cm.main(["--state-dir", str(state), "--tools-hip-dir", str(hip), "--check"])
        assert rc3 == 0


def test_doctor_reports_pending_migrations_and_stale_shims(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NOTENSOR_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    state = tmp_path / "state"
    state.mkdir()
    (state / "q40-setup.json").write_text(json.dumps({"quant_tag": "gsq3xxs", "context": 262144}), encoding="utf-8")
    dead_shim = tmp_path / "home" / ".local" / "bin" / "notstrata"
    dead_shim.parent.mkdir(parents=True)
    dead_shim.write_text('#!/bin/sh\nexec "/nonexistent/notstrata" "$@"\n', encoding="utf-8")

    hip = _make_hip_dir(tmp_path)
    term = tmp_path / "terminal"
    repo = tmp_path
    with mock.patch("strata_control.therock.discover_therock", return_value=None), \
         mock.patch("strata_control.rocm_check.inspect_rocm", return_value={"runtime_ok": True, "build_ok": True, "missing_runtime": [], "missing_build": [], "distro_family": "arch", "install_hint_build": ""}):
        lines, next_cmds, _ = doctor_cli._check_shared_runtime(repo, term)
    text = "\n".join(lines)
    assert "config migration:" in text
    assert "notstrata migrate --apply" in text
    assert "missing path" in text
    assert "notstrata migrate --apply" in next_cmds


def test_detect_rocblas_version_prefers_therock():
    fake = mock.Mock(rocblas_version="5.10.0.cd3e9b12c61-dirty")
    with mock.patch("strata_control.therock.discover_therock", return_value=fake):
        assert q4_setup._detect_rocblas_version() == "5.10.0.cd3e9b12c61-dirty"


def test_setup_cli_q38_writes_schema_v2_and_vision_default(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NOTENSOR_STATE_DIR", str(tmp_path / "state"))
    save_file = tmp_path / "state" / "q38-setup.json"
    with mock.patch.object(setup_cli, "install_path_wrapper", return_value=""):
        rc = setup_cli.main(["q38", "--models", str(tmp_path), "--save", str(save_file)])
    assert rc == 0
    saved = json.loads(save_file.read_text(encoding="utf-8"))
    assert saved["schema_version"] == cm.SCHEMA_VERSION
    assert saved["vision"] == "gpu"


def test_system_rocm_fallback_migrates_stale_table_to_dir_auto(tmp_path: Path):
    hip = _make_hip_dir(tmp_path)
    cfg = tmp_path / "q40-setup.json"
    cfg.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "env": {"STRATA_ROCBLAS_TUNING": "/other/tree/terminal/tools/hip/gfx1030-rocblas-5.8.0-q4lite.txt"},
                "hardware": {"gpu_arch": "gfx1030", "gpu_family": "rdna2"},
            }
        ),
        encoding="utf-8",
    )
    sys_rocm = mock.Mock(kind="system-rocm", rocblas_version="5.8.0")
    with mock.patch("strata_control.therock.discover_therock", return_value=sys_rocm):
        reps = cm.migrate_paths([cfg], tools_hip_dir=hip, apply=True, os_tag="linux")
    assert reps[0].applied
    updated = json.loads(cfg.read_text(encoding="utf-8"))
    assert updated["env"]["STRATA_ROCBLAS_TUNING"] == str(hip.resolve())

    # Active therock-tree dist resolves directly to the matching V2 table
    cfg2 = tmp_path / "q40-setup-tr.json"
    cfg2.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "env": {"STRATA_ROCBLAS_TUNING": "/other/tree/terminal/tools/hip/gfx1030-rocblas-5.8.0-q4lite.txt"},
                "hardware": {"gpu_arch": "gfx1030", "gpu_family": "rdna2"},
            }
        ),
        encoding="utf-8",
    )
    tr_stack = mock.Mock(kind="therock-tree", rocblas_version="5.10.0.cd3e9b12c61-dirty")
    with mock.patch("strata_control.therock.discover_therock", return_value=tr_stack):
        reps2 = cm.migrate_paths([cfg2], tools_hip_dir=hip, apply=True, os_tag="linux")
    assert reps2[0].applied
    updated2 = json.loads(cfg2.read_text(encoding="utf-8"))
    assert updated2["env"]["STRATA_ROCBLAS_TUNING"].endswith("gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-q4lite.txt")



def test_qwen4_expdec_env_migration(tmp_path: Path) -> None:
    cfg = tmp_path / "strata-qwen4.json"
    cfg.write_text(
        json.dumps(
            {
                "exe": "qwen4_lite/strata",
                "model_name": "qwen4-35b-a3b",
                "args": [],
                "env": {
                    "STRATA_EXPDEC": "1",
                    "STRATA_EXPDEC_MINB": "4",
                },
            }
        ),
        encoding="utf-8",
    )
    report, updated = cm.plan_file_migration(cfg, tools_hip_dir=tmp_path)
    assert updated is not None
    assert updated["env"]["STRATA_EXPDEC_MINB"] == "2"
    assert updated["env"]["STRATA_EXPDEC_GSW_KQ"] == "1"
    keys = {c.field for c in report.changes}
    assert "env.STRATA_EXPDEC_MINB" in keys
    assert "env.STRATA_EXPDEC_GSW_KQ" in keys

    # GSW_KQ=0 also migrates to 1 when EXPDEC=1
    cfg2 = tmp_path / "strata-qwen4-gsw0.json"
    cfg2.write_text(
        json.dumps(
            {
                "exe": "qwen4_lite/strata",
                "model_name": "qwen4-35b-a3b",
                "args": [],
                "env": {
                    "STRATA_EXPDEC": "1",
                    "STRATA_EXPDEC_MINB": "2",
                    "STRATA_EXPDEC_GSW_KQ": "0",
                },
            }
        ),
        encoding="utf-8",
    )
    _, updated2 = cm.plan_file_migration(cfg2, tools_hip_dir=tmp_path)
    assert updated2 is not None
    assert updated2["env"]["STRATA_EXPDEC_GSW_KQ"] == "1"

    # EXPDEC=0 must NOT force GSW_KQ=1
    cfg3 = tmp_path / "strata-qwen4-off.json"
    cfg3.write_text(
        json.dumps(
            {
                "exe": "qwen4_lite/strata",
                "model_name": "qwen4-35b-a3b",
                "args": [],
                "env": {
                    "STRATA_EXPDEC": "0",
                    "STRATA_EXPDEC_MINB": "2",
                },
            }
        ),
        encoding="utf-8",
    )
    report3, _ = cm.plan_file_migration(cfg3, tools_hip_dir=tmp_path)
    assert "env.STRATA_EXPDEC_GSW_KQ" not in {c.field for c in report3.changes}


def test_archive_stale_autotune_profiles(tmp_path: Path) -> None:
    at_dir = tmp_path / "autotune"
    at_dir.mkdir()
    stale_rb = at_dir / "old_rb.json"
    stale_sha = at_dir / "old_sha.json"
    good = at_dir / "good.json"
    stale_rb.write_text(
        json.dumps({"fingerprint": {"software": {"rocblas_hash": "aaaa1111", "engine_sha": "deadbeef"}}}),
        encoding="utf-8",
    )
    stale_sha.write_text(
        json.dumps({"fingerprint": {"software": {"rocblas_hash": "cd3e9b1", "engine_sha": "11112222"}}}),
        encoding="utf-8",
    )
    good.write_text(
        json.dumps({"fingerprint": {"software": {"rocblas_hash": "cd3e9b1234", "engine_sha": "deadbeef00"}}}),
        encoding="utf-8",
    )

    # Dry-run reports 2 changes without moving anything
    dry = cm.archive_stale_autotune_profiles(
        tmp_path, current_rocblas_hash="cd3e9b1", current_engine_sha="deadbeef", apply=False
    )
    assert len(dry) == 2
    assert stale_rb.exists() and stale_sha.exists() and good.exists()

    # Apply moves mismatched profiles into autotune/archive/ and preserves matching
    applied = cm.archive_stale_autotune_profiles(
        tmp_path, current_rocblas_hash="cd3e9b1", current_engine_sha="deadbeef", apply=True
    )
    assert len(applied) == 2
    assert not stale_rb.exists()
    assert not stale_sha.exists()
    assert (at_dir / "archive" / "old_rb.json").exists()
    assert (at_dir / "archive" / "old_sha.json").exists()
    assert good.exists()

    # Collision-safe archive (never overwrites existing archived file)
    stale_rb.write_text(json.dumps({"rocblas_hash": "bbbb2222"}), encoding="utf-8")
    cm.archive_stale_autotune_profiles(tmp_path, current_rocblas_hash="cd3e9b1", apply=True)
    assert not stale_rb.exists()
    archived_rb = list((at_dir / "archive").glob("old_rb*.json"))
    assert len(archived_rb) == 2


def test_nemochonk_serve_migrates_stale_tuning_and_adds_hhs_without_touching_kv(tmp_path: Path):
    hip = _make_hip_dir(tmp_path)
    (hip / "gfx1030-rocblas-5.10.0.cd3e9b12c61-dirty-nemochonk.txt").write_text(
        "# tuned-on: 76a286461816ba05\n"
        "STRATA_ROCBLAS_TUNING_V2 gfx1030 5.10.0.cd3e9b12c61-dirty os=linux lib=76a286461816ba05 mp=30\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "serve-nemochonk.json"
    cfg.write_text(
        json.dumps({
            "family": "nemochonk",
            "arch": "nemochonk",
            "backend": "hip",
            "args": [],
            "lib_dirs": ["/opt/rocm/lib"],
            "env": {
                "NCX_KV_TYPE": "q4_0",
                "STRATA_ROCBLAS_TUNING": "/other/checkout/terminal/tools/hip/gfx1030-rocblas-5.8.0-nemochonk.txt",
            },
        }),
        encoding="utf-8",
    )
    rep, updated = cm.plan_file_migration(
        cfg, tools_hip_dir=hip, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="linux",
    )
    assert updated is not None
    assert updated["env"]["NCX_KV_TYPE"] == "q4_0"
    assert updated["env"]["STRATA_NEMOCHONK_RDNA2_HHS"] == "1"
    assert "NCX_RDNA2_HHS" not in updated["env"]
    assert updated["env"]["STRATA_ROCBLAS_TUNING"].endswith("5.10.0.cd3e9b12c61-dirty-nemochonk.txt")
    assert updated["lib_dirs"] == []


def test_nemochonk_rdna2_hhs_preserves_explicit_opt_out(tmp_path: Path) -> None:
    hip = _make_hip_dir(tmp_path)
    for idx, (existing_key, existing_val) in enumerate(
        [("NCX_RDNA2_HHS", "0"), ("STRATA_NEMOCHONK_RDNA2_HHS", "0")]
    ):
        cfg = tmp_path / f"serve-nemochonk-{idx}.json"
        cfg.write_text(
            json.dumps({
                "family": "nemochonk",
                "arch": "nemochonk",
                "backend": "hip",
                "args": [],
                "lib_dirs": [],
                "env": {
                    "NCX_KV_TYPE": "q4_0",
                    existing_key: existing_val,
                },
            }),
            encoding="utf-8",
        )
        rep, updated = cm.plan_file_migration(
            cfg, tools_hip_dir=hip, rocblas_version="5.10.0.cd3e9b12c61-dirty", os_tag="linux",
        )
        assert not any("RDNA2_HHS" in ch.field for ch in rep.changes)
        if updated is not None:
            assert updated["env"].get(existing_key) == existing_val
            if existing_key == "NCX_RDNA2_HHS":
                assert "STRATA_NEMOCHONK_RDNA2_HHS" not in updated["env"]
