import json
import tempfile
import unittest
from pathlib import Path

from strata_control import windows_wddm_doctor as wd


class TestWindowsWddmDoctor(unittest.TestCase):
    def test_clean_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            rep = wd.audit_windows_wddm(
                reg_get=lambda h, s, v: None,
                path_finder=lambda: [],
                state_dir=Path(td),
                env={},
                memory_get=lambda: {"commit_limit_bytes": 96 * 1024**3},
            )
            self.assertEqual({c["status"] for c in rep["checks"]}, {"ok"})
            self.assertIn("No WDDM/error-719 hazards", "\n".join(wd.format_windows_wddm_lines(rep)))

    def test_detects_all_hazards(self):
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            (sd / "logs").mkdir()
            (sd / "logs" / "serve.log").write_text(
                "HIP error 719 unspecified launch failure\nrocBLAS HHS table unavailable\n",
                encoding="utf-8",
            )
            bad_cfg = {
                "identity": {"family": "glimmer15"},
                "paths": {"model": "D:/models/fq4-hybrid/target-hybrid.fq4.json"},
                "context": {"vram_reserve_mib": 512},
                "arch_options": {"parallel": 2},
                "env": {
                    "STRATA_SH_STREAM": "1",
                    "STRATA_VERIFY_ASYNC_LAUNCH": "1",
                    "STRATA_ARENA_PIN_GIB": "11",
                    "STRATA_PREFILL_AUTO_MAX": "8192",
                },
            }
            (sd / "glimmer.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
            rep = wd.audit_windows_wddm(
                reg_get=lambda h, s, v: 1 if v == "TdrDelay" else None,
                path_finder=lambda: ["C:\\Windows\\System32\\amdhip64_7.dll", "D:\\rocm\\bin\\amdhip64_7.dll"],
                state_dir=sd,
                env={"STRATA_ROCBLAS_TUNING": "G:\\tables\\foo-inkling.txt"},
                memory_get=lambda: {"commit_limit_bytes": 68 * 1024**3},
            )
            ids = {c["id"] for c in rep["checks"] if c["status"] == "warn"}
            for expected in (
                "wddm_tdr",
                "wddm_amdhip_dll",
                "wddm_sh_stream",
                "wddm_verify_async",
                "wddm_pin_cap",
                "wddm_vram_reserve",
                "wddm_glimmer_fq4",
                "wddm_prefill_chunk",
                "wddm_tuning_env",
                "wddm_log_error_719",
                "wddm_log_table_unavailable",
            ):
                self.assertIn(expected, ids)


if __name__ == "__main__":
    unittest.main()
