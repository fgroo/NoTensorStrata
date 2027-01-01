// One-screen environment and portable-folder health check using the shared sensors module.
// Mirrors terminal/strata_control/doctor.py and doctor_cli.py using pure sysfs/procfs reads.
// Atlas contract: every check carries a severity; `--fix` heals what is healable (missing
// config.json, missing directories); exit code 0 = all ok, 1 = warnings only, 2 = any FAIL.
use crate::config::{self, Config};
use crate::json::Json;
use crate::proc;
use crate::sensors;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sev {
    Ok,
    Warn,
    Fail,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub name: &'static str,
    pub sev: Sev,
    pub detail: String,
    /// Set when `--fix` can heal this check; the message says what was done.
    pub fixed: Option<String>,
}

impl Check {
    fn ok(name: &'static str, detail: String) -> Self {
        Check { name, sev: Sev::Ok, detail, fixed: None }
    }
    fn fail(name: &'static str, detail: String) -> Self {
        Check { name, sev: Sev::Fail, detail, fixed: None }
    }
    fn warn(name: &'static str, detail: String) -> Self {
        Check { name, sev: Sev::Warn, detail, fixed: None }
    }
}

/// Aggregate severity for the exit-code contract.
pub fn worst(checks: &[Check]) -> Sev {
    checks
        .iter()
        .map(|c| c.sev)
        .max_by_key(|s| match s {
            Sev::Ok => 0,
            Sev::Warn => 1,
            Sev::Fail => 2,
        })
        .unwrap_or(Sev::Ok)
}

pub fn run_doctor(root: &Path, cfg: Option<&Config>, fix: bool) -> Vec<Check> {
    let mut checks = Vec::new();
    let is_win = cfg!(windows);
    let snap = sensors::collect(root);

    checks.push(Check::ok("portable_root", root.display().to_string()));
    let cfg_path = root.join("config.json");
    if cfg_path.is_file() {
        checks.push(Check::ok("config.json", "present".into()));
    } else if fix {
        let healed = Config::default()
            .save_atomic(&cfg_path)
            .map(|_| format!("wrote default {} (re-run doctor to verify)", cfg_path.display()))
            .map_err(|e| e.to_string());
        checks.push(match healed {
            Ok(msg) => Check { name: "config.json", sev: Sev::Ok, detail: "was missing".into(), fixed: Some(msg) },
            Err(e) => Check::fail("config.json", format!("missing and fix failed: {}", e)),
        });
    } else {
        checks.push(Check {
            name: "config.json",
            sev: Sev::Warn,
            detail: "missing (healable: run `notstrata doctor --fix`)".into(),
            fixed: None,
        });
    }
    let engines_dir = root.join("engines");
    let eng_count = std::fs::read_dir(&engines_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
                .count()
        })
        .unwrap_or(0);
    if eng_count > 0 {
        checks.push(Check::ok("engines/", format!("{} files", eng_count)));
    } else if fix {
        let healed = std::fs::create_dir_all(&engines_dir)
            .map(|_| "created engines/ (drop strata-* binaries in; `notstrata models` scans models/)".to_string())
            .map_err(|e| e.to_string());
        checks.push(match healed {
            Ok(msg) => Check { name: "engines/", sev: Sev::Ok, detail: "was missing".into(), fixed: Some(msg) },
            Err(e) => Check::fail("engines/", format!("missing and fix failed: {}", e)),
        });
    } else {
        checks.push(Check {
            name: "engines/",
            sev: Sev::Fail,
            detail: "missing or empty (healable: `notstrata doctor --fix` creates it)".into(),
            fixed: None,
        });
    }
    checks.push(if snap.rocm.present && snap.rocm.has_hip && snap.rocm.has_rocblas {
        Check::ok(
            "rocm/",
            format!(
                "hip={} rocblas={} ({}) tables={}",
                snap.rocm.has_hip,
                snap.rocm.has_rocblas,
                snap.rocm.rocblas_name.as_deref().unwrap_or("missing"),
                snap.rocm.has_tables
            ),
        )
    } else {
        Check::fail("rocm/", "missing (place the hermetic TheRock runtime in rocm/)".into())
    });
    if snap.host.mem_avail_mib == 0 || snap.host.mem_avail_mib >= 1536 {
        checks.push(Check::ok(
            "host_ram",
            format!(
                "avail {} / {} MiB, swap free {} MiB, hugepages {}/{}",
                snap.host.mem_avail_mib,
                snap.host.mem_total_mib,
                snap.host.swap_free_mib,
                snap.host.hugepages_free,
                snap.host.hugepages_total
            ),
        ));
    } else {
        checks.push(Check::warn(
            "host_ram",
            format!("avail only {} MiB (>= 1536 recommended)", snap.host.mem_avail_mib),
        ));
    }
    if let Some(c) = cfg {
        let pol = c.validate();
        checks.push(match pol {
            Ok(()) => Check::ok(
                "policy",
                format!(
                    "preset={} reserve={} MiB ple_io={} (NVMe-only) kv={}",
                    c.preset, c.vram_reserve_mib, c.ple_io, c.kv
                ),
            ),
            Err(e) => Check::fail("policy", e),
        });
        let mdir = config::resolve_rel(root, &c.models_dir);
        checks.push(if mdir.is_dir() {
            Check::ok("models_dir", mdir.display().to_string())
        } else if fix {
            match std::fs::create_dir_all(&mdir) {
                Ok(()) => Check {
                    name: "models_dir",
                    sev: Sev::Ok,
                    detail: "was missing".into(),
                    fixed: Some(format!("created {}", mdir.display())),
                },
                Err(e) => Check::fail("models_dir", format!("missing and fix failed: {}", e)),
            }
        } else {
            Check {
                name: "models_dir",
                sev: Sev::Warn,
                detail: format!("{} missing (healable: --fix)", mdir.display()),
                fixed: None,
            }
        });
        if let Some(m) = c.models.get(&c.active_model) {
            let epath = config::engine_exe_path(root, &m.engine, is_win);
            checks.push(if epath.is_file() {
                Check::ok("active_engine", epath.display().to_string())
            } else {
                Check::warn(
                    "active_engine",
                    format!("{} missing (NOTENSOR_QWEN4_ENGINE can point at a build tree)", epath.display()),
                )
            });
        }
    }
    let pid_detail = match proc::read_pid(root) {
        Some(pid) if proc::is_alive(pid) => format!("running PID {}", pid),
        Some(pid) => format!("stale pidfile ({})", pid),
        None => "idle".into(),
    };
    checks.push(Check::ok("engine_pid", pid_detail));

    if std::env::var("NOTSTRATA_NO_GPU").ok().as_deref() == Some("1") {
        checks.push(Check::ok("gpu", "skipped (NOTSTRATA_NO_GPU=1 — hardware busy)".into()));
    } else if snap.gpus.is_empty() {
        checks.push(Check::fail("gpu", "no AMD sysfs GPU found under /sys/class/drm".into()));
    } else {
        for g in &snap.gpus {
            let vram = match (g.vram_used_bytes, g.vram_total_bytes) {
                (Some(u), Some(t)) => format!("{}/{} MiB", u >> 20, t >> 20),
                _ => "n/a".into(),
            };
            let temp = g
                .temp_edge_c
                .map(|t| format!("{:.0}C", t))
                .unwrap_or_else(|| "n/a".into());
            let pcie = match (g.pcie_gen, g.pcie_width) {
                (Some(gen), Some(w)) => format!("PCIe Gen{} x{} ({})", gen, w, g.pcie_path),
                _ => "PCIe n/a".into(),
            };
            checks.push(Check::ok(
                "gpu",
                format!("{} {} VRAM {} edge {} {}", g.card, g.name, vram, temp, pcie),
            ));
        }
    }
    checks
}

pub fn checks_to_json(checks: &[Check]) -> Json {
    Json::Arr(
        checks
            .iter()
            .map(|c| {
                let mut o = BTreeMap::new();
                o.insert("name".into(), Json::Str(c.name.to_string()));
                o.insert(
                    "sev".into(),
                    Json::Str(match c.sev {
                        Sev::Ok => "ok".into(),
                        Sev::Warn => "warn".into(),
                        Sev::Fail => "fail".into(),
                    }),
                );
                o.insert("detail".into(), Json::Str(c.detail.clone()));
                if let Some(f) = &c.fixed {
                    o.insert("fixed".into(), Json::Str(f.clone()));
                }
                Json::Obj(o)
            })
            .collect(),
    )
}
