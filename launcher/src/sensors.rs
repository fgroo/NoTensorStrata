// Hardware & runtime sensors mirroring terminal/serve/telemetry.py (_Amd) and ui_actions.py.
// Pure sysfs / procfs / filesystem reads — zero ROCm library calls, safe even while the GPU is busy.
use crate::json::Json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct CpuRam {
    pub cpu_model: String,
    pub cores: u64,
    pub mem_total_mib: u64,
    pub mem_avail_mib: u64,
    pub swap_total_mib: u64,
    pub swap_free_mib: u64,
    pub hugepages_total: u64,
    pub hugepages_free: u64,
    pub hugepage_kb: u64,
}

#[derive(Debug, Clone, Default)]
pub struct AmdGpu {
    pub card: String,
    pub name: String,
    pub device_id: String,
    pub util_pct: Option<u64>,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub temp_edge_c: Option<f64>,
    pub temp_junction_c: Option<f64>,
    pub temp_mem_c: Option<f64>,
    pub power_w: Option<f64>,
    pub power_cap_w: Option<f64>,
    pub pcie_gen: Option<u64>,
    pub pcie_own_gen: Option<u64>,
    pub pcie_width: Option<u64>,
    pub pcie_width_max: Option<u64>,
    pub pcie_path: String,
}

#[derive(Debug, Clone, Default)]
pub struct RocmBundle {
    pub present: bool,
    pub has_hip: bool,
    pub has_rocblas: bool,
    pub has_tables: bool,
    pub rocblas_name: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct RequestSample {
    pub file: String,
    pub prompt_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub reused: Option<u64>,
    pub prompt_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub hit_rate: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub host: CpuRam,
    pub gpus: Vec<AmdGpu>,
    pub rocm: RocmBundle,
    pub requests: Vec<RequestSample>,
}

fn read_trim(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn read_u64(path: &Path) -> Option<u64> {
    read_trim(path)?.parse::<u64>().ok()
}

fn pcie_gen_from_speed(text: &str) -> Option<u64> {
    let v: f64 = text.split_whitespace().next()?.parse().ok()?;
    if (v - 2.5).abs() < 0.2 {
        Some(1)
    } else if (v - 5.0).abs() < 0.2 {
        Some(2)
    } else if (v - 8.0).abs() < 0.2 {
        Some(3)
    } else if (v - 16.0).abs() < 0.2 {
        Some(4)
    } else if (v - 32.0).abs() < 0.2 {
        Some(5)
    } else if (v - 64.0).abs() < 0.2 {
        Some(6)
    } else {
        None
    }
}

fn is_bdf(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 12
        && b[4] == b':'
        && b[7] == b':'
        && b[10] == b'.'
        && (b'0'..=b'7').contains(&b[11])
        && [0, 1, 2, 3, 5, 6, 8, 9]
            .iter()
            .all(|&i| b[i].is_ascii_hexdigit())
}

fn known_amd_name(device_id: &str) -> &'static str {
    match device_id {
        "0x73bf" => "AMD Radeon RX 6800 / 6800 XT (gfx1030)",
        "0x73af" => "AMD Radeon RX 6900 XT (gfx1030)",
        "0x73df" => "AMD Radeon RX 6700 / 6700 XT (gfx1031)",
        "0x73ff" => "AMD Radeon RX 6600 (gfx1032)",
        "0x744c" => "AMD Radeon RX 7900 series (gfx1100)",
        "0x7550" => "AMD Radeon RX 9070 series (gfx1201)",
        _ => "AMD Radeon GPU",
    }
}

pub fn read_cpu_ram() -> CpuRam {
    let mut out = CpuRam::default();
    if let Ok(mi) = fs::read_to_string("/proc/meminfo") {
        for line in mi.lines() {
            let mut it = line.split_whitespace();
            let key = match it.next() {
                Some(k) => k,
                None => continue,
            };
            let val: u64 = match it.next().and_then(|s| s.parse().ok()) {
                Some(v) => v,
                None => continue,
            };
            match key {
                "MemTotal:" => out.mem_total_mib = val / 1024,
                "MemAvailable:" => out.mem_avail_mib = val / 1024,
                "SwapTotal:" => out.swap_total_mib = val / 1024,
                "SwapFree:" => out.swap_free_mib = val / 1024,
                "HugePages_Total:" => out.hugepages_total = val,
                "HugePages_Free:" => out.hugepages_free = val,
                "Hugepagesize:" => out.hugepage_kb = val,
                _ => {}
            }
        }
    }
    if let Ok(ci) = fs::read_to_string("/proc/cpuinfo") {
        let mut count = 0u64;
        for line in ci.lines() {
            if line.starts_with("processor") {
                count += 1;
            } else if out.cpu_model.is_empty() && line.starts_with("model name") {
                if let Some((_, v)) = line.split_once(':') {
                    out.cpu_model = v.trim().to_string();
                }
            }
        }
        out.cores = count;
    }
    if out.cpu_model.is_empty() {
        out.cpu_model = format!("{} CPU ({})", std::env::consts::OS, std::env::consts::ARCH);
    }
    out
}

pub fn read_amd_gpus() -> Vec<AmdGpu> {
    let mut out = Vec::new();
    let drm = Path::new("/sys/class/drm");
    let Ok(rd) = fs::read_dir(drm) else {
        return out;
    };
    let mut cards: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            n.starts_with("card") && n.len() > 4 && n[4..].bytes().all(|b| b.is_ascii_digit())
        })
        .collect();
    cards.sort();

    for card in cards {
        let dev = card.join("device");
        let vendor = read_trim(&dev.join("vendor"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        if vendor != "0x1002" {
            continue;
        }
        let card_name = card
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("card?")
            .to_string();
        let device_id = read_trim(&dev.join("device"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        let name = read_trim(&dev.join("product_name"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| known_amd_name(&device_id).to_string());

        let mut g = AmdGpu {
            card: card_name,
            name,
            device_id,
            util_pct: read_u64(&dev.join("gpu_busy_percent")),
            vram_used_bytes: read_u64(&dev.join("mem_info_vram_used")),
            vram_total_bytes: read_u64(&dev.join("mem_info_vram_total")),
            ..AmdGpu::default()
        };

        // hwmon sensors (edge / junction / mem temp, power, cap) — matches telemetry.py _Amd.read()
        if let Ok(hwr) = fs::read_dir(dev.join("hwmon")) {
            let mut hws: Vec<PathBuf> = hwr.flatten().map(|e| e.path()).collect();
            hws.sort();
            if let Some(hw) = hws.first() {
                g.temp_edge_c = read_u64(&hw.join("temp1_input")).map(|v| v as f64 / 1000.0);
                g.temp_junction_c = read_u64(&hw.join("temp2_input")).map(|v| v as f64 / 1000.0);
                g.temp_mem_c = read_u64(&hw.join("temp3_input")).map(|v| v as f64 / 1000.0);
                let pw = read_u64(&hw.join("power1_average"))
                    .or_else(|| read_u64(&hw.join("power1_input")));
                g.power_w = pw.map(|v| v as f64 / 1e6);
                g.power_cap_w = read_u64(&hw.join("power1_cap")).map(|v| v as f64 / 1e6);
            }
        }

        // PCIe link hop walk — matches telemetry.py _Amd.link()
        let real = fs::canonicalize(&dev).unwrap_or_else(|_| dev.clone());
        let mut hops = Vec::new();
        let mut prefix = PathBuf::new();
        for comp in real.components() {
            prefix.push(comp);
            if let Some(s) = comp.as_os_str().to_str() {
                if is_bdf(s) {
                    hops.push(prefix.clone());
                }
            }
        }
        let mut gens = Vec::new();
        let mut widths = Vec::new();
        let mut read_ok = 0usize;
        for h in &hops {
            let hg = read_trim(&h.join("max_link_speed")).and_then(|s| pcie_gen_from_speed(&s));
            let hw = read_u64(&h.join("max_link_width"));
            if hg.is_some() || hw.is_some() {
                read_ok += 1;
            }
            if let Some(v) = hg {
                gens.push(v);
            }
            if let Some(v) = hw {
                widths.push(v);
            }
        }
        let own_gen =
            read_trim(&dev.join("current_link_speed")).and_then(|s| pcie_gen_from_speed(&s));
        let whole = !hops.is_empty() && read_ok == hops.len();
        g.pcie_own_gen = own_gen;
        g.pcie_gen = if whole && !gens.is_empty() {
            gens.into_iter().min()
        } else {
            own_gen
        };
        g.pcie_width = if whole && !widths.is_empty() {
            widths.into_iter().min()
        } else {
            read_u64(&dev.join("current_link_width"))
        };
        g.pcie_width_max = read_u64(&dev.join("max_link_width"));
        g.pcie_path = format!("{}/{}", read_ok, hops.len());

        out.push(g);
    }
    out
}

pub fn probe_rocm_bundle(root: &Path) -> RocmBundle {
    let rocm = root.join("rocm");
    if !rocm.is_dir() {
        return RocmBundle::default();
    }
    let mut b = RocmBundle {
        present: true,
        ..RocmBundle::default()
    };
    let search = [rocm.join("lib"), rocm.join("bin"), rocm.clone()];
    for d in &search {
        let Ok(rd) = fs::read_dir(d) else { continue };
        for ent in rd.flatten() {
            let n = ent.file_name().to_string_lossy().to_string();
            let low = n.to_ascii_lowercase();
            if low.starts_with("libamdhip64") || low.starts_with("amdhip64") {
                b.has_hip = true;
            }
            if low.starts_with("librocblas") || low.starts_with("rocblas.dll") {
                b.has_rocblas = true;
                if b.rocblas_name.is_none() {
                    b.rocblas_name = Some(n);
                }
            }
        }
    }
    b.has_tables = rocm.join("tables").is_dir() || root.join("tables").is_dir();
    b
}

/// Reads recent `requests-engine-*.jsonl` rows from `<root>/logs`, the original state
/// base's `logs/` (NOTENSOR_STATE_DIR | ~/.notensor, sensor_log::logs_dir) and the
/// dev-state dir `~/.notensor-dev/logs` when it differs.
pub fn read_recent_requests(root: &Path, limit: usize) -> Vec<RequestSample> {
    let mut dirs = vec![root.join("logs"), crate::sensor_log::logs_dir()];
    if let Ok(home) = std::env::var("HOME") {
        let dev_logs = PathBuf::from(home).join(".notensor-dev").join("logs");
        if !dirs.contains(&dev_logs) {
            dirs.push(dev_logs);
        }
    }
    let mut files = Vec::new();
    for d in dirs {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let n = ent.file_name().to_string_lossy().to_string();
            if n.starts_with("requests-engine-") && n.ends_with(".jsonl") {
                if let Ok(meta) = ent.metadata() {
                    let m = meta.modified().ok();
                    files.push((m, ent.path()));
                }
            }
        }
    }
    files.sort_by(|a, b| b.0.cmp(&a.0));
    let mut out = Vec::new();
    for (_, path) in files.into_iter().take(4) {
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        for line in text.lines().rev() {
            let Ok(v) = crate::json::parse(line) else {
                continue;
            };
            let Some(o) = v.as_obj() else { continue };
            let pt = o.get("prompt_tokens").and_then(Json::as_u64);
            let pm = o.get("prompt_ms").and_then(|x| match x {
                Json::Num(n) => Some(*n),
                _ => None,
            });
            let prefill = match (pt, pm) {
                (Some(t), Some(ms)) if ms > 0.0 => Some(t as f64 / (ms / 1000.0)),
                _ => None,
            };
            out.push(RequestSample {
                file: fname.clone(),
                prompt_tokens: pt,
                output_tokens: o.get("output_tokens").and_then(Json::as_u64),
                reused: o.get("reused").and_then(Json::as_u64),
                prompt_ms: pm,
                prefill_tok_s: prefill,
                decode_tok_s: o.get("decode_tok_s").and_then(|x| match x {
                    Json::Num(n) => Some(*n),
                    _ => None,
                }),
                hit_rate: o.get("hit_rate").and_then(|x| match x {
                    Json::Num(n) => Some(*n),
                    _ => None,
                }),
            });
            if out.len() >= limit {
                return out;
            }
        }
    }
    out
}

pub fn collect(root: &Path) -> Snapshot {
    let skip_gpu = std::env::var("NOTSTRATA_NO_GPU").ok().as_deref() == Some("1");
    Snapshot {
        host: read_cpu_ram(),
        // Sysfs reads never touch the GPU command processor, so they are safe even when busy;
        // still honor NOTSTRATA_NO_GPU=1 if the user wants zero GPU-file reads.
        gpus: if skip_gpu {
            Vec::new()
        } else {
            read_amd_gpus()
        },
        rocm: probe_rocm_bundle(root),
        requests: read_recent_requests(root, 10),
    }
}

fn opt_num(v: Option<f64>) -> Json {
    v.map(Json::Num).unwrap_or(Json::Null)
}
fn opt_u64(v: Option<u64>) -> Json {
    v.map(|x| Json::Num(x as f64)).unwrap_or(Json::Null)
}
fn opt_str(v: Option<&str>) -> Json {
    v.map(|s| Json::Str(s.to_string())).unwrap_or(Json::Null)
}

pub fn snapshot_to_json(s: &Snapshot) -> Json {
    let mut root = BTreeMap::new();
    let mut h = BTreeMap::new();
    h.insert("cpu_model".into(), Json::Str(s.host.cpu_model.clone()));
    h.insert("cores".into(), Json::Num(s.host.cores as f64));
    h.insert(
        "mem_total_mib".into(),
        Json::Num(s.host.mem_total_mib as f64),
    );
    h.insert(
        "mem_avail_mib".into(),
        Json::Num(s.host.mem_avail_mib as f64),
    );
    h.insert(
        "swap_total_mib".into(),
        Json::Num(s.host.swap_total_mib as f64),
    );
    h.insert(
        "swap_free_mib".into(),
        Json::Num(s.host.swap_free_mib as f64),
    );
    h.insert(
        "hugepages_total".into(),
        Json::Num(s.host.hugepages_total as f64),
    );
    h.insert(
        "hugepages_free".into(),
        Json::Num(s.host.hugepages_free as f64),
    );
    h.insert("hugepage_kb".into(), Json::Num(s.host.hugepage_kb as f64));
    root.insert("host".into(), Json::Obj(h));

    root.insert(
        "gpus".into(),
        Json::Arr(
            s.gpus
                .iter()
                .map(|g| {
                    let mut o = BTreeMap::new();
                    o.insert("card".into(), Json::Str(g.card.clone()));
                    o.insert("name".into(), Json::Str(g.name.clone()));
                    o.insert("device_id".into(), Json::Str(g.device_id.clone()));
                    o.insert("util_pct".into(), opt_u64(g.util_pct));
                    o.insert("vram_used_bytes".into(), opt_u64(g.vram_used_bytes));
                    o.insert("vram_total_bytes".into(), opt_u64(g.vram_total_bytes));
                    o.insert("temp_edge_c".into(), opt_num(g.temp_edge_c));
                    o.insert("temp_junction_c".into(), opt_num(g.temp_junction_c));
                    o.insert("temp_mem_c".into(), opt_num(g.temp_mem_c));
                    o.insert("power_w".into(), opt_num(g.power_w));
                    o.insert("power_cap_w".into(), opt_num(g.power_cap_w));
                    o.insert("pcie_gen".into(), opt_u64(g.pcie_gen));
                    o.insert("pcie_own_gen".into(), opt_u64(g.pcie_own_gen));
                    o.insert("pcie_width".into(), opt_u64(g.pcie_width));
                    o.insert("pcie_width_max".into(), opt_u64(g.pcie_width_max));
                    o.insert("pcie_path".into(), Json::Str(g.pcie_path.clone()));
                    Json::Obj(o)
                })
                .collect(),
        ),
    );

    let mut r = BTreeMap::new();
    r.insert("present".into(), Json::Bool(s.rocm.present));
    r.insert("has_hip".into(), Json::Bool(s.rocm.has_hip));
    r.insert("has_rocblas".into(), Json::Bool(s.rocm.has_rocblas));
    r.insert("has_tables".into(), Json::Bool(s.rocm.has_tables));
    r.insert(
        "rocblas_name".into(),
        opt_str(s.rocm.rocblas_name.as_deref()),
    );
    root.insert("rocm".into(), Json::Obj(r));

    root.insert(
        "requests".into(),
        Json::Arr(
            s.requests
                .iter()
                .map(|q| {
                    let mut o = BTreeMap::new();
                    o.insert("file".into(), Json::Str(q.file.clone()));
                    o.insert("prompt_tokens".into(), opt_u64(q.prompt_tokens));
                    o.insert("output_tokens".into(), opt_u64(q.output_tokens));
                    o.insert("reused".into(), opt_u64(q.reused));
                    o.insert("prompt_ms".into(), opt_num(q.prompt_ms));
                    o.insert("prefill_tok_s".into(), opt_num(q.prefill_tok_s));
                    o.insert("decode_tok_s".into(), opt_num(q.decode_tok_s));
                    o.insert("hit_rate".into(), opt_num(q.hit_rate));
                    Json::Obj(o)
                })
                .collect(),
        ),
    );

    Json::Obj(root)
}
