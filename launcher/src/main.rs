// NoTensorStrata unified portable launcher (integrates strata + notstrata semantics, zero deps).
// Uses the exact same sysfs/procfs sensors, runtime/ui_catalog.json, presets, and requests-*.jsonl telemetry.
mod catalog;
mod config;
mod bpe;
mod doctor;
mod families;
mod http;
mod wire;
mod json;
mod models;
mod proc;
mod sensor_log;
mod sensors;
mod wizard;
mod ui;

use catalog::Catalog;
use config::Config;
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn print_help() {
    println!(
        "notstrata {} — unified portable NoTensorStrata launcher\n\
         \n\
         USAGE:\n\
         \x20 notstrata                start serving the default family (q40)\n\
         \x20 notstrata up [family]    auto-heal and start resident Rust supervisor + HTTP /v1\n\
         \x20 notstrata down           stop tracked supervisor / engine processes cleanly\n\
         \x20 notstrata ps             one-line running status (PID, port, URL)\n\
         \x20 notstrata setup [flags]  interactive setup wizard (--family/--preset/--port/--yes/--json)\n\
         \x20 notstrata init           write default config.json next to this binary\n\
         \x20 notstrata doctor         check portable folder, rocm/, engines/, RAM, GPU, policy [--fix|--json|--brief]\n\
         \x20 notstrata sensors        print live sysfs/procfs/rocm/request telemetry JSON\n\
         \x20 notstrata catalog        list embedded runtime/ui_catalog.json models & presets\n\
         \x20 notstrata models         scan models_dir for .gguf / .rad / .strata files\n\
         \x20 notstrata start [model]  start configured engine subprocess with preset env vars\n\
         \x20 notstrata stop           stop tracked engine PID cleanly\n\
         \x20 notstrata status         print active PID, root, preset, reserve, PLE policy\n\
         \x20 notstrata ui [port]      serve embedded unified web dashboard on 127.0.0.1:PORT\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut cmd = args
        .first()
        .map(String::as_str)
        .unwrap_or("")
        .to_string();
    // Bare `notstrata` IS the product: no command means "start serving the default".
    // (ollama-style zero-thought UX; `notstrata help` still lists everything.)
    if cmd.is_empty() {
        let _ = writeln!(
            std::io::stdout(),
            "onestep: no command — starting the default serve (q40). `notstrata help` for everything else."
        );
        args.insert(0, "q40".to_string());
        args.insert(0, "up".to_string());
        cmd = "up".to_string();
    }
    // onestep: `up`/`down` are the product; everything else is plumbing.
    let up_card = cmd == "up";
    if cmd == "up" || cmd == "down" {
        let target = if cmd == "up" { "start" } else { "stop" };
        args.remove(0);
        args.insert(0, target.to_string());
        cmd = target.to_string();
    }
    // The original launcher takes the family mode as the command itself: `notstrata q40`.
    const SUBCOMMANDS: [&str; 10] = [
        "help", "-h", "--help", "init", "sensors", "catalog", "doctor", "models", "status", "stop",
    ];
    if cmd != "start"
        && !SUBCOMMANDS.contains(&cmd.as_str())
        && cmd != "ui"
        && families::parse_mode(&cmd).is_some()
    {
        args.insert(0, "start".to_string());
        cmd = "start".to_string();
    }
    let root = config::portable_root()?;
    let cfg_path = root.join("config.json");

    match cmd.as_str() {
        "help" | "-h" | "--help" => {
            print_help();
            Ok(())
        }
        "init" => {
            if cfg_path.exists() {
                println!("config.json already exists at {}", cfg_path.display());
                return Ok(());
            }
            let cfg = Config::default();
            cfg.save_atomic(&cfg_path)?;
            println!("wrote {}", cfg_path.display());
            Ok(())
        }
        "sensors" => {
            println!(
                "{}",
                sensors::snapshot_to_json(&sensors::collect(&root)).to_pretty()
            );
            Ok(())
        }
        "catalog" => {
            let cat = Catalog::load_embedded()?;
            println!("Presets:");
            for p in &cat.presets {
                println!("  {:14} {} — {}", p.id, p.label, p.desc);
            }
            println!("Models:");
            for m in &cat.models {
                println!(
                    "  {:14} {:20} {:20} kv={} ctx={}",
                    m.id, m.name, m.engine, m.default_kv, m.default_ctx
                );
            }
            Ok(())
        }
        "doctor" => {
            // Atlas contract: `doctor [--fix] [--json]`; exit 0 ok, 1 warnings, 2 failures.
            let fix = args.iter().skip(1).any(|a| a == "--fix");
            let as_json = args.iter().skip(1).any(|a| a == "--json");
            let brief = args.iter().skip(1).any(|a| a == "--brief");
            let cfg = Config::load(&cfg_path).ok();
            let mut checks = doctor::run_doctor(&root, cfg.as_ref(), fix);
            // Fix-then-verify single pass: when --fix healed the config itself, the checks
            // that DEPEND on config (policy/models_dir/active_engine) ran with no config —
            // re-run once with the healed config so the report is the post-fix truth.
            if fix && cfg.is_none() {
                let healed = Config::load(&cfg_path).ok();
                if healed.is_some() {
                    let prev_fixed: BTreeMap<&'static str, String> = checks
                        .iter()
                        .filter_map(|c| c.fixed.as_ref().map(|f| (c.name, f.clone())))
                        .collect();
                    checks = doctor::run_doctor(&root, healed.as_ref(), true);
                    for c in &mut checks {
                        if c.fixed.is_none() {
                            if let Some(f) = prev_fixed.get(c.name) {
                                c.fixed = Some(f.clone());
                            }
                        }
                    }
                }
            }
            if brief {
                let (ok_n, warn_n, fail_n) = checks.iter().fold((0, 0, 0), |(o, w, f), c| match c.sev {
                    doctor::Sev::Ok => (o + 1, w, f),
                    doctor::Sev::Warn => (o, w + 1, f),
                    doctor::Sev::Fail => (o, w, f + 1),
                });
                println!(
                    "doctor: {} ({} checks: {} ok, {} warn, {} fail)",
                    match doctor::worst(&checks) {
                        doctor::Sev::Ok => "ok",
                        doctor::Sev::Warn => "warn",
                        doctor::Sev::Fail => "fail",
                    },
                    checks.len(),
                    ok_n,
                    warn_n,
                    fail_n
                );
            } else if as_json {
                println!(
                    "{{\"result\": \"{}\", \"checks\": {}}}",
                    match doctor::worst(&checks) {
                        doctor::Sev::Ok => "ok",
                        doctor::Sev::Warn => "warn",
                        doctor::Sev::Fail => "fail",
                    },
                    doctor::checks_to_json(&checks).to_pretty()
                );
            } else {
                for c in &checks {
                    let tag = match c.sev {
                        doctor::Sev::Ok => "  OK",
                        doctor::Sev::Warn => "WARN",
                        doctor::Sev::Fail => "FAIL",
                    };
                    println!("[{}] {:14} {}", tag, c.name, c.detail);
                    if let Some(f) = &c.fixed {
                        println!("        fix: {}", f);
                    }
                }
                let w = doctor::worst(&checks);
                println!(
                    "doctor: {}",
                    match w {
                        doctor::Sev::Ok => "all checks pass",
                        doctor::Sev::Warn => "warnings only (scripts: exit 1)",
                        doctor::Sev::Fail => "failures (scripts: exit 2)",
                    }
                );
            }
            match doctor::worst(&checks) {
                doctor::Sev::Ok => Ok(()),
                doctor::Sev::Warn => std::process::exit(1),
                doctor::Sev::Fail => std::process::exit(2),
            }
        }
        "models" => {
            let cfg = Config::load(&cfg_path).ok();
            let mdir = cfg
                .as_ref()
                .map(|c| config::resolve_rel(&root, &c.models_dir))
                .unwrap_or_else(|| root.join("models"));
            let found = models::scan_models(&mdir);
            if found.is_empty() {
                println!(
                    "no .gguf / .rad / .strata files found in {}",
                    mdir.display()
                );
                return Ok(());
            }
            for m in found {
                let tag = if m.is_engram_hint { " (engram)" } else { "" };
                println!(
                    "{:6} {:7.2} GiB  {}{}",
                    m.kind,
                    m.bytes as f64 / 1073741824.0,
                    m.rel_path,
                    tag
                );
            }
            Ok(())
        }
        "status" => {
            let cfg = Config::load(&cfg_path).ok();
            println!("{}", ui::status_json(&root, cfg.as_ref()).to_pretty());
            Ok(())
        }
        "stop" => {
            let mut stopped = Vec::new();
            if let Some(pid) = proc::read_pid(&root) {
                if proc::is_alive(pid) {
                    proc::stop_pid(pid)?;
                    stopped.push(pid);
                } else {
                    out_line(&format!("stale pidfile ({}), cleared", pid));
                }
                proc::clear_pid(&root);
            }
            // Original launcher behaviour: find OUR engines by name pattern, kill by PID only.
            for (pid, cmd) in families::find_engine_processes() {
                proc::stop_pid(pid)?;
                stopped.push(pid);
                println!("stopped PID {} ({})", pid, &cmd[..cmd.len().min(60)]);
            }
            if stopped.is_empty() {
                println!("no tracked engine PID and no engine processes found");
            } else {
                println!("stopped clean");
            }
            Ok(())
        }
        "start" => {
            if let Some(pid) = proc::read_pid(&root) {
                if proc::is_alive(pid) {
                    return Err(format!(
                        "engine already running (PID {}); run `notstrata stop` first",
                        pid
                    ));
                }
                proc::clear_pid(&root);
            }
            if up_card {
                // one-step: heal the boring stuff silently (config.json, engines/, models/)
                let cfg_p = root.join("config.json");
                if !cfg_p.exists() {
                    let _ = Config::default().save_atomic(&cfg_p);
                }
                let _ = std::fs::create_dir_all(root.join("engines"));
                let _ = std::fs::create_dir_all(root.join("models"));
            }
            let cfg = Config::load(&cfg_path);
            let name = args.get(1).cloned().unwrap_or_else(|| {
                cfg.as_ref()
                    .ok()
                    .map(|c| c.active_model.clone())
                    .unwrap_or_else(|| "qwen4".to_string())
            });
            let dry = std::env::var("NOTENSOR_DRY_RUN").ok().as_deref() == Some("1");

            // Family-mode path (`notstrata q40[...]`): derive from <fam>-setup.json like the
            // original launcher; NOTENSOR_QWEN4_ENGINE overrides the q40 engine binary.
            let derived = families::parse_mode(&name).map(|(key, ctx)| {
                let exe_raw = if key == families::FamilyKey::Q40 {
                    std::env::var("NOTENSOR_QWEN4_ENGINE")
                        .ok()
                        .filter(|s| !s.is_empty())
                } else {
                    None
                };
                let exe = match exe_raw {
                    Some(p) if Path::new(&p).is_absolute() => PathBuf::from(p),
                    Some(p) => config::engine_exe_path(&root, &p, cfg!(windows)),
                    None => config::engine_exe_path(
                        &root,
                        &format!("engines/{}", key.engine()),
                        cfg!(windows),
                    ),
                };
                (key, ctx, exe, key.default_port())
            });

            // Family modes derive everything from the setup file — config.json is optional
            // for them (the original launcher needs neither a portable config nor init).
            let cfg = if derived.is_some() {
                cfg.unwrap_or_default()
            } else {
                cfg?
            };
            cfg.validate()?;

            let (exe, family_id, engine_args, port, model_label) = if let Some((
                key,
                ctx,
                exe,
                dport,
            )) = derived
            {
                if !exe.is_file() {
                    return Err(format!(
                        "engine binary not found: {} (NOTENSOR_QWEN4_ENGINE can point at a build tree binary)",
                        exe.display()
                    ));
                }
                let setup_file = families::setup_path(key.id()).ok_or_else(|| {
                    format!(
                        "{}: family setup disabled (NOTENSOR_IGNORE_FAMILY_SETUP=1)",
                        name
                    )
                })?;
                let setup = families::Q4Setup::load(&setup_file)?;
                let a = families::derive_q40_args(&setup, ctx)?;
                // Engine log tag carries the quant (original logs are quant-scoped).
                let tag = if setup.quant_tag.is_empty() {
                    name.clone()
                } else {
                    setup.quant_tag.clone()
                };
                (exe, key.id().to_string(), a, dport, tag)
            } else {
                let entry = cfg.models.get(name.as_str())
                    .ok_or_else(|| format!("model '{}' not found in config.json (family modes: q40, q40-512k, q40-1m, q38, ink, ink-fast, glimmer15, nemochonk; try `notstrata help`)", name))?;
                let exe = config::engine_exe_path(&root, &entry.engine, cfg!(windows));
                if !exe.is_file() {
                    return Err(format!("engine binary not found: {}", exe.display()));
                }
                let mdir = config::resolve_rel(&root, &cfg.models_dir);
                let model_path = config::resolve_rel(&mdir, &entry.model);
                if !model_path.is_file() {
                    return Err(format!("model file not found: {}", model_path.display()));
                }
                let setup =
                    families::setup_path("q40").and_then(|p| families::Q4Setup::load(&p).ok());
                let mut a: Vec<String> = vec![
                    "--model".into(),
                    model_path.to_string_lossy().into(),
                    "--ctx".into(),
                    entry.ctx.to_string(),
                    "--kv".into(),
                    cfg.kv.clone(),
                    "--vram-reserve-mib".into(),
                    cfg.vram_reserve_mib.to_string(),
                    "--port".into(),
                    cfg.port.to_string(),
                ];
                if let Some(ple) = &entry.ple {
                    let ple = match &setup {
                        Some(s) => families::resolve_placeholder(ple, s),
                        None => ple.clone(),
                    };
                    a.push("--ple-gguf".into());
                    a.push(config::resolve_rel(&mdir, &ple).to_string_lossy().into());
                    a.push("--ple-io".into());
                    a.push(cfg.ple_io.clone());
                }
                a.extend(entry.extra_args.iter().cloned());
                (
                    exe,
                    entry.family.clone().unwrap_or_else(|| name.to_string()),
                    a,
                    cfg.port,
                    name.to_string(),
                )
            };

            // Preset env vars from the shared embedded runtime/ui_catalog.json.
            let cat = Catalog::load_embedded()?;
            let preset_env = cat.preset_env(&cfg.preset, &family_id);

            let log_path = crate::sensor_log::engine_log_path(&family_id, &model_label);
            let req_path = crate::sensor_log::request_log_path(&log_path);
            if dry {
                println!("[dry-run] exe {}", exe.display());
                println!(
                    "[dry-run] family {} | port {} | preset {}",
                    family_id, port, cfg.preset
                );
                println!(
                    "[dry-run] engine log {} (requests: {})",
                    log_path.display(),
                    req_path.display()
                );
                println!("[dry-run] args {}", engine_args.join(" "));
                return Ok(());
            }

            // Supervisor-first (F1): serve.server owns the engine lifecycle, HTTP /v1 and
            // request telemetry — full original parity. Without it: engine-direct debug mode.
            let tokenizer = families::setup_path("q40")
                .and_then(|p| families::Q4Setup::load(&p).ok())
                .map(|s| format!("{}/tokenizer", s.pack_dir))
                .unwrap_or_default();
            // Supervisor selection (F1 evolution): the RUST supervisor is the default —
            // the launcher itself becomes the resident process owning the engine lifecycle
            // (wire.rs) and HTTP (http.rs), zero python. NOTENSOR_SUPERVISOR=python keeps
            // the legacy serve.server parity path; =direct stays the debug mode.
            let sup = std::env::var("NOTENSOR_SUPERVISOR").ok().unwrap_or_default();
            let resident_mode = std::env::var("NOTENSOR_RESIDENT").ok().as_deref() == Some("1")
                || args.iter().any(|a| a == "--resident");
            let sup_python = sup == "python";
            let sup_direct = sup == "direct";
            if !resident_mode && !sup_python && !sup_direct {
                // Re-exec self as the resident supervisor (detached), then poll /health.
                let exe_path =
                    std::env::current_exe().map_err(|e| format!("current_exe: {}", e))?;
                let mut detached = Command::new(&exe_path);
                detached
                    .args(&args)
                    .arg("--resident")
                    .env("NOTENSOR_RESIDENT", "1")
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null());
                let mut child = detached
                    .spawn()
                    .map_err(|e| format!("failed to spawn resident: {}", e))?;
                let rpid = child.id();
                let base = format!("http://127.0.0.1:{}/health", port);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(900);
                loop {
                    if std::time::Instant::now() > deadline {
                        return Err(format!(
                            "resident (PID {}) not READY after 900 s; log: {}",
                            rpid,
                            log_path.display()
                        ));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2000));
                    if let Ok(resp) = ureq_like_get(&base) {
                        if resp.contains("\"status\"") {
                            proc::write_pid(&root, rpid)?;
                            out_line(&format!(
                                "started {} (family={}, supervisor=rust, resident PID {}) -> http://127.0.0.1:{}/v1",
                                model_label, family_id, rpid, port
                            ));
                            out_line(&format!(
                                "log: {} (requests: {})   stop: `notstrata down`",
                                log_path.display(),
                                req_path.display()
                            ));
                            return Ok(());
                        }
                    }
                    if let Some(status) = child.try_wait().ok().flatten() {
                        let tail = std::fs::read_to_string(&log_path)
                            .ok()
                            .and_then(|t| {
                                t.lines()
                                    .rev()
                                    .find(|l| !l.trim().is_empty())
                                    .map(ToString::to_string)
                            })
                            .unwrap_or_else(|| "(no output)".into());
                        return Err(format!(
                            "resident (PID {}) exited ({}) before READY; log: {}
  last log line: {}",
                            rpid,
                            status,
                            log_path.display(),
                            tail
                        ));
                    }
                    if !proc::is_alive(rpid) {
                        return Err(format!(
                            "resident (PID {}) exited before READY; log: {}",
                            rpid,
                            log_path.display()
                        ));
                    }
                }
            }
            if resident_mode {
                // I am the resident supervisor: own the engine (wire) + HTTP, run forever.
                let tokenizer_dir = resolve_tokenizer_dir(&root, &family_id).ok_or_else(|| {
                    "resident mode needs a tokenizer dir (set NOTENSOR_TOKENIZER_DIR or pack_dir/tokenizer in setup)".to_string()
                })?;
                let bpe = bpe::Bpe::load(&tokenizer_dir)?;
                let alive = Arc::new(AtomicBool::new(false));
                let eng = wire::Engine::spawn(&exe, &engine_args, &preset_env, &log_path, alive.clone())?;
                let ready_line = eng.ready_line.clone();
                out_line(&format!(
                    "resident READY: {}",
                    if ready_line.is_empty() { "READY" } else { &ready_line }
                ));
                let max_context = engine_args
                    .iter()
                    .position(|a| a == "--max-context")
                    .and_then(|i| engine_args.get(i + 1))
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(262144);
                let st = Arc::new(http::ServeState {
                    root: root.clone(),
                    engine: Mutex::new(eng),
                    alive,
                    ready_line,
                    bpe,
                    model_name: model_label.clone(),
                    family_id: family_id.clone(),
                    max_context,
                });
                proc::write_pid(&root, std::process::id())?;
                println!(
                    "started {} (family={}, supervisor=rust, resident PID {}) -> http://127.0.0.1:{}/v1",
                    model_label,
                    family_id,
                    std::process::id(),
                    port
                );
                println!(
                    "log: {} (requests: {})   stop: `notstrata down`",
                    log_path.display(),
                    req_path.display()
                );
                return http::serve(st, port);
            }
            if sup_python {
            match spawn_supervised(
                &root,
                &exe,
                &engine_args,
                &family_id,
                &model_label,
                &log_path,
                port,
                &tokenizer,
            ) {
                Ok((mut sup, url, true)) => {
                    let sup_pid = sup.id();
                    proc::write_pid(&root, sup_pid)?;
                    // The supervisor must survive its first seconds too.
                    std::thread::sleep(std::time::Duration::from_millis(1500));
                    if let Some(status) = sup.try_wait().ok().flatten() {
                        let tail = std::fs::read_to_string(&log_path)
                            .ok()
                            .and_then(|t| {
                                t.lines()
                                    .rev()
                                    .find(|l| !l.trim().is_empty())
                                    .map(ToString::to_string)
                            })
                            .unwrap_or_else(|| "(no output)".into());
                        return Err(format!(
                            "supervisor died immediately ({}): {}\n  last log line: {}",
                            status,
                            serve_server_hint(&root),
                            tail
                        ));
                    }
                    drop(sup); // resident by design: leaked deliberately so the serve keeps running
                    out_line(&format!(
                        "started {} (family={}, supervisor=serve.server, PID {}) -> {}",
                        model_label, family_id, sup_pid, url
                    ));
                    out_line(&format!(
                        "log: {} (requests: {})   stop: `notstrata down`",
                        log_path.display(),
                        req_path.display()
                    ));
                    return Ok(());
                }
                Err(e) if e != "no supervisor" => return Err(e),
                _ => {
                    out_line(
                        "supervisor: serve.server not found — engine-direct debug mode (logs only, no HTTP)",
                    );
                }
            }
            }

            let mut cmd = Command::new(&exe);
            // Direct spawn: WE add --serve (serve.server is not in the loop here).
            cmd.arg("--serve");
            for a in &engine_args {
                cmd.arg(a);
            }
            for (k, v) in &preset_env {
                cmd.env(k, v);
            }
            let log_file = crate::sensor_log::open_append(&log_path)
                .map_err(|e| format!("open {}: {}", log_path.display(), e))?;
            let log_err = log_file.try_clone().map_err(|e| e.to_string())?;
            cmd.stdout(Stdio::from(log_file))
                .stderr(Stdio::from(log_err));

            let mut child = cmd
                .spawn()
                .map_err(|e| format!("failed to spawn {}: {}", exe.display(), e))?;
            let pid = child.id();
            // Liveness gate (r4): an engine that dies in its first seconds must not leave a
            // promising status card. Wait briefly, then either commit the pid or surface the
            // engine's own last words from its log.
            std::thread::sleep(std::time::Duration::from_millis(1500));
            if let Some(status) = child.try_wait().ok().flatten() {
                let tail = std::fs::read_to_string(&log_path)
                    .ok()
                    .and_then(|t| {
                        t.lines().rev().find(|l| !l.trim().is_empty()).map(ToString::to_string)
                    })
                    .unwrap_or_else(|| "(no output)".into());
                return Err(format!(
                    "engine died immediately ({}): {}\n  last log line: {}",
                    status, exe.display(), tail
                ));
            }
            proc::write_pid(&root, pid)?;
            if up_card {
                let as_json = args.iter().any(|a| a == "--json");
                let checks = doctor::run_doctor(&root, None, false);
                let worst = match doctor::worst(&checks) {
                    doctor::Sev::Ok => "ok",
                    doctor::Sev::Warn => "warn",
                    doctor::Sev::Fail => "fail",
                };
                if as_json {
                    out_line(&format!(
                        "{{\"pid\": {}, \"url\": \"http://127.0.0.1:{}/v1\", \"family\": \"{}\", \"model\": \"{}\", \"doctor\": \"{}\", \"log\": \"{}\"}}",
                        pid, port, family_id, model_label, worst, log_path.display()
                    ));
                } else {
                    out_line(&format!(
                        "+----------------------------------------------+\n\
                         |  http://127.0.0.1:{}/v1\n\
                         |  {} / {}   PID {}   reserve {} MiB\n\
                         |  log {}\n\
                         +----------------------------------------------+",
                        port, model_label, family_id, pid, cfg.vram_reserve_mib,
                        log_path.display()
                    ));
                    out_line(&format!(
                        "doctor: {} (details: `notstrata doctor`)   requests: {}   stop: `notstrata down`",
                        worst,
                        req_path.display()
                    ));
                }
            } else {
                out_line(&format!(
                    "started {} (family={}, preset={}, PID {}) -> http://127.0.0.1:{}/v1",
                    model_label, family_id, cfg.preset, pid, port
                ));
                out_line(&format!(
                    "log: {} (requests: {})",
                    log_path.display(),
                    req_path.display()
                ));
            }
            Ok(())
        }
        "setup" => {
            // Wizard: interactive numbered menus on a TTY; every answer preseedable by
            // --family/--preset/--port/--yes (or NOTENSOR_WIZARD_*) so scripts skip menus.
            let flags = parse_setup_flags(&args[1..]);
            let as_json = flags.iter().any(|(k, _)| k == "json");
            let (a, applied) = if as_json {
                wizard::run(&root, &cfg_path, &flags, &mut std::io::sink())?
            } else {
                wizard::run(&root, &cfg_path, &flags, &mut std::io::stdout())?
            };
            if as_json {
                let qt = a
                    .quant_tag
                    .as_deref()
                    .map(|q| format!("\"{}\"", q))
                    .unwrap_or_else(|| "null".into());
                println!(
                    "{{\"mode\": \"{}\", \"preset\": \"{}\", \"port\": {}, \"applied\": {}, \"setup_written\": {}, \"quant_tag\": {}}}",
                    a.mode, a.preset, a.port, applied, a.setup_written, qt
                );
                if applied { Ok(()) } else { std::process::exit(3) }
            } else if applied {
                println!("wizard: ready → `notstrata start {}` (preset {})", a.mode, a.preset);
                Ok(())
            } else {
                // Exit contract: 3 = preview-only (scripts must pass flags to apply).
                std::process::exit(3);
            }
        }
        "tokenize" => {
            // debug verb: ids for a prompt via the pack BPE (parity checks vs the python encoder)
            let text = args.get(1).cloned().unwrap_or_default();
            let dir = resolve_tokenizer_dir(&root, "q40")
                .ok_or("no tokenizer dir found (set NOTENSOR_TOKENIZER_DIR or q40-setup.json pack_dir)")?;
            let bpe = bpe::Bpe::load(&dir)?;
            let ids = bpe.encode(&text);
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        "ps" => {
            // ollama-style one-line status: what is running, since when, where.
            let cfg = Config::load(&cfg_path).ok();
            match proc::read_pid(&root) {
                Some(pid) if proc::is_alive(pid) => {
                    let (model, port) = (
                        cfg.as_ref()
                            .map(|c| c.active_model.clone())
                            .unwrap_or_else(|| "?".to_string()),
                        cfg.as_ref().map(|c| c.port).unwrap_or(0),
                    );
                    println!("NAME         PID      PORT  URL");
                    println!(
                        "{:<12} {:>8}  {:>5}  http://127.0.0.1:{}/v1",
                        model, pid, port, port
                    );
                }
                _ => println!("no engine running (`notstrata up <family>` starts one)"),
            }
            Ok(())
        }
        "ui" => {
            let cfg = Config::load(&cfg_path).ok();
            let port = args
                .get(1)
                .and_then(|s| s.parse::<u16>().ok())
                .or_else(|| cfg.as_ref().map(|c| c.port.saturating_add(1)))
                .unwrap_or(config::DEFAULT_PORT + 1);
            ui::serve_ui(&root, cfg.as_ref(), port)
        }
        other => Err(format!(
            "unknown command '{}' (try `notstrata help`)",
            other
        )),
    }
}


/// The resident supervisor (F1): engine-direct spawn cannot own stdio/HTTP. When a
/// serve.server is available (NOTENSOR_SERVE_SERVER, else <root>/terminal/serve/server.py)
/// we hand the derived config to it — full original parity: /v1 HTTP, request telemetry
/// jsonl, engine lifecycle owned by the server. Returns (child, url, is_supervised).
#[allow(clippy::too_many_arguments)] // one derived serve: every field is required by the config
fn spawn_supervised(
    root: &Path,
    exe: &Path,
    engine_args: &[String],
    family_id: &str,
    model_label: &str,
    log_path: &Path,
    port: u16,
    tokenizer: &str,
) -> Result<(std::process::Child, String, bool), String> {
    let server_py = std::env::var("NOTENSOR_SERVE_SERVER")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("terminal").join("serve").join("server.py"));
    if !server_py.is_file() {
        return Err("no supervisor".to_string());
    }
    let serve_dir = server_py
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .ok_or_else(|| "serve.server path has no terminal/ parent".to_string())?;
    let py = if cfg!(windows) { "python" } else { "python3" };
    let cfg = crate::json::Json::Obj({
        let mut o = BTreeMap::new();
        o.insert("exe".into(), crate::json::Json::Str(exe.to_string_lossy().into()));
        o.insert("args".into(), crate::json::Json::Arr(engine_args.iter().cloned().map(crate::json::Json::Str).collect()));
        o.insert("cwd".into(), crate::json::Json::Str(".".into()));
        o.insert("log".into(), crate::json::Json::Str(log_path.to_string_lossy().into()));
        o.insert("port".into(), crate::json::Json::Num(port as f64));
        o.insert("backend".into(), crate::json::Json::Str("hip".into()));
        o.insert("model_name".into(), crate::json::Json::Str(model_label.to_string()));
        if !tokenizer.is_empty() {
            o.insert("tokenizer".into(), crate::json::Json::Str(tokenizer.to_string()));
        }
        o.insert("family".into(), crate::json::Json::Str(family_id.to_string()));
        o
    });
    let cfg_path = crate::sensor_log::state_base()
        .join("tmp")
        .join(format!("notstrata-rs-{}-{}.json", family_id, std::process::id()));
    if let Some(parent) = cfg_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
    }
    std::fs::write(&cfg_path, cfg.to_pretty())
        .map_err(|e| format!("write {}: {}", cfg_path.display(), e))?;
    let mut sup_cmd = Command::new(py);
    sup_cmd
        .current_dir(&serve_dir)
        .env("PYTHONPATH", &serve_dir)
        .args([
            "-m",
            "serve.server",
            "--engine",
            "strata",
            "--config",
            &cfg_path.to_string_lossy(),
            "--port",
            &port.to_string(),
            "--host",
            "127.0.0.1",
        ]);
    // Detach the supervisor's stdio into the engine log (append-safe): `up` must exit
    // immediately without holding pipes open, and supervisor chatter belongs beside the
    // engine's own log (appendlog semantics keep every write at the end).
    {
        let lf = crate::sensor_log::open_append(log_path)
            .map_err(|e| format!("open {}: {}", log_path.display(), e))?;
        let le = lf.try_clone().map_err(|e| e.to_string())?;
        sup_cmd.stdout(std::process::Stdio::from(lf));
        sup_cmd.stderr(std::process::Stdio::from(le));
    }
    sup_cmd.stdin(std::process::Stdio::null());
    let child = sup_cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {} in {}: {}", py, serve_dir.display(), e))?;
    Ok((child, format!("http://127.0.0.1:{}/v1", port), true))
}

fn serve_server_hint(root: &Path) -> String {
    format!(
        "set NOTENSOR_SERVE_SERVER to a serve.server (e.g. <install>/terminal/serve/server.py) or place one at {}",
        root.join("terminal").join("serve").join("server.py").display()
    )
}

/// One GET, collect the response text (no deps): used by `up` to poll the resident's /health.
fn ureq_like_get(url: &str) -> Result<String, String> {
    let (host_port, path) = url
        .strip_prefix("http://")
        .ok_or("only http://")?
        .split_once('/')
        .map(|(h, p)| (h.to_string(), format!("/{}", p)))
        .ok_or("no path")?;
    let mut s = std::net::TcpStream::connect(host_port.as_str())
        .map_err(|e| format!("connect {}: {}", host_port, e))?;
    s.set_read_timeout(Some(std::time::Duration::from_secs(3)))
        .ok();
    write!(
        s,
        "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        path, host_port
    )
    .map_err(|e| format!("write: {}", e))?;
    let mut buf = Vec::new();
    use std::io::Read as _;
    let mut chunk = [0u8; 4096];
    loop {
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
        if buf.len() > (1 << 22) {
            break;
        }
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn resolve_tokenizer_dir(root: &Path, family_id: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("NOTENSOR_TOKENIZER_DIR") {
        if !p.is_empty() {
            let pb = PathBuf::from(p);
            if pb.join("vocab.json").is_file() {
                return Some(pb);
            }
        }
    }
    for fam in [family_id, "q40"] {
        if let Some(setup) = families::setup_path(fam).and_then(|p| families::Q4Setup::load(&p).ok())
        {
            if !setup.pack_dir.is_empty() {
                let cand = PathBuf::from(&setup.pack_dir).join("tokenizer");
                if cand.join("vocab.json").is_file() {
                    return Some(cand);
                }
            }
            if let Some(rad) = setup.rad_pack.as_deref() {
                if let Some(parent) = Path::new(rad).parent() {
                    let cand = parent.join("tokenizer");
                    if cand.join("vocab.json").is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    let fallback = root.join("tokenizer");
    if fallback.join("vocab.json").is_file() {
        return Some(fallback);
    }
    None
}

fn parse_setup_flags(args: &[String]) -> Vec<(String, String)> {
    let mut flags = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(name) = args[i].strip_prefix("--") {
            if let Some((k, v)) = name.split_once('=') {
                flags.push((k.to_string(), v.to_string()));
                i += 1;
                continue;
            }
            if name == "yes" || name == "json" {
                flags.push((name.to_string(), "1".to_string()));
                i += 1;
                continue;
            }
            if let Some(v) = args.get(i + 1) {
                flags.push((name.to_string(), v.clone()));
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    flags
}

fn out_line(s: &str) {
    // Broken pipe (e.g. `up | head`) must not panic the launcher.
    let _ = writeln!(std::io::stdout(), "{}", s);
}

fn main() {
    if let Err(e) = run() {
        eprintln!("notstrata: error: {}", e);
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    #[test]
    fn json_roundtrip() {
        let cfg = Config::default();
        let text = cfg.to_json().to_pretty();
        let parsed = json::parse(&text).unwrap();
        let cfg2 = Config::from_json(&parsed).unwrap();
        assert_eq!(cfg2.vram_reserve_mib, 2048);
        assert_eq!(cfg2.ple_io, "direct");
        assert_eq!(cfg2.preset, "balanced");
        assert!(cfg2.models.contains_key("qwen4"));
        assert!(cfg2.models.contains_key("nemochonk"));
    }

    #[test]
    fn embedded_catalog_and_presets() {
        let cat = Catalog::load_embedded().unwrap();
        assert_eq!(cat.models.len(), 5);
        assert_eq!(cat.presets.len(), 4);
        let fast_q4 = cat.preset_env("fast_prefill", "q40");
        assert_eq!(
            fast_q4.get("STRATA_RDNA2_SDOT4_DENSE").map(String::as_str),
            Some("256")
        );
        let fast_ncx = cat.preset_env("fast_prefill", "nemochonk");
        assert_eq!(
            fast_ncx
                .get("STRATA_NEMOCHONK_R2_SDOT4")
                .map(String::as_str),
            Some("3")
        );
        let strict = cat.preset_env("strict_parity", "q40");
        assert_eq!(
            strict.get("STRATA_RDNA2_SDOT4_DENSE").map(String::as_str),
            Some("0")
        );
    }

    #[test]
    fn rejects_ple_io_ram() {
        let cfg = Config {
            ple_io: "ram".to_string(),
            ..Config::default()
        };
        assert!(cfg.validate().unwrap_err().contains("prohibited"));
    }

    #[test]
    fn setup_flag_parser_handles_booleans_before_value_flags() {
        let args: Vec<String> = vec![
            "--yes".into(),
            "--json".into(),
            "--family".into(),
            "q40".into(),
            "--port=23420".into(),
        ];
        let parsed = parse_setup_flags(&args);
        assert_eq!(
            parsed,
            vec![
                ("yes".into(), "1".into()),
                ("json".into(), "1".into()),
                ("family".into(), "q40".into()),
                ("port".into(), "23420".into()),
            ]
        );
    }

    #[test]
    fn exe_relative_and_windows_suffix() {
        let root = Path::new("/opt/NoTensorStrata");
        assert_eq!(
            config::engine_exe_path(root, "engines/strata-qwen4", false),
            Path::new("/opt/NoTensorStrata/engines/strata-qwen4")
        );
        assert_eq!(
            config::engine_exe_path(root, "engines/strata-qwen4", true),
            Path::new("/opt/NoTensorStrata/engines/strata-qwen4.exe")
        );
        assert_eq!(
            config::engine_exe_path(root, "engines/strata-qwen4.exe", true),
            Path::new("/opt/NoTensorStrata/engines/strata-qwen4.exe")
        );
    }

    #[test]
    fn atomic_save_scan_and_ui_endpoints() {
        let dir = std::env::temp_dir().join(format!("notstrata_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("models/qwen4")).unwrap();
        fs::write(dir.join("models/qwen4/model.rad"), b"RAD1").unwrap();
        fs::write(dir.join("models/qwen4/engram-bf16.gguf"), b"GGUF").unwrap();
        let cfg_p = dir.join("config.json");
        Config::default().save_atomic(&cfg_p).unwrap();
        let loaded = Config::load(&cfg_p).unwrap();
        let found = models::scan_models(&dir.join("models"));
        assert_eq!(found.len(), 2);
        let (c1, _, b1) = ui::handle_request("GET /api/status HTTP/1.1", &dir, Some(&loaded));
        assert_eq!(c1, "200 OK");
        assert!(String::from_utf8(b1)
            .unwrap()
            .contains("\"vram_reserve_mib\":2048"));
        let (c2, _, b2) = ui::handle_request("GET /api/catalog HTTP/1.1", &dir, Some(&loaded));
        assert_eq!(c2, "200 OK");
        assert!(String::from_utf8(b2).unwrap().contains("\"fast_prefill\""));
        let (c3, _, b3) = ui::handle_request("GET /api/sensors HTTP/1.1", &dir, Some(&loaded));
        assert_eq!(c3, "200 OK");
        assert!(String::from_utf8(b3).unwrap().contains("\"host\""));
        let _ = fs::remove_dir_all(&dir);
    }
}
