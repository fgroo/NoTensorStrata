// Tiny std::net::TcpListener HTTP server for the unified embedded dashboard.
// Uses the exact same sensors, ui_catalog.json, presets, and requests-*.jsonl telemetry as strata/notstrata.
use crate::catalog::Catalog;
use crate::config::{self, Config};
use crate::doctor;
use crate::json::Json;
use crate::models;
use crate::proc;
use crate::sensors;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;

const UI_HTML: &str = include_str!("ui.html");

pub fn status_json(root: &Path, cfg: Option<&Config>) -> Json {
    let pid = proc::read_pid(root);
    let running = pid.map(proc::is_alive).unwrap_or(false);
    let mut m = BTreeMap::new();
    m.insert("root".into(), Json::Str(root.display().to_string()));
    m.insert("os".into(), Json::Str(std::env::consts::OS.to_string()));
    m.insert("arch".into(), Json::Str(std::env::consts::ARCH.to_string()));
    m.insert(
        "version".into(),
        Json::Str(env!("CARGO_PKG_VERSION").to_string()),
    );
    m.insert(
        "pid".into(),
        pid.map(|p| Json::Num(p as f64)).unwrap_or(Json::Null),
    );
    m.insert("running".into(), Json::Bool(running));
    if let Some(c) = cfg {
        m.insert("active_model".into(), Json::Str(c.active_model.clone()));
        m.insert("preset".into(), Json::Str(c.preset.clone()));
        m.insert(
            "models_dir".into(),
            Json::Str(
                config::resolve_rel(root, &c.models_dir)
                    .display()
                    .to_string(),
            ),
        );
        m.insert(
            "vram_reserve_mib".into(),
            Json::Num(c.vram_reserve_mib as f64),
        );
        m.insert("ple_io".into(), Json::Str(c.ple_io.clone()));
        m.insert("kv".into(), Json::Str(c.kv.clone()));
        m.insert("port".into(), Json::Num(c.port as f64));
        let mut profiles = Vec::new();
        for (name, e) in &c.models {
            let mut po = BTreeMap::new();
            let exe = config::engine_exe_path(root, &e.engine, cfg!(windows));
            let mdir = config::resolve_rel(root, &c.models_dir);
            let mpath = config::resolve_rel(&mdir, &e.model);
            po.insert("name".into(), Json::Str(name.clone()));
            po.insert(
                "family".into(),
                e.family.clone().map(Json::Str).unwrap_or(Json::Null),
            );
            po.insert("engine".into(), Json::Str(exe.display().to_string()));
            po.insert("engine_exists".into(), Json::Bool(exe.is_file()));
            po.insert("model".into(), Json::Str(mpath.display().to_string()));
            po.insert("model_exists".into(), Json::Bool(mpath.is_file()));
            po.insert(
                "ple".into(),
                e.ple
                    .as_ref()
                    .map(|p| Json::Str(config::resolve_rel(&mdir, p).display().to_string()))
                    .unwrap_or(Json::Null),
            );
            po.insert("ctx".into(), Json::Num(e.ctx as f64));
            po.insert(
                "start_cmd".into(),
                Json::Str(format!("notstrata start {}", name)),
            );
            profiles.push(Json::Obj(po));
        }
        m.insert("profiles".into(), Json::Arr(profiles));
    } else {
        m.insert("active_model".into(), Json::Str("(no config.json)".into()));
        m.insert("preset".into(), Json::Str("balanced".into()));
        m.insert(
            "models_dir".into(),
            Json::Str(root.join("models").display().to_string()),
        );
        m.insert(
            "vram_reserve_mib".into(),
            Json::Num(config::DEFAULT_RESERVE_MIB as f64),
        );
        m.insert("ple_io".into(), Json::Str("direct".into()));
        m.insert("kv".into(), Json::Str("nvfp4".into()));
        m.insert("port".into(), Json::Num(config::DEFAULT_PORT as f64));
        m.insert("profiles".into(), Json::Arr(vec![]));
    }
    Json::Obj(m)
}

fn logs_tail_json(root: &Path) -> Json {
    let logs_dir = root.join("logs");
    let mut entries: Vec<_> = fs::read_dir(&logs_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".log"))
                .collect()
        })
        .unwrap_or_default();
    entries.sort_by_key(|e| e.file_name());
    let mut m = BTreeMap::new();
    if let Some(last) = entries.last() {
        let name = last.file_name().to_string_lossy().to_string();
        let text = fs::read_to_string(last.path()).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        let from = lines.len().saturating_sub(60);
        m.insert("file".into(), Json::Str(name));
        m.insert("tail".into(), Json::Str(lines[from..].join("\n")));
    } else {
        m.insert("file".into(), Json::Null);
        m.insert("tail".into(), Json::Str(String::new()));
    }
    Json::Obj(m)
}

pub fn handle_request(
    req_line: &str,
    root: &Path,
    cfg: Option<&Config>,
) -> (&'static str, &'static str, Vec<u8>) {
    let path = req_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/");
    match path {
        "/" | "/index.html" => (
            "200 OK",
            "text/html; charset=utf-8",
            UI_HTML.as_bytes().to_vec(),
        ),
        "/api/status" => (
            "200 OK",
            "application/json",
            status_json(root, cfg).to_compact().into_bytes(),
        ),
        "/api/sensors" => (
            "200 OK",
            "application/json",
            sensors::snapshot_to_json(&sensors::collect(root))
                .to_compact()
                .into_bytes(),
        ),
        "/api/catalog" => {
            let body = Catalog::load_embedded()
                .map(|c| c.to_json().to_compact())
                .unwrap_or_else(|_| "{}".into());
            ("200 OK", "application/json", body.into_bytes())
        }
        "/api/doctor" => (
            "200 OK",
            "application/json",
            doctor::checks_to_json(&doctor::run_doctor(root, cfg, false))
                .to_compact()
                .into_bytes(),
        ),
        "/api/models" => {
            let mdir = cfg
                .map(|c| config::resolve_rel(root, &c.models_dir))
                .unwrap_or_else(|| root.join("models"));
            (
                "200 OK",
                "application/json",
                models::models_to_json(&models::scan_models(&mdir))
                    .to_compact()
                    .into_bytes(),
            )
        }
        "/api/logs" => (
            "200 OK",
            "application/json",
            logs_tail_json(root).to_compact().into_bytes(),
        ),
        "/api/config" => {
            let body = cfg
                .map(|c| c.to_json().to_pretty())
                .unwrap_or_else(|| "{}\n".to_string());
            ("200 OK", "application/json", body.into_bytes())
        }
        _ => ("404 Not Found", "text/plain", b"not found\n".to_vec()),
    }
}

fn serve_conn(mut stream: TcpStream, root: &Path, cfg: Option<&Config>) {
    let mut buf = [0u8; 2048];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let text = String::from_utf8_lossy(&buf[..n]);
    let line = text.lines().next().unwrap_or("");
    let (code, ctype, body) = handle_request(line, root, cfg);
    let hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        code, ctype, body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(&body);
}

pub fn serve_ui(root: &Path, cfg: Option<&Config>, port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    println!(
        "notstrata ui: http://{}/  (Ctrl+C to stop, PID {})",
        addr,
        std::process::id()
    );
    for stream in listener.incoming().flatten() {
        serve_conn(stream, root, cfg);
    }
    Ok(())
}
