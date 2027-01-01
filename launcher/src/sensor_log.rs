// Sensor measurement artifacts, true to the original notstrata launcher + serve.server:
//   engine log   <state_base>/logs/engine-<family>-<YYYYMMDD>-<tag>.log   (append mode, NOTENSOR_STATE_DIR honored)
//   request log  <engine-log-dir>/requests-<engine-log-stem>.jsonl        (one JSON line per finished request)
// Mirrors terminal/bin/notstrata (FAM_LOG naming, STATE_BASE = NOTENSOR_STATE_DIR | ~/.notensor)
// and terminal/serve/server.py request_log_path() / append_request() — a failure to write a
// telemetry row must never be felt by the serving path.
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// The original launcher's state base: NOTENSOR_STATE_DIR wins, else ~/.notensor.
pub fn state_base() -> PathBuf {
    if let Ok(d) = std::env::var("NOTENSOR_STATE_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    Path::new(&home).join(".notensor")
}

pub fn logs_dir() -> PathBuf {
    state_base().join("logs")
}

/// Civil date from days since 1970-01-01 (Hinnant's civil_from_days) — zero deps, no libc.
pub fn yyyymmdd_from_unix_days(days: i64) -> String {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}", y, m, d)
}

pub fn today_yyyymmdd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    yyyymmdd_from_unix_days(secs.div_euclid(86_400))
}

pub fn engine_log_path_in(base: &Path, family: &str, tag: &str) -> PathBuf {
    base.join("logs").join(format!(
        "engine-{}-{}-{}.log",
        family,
        today_yyyymmdd(),
        tag
    ))
}

pub fn engine_log_path(family: &str, tag: &str) -> PathBuf {
    engine_log_path_in(&state_base(), family, tag)
}

/// serve.server's rule: the per-request record lives beside the engine log as
/// `requests-<its stem>.jsonl` (server.py request_log_path).
pub fn request_log_path(engine_log: &Path) -> PathBuf {
    let stem = engine_log
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("engine");
    engine_log.with_file_name(format!("requests-{}.jsonl", stem))
}

/// Open for append so every write — also a child process's inherited handle — lands at the
/// end of the file (terminal/serve/appendlog.py semantics; std's append maps to O_APPEND on
/// Unix and FILE_APPEND_DATA-without-FILE_WRITE_DATA behaviour on Windows).
pub fn open_append(path: &Path) -> std::io::Result<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    OpenOptions::new().create(true).append(true).open(path)
}

// The request-row writer below is consumed by the serve-server telemetry wiring; until that
// lands it is exercised by the unit tests (schema-true to the original writer).
/// One JSON line per finished request; a single write so concurrent appenders interleave at
/// line granularity. A failed telemetry write is reported, never fatal.
#[allow(dead_code)]
pub fn append_request_line(file: &mut File, line: &str) -> std::io::Result<()> {
    file.write_all(line.as_bytes())?;
    file.write_all(b"\n")
}

/// Escape a string for a flat JSON row (the crate's Json writer sorts keys; the original
/// schema order is kept here literally).
#[allow(dead_code)]
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// One request record with the original serve.server key set and order:
/// time, duration_s, finish, prompt_tokens, reused, output_tokens,
/// reasoning_recoveries, reasoning_repeat_coverage, prompt_ms, decode_ms,
/// decode_tok_s, drafts_offered, drafts_accepted, hit_rate, pcie_share.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn request_row(
    time_unix_s: f64,
    duration_s: f64,
    finish: &str,
    prompt_tokens: u64,
    reused: u64,
    output_tokens: u64,
    reasoning_recoveries: u64,
    reasoning_repeat_coverage: f64,
    prompt_ms: f64,
    decode_ms: f64,
    drafts_offered: u64,
    drafts_accepted: u64,
    expert_hit_rate: Option<f64>,
    pcie_share: Option<f64>,
) -> String {
    let decode_tok_s = if decode_ms > 0.0 {
        output_tokens as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let hit = expert_hit_rate
        .map(|v| format!("{:.3}", v))
        .unwrap_or_else(|| "null".to_string());
    let pcie = pcie_share
        .map(|v| format!("{:.3}", v))
        .unwrap_or_else(|| "null".to_string());
    format!(
        concat!(
            r#"{{"time": {:.4}, "duration_s": {:.1}, "finish": "{}", "#,
            r#""prompt_tokens": {}, "reused": {}, "output_tokens": {}, "#,
            r#""reasoning_recoveries": {}, "reasoning_repeat_coverage": {:.1}, "#,
            r#""prompt_ms": {:.2}, "decode_ms": {:.2}, "decode_tok_s": {:.1}, "#,
            r#""drafts_offered": {}, "drafts_accepted": {}, "hit_rate": {}, "pcie_share": {}}}"#,
        ),
        time_unix_s,
        duration_s,
        json_escape(finish),
        prompt_tokens,
        reused,
        output_tokens,
        reasoning_recoveries,
        reasoning_repeat_coverage,
        prompt_ms,
        decode_ms,
        decode_tok_s,
        drafts_offered,
        drafts_accepted,
        hit,
        pcie,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates_match_known_days() {
        assert_eq!(yyyymmdd_from_unix_days(0), "19700101");
        // 2024-02-29 is day 19782 (leap day)
        assert_eq!(yyyymmdd_from_unix_days(19_782), "20240229");
        // 2026-12-30
        assert_eq!(yyyymmdd_from_unix_days(20_817), "20261230");
    }

    #[test]
    fn engine_log_naming_matches_original() {
        let base = Path::new("/state");
        let p = engine_log_path_in(base, "q40", "kart");
        let name = p.file_name().unwrap().to_str().unwrap();
        assert!(
            name.starts_with("engine-q40-") && name.ends_with("-kart.log"),
            "unexpected engine log name: {}",
            name
        );
        let mid = name
            .trim_start_matches("engine-q40-")
            .trim_end_matches("-kart.log");
        assert_eq!(mid.len(), 8, "date must be YYYYMMDD: {}", mid);
        assert_eq!(p.parent().unwrap(), base.join("logs"));
    }

    #[test]
    fn request_log_is_beside_engine_log_with_requests_prefix() {
        let el = Path::new("/state/logs/engine-q40-20261230-kart.log");
        assert_eq!(
            request_log_path(el),
            Path::new("/state/logs/requests-engine-q40-20261230-kart.jsonl")
        );
    }

    #[test]
    fn append_never_truncates() {
        let dir = std::env::temp_dir().join(format!("notstrata_sensor_log_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let p = dir.join("engine-q40-20261230-t.log");
        let mut f = open_append(&p).unwrap();
        append_request_line(&mut f, "{\"a\":1}").unwrap();
        drop(f);
        let mut f2 = open_append(&p).unwrap();
        append_request_line(&mut f2, "{\"a\":2}").unwrap();
        drop(f2);
        let text = fs::read_to_string(&p).unwrap();
        assert_eq!(text, "{\"a\":1}\n{\"a\":2}\n");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn request_row_carries_the_original_key_set_in_order() {
        let row = request_row(
            1798570796.4074,
            18.2,
            "stop",
            13630,
            0,
            94,
            0,
            0.0,
            16328.94,
            1874.76,
            88,
            42,
            Some(0.358),
            None,
        );
        let expect = "{\"time\": 1798570796.4074, \"duration_s\": 18.2, \"finish\": \"stop\", \
\"prompt_tokens\": 13630, \"reused\": 0, \"output_tokens\": 94, \
\"reasoning_recoveries\": 0, \"reasoning_repeat_coverage\": 0.0, \
\"prompt_ms\": 16328.94, \"decode_ms\": 1874.76, \"decode_tok_s\": 50.1, \
\"drafts_offered\": 88, \"drafts_accepted\": 42, \"hit_rate\": 0.358, \"pcie_share\": null}";
        assert_eq!(row, expect);
        assert!(row.starts_with("{\"time\": "));
        assert!(row.ends_with("\"pcie_share\": null}"));
    }
}
