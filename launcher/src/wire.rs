// Engine stdio wire protocol — the Rust supervisor (replaces serve.server for serving):
// spawn the engine with `--serve` + stdin/stdout pipes (stderr -> engine log), read the
// READY line, then one sequence at a time:
//   GEN <max_new> temperature=<t> seed=<s> <ids...>   ->  "T <id>" lines ... "DONE ..."
// Every wire line read is teed into the engine log via a persistent append handle.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub struct Engine {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    pub ready_line: String,
    supports_stop: bool,
    log_path: PathBuf,
    log_file: Option<File>,
    alive: Arc<AtomicBool>,
}

/// Parse the finish reason (5th argument) from an engine DONE line:
/// `DONE <gen_n> <prompt_n> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> ...`
pub fn parse_done_finish(line: &str) -> Option<String> {
    let mut it = line.split_whitespace();
    if it.next()? != "DONE" {
        return None;
    }
    // Skip gen_n, prompt_n, prompt_ms, decode_ms; take finish_reason.
    let finish = it.nth(4)?;
    if matches!(finish, "stop" | "length" | "cancel" | "nonfinite" | "hold") {
        Some(finish.to_string())
    } else {
        None
    }
}

impl Engine {
    /// Spawn the engine in stdio serve mode and wait for READY. `args` must NOT contain
    /// --serve (added here). Blocks until READY.
    pub fn spawn(
        exe: &Path,
        args: &[String],
        env_vars: &BTreeMap<String, String>,
        log_path: &Path,
        alive: Arc<AtomicBool>,
    ) -> Result<Engine, String> {
        if let Some(parent) = log_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
        }
        let lf = crate::sensor_log::open_append(log_path)
            .map_err(|e| format!("open {}: {}", log_path.display(), e))?;
        let le = lf.try_clone().map_err(|e| e.to_string())?;
        let mut cmd = Command::new(exe);
        cmd.arg("--serve");
        for a in args {
            if a != "--serve" {
                cmd.arg(a);
            }
        }
        for (k, v) in env_vars {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(le));
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {}", exe.display(), e))?;
        // Liveness gate: an engine that dies before READY reports via its own stderr (log).
        std::thread::sleep(Duration::from_millis(1500));
        if let Some(status) = child
            .try_wait()
            .map_err(|e| format!("engine wait: {}", e))?
        {
            alive.store(false, Ordering::Release);
            let tail = std::fs::read_to_string(log_path)
                .ok()
                .and_then(|t| {
                    t.lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .map(ToString::to_string)
                })
                .unwrap_or_else(|| "(no output)".into());
            return Err(format!("engine died immediately ({}): {}", status, tail));
        }
        let stdout = child.stdout.take().ok_or("engine stdout not captured")?;
        let stdin = child.stdin.take().ok_or("engine stdin not captured")?;
        let mut eng = Engine {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            ready_line: String::new(),
            supports_stop: false,
            log_path: log_path.to_path_buf(),
            log_file: Some(lf),
            alive,
        };
        eng.wait_ready()?;
        eng.alive.store(true, Ordering::Release);
        Ok(eng)
    }

    fn tee(&mut self, line: &str) {
        if let Some(f) = &mut self.log_file {
            let _ = writeln!(f, "{}", line);
        }
    }

    /// Read wire lines until one starts with READY; every line is teed to the log.
    fn wait_ready(&mut self) -> Result<(), String> {
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("engine stdout read: {}", e))?;
            if n == 0 {
                self.alive.store(false, Ordering::Release);
                return Err(format!(
                    "engine closed stdout before READY — last log line: {}",
                    std::fs::read_to_string(&self.log_path)
                        .ok()
                        .and_then(|t| t
                            .lines()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .map(ToString::to_string))
                        .unwrap_or_else(|| "(no output)".into())
                ));
            }
            let line = line.trim_end();
            self.tee(line);
            match line.strip_prefix("READY") {
                Some(rest) => {
                    self.ready_line = format!("READY{}", rest);
                    self.supports_stop = rest.split_whitespace().any(|tok| tok == "stop");
                    return Ok(());
                }
                None => {
                    if let Some(status) = self
                        .child
                        .try_wait()
                        .map_err(|e| format!("engine wait: {}", e))?
                    {
                        self.alive.store(false, Ordering::Release);
                        return Err(format!("engine exited ({}) before READY", status));
                    }
                }
            }
        }
    }

    /// One GEN sequence (non-streaming): returns (ids, finish_reason).
    pub fn gen(
        &mut self,
        max_new: u32,
        temperature: f64,
        seed: u32,
        ids: &[u32],
        stop_id: Option<u32>,
    ) -> Result<(Vec<u32>, String), String> {
        let mut noop = |_: u32| {};
        self.gen_stream(max_new, temperature, seed, ids, stop_id, &mut noop)
    }

    /// One GEN sequence. Returns (ids, finish_reason). Always drains until DONE so the
    /// stdio wire stays strictly synchronized across back-to-back requests.
    pub fn gen_stream(
        &mut self,
        max_new: u32,
        temperature: f64,
        seed: u32,
        ids: &[u32],
        stop_id: Option<u32>,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<(Vec<u32>, String), String> {
        let ids_str: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        writeln!(
            self.stdin,
            "GEN {} temperature={} seed={} {}",
            max_new,
            temperature,
            seed,
            ids_str.join(" ")
        )
        .map_err(|e| {
            self.alive.store(false, Ordering::Release);
            format!("engine stdin write: {} (engine died?)", e)
        })?;
        let _ = self.stdin.flush();

        let mut done_finish: Option<String> = None;
        let mut hit_stop = false;
        let deadline = std::time::Instant::now() + Duration::from_secs(600);
        let mut out = Vec::new();
        loop {
            let mut line = String::new();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("engine stdout read: {}", e))?;
            if n == 0 {
                self.alive.store(false, Ordering::Release);
                return Err("engine closed stdout mid-generation".into());
            }
            let line = line.trim_end();
            self.tee(line);
            if let Some(id) = line
                .strip_prefix("T ")
                .and_then(|x| x.trim().parse::<u32>().ok())
            {
                if !hit_stop {
                    out.push(id);
                    on_token(id);
                    if stop_id == Some(id) {
                        hit_stop = true;
                        if self.supports_stop {
                            let _ = writeln!(self.stdin, "STOP");
                            let _ = self.stdin.flush();
                        }
                    }
                }
            } else if line.starts_with("DONE") {
                done_finish = parse_done_finish(line);
                break;
            } else if line.starts_with("READY") {
                break;
            }
            if std::time::Instant::now() > deadline {
                return Err("generation exceeded 600 s without DONE".into());
            }
        }
        let finish = if hit_stop {
            "stop".to_string()
        } else {
            done_finish.unwrap_or_else(|| "length".to_string())
        };
        Ok((out, finish))
    }

    #[allow(dead_code)] // used by down-style tooling paths and future supervision
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn is_alive(&mut self) -> bool {
        let up = matches!(self.child.try_wait(), Ok(None));
        self.alive.store(up, Ordering::Release);
        up
    }

    /// TERM, then wait up to 3 s, then KILL. Removes the engine from the process table.
    pub fn stop(&mut self) -> Result<(), String> {
        self.alive.store(false, Ordering::Release);
        let pid = self.child.id();
        #[cfg(unix)]
        {
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
        }
        #[cfg(windows)]
        {
            let _ = Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .status();
        }
        for _ in 0..30 {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        self.child.kill().map_err(|e| format!("kill {}: {}", pid, e))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
        if matches!(self.child.try_wait(), Ok(None) | Err(_)) {
            let _ = self.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_engine_done_finish_reasons() {
        assert_eq!(
            parse_done_finish("DONE 42 128 31.4 512.0 stop 35 40 64 0"),
            Some("stop".into())
        );
        assert_eq!(
            parse_done_finish("DONE 64 128 31.4 800.0 length 0 0 0"),
            Some("length".into())
        );
        assert_eq!(
            parse_done_finish("DONE 0 128 10.0 0.0 cancel 0 0 0"),
            Some("cancel".into())
        );
        assert_eq!(parse_done_finish("DONE 0 10 1.0 0.0 nonfinite"), Some("nonfinite".into()));
        assert_eq!(parse_done_finish("READY 262144 stop"), None);
    }
}
