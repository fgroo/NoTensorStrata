// PID-only process tracking and stop (never pattern-kills). Works on Linux and Windows.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn pid_file(root: &Path) -> PathBuf {
    root.join("logs").join("notstrata.pid")
}

pub fn write_pid(root: &Path, pid: u32) -> Result<(), String> {
    let p = pid_file(root);
    if let Some(dir) = p.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
    }
    fs::write(&p, format!("{}\n", pid)).map_err(|e| format!("write {}: {}", p.display(), e))
}

pub fn read_pid(root: &Path) -> Option<u32> {
    fs::read_to_string(pid_file(root))
        .ok()?
        .trim()
        .parse::<u32>()
        .ok()
}

pub fn clear_pid(root: &Path) {
    let _ = fs::remove_file(pid_file(root));
}

pub fn is_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        // On Linux, /proc/<pid> exists even for <defunct> zombies; check /proc/<pid>/stat
        // state byte (after the last ')') so a zombie is never reported as alive.
        let stat_p = format!("/proc/{}/stat", pid);
        if let Ok(stat) = fs::read_to_string(&stat_p) {
            if let Some(rest) = stat.rsplit_once(')') {
                let state = rest.1.trim_start().as_bytes().first().copied();
                return !matches!(state, Some(b'Z') | Some(b'X') | Some(b'x'));
            }
            return true;
        }
        Path::new(&format!("/proc/{}", pid)).exists()
    }
    #[cfg(windows)]
    {
        Command::new("tasklist")
            .args(["/FI", &format!("PID eq {}", pid), "/NH"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains(&pid.to_string()))
            .unwrap_or(false)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

/// Stops exactly `pid` (never pattern-kills).
pub fn stop_pid(pid: u32) -> Result<(), String> {
    if !is_alive(pid) {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
        for _ in 0..30 {
            if !is_alive(pid) {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let status = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status()
            .map_err(|e| format!("kill -KILL {}: {}", pid, e))?;
        if status.success() || !is_alive(pid) {
            Ok(())
        } else {
            Err(format!("failed to stop PID {}", pid))
        }
    }
    #[cfg(windows)]
    {
        let status = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status()
            .map_err(|e| format!("taskkill /PID {}: {}", pid, e))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("taskkill failed for PID {}", pid))
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(format!("unsupported OS for stop_pid({})", pid))
    }
}
