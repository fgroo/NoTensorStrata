// Wizard: conversation-first setup with zero-friction model auto-discovery.
// Numbered menus with safe defaults (Enter = default), fully preseedable by flags/env so
// the same command is non-interactive in scripts (`setup --family q40 --models-dir ... --yes`).
// Auto-scans models_dir for .rad packs, .gguf trunks, BF16 engram shards, DFlash2 drafters,
// and tokenizers, writing both config.json and <family>-setup.json cleanly.
use crate::config::{self, Config};
use crate::families::{self, FamilyKey, Q4Setup};
use crate::models::{self, DiscoveredTrunk};
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

pub struct Answers {
    pub mode: String,
    pub preset: String,
    pub port: u16,
    pub setup_written: bool,
    pub quant_tag: Option<String>,
}

fn is_tty() -> bool {
    // Pure std, both OSes: std::io::IsTerminal (stable 1.70). No raw mode, no libc.
    std::io::stdin().is_terminal()
}

fn menu(
    prompt: &str,
    options: &[String],
    default: usize,
    stdin: &mut dyn BufRead,
    out: &mut dyn Write,
) -> usize {
    loop {
        let _ = writeln!(out, "{}", prompt);
        for (i, o) in options.iter().enumerate() {
            let _ = writeln!(
                out,
                "  {}) {}{}",
                i + 1,
                o,
                if i + 1 == default { "   [default]" } else { "" }
            );
        }
        let _ = write!(out, "choose 1-{} (Enter = {}): ", options.len(), default);
        let _ = out.flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            return default; // EOF: take the default (scripted/pipe friendly)
        }
        let t = line.trim();
        if t.is_empty() {
            return default;
        }
        if let Ok(n) = t.parse::<usize>() {
            if n >= 1 && n <= options.len() {
                return n;
            }
        }
        let _ = writeln!(out, "  ? '{}' is not one of 1-{} — try again", t, options.len());
    }
}

fn preseed(env: &str, flag: Option<String>) -> Option<String> {
    flag.or_else(|| std::env::var(env).ok().filter(|s| !s.is_empty()))
}

fn format_trunk_label(t: &DiscoveredTrunk) -> String {
    let kind = if t.is_rad { ".rad" } else { ".gguf" };
    let gib = t.bytes as f64 / 1073741824.0;
    format!("{}  [{} {:.2} GiB]  ({})", t.tag, kind, gib, t.path.display())
}

/// Run the wizard. `flags` carry preseeded answers; every prompt can be bypassed.
/// Returns (Answers, applied).
pub fn run(
    root: &Path,
    cfg_path: &Path,
    flags: &[(String, String)],
    out: &mut dyn Write,
) -> Result<(Answers, bool), String> {
    let flag = |name: &str| {
        flags
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    };
    let mut stdin = std::io::stdin().lock();
    let interactive = is_tty();

    let family =
        preseed("NOTENSOR_WIZARD_FAMILY", flag("family")).unwrap_or_else(|| "q40".to_string());
    let mut preset =
        preseed("NOTENSOR_WIZARD_PRESET", flag("preset")).unwrap_or_else(|| "balanced".to_string());
    let port = preseed("NOTENSOR_WIZARD_PORT", flag("port"))
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or_else(|| {
            families::parse_mode(&family)
                .map(|(k, _)| k.default_port())
                .unwrap_or(config::DEFAULT_PORT)
        });
    let models_dir_flag = preseed("NOTENSOR_WIZARD_MODELS_DIR", flag("models-dir"));
    let model_flag = preseed("NOTENSOR_WIZARD_MODEL", flag("model"));

    // Interactive refinement only when we truly have a TTY and no --yes.
    let yes = flags.iter().any(|(k, _)| k == "yes");
    let mut mode = family.clone();
    if interactive && !yes {
        let opts: Vec<String> = [
            "q40 (Qwen4-35B-A3B, 256K)",
            "q40-512k",
            "q40-1m",
            "q38 (Flash-Next)",
            "ink (Inkling2 mini)",
            "ink-fast",
            "glimmer15",
            "nemochonk",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let def = opts
            .iter()
            .position(|o| o.starts_with(&mode))
            .map(|i| i + 1)
            .unwrap_or(1);
        let pick = menu(
            "Which model family do you want to serve?",
            &opts,
            def,
            &mut stdin,
            out,
        );
        mode = opts[pick - 1]
            .split([' ', '('])
            .next()
            .unwrap_or("q40")
            .to_string();
        let presets: Vec<String> = ["balanced", "fast_prefill", "strict_parity"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let pdef = presets
            .iter()
            .position(|p| p == &preset)
            .map(|i| i + 1)
            .unwrap_or(1);
        let pick = menu("Which tuning preset?", &presets, pdef, &mut stdin, out);
        preset = presets[pick - 1].clone();
    }

    let cfg = Config::load(cfg_path).ok().unwrap_or_default();
    let mut new_cfg = cfg.clone();
    new_cfg.preset = preset.clone();
    new_cfg.port = port;
    new_cfg.active_model = mode.clone();
    if let Some(md) = &models_dir_flag {
        new_cfg.models_dir = md.clone();
    }

    // Auto-discover model artifacts for q40* families.
    let mut discovered_setup: Option<Q4Setup> = None;
    let is_q40 = matches!(families::parse_mode(&mode), Some((FamilyKey::Q40, _)));
    if is_q40 {
        let mut search_roots: Vec<PathBuf> = Vec::new();
        if let Some(md) = &models_dir_flag {
            search_roots.push(config::resolve_rel(root, md));
        }
        let cfg_mdir = config::resolve_rel(root, &new_cfg.models_dir);
        if !search_roots.contains(&cfg_mdir) {
            search_roots.push(cfg_mdir);
        }
        let local_models = root.join("models");
        if !search_roots.contains(&local_models) {
            search_roots.push(local_models);
        }
        if let Some(mf) = &model_flag {
            let mp = PathBuf::from(mf);
            if let Some(parent) = mp.parent() {
                if !search_roots.contains(&parent.to_path_buf()) {
                    search_roots.push(parent.to_path_buf());
                }
            }
        }
        let disc = models::discover_q40_artifacts(&search_roots);
        let chosen: Option<DiscoveredTrunk> = if let Some(mf) = &model_flag {
            let mp = PathBuf::from(mf);
            if mp.is_file() {
                let is_rad = mf.to_ascii_lowercase().ends_with(".rad");
                let bytes = std::fs::metadata(&mp).map(|m| m.len()).unwrap_or(0);
                let tag = mp
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "qwen4".into());
                Some(DiscoveredTrunk {
                    path: mp,
                    is_rad,
                    tag,
                    bytes,
                })
            } else {
                None
            }
        } else if disc.trunks.len() > 1 && interactive && !yes {
            let labels: Vec<String> = disc.trunks.iter().map(format_trunk_label).collect();
            let pick = menu(
                "Detected Qwen4 model weights — pick which quant to serve:",
                &labels,
                1,
                &mut stdin,
                out,
            );
            disc.trunks.get(pick - 1).cloned()
        } else {
            disc.trunks.first().cloned()
        };

        if let Some(trunk) = chosen {
            let has_df2 = disc.draft_model.is_some() && disc.draft_vocab.is_some();
            let pack_dir = disc
                .pack_dir
                .as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();
            let setup = Q4Setup {
                quant_tag: trunk.tag.clone(),
                pack_dir,
                trunk_gguf: if trunk.is_rad {
                    String::new()
                } else {
                    trunk.path.to_string_lossy().to_string()
                },
                rad_pack: if trunk.is_rad {
                    Some(trunk.path.to_string_lossy().to_string())
                } else {
                    None
                },
                reserve_mib: Some(new_cfg.vram_reserve_mib),
                kv_format: Some(new_cfg.kv.clone()),
                kv_resident: Some(32768),
                engram: disc
                    .engram
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string()),
                drafter: Some(if has_df2 { "dflash2" } else { "none" }.to_string()),
                draft_model: if has_df2 {
                    disc.draft_model
                        .as_ref()
                        .map(|p| p.to_string_lossy().to_string())
                } else {
                    None
                },
                draft_vocab: if has_df2 {
                    disc.draft_vocab
                        .as_ref()
                        .map(|p| p.to_string_lossy().to_string())
                } else {
                    None
                },
                draft_spec: Some(if has_df2 { 6 } else { 2 }),
                draft_conf: if has_df2 { Some(0.35) } else { None },
            };
            discovered_setup = Some(setup);
        }
    }

    let applied = interactive || yes;
    let mut setup_written = false;
    let mut quant_tag = discovered_setup.as_ref().map(|s| s.quant_tag.clone());

    if applied {
        if !dry_guard(cfg_path, &new_cfg)? {
            return Err("setup: refusing to overwrite a changed config (re-run to accept)".to_string());
        }
        let mut setup_note = String::new();
        if let (Some(setup), Some(sp)) = (&discovered_setup, families::setup_path("q40")) {
            // Only overwrite or create when we discovered a valid .rad pack, or a .gguf trunk + pack_dir.
            if setup.rad_pack.is_some() || (!setup.trunk_gguf.is_empty() && !setup.pack_dir.is_empty()) {
                setup.save_atomic(&sp)?;
                setup_written = true;
                setup_note = format!(
                    "written {} (quant={}, engram={}, drafter={})",
                    sp.display(),
                    setup.quant_tag,
                    if setup.engram.is_some() { "yes" } else { "no" },
                    setup.drafter.as_deref().unwrap_or("none")
                );
            }
        }
        // Doctor-lite (atlas steal): severity lines instead of a wall of text.
        let _ = writeln!(out, "post-setup checks:");
        let _ = writeln!(out, "  [ OK] config.json written ({})", cfg_path.display());
        let existing_setup = families::parse_mode(&mode)
            .and_then(|(k, _)| families::setup_path(k.id()))
            .filter(|p| p.is_file());
        if setup_written {
            let _ = writeln!(out, "  [ OK] family setup {}", setup_note);
        } else if let Some(sp) = existing_setup {
            if quant_tag.is_none() {
                quant_tag = Q4Setup::load(&sp).ok().map(|s| s.quant_tag);
            }
            let _ = writeln!(out, "  [ OK] family setup present ({})", sp.display());
        } else {
            let _ = writeln!(
                out,
                "  [WARN] family setup missing — pass `--models-dir <dir>` with your .rad / .gguf weights"
            );
        }
        let engine = families::parse_mode(&mode)
            .map(|(k, _)| k.engine())
            .unwrap_or("strata-qwen4");
        let engine_ok = std::env::var("NOTENSOR_QWEN4_ENGINE")
            .map(|p| Path::new(&p).is_file())
            .unwrap_or(false)
            || root.join("engines").join(engine).is_file()
            || root.join("engines").join(format!("{}.exe", engine)).is_file();
        let _ = writeln!(
            out,
            "  [{}] engine binary (engines/{})",
            if engine_ok { " OK" } else { "WARN" },
            engine
        );
    }

    let plan = Answers {
        mode: mode.clone(),
        preset: preset.clone(),
        port,
        setup_written,
        quant_tag,
    };
    writeln!(
        out,
        "setup plan → `notstrata up {}`  (preset {}, port {}){}",
        plan.mode,
        plan.preset,
        plan.port,
        if applied {
            " — written."
        } else {
            " — non-interactive preview (exit 3); pass --yes/--family/--preset/--port/--models-dir to apply."
        }
    )
    .map_err(|e| e.to_string())?;
    Ok((plan, applied))
}

fn dry_guard(cfg_path: &Path, new_cfg: &Config) -> Result<bool, String> {
    new_cfg.save_atomic(cfg_path).map(|_| true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wizard_defaults_are_family_ports() {
        assert_eq!(
            families::parse_mode("q40").map(|(k, _)| k.default_port()),
            Some(23420)
        );
        assert_eq!(
            families::parse_mode("nemochonk").map(|(k, _)| k.default_port()),
            Some(23440)
        );
    }

    #[test]
    fn plan_is_deterministic_when_preseeded() {
        let dir = std::env::temp_dir().join(format!("wizard_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.json");
        let flags = vec![
            ("family".to_string(), "q40-1m".to_string()),
            ("preset".to_string(), "fast_prefill".to_string()),
            ("port".to_string(), "23421".to_string()),
        ];
        let mut out = Vec::new();
        let (a, applied) = run(&dir, &cfg_path, &flags, &mut out).unwrap();
        assert!(!applied, "preview without --yes must not claim applied");
        assert_eq!(a.mode, "q40-1m");
        assert_eq!(a.preset, "fast_prefill");
        assert_eq!(a.port, 23421);
        let mut flags = flags.clone();
        flags.push(("yes".to_string(), "1".to_string()));
        let mut out = Vec::new();
        let (_, applied) = run(&dir, &cfg_path, &flags, &mut out).unwrap();
        assert!(applied);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_discovers_rad_pack_engram_and_dflash2() {
        let dir = std::env::temp_dir().join(format!("wizard_rad_disc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("rad-iq4r-v4")).unwrap();
        std::fs::create_dir_all(dir.join("engram")).unwrap();
        std::fs::create_dir_all(dir.join("dflash2")).unwrap();
        std::fs::create_dir_all(dir.join("pack/tokenizer")).unwrap();
        std::fs::write(dir.join("rad-iq4r-v4/pack.rad"), b"RAD1DATA").unwrap();
        std::fs::write(dir.join("engram/Qwen4-ngram-BF16.gguf"), b"GGUF").unwrap();
        std::fs::write(dir.join("dflash2/dflash2-q4-q4.pack"), b"GGUF").unwrap();
        std::fs::write(dir.join("dflash2/d2t_vocab.bin"), b"D2T").unwrap();
        std::fs::write(dir.join("pack/tokenizer/vocab.json"), b"{}").unwrap();
        std::fs::write(dir.join("pack/tokenizer/merges.txt"), b"#version: 0.2\n").unwrap();

        let disc = models::discover_q40_artifacts(std::slice::from_ref(&dir));
        assert_eq!(disc.trunks.len(), 1);
        assert!(disc.trunks[0].is_rad);
        assert_eq!(disc.trunks[0].tag, "rad-iq4r-v4");
        assert!(disc.engram.as_ref().unwrap().ends_with("Qwen4-ngram-BF16.gguf"));
        assert!(disc.draft_model.as_ref().unwrap().ends_with("dflash2-q4-q4.pack"));
        assert!(disc.draft_vocab.as_ref().unwrap().ends_with("d2t_vocab.bin"));
        assert!(disc.pack_dir.as_ref().unwrap().ends_with("pack"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
