// Scans models_dir for .gguf, .rad, and .strata model artifacts (max depth 4, ignores hidden dirs)
// and auto-discovers Qwen4 trunks (.rad / .gguf), BF16 engrams, DFlash2 drafters, and tokenizers.
use crate::json::Json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct FoundModel {
    pub rel_path: String,
    pub kind: &'static str,
    pub bytes: u64,
    pub is_engram_hint: bool,
}

#[derive(Debug, Clone)]
pub struct DiscoveredTrunk {
    pub path: PathBuf,
    pub is_rad: bool,
    pub tag: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Q4Discovery {
    pub trunks: Vec<DiscoveredTrunk>,
    pub engram: Option<PathBuf>,
    pub draft_model: Option<PathBuf>,
    pub draft_vocab: Option<PathBuf>,
    pub pack_dir: Option<PathBuf>,
}

pub fn scan_models(base: &Path) -> Vec<FoundModel> {
    let mut out = Vec::new();
    if !base.is_dir() {
        return out;
    }
    walk(base, base, 0, &mut out);
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    out
}

fn is_engram_name(low: &str) -> bool {
    low.contains("engram") || low.contains("ngram") || low.contains("ple")
}

fn is_draft_name(low: &str) -> bool {
    low.contains("dflash") || low.contains("draft")
}

fn walk(root: &Path, dir: &Path, depth: usize, out: &mut Vec<FoundModel>) {
    if depth > 4 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        // Use fs::metadata so symlinked model files / directories are followed cleanly.
        let Ok(meta) = fs::metadata(&path) else { continue };
        if meta.is_dir() {
            walk(root, &path, depth + 1, out);
        } else if meta.is_file() {
            let low = name.to_ascii_lowercase();
            let kind = if low.ends_with(".gguf") {
                "gguf"
            } else if low.ends_with(".rad") {
                "rad"
            } else if low.ends_with(".strata") {
                "strata"
            } else {
                continue;
            };
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push(FoundModel {
                rel_path: rel,
                kind,
                bytes: meta.len(),
                is_engram_hint: is_engram_name(&low),
            });
        }
    }
}

fn infer_tag(path: &Path, is_rad: bool) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string());
    if is_rad && (stem.eq_ignore_ascii_case("pack") || stem.eq_ignore_ascii_case("model")) {
        if let Some(parent) = path.parent().and_then(|p| p.file_name()) {
            return parent.to_string_lossy().to_string();
        }
    }
    stem
}

fn walk_q4(dir: &Path, depth: usize, disc: &mut Q4Discovery) {
    if depth > 4 || !dir.is_dir() {
        return;
    }
    // Check if this directory holds a tokenizer bundle (vocab.json + merges.txt + tokenizer.json).
    if disc.pack_dir.is_none()
        && dir.join("tokenizer").join("vocab.json").is_file()
        && dir.join("tokenizer").join("merges.txt").is_file()
    {
        disc.pack_dir = Some(dir.to_path_buf());
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = fs::metadata(&path) else { continue };
        if meta.is_dir() {
            walk_q4(&path, depth + 1, disc);
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let low = name.to_ascii_lowercase();
        if low.ends_with(".rad") {
            let tag = infer_tag(&path, true);
            disc.trunks.push(DiscoveredTrunk {
                path,
                is_rad: true,
                tag,
                bytes: meta.len(),
            });
        } else if low.ends_with(".gguf") {
            if low.contains("mmproj") || low.contains("vision") {
                continue;
            }
            if is_engram_name(&low) {
                if disc.engram.is_none() || low.contains("bf16") {
                    disc.engram = Some(path);
                }
            } else if is_draft_name(&low) {
                if disc.draft_model.is_none() {
                    disc.draft_model = Some(path);
                }
            } else {
                // Skip secondary shards like -00002-of-00002.gguf (keep shard 1 or single-file).
                if low.contains("-of-") && !low.contains("-00001-of-") {
                    continue;
                }
                let tag = infer_tag(&path, false);
                disc.trunks.push(DiscoveredTrunk {
                    path,
                    is_rad: false,
                    tag,
                    bytes: meta.len(),
                });
            }
        } else if low.ends_with(".pack") && is_draft_name(&low) {
            if disc.draft_model.is_none() || low.contains("q4-q4") {
                disc.draft_model = Some(path);
            }
        } else if (low.contains("d2t") || (low.contains("draft") && low.contains("vocab")))
            && (low.ends_with(".bin") || low.ends_with(".txt") || low.ends_with(".json") || low.ends_with(".npy"))
            && disc.draft_vocab.is_none()
        {
            disc.draft_vocab = Some(path);
        }
    }
}

/// Auto-discover Qwen4 trunks (.rad / .gguf), BF16 engram, DFlash2 drafter, and pack tokenizer
/// across one or more candidate search directories.
pub fn discover_q40_artifacts(search_roots: &[PathBuf]) -> Q4Discovery {
    let mut disc = Q4Discovery::default();
    for root in search_roots {
        walk_q4(root, 0, &mut disc);
    }
    // Sort deterministically: .rad packs first, then largest trunk first, then path.
    disc.trunks.sort_by(|a, b| {
        b.is_rad
            .cmp(&a.is_rad)
            .then_with(|| b.bytes.cmp(&a.bytes))
            .then_with(|| a.path.cmp(&b.path))
    });
    disc.trunks.dedup_by(|a, b| a.path == b.path);
    disc
}

pub fn models_to_json(models: &[FoundModel]) -> Json {
    Json::Arr(
        models
            .iter()
            .map(|m| {
                let mut o = BTreeMap::new();
                o.insert("path".into(), Json::Str(m.rel_path.clone()));
                o.insert("kind".into(), Json::Str(m.kind.to_string()));
                o.insert("bytes".into(), Json::Num(m.bytes as f64));
                o.insert("engram_hint".into(), Json::Bool(m.is_engram_hint));
                Json::Obj(o)
            })
            .collect(),
    )
}
