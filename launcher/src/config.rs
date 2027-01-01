// Portable config.json anchored to the executable's own directory (zero PATH / AppData surprises).
// Enforces owner rules: vram_reserve_mib default 2048, ple_io == "ram" refused (NVMe only).
use crate::json::Json;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const DEFAULT_RESERVE_MIB: u64 = 2048;
pub const DEFAULT_PORT: u16 = 23420;

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub family: Option<String>,
    pub engine: String,
    pub model: String,
    pub ple: Option<String>,
    pub ctx: u64,
    pub extra_args: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub schema: u64,
    pub models_dir: String,
    pub preset: String,
    pub vram_reserve_mib: u64,
    pub ple_io: String,
    pub kv: String,
    pub port: u16,
    pub active_model: String,
    pub models: BTreeMap<String, ModelEntry>,
}

impl Default for Config {
    fn default() -> Self {
        let mut models = BTreeMap::new();
        models.insert(
            "qwen4".to_string(),
            ModelEntry {
                family: Some("q40".to_string()),
                engine: "engines/strata-qwen4".to_string(),
                model: "qwen4/model.gguf".to_string(),
                ple: Some("qwen4/engram-bf16.gguf".to_string()),
                ctx: 262144,
                extra_args: vec![],
            },
        );
        models.insert(
            "nemochonk".to_string(),
            ModelEntry {
                family: Some("nemochonk".to_string()),
                engine: "engines/strata-nemochonk".to_string(),
                model: "nemochonk/model.gguf".to_string(),
                ple: None,
                ctx: 131072,
                extra_args: vec![],
            },
        );
        Config {
            schema: 1,
            models_dir: "models".to_string(),
            preset: "balanced".to_string(),
            vram_reserve_mib: DEFAULT_RESERVE_MIB,
            ple_io: "direct".to_string(),
            kv: "nvfp4".to_string(),
            port: DEFAULT_PORT,
            active_model: "qwen4".to_string(),
            models,
        }
    }
}

/// Resolves the portable root directory: NOTSTRATA_ROOT (for dev tests) or current_exe().parent().
pub fn portable_root() -> Result<PathBuf, String> {
    if let Ok(over) = std::env::var("NOTSTRATA_ROOT") {
        if !over.is_empty() {
            return Ok(PathBuf::from(over));
        }
    }
    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {}", e))?;
    exe.parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "executable has no parent directory".to_string())
}

/// Joins a relative path against `root`; keeps explicit absolute paths untouched.
pub fn resolve_rel(root: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

/// Appends `.exe` on Windows when missing so one config.json works identically on both OSes.
pub fn engine_exe_path(root: &Path, raw: &str, is_windows: bool) -> PathBuf {
    let mut name = raw.to_string();
    if is_windows && !name.to_ascii_lowercase().ends_with(".exe") {
        name.push_str(".exe");
    }
    resolve_rel(root, &name)
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != 1 {
            return Err(format!(
                "unsupported config schema {} (expected 1)",
                self.schema
            ));
        }
        if self.ple_io == "ram" {
            return Err(
                "ple_io=\"ram\" is prohibited: BF16 engram/PLE tables must stream from NVMe (use \"direct\" or \"mmap\")"
                    .to_string(),
            );
        }
        if self.ple_io != "direct" && self.ple_io != "mmap" {
            return Err(format!(
                "invalid ple_io '{}' (expected 'direct' or 'mmap')",
                self.ple_io
            ));
        }
        if self.port == 0 {
            return Err("port must be in 1..=65535".to_string());
        }
        Ok(())
    }

    pub fn from_json(v: &Json) -> Result<Self, String> {
        let obj = v.as_obj().ok_or("config.json root must be an object")?;
        let mut cfg = Config::default();
        if let Some(x) = obj.get("schema").and_then(Json::as_u64) {
            cfg.schema = x;
        }
        if let Some(x) = obj.get("models_dir").and_then(Json::as_str) {
            cfg.models_dir = x.to_string();
        }
        if let Some(x) = obj.get("preset").and_then(Json::as_str) {
            cfg.preset = x.to_string();
        }
        if let Some(x) = obj.get("vram_reserve_mib").and_then(Json::as_u64) {
            cfg.vram_reserve_mib = x;
        }
        if let Some(x) = obj.get("ple_io").and_then(Json::as_str) {
            cfg.ple_io = x.to_string();
        }
        if let Some(x) = obj.get("kv").and_then(Json::as_str) {
            cfg.kv = x.to_string();
        }
        if let Some(x) = obj.get("port").and_then(Json::as_u64) {
            cfg.port = u16::try_from(x).map_err(|_| "port out of range 0..=65535")?;
        }
        if let Some(x) = obj.get("active_model").and_then(Json::as_str) {
            cfg.active_model = x.to_string();
        }
        if let Some(mm) = obj.get("models").and_then(Json::as_obj) {
            let mut models = BTreeMap::new();
            for (k, mv) in mm {
                let mo = mv
                    .as_obj()
                    .ok_or_else(|| format!("models.{} must be an object", k))?;
                let family = mo
                    .get("family")
                    .and_then(Json::as_str)
                    .map(ToString::to_string);
                let engine = mo
                    .get("engine")
                    .and_then(Json::as_str)
                    .ok_or_else(|| format!("models.{}.engine missing", k))?
                    .to_string();
                let model = mo
                    .get("model")
                    .and_then(Json::as_str)
                    .ok_or_else(|| format!("models.{}.model missing", k))?
                    .to_string();
                let ple = mo
                    .get("ple")
                    .and_then(Json::as_str)
                    .map(ToString::to_string);
                let ctx = mo.get("ctx").and_then(Json::as_u64).unwrap_or(131072);
                let extra_args = mo
                    .get("extra_args")
                    .and_then(Json::as_arr)
                    .map(|a| {
                        a.iter()
                            .filter_map(Json::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                models.insert(
                    k.clone(),
                    ModelEntry {
                        family,
                        engine,
                        model,
                        ple,
                        ctx,
                        extra_args,
                    },
                );
            }
            cfg.models = models;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_json(&self) -> Json {
        let mut root = BTreeMap::new();
        root.insert("schema".into(), Json::Num(self.schema as f64));
        root.insert("models_dir".into(), Json::Str(self.models_dir.clone()));
        root.insert("preset".into(), Json::Str(self.preset.clone()));
        root.insert(
            "vram_reserve_mib".into(),
            Json::Num(self.vram_reserve_mib as f64),
        );
        root.insert("ple_io".into(), Json::Str(self.ple_io.clone()));
        root.insert("kv".into(), Json::Str(self.kv.clone()));
        root.insert("port".into(), Json::Num(self.port as f64));
        root.insert("active_model".into(), Json::Str(self.active_model.clone()));
        let mut mm = BTreeMap::new();
        for (k, m) in &self.models {
            let mut mo = BTreeMap::new();
            if let Some(fam) = &m.family {
                mo.insert("family".into(), Json::Str(fam.clone()));
            }
            mo.insert("engine".into(), Json::Str(m.engine.clone()));
            mo.insert("model".into(), Json::Str(m.model.clone()));
            if let Some(p) = &m.ple {
                mo.insert("ple".into(), Json::Str(p.clone()));
            }
            mo.insert("ctx".into(), Json::Num(m.ctx as f64));
            if !m.extra_args.is_empty() {
                mo.insert(
                    "extra_args".into(),
                    Json::Arr(m.extra_args.iter().cloned().map(Json::Str).collect()),
                );
            }
            mm.insert(k.clone(), Json::Obj(mo));
        }
        root.insert("models".into(), Json::Obj(mm));
        Json::Obj(root)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| {
            format!(
                "cannot read {}: {} (run `notstrata init` first)",
                path.display(),
                e
            )
        })?;
        let val = crate::json::parse(&text)
            .map_err(|e| format!("invalid JSON in {}: {}", path.display(), e))?;
        Self::from_json(&val)
    }

    /// Atomic write: tmp file -> sync_all -> rename. Avoids half-written config.json on crash.
    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
        }
        let tmp = path.with_extension("json.tmp");
        let bytes = self.to_json().to_pretty();
        {
            let mut f =
                File::create(&tmp).map_err(|e| format!("create {}: {}", tmp.display(), e))?;
            f.write_all(bytes.as_bytes())
                .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
            f.sync_all()
                .map_err(|e| format!("sync {}: {}", tmp.display(), e))?;
        }
        fs::rename(&tmp, path)
            .map_err(|e| format!("rename {} -> {}: {}", tmp.display(), path.display(), e))
    }
}
