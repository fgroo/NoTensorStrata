// Family modes true to the original notstrata launcher (terminal/bin/notstrata):
//   q40[-512k|-1m] (alias q40mid), q38|q38fn, ink, ink-fast, glimmer15[-128k],
//   nemochonk[-512k|-1m]; ports 23420 / glimmer15 23430 / nemochonk 23440;
//   `notstrata q40` derives the serve from $NOTENSOR_STATE_DIR|$HOME/.notensor/<fam>-setup.json
//   (quant_tag -> pack_dir + trunk_gguf + BF16 engram + DFlash2 drafter), the same
//   __Q4TRUNK__/__Q4PACK__/__Q4PLE__/__Q4ROOT__ placeholders the config templates use.
use crate::json::Json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `ink-fast` is the same engine family as `ink` in the original launcher (the
/// inkling-2-mini serve template) — kept as a mode alias, never a new family.
pub fn parse_mode(mode: &str) -> Option<(FamilyKey, u64)> {
    let mode = mode.to_ascii_lowercase();
    // "ink-fast" is a mode name in its own right, not family+suffix.
    if mode == "ink-fast" {
        return Some((FamilyKey::InkFast, 131_072));
    }
    let (fam, suf) = match mode.split_once(['-', '_']) {
        Some((f, s)) => (f, s),
        None => (mode.as_str(), ""),
    };
    let ctx = match suf {
        "" => None,
        "256k" => Some(262_144),
        "512k" => Some(524_288),
        "1024k" | "1m" => Some(1_048_576),
        "128k" => Some(131_072),
        "mid" => Some(262_144),
        _ => return None,
    };
    let key = match fam {
        "q40" | "q40mid" => FamilyKey::Q40,
        "q38" | "q38fn" => FamilyKey::Q38,
        "ink" => FamilyKey::Ink,
        "ink-fast" => FamilyKey::InkFast,
        "glimmer15" => FamilyKey::Glimmer15,
        "nemochonk" => FamilyKey::Nemochonk,
        _ => return None,
    };
    // "mid"/"256k" are synonyms on q40 only; other families reject the q40 suffixes.
    if matches!(suf, "mid") && key != FamilyKey::Q40 {
        return None;
    }
    Some((
        key,
        ctx.unwrap_or(match key {
            FamilyKey::Q40 => 262_144,
            FamilyKey::Glimmer15 => 131_072,
            _ => 131_072,
        }),
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FamilyKey {
    Q40,
    Q38,
    Ink,
    InkFast,
    Glimmer15,
    Nemochonk,
}

impl FamilyKey {
    pub fn id(&self) -> &'static str {
        match self {
            FamilyKey::Q40 => "q40",
            FamilyKey::Q38 => "q38",
            FamilyKey::Ink | FamilyKey::InkFast => "ink",
            FamilyKey::Glimmer15 => "glimmer15",
            FamilyKey::Nemochonk => "nemochonk",
        }
    }

    pub fn engine(&self) -> &'static str {
        match self {
            FamilyKey::Q40 => "strata-qwen4",
            FamilyKey::Q38 => "strata-qwen38fn",
            FamilyKey::Ink | FamilyKey::InkFast => "strata-inkling2mini",
            FamilyKey::Glimmer15 => "strata-glimmer15",
            FamilyKey::Nemochonk => "strata-nemochonk",
        }
    }

    pub fn default_port(&self) -> u16 {
        match self {
            FamilyKey::Glimmer15 => 23430,
            FamilyKey::Nemochonk => 23440,
            _ => 23420,
        }
    }
}

/// `<fam>-setup.json` beside the state base, as the original launcher reads it
/// (`NOTENSOR_IGNORE_FAMILY_SETUP=1` skips it — same escape hatch here).
pub fn setup_path(family_id: &str) -> Option<PathBuf> {
    if std::env::var("NOTENSOR_IGNORE_FAMILY_SETUP")
        .ok()
        .as_deref()
        == Some("1")
    {
        return None;
    }
    Some(crate::sensor_log::state_base().join(format!("{}-setup.json", family_id)))
}

/// The fields the original q40 serve derivation consumes.
#[derive(Debug, Clone, Default)]
pub struct Q4Setup {
    pub quant_tag: String,
    pub pack_dir: String,
    pub trunk_gguf: String,
    pub rad_pack: Option<String>,
    pub reserve_mib: Option<u64>,
    pub kv_format: Option<String>,
    pub kv_resident: Option<u64>,
    pub engram: Option<String>,
    pub drafter: Option<String>,
    pub draft_model: Option<String>,
    pub draft_vocab: Option<String>,
    pub draft_spec: Option<u64>,
    pub draft_conf: Option<f64>,
}

impl Q4Setup {
    pub fn from_json(v: &Json) -> Result<Self, String> {
        let o = v.as_obj().ok_or("setup file must be a JSON object")?;
        let s = |k: &str| o.get(k).and_then(Json::as_str).map(ToString::to_string);
        let n = |k: &str| o.get(k).and_then(Json::as_u64);
        Ok(Q4Setup {
            quant_tag: s("quant_tag").unwrap_or_default(),
            pack_dir: s("pack_dir").unwrap_or_default(),
            trunk_gguf: s("trunk_gguf").unwrap_or_default(),
            rad_pack: s("rad_pack"),
            reserve_mib: n("reserve_mib"),
            kv_format: s("kv_format"),
            kv_resident: n("kv_resident"),
            engram: o
                .get("engram")
                .and_then(Json::as_obj)
                .and_then(|e| e.get("path"))
                .and_then(Json::as_str)
                .map(ToString::to_string),
            drafter: s("drafter"),
            draft_model: s("draft_model"),
            draft_vocab: s("draft_vocab"),
            draft_spec: n("draft_spec"),
            draft_conf: o.get("draft_conf").and_then(|x| match x {
                Json::Num(n) => Some(*n),
                _ => None,
            }),
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
        let v = crate::json::parse(&text)
            .map_err(|e| format!("invalid JSON in {}: {}", path.display(), e))?;
        Self::from_json(&v)
    }

    pub fn to_json(&self) -> Json {
        let mut o = BTreeMap::new();
        o.insert("quant_tag".into(), Json::Str(self.quant_tag.clone()));
        o.insert("pack_dir".into(), Json::Str(self.pack_dir.clone()));
        o.insert("trunk_gguf".into(), Json::Str(self.trunk_gguf.clone()));
        if let Some(rp) = &self.rad_pack {
            o.insert("rad_pack".into(), Json::Str(rp.clone()));
        }
        if let Some(r) = self.reserve_mib {
            o.insert("reserve_mib".into(), Json::Num(r as f64));
        }
        if let Some(kv) = &self.kv_format {
            o.insert("kv_format".into(), Json::Str(kv.clone()));
        }
        if let Some(kvr) = self.kv_resident {
            o.insert("kv_resident".into(), Json::Num(kvr as f64));
        }
        if let Some(eng) = &self.engram {
            let mut eo = BTreeMap::new();
            eo.insert("path".into(), Json::Str(eng.clone()));
            o.insert("engram".into(), Json::Obj(eo));
        }
        if let Some(dr) = &self.drafter {
            o.insert("drafter".into(), Json::Str(dr.clone()));
        }
        if let Some(dm) = &self.draft_model {
            o.insert("draft_model".into(), Json::Str(dm.clone()));
        }
        if let Some(dv) = &self.draft_vocab {
            o.insert("draft_vocab".into(), Json::Str(dv.clone()));
        }
        if let Some(sp) = self.draft_spec {
            o.insert("draft_spec".into(), Json::Num(sp as f64));
        }
        if let Some(cf) = self.draft_conf {
            o.insert("draft_conf".into(), Json::Num(cf));
        }
        Json::Obj(o)
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
        }
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        std::fs::write(&tmp, self.to_json().to_pretty())
            .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("rename {} -> {}: {}", tmp.display(), path.display(), e))?;
        Ok(())
    }
}

/// The exact arg posture the original `notstrata q40` derives (mirrored 1:1 from its
/// derived-config args: pack/native/PLE/expert-profile/cache/kv/drafter blocks).
pub fn derive_q40_args(setup: &Q4Setup, max_ctx: u64) -> Result<Vec<String>, String> {
    let rad_path = setup
        .rad_pack
        .as_deref()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            if setup.trunk_gguf.ends_with(".rad") {
                Some(setup.trunk_gguf.as_str())
            } else {
                None
            }
        });
    if rad_path.is_none() && (setup.pack_dir.is_empty() || setup.trunk_gguf.is_empty()) {
        return Err("q40-setup.json is missing pack_dir or trunk_gguf (or rad_pack) — run `notstrata setup`".to_string());
    }
    let kv = setup
        .kv_format
        .clone()
        .unwrap_or_else(|| "nvfp4".to_string());
    let kv_resident = setup.kv_resident.unwrap_or(32768);
    let reserve = setup.reserve_mib.unwrap_or(2048);
    let mut a: Vec<String> = if let Some(rp) = rad_path {
        vec!["--native".into(), rp.to_string()]
    } else {
        vec![
            "--pack".into(),
            setup.pack_dir.clone(),
            "--native".into(),
            setup.trunk_gguf.clone(),
            "--native-dense-gguf".into(),
            setup.trunk_gguf.clone(),
        ]
    };
    if let Some(engram) = &setup.engram {
        a.push("--ple-gguf".into());
        a.push(engram.clone());
        a.push("--ple-io".into());
        a.push("mmap".into());
    }
    if let Some(root) = Path::new(&setup.trunk_gguf).parent() {
        let profile = root.join("expert-profile-q4.bin");
        if profile.is_file() {
            a.push("--expert-profile".into());
            a.push(profile.to_string_lossy().into());
        }
    }
    a.push("--expert-cache".into());
    a.push("auto".into());
    a.push("--prefill".into());
    a.push("auto".into());
    a.push("--kv".into());
    a.push(kv);
    a.push("--pcie-frac".into());
    a.push("0".into());
    a.push("--prompt-cache-every".into());
    a.push("1024".into());
    a.push("--prompt-cache-tail".into());
    a.push("--conversation-cache-min-tokens".into());
    a.push("1024".into());
    a.push("--conversation-cache-slots".into());
    a.push("4".into());
    a.push("--conversation-spill-persist".into());
    a.push("--kv-resident".into());
    a.push(kv_resident.to_string());
    a.push("--vram-reserve-mib".into());
    a.push(reserve.to_string());
    a.push("--max-context".into());
    a.push(max_ctx.to_string());
    match setup.drafter.as_deref() {
        Some("dflash2") | None => {
            let dm = setup
                .draft_model
                .clone()
                .ok_or("drafter dflash2 needs draft_model in setup")?;
            let dv = setup
                .draft_vocab
                .clone()
                .ok_or("drafter dflash2 needs draft_vocab in setup")?;
            a.push("--draft".into());
            a.push("dflash2".into());
            a.push("--draft-model".into());
            a.push(dm);
            a.push("--draft-tap".into());
            a.push("block-input".into());
            a.push("--draft-fallback".into());
            a.push("none".into());
            a.push("--mtp-draft-vocab".into());
            a.push(dv);
            a.push("--spec".into());
            a.push(setup.draft_spec.unwrap_or(6).to_string());
            a.push("--draft-conf".into());
            a.push(format!("{}", setup.draft_conf.unwrap_or(0.35)));
        }
        Some("none") => {
            a.push("--spec".into());
            a.push(setup.draft_spec.unwrap_or(2).max(2).to_string());
        }
        Some(other) => {
            return Err(format!(
                "drafter '{}' not supported by this launcher yet (dflash2, none)",
                other
            ))
        }
    }
    a.push("--conversation-cache-mib".into());
    a.push("8192".into());
    Ok(a)
}

/// Resolve the config-template placeholders against a q40 setup, so a config.json entry can
/// stay declarative: __Q4TRUNK__/__Q4PACK__/__Q4PLE__/__Q4ROOT__.
pub fn resolve_placeholder(raw: &str, setup: &Q4Setup) -> String {
    let root = Path::new(&setup.trunk_gguf)
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let map: BTreeMap<&str, &String> = BTreeMap::from([
        ("__Q4TRUNK__", &setup.trunk_gguf),
        ("__Q4PACK__", &setup.pack_dir),
        (
            "__Q4PLE__",
            setup.engram.as_ref().unwrap_or(&setup.trunk_gguf),
        ),
        ("__Q4ROOT__", &root),
    ]);
    let mut out = raw.to_string();
    for (k, v) in map {
        if out.contains(k) {
            out = out.replace(k, v);
        }
    }
    out
}

/// The original stop behaviour finds OUR engines by name patterns, then kills by PID only —
/// never a foreign holder. Same patterns as the original launcher's ENGINE_PATTERNS.
pub const ENGINE_PATTERNS: [&str; 17] = [
    "serve.server --engine strata",
    // Unprefixed: engines spawned by NOTENSOR_QWEN4_ENGINE-style overrides carry no build-dir prefix.
    "strata-qwen4 --serve",
    "strata-qwen38fn --serve",
    "strata-inkling2mini --serve",
    "strata-inkling --serve",
    "strata-glimmer15 --serve",
    "strata-nemochonk --serve",
    "qwen38-flash-next/strata-qwen38fn --serve",
    "qwen38-flash-next/strata --serve",
    "qwen4_lite/strata-qwen4 --serve",
    "qwen4_lite/strata --serve",
    "strata-inkling2mini --serve",
    "strata-inkling --serve",
    "glimmer/strata-glimmer15 --serve",
    "glimmer/strata-glimmer --serve",
    "strata-nemochonk --serve",
    "strata-vision",
];

/// Scan /proc for engine processes matching the original patterns. Returns (pid, cmdline).
pub fn find_engine_processes() -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir("/proc") else {
        return out;
    };
    for ent in rd.flatten() {
        let n = ent.file_name().to_string_lossy().to_string();
        let Ok(pid) = n.parse::<u32>() else { continue };
        if pid == std::process::id() {
            continue;
        }
        let Ok(cmdline) = std::fs::read_to_string(format!("/proc/{}/cmdline", pid)) else {
            continue;
        };
        let cmd = cmdline.replace('\0', " ");
        if ENGINE_PATTERNS.iter().any(|p| cmd.contains(p)) {
            out.push((pid, cmd.trim().to_string()));
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> Q4Setup {
        Q4Setup {
            quant_tag: "gsq3xxs".into(),
            pack_dir: "/models/qwen4-35b-a3b/strata/pack-gsq3xxs".into(),
            trunk_gguf: "/models/qwen4-35b-a3b/strata/trunk40-gsq3xxs.gguf".into(),
            rad_pack: None,
            reserve_mib: Some(2544),
            kv_format: Some("nvfp4".into()),
            kv_resident: Some(32768),
            engram: Some("/models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-ngram-BF16.gguf".into()),
            drafter: Some("dflash2".into()),
            draft_model: Some("/models/qwen4-35b-a3b/strata/dflash2-q4-q4.pack".into()),
            draft_vocab: Some("/models/qwen4-35b-a3b/strata/mtp-q4-rt/draft_vocab.bin".into()),
            draft_spec: Some(6),
            draft_conf: Some(0.35),
        }
    }

    #[test]
    fn mode_parsing_matches_original_surface() {
        assert!(matches!(parse_mode("q40"), Some((FamilyKey::Q40, 262144))));
        assert!(matches!(
            parse_mode("q40-512K"),
            Some((FamilyKey::Q40, 524288))
        ));
        assert!(matches!(
            parse_mode("q40_1m"),
            Some((FamilyKey::Q40, 1048576))
        ));
        assert!(matches!(
            parse_mode("q40mid"),
            Some((FamilyKey::Q40, 262144))
        ));
        assert!(matches!(parse_mode("q38fn"), Some((FamilyKey::Q38, _))));
        assert!(matches!(
            parse_mode("ink-fast"),
            Some((FamilyKey::InkFast, _))
        ));
        assert!(matches!(
            parse_mode("glimmer15-128k"),
            Some((FamilyKey::Glimmer15, 131072))
        ));
        assert!(matches!(
            parse_mode("nemochonk-512k"),
            Some((FamilyKey::Nemochonk, 524288))
        ));
        assert!(parse_mode("q40-700k").is_none());
        assert!(parse_mode("glimmer15-mid").is_none());
        assert!(parse_mode("totally-unknown").is_none());
    }

    #[test]
    fn ports_match_original_defaults() {
        assert_eq!(FamilyKey::Q40.default_port(), 23420);
        assert_eq!(FamilyKey::Q38.default_port(), 23420);
        assert_eq!(FamilyKey::Glimmer15.default_port(), 23430);
        assert_eq!(FamilyKey::Nemochonk.default_port(), 23440);
    }

    #[test]
    fn derived_args_mirror_original_dry_run() {
        // The expert-profile block needs a real file beside the trunk (the code checks
        // is_file, exactly like the original skips absent profiles).
        let dir = std::env::temp_dir().join(format!("notstrata_fam_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("trunk40-gsq3xxs.gguf");
        std::fs::write(&trunk, b"GGUF").unwrap();
        std::fs::write(dir.join("expert-profile-q4.bin"), b"prof").unwrap();
        let mut s = setup();
        s.trunk_gguf = trunk.to_string_lossy().into();
        let a = derive_q40_args(&s, 1048576).unwrap();
        let get = |flag: &str| a.iter().position(|x| x == flag).map(|i| a[i + 1].clone());
        assert_eq!(get("--kv").as_deref(), Some("nvfp4"));
        assert_eq!(get("--max-context").as_deref(), Some("1048576"));
        assert_eq!(get("--kv-resident").as_deref(), Some("32768"));
        assert_eq!(get("--vram-reserve-mib").as_deref(), Some("2544"));
        assert_eq!(get("--draft").as_deref(), Some("dflash2"));
        assert_eq!(get("--draft-tap").as_deref(), Some("block-input"));
        assert_eq!(get("--spec").as_deref(), Some("6"));
        assert_eq!(get("--pcie-frac").as_deref(), Some("0"));
        assert_eq!(a[0], "--pack", "no --serve in derived args (server.py adds it; direct spawn sites prepend)");
        assert!(a.windows(2).any(|w| w[0] == "--native-dense-gguf"));
        assert!(a.iter().any(|x| x.ends_with("expert-profile-q4.bin")));
        // drafter none drops the whole draft block
        let mut s = setup();
        s.drafter = Some("none".into());
        let a2 = derive_q40_args(&s, 262144).unwrap();
        assert!(!a2.iter().any(|x| x == "--draft"));
    }

    #[test]
    fn placeholders_resolve_against_setup() {
        let s = setup();
        assert_eq!(
            resolve_placeholder("__Q4PACK__/tokenizer", &s),
            "/models/qwen4-35b-a3b/strata/pack-gsq3xxs/tokenizer"
        );
        assert_eq!(
            resolve_placeholder("__Q4ROOT__/strata/expert-profile-q4.bin", &s),
            "/models/qwen4-35b-a3b/strata/strata/expert-profile-q4.bin"
        );
        assert_eq!(resolve_placeholder("plain/path", &s), "plain/path");
    }

    #[test]
    fn derived_args_support_rad_pack() {
        let mut s = setup();
        s.rad_pack = Some("/models/qwen4/pack.rad".into());
        s.pack_dir.clear();
        let a = derive_q40_args(&s, 262144).unwrap();
        assert_eq!(a[0], "--native");
        assert_eq!(a[1], "/models/qwen4/pack.rad");
        assert!(!a.iter().any(|x| x == "--pack" || x == "--native-dense-gguf"));
        assert!(a.windows(2).any(|w| w[0] == "--ple-gguf"));
        assert!(a.windows(2).any(|w| w[0] == "--draft" && w[1] == "dflash2"));
    }

    #[test]
    fn engine_patterns_cover_the_original_list() {
        assert!(ENGINE_PATTERNS.contains(&"serve.server --engine strata"));
        assert!(ENGINE_PATTERNS.contains(&"qwen4_lite/strata-qwen4 --serve"));
        assert!(ENGINE_PATTERNS.contains(&"strata-nemochonk --serve"));
    }
}
