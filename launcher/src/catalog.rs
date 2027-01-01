// Single source of truth: embeds runtime/ui_catalog.json directly into the launcher binary.
// Gives exact parity with terminal/bin/notstrata and terminal/strata_control/ui_server.py
// for all 5 model families and all 4 tuning presets (zero drift, zero duplication).
use crate::json::{self, Json};
use std::collections::BTreeMap;

pub const UI_CATALOG_RAW: &str = include_str!("../../runtime/ui_catalog.json");

#[derive(Debug, Clone)]
pub struct CatalogPreset {
    pub id: String,
    pub label: String,
    pub desc: String,
    pub env: BTreeMap<String, String>,
    pub by_model: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Debug, Clone)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub short: String,
    pub engine: String,
    pub notes: String,
    pub default_kv: String,
    pub default_ctx: u64,
    pub default_reserve_mib: u64,
    pub default_drafter: String,
    pub vram: String,
    pub speed_hint: String,
    pub uses_engram: bool,
    pub engram_label: String,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub presets: Vec<CatalogPreset>,
    pub models: Vec<CatalogModel>,
}

impl Catalog {
    pub fn load_embedded() -> Result<Self, String> {
        let v = json::parse(UI_CATALOG_RAW)?;
        let root = v.as_obj().ok_or("ui_catalog.json root must be an object")?;
        let mut presets = Vec::new();
        if let Some(pm) = root.get("presets").and_then(Json::as_obj) {
            for (id, pv) in pm {
                let Some(po) = pv.as_obj() else { continue };
                let label = po
                    .get("label")
                    .and_then(Json::as_str)
                    .unwrap_or(id)
                    .to_string();
                let desc = po
                    .get("desc")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_string();
                let env = str_map(po.get("env"));
                let mut by_model = BTreeMap::new();
                if let Some(bm) = po.get("by_model").and_then(Json::as_obj) {
                    for (mk, mv) in bm {
                        by_model.insert(mk.clone(), str_map(Some(mv)));
                    }
                }
                presets.push(CatalogPreset {
                    id: id.clone(),
                    label,
                    desc,
                    env,
                    by_model,
                });
            }
        }
        let mut models = Vec::new();
        if let Some(arr) = root.get("models").and_then(Json::as_arr) {
            for mv in arr {
                let Some(mo) = mv.as_obj() else { continue };
                let s = |k: &str| mo.get(k).and_then(Json::as_str).unwrap_or("").to_string();
                let u = |k: &str| mo.get(k).and_then(Json::as_u64).unwrap_or(0);
                let b = |k: &str| matches!(mo.get(k), Some(Json::Bool(true)));
                models.push(CatalogModel {
                    id: s("id"),
                    name: s("name"),
                    short: s("short"),
                    engine: s("engine"),
                    notes: s("notes"),
                    default_kv: s("default_kv"),
                    default_ctx: u("default_ctx"),
                    default_reserve_mib: u("default_reserve_mib"),
                    default_drafter: s("default_drafter"),
                    vram: s("vram"),
                    speed_hint: s("speed_hint"),
                    uses_engram: b("uses_engram"),
                    engram_label: s("engram_label"),
                });
            }
        }
        Ok(Catalog { presets, models })
    }

    /// Resolves preset env vars for a given model family id (e.g. `q40`, `nemochonk`).
    pub fn preset_env(&self, preset_id: &str, model_id: &str) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        if let Some(p) = self.presets.iter().find(|p| p.id == preset_id) {
            for (k, v) in &p.env {
                out.insert(k.clone(), v.clone());
            }
            if let Some(bm) = p.by_model.get(model_id) {
                for (k, v) in bm {
                    out.insert(k.clone(), v.clone());
                }
            }
        }
        out
    }

    pub fn to_json(&self) -> Json {
        let mut root = BTreeMap::new();
        root.insert(
            "presets".into(),
            Json::Arr(
                self.presets
                    .iter()
                    .map(|p| {
                        let mut o = BTreeMap::new();
                        o.insert("id".into(), Json::Str(p.id.clone()));
                        o.insert("label".into(), Json::Str(p.label.clone()));
                        o.insert("desc".into(), Json::Str(p.desc.clone()));
                        Json::Obj(o)
                    })
                    .collect(),
            ),
        );
        root.insert(
            "models".into(),
            Json::Arr(
                self.models
                    .iter()
                    .map(|m| {
                        let mut o = BTreeMap::new();
                        o.insert("id".into(), Json::Str(m.id.clone()));
                        o.insert("name".into(), Json::Str(m.name.clone()));
                        o.insert("short".into(), Json::Str(m.short.clone()));
                        o.insert("engine".into(), Json::Str(m.engine.clone()));
                        o.insert("notes".into(), Json::Str(m.notes.clone()));
                        o.insert("default_kv".into(), Json::Str(m.default_kv.clone()));
                        o.insert("default_ctx".into(), Json::Num(m.default_ctx as f64));
                        o.insert(
                            "default_reserve_mib".into(),
                            Json::Num(m.default_reserve_mib as f64),
                        );
                        o.insert(
                            "default_drafter".into(),
                            Json::Str(m.default_drafter.clone()),
                        );
                        o.insert("vram".into(), Json::Str(m.vram.clone()));
                        o.insert("speed_hint".into(), Json::Str(m.speed_hint.clone()));
                        o.insert("uses_engram".into(), Json::Bool(m.uses_engram));
                        o.insert("engram_label".into(), Json::Str(m.engram_label.clone()));
                        Json::Obj(o)
                    })
                    .collect(),
            ),
        );
        Json::Obj(root)
    }
}

fn str_map(v: Option<&Json>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if let Some(m) = v.and_then(Json::as_obj) {
        for (k, val) in m {
            if let Some(s) = val.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    out
}
