use std::fs;
use std::path::{Path, PathBuf};

use kvtrace_core::options::TraceOptions;
use serde::{Deserialize, Serialize};

pub const APP_NAME: &str = "kvtrace";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetailMode {
    #[serde(rename = "Clean + AI")]
    CleanAi,
    #[serde(rename = "Custom")]
    Custom,
}

impl Default for DetailMode {
    fn default() -> Self {
        Self::CleanAi
    }
}

impl DetailMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CleanAi => "Clean + AI",
            Self::Custom => "Custom",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Self::CleanAi => "AI redraws the image, then the curves are fitted again: no halo, few nodes",
            Self::Custom => "Clean + AI with your own settings below",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomSettings {
    pub tol: f64,
    pub flat_min: f64,
    pub halo: f64,
    pub white_snap: f64,
    pub line_tol: f64,
    pub snap: f64,
    pub fill_holes: bool,
    pub refine: bool,
}

impl Default for CustomSettings {
    fn default() -> Self {
        Self {
            tol: 0.8,
            flat_min: 2.0,
            halo: 1.5,
            white_snap: 96.0,
            line_tol: 0.25,
            snap: 0.8,
            fill_holes: true,
            refine: true,
        }
    }
}

impl CustomSettings {
    pub fn clamp_all(&mut self) {
        self.tol = self.tol.clamp(0.3, 1.5);
        self.flat_min = self.flat_min.clamp(0.0, 8.0);
        self.halo = self.halo.clamp(0.0, 3.0);
        self.white_snap = self.white_snap.clamp(0.0, 160.0);
        self.line_tol = self.line_tol.clamp(0.0, 1.0);
        self.snap = self.snap.clamp(0.0, 1.0);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub input: String,
    pub output: String,
    pub workers: usize,
    pub force: bool,
    pub detail: DetailMode,
    pub kv: String,
    pub custom: CustomSettings,
    pub app: Option<String>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            input: String::new(),
            output: String::new(),
            workers: default_workers(),
            force: false,
            detail: DetailMode::CleanAi,
            kv: String::new(),
            custom: CustomSettings::default(),
            app: Some(APP_VERSION.to_string()),
        }
    }
}

pub fn settings_path() -> PathBuf {
    if let Some(p) = std::env::var_os("KVTRACE_SETTINGS_PATH") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("kvtrace-app").join("settings.json")
}

pub fn load_settings() -> AppSettings {
    let path = settings_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return AppSettings::default();
    };
    let clean = raw.trim_start_matches('\u{feff}');
    let Ok(mut s) = serde_json::from_str::<AppSettings>(clean) else {
        return AppSettings::default();
    };
    let max_w = max_workers();
    if s.app.is_none() || s.workers == 0 {
        s.workers = default_workers();
    } else {
        s.workers = s.workers.clamp(1, max_w);
    }
    if s.app.is_none() {
        s.kv.clear();
    }
    s.custom.clamp_all();
    s
}

pub fn save_settings(settings: &AppSettings) {
    let path = settings_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut to_save = settings.clone();
    to_save.custom.clamp_all();
    to_save.app = Some(APP_VERSION.to_string());
    if let Ok(json) = serde_json::to_string_pretty(&to_save) {
        let _ = fs::write(path, json);
    }
}

pub fn suggest_output(input: &Path) -> PathBuf {
    let s = input.to_string_lossy();
    let trimmed = s.trim_end_matches(['\\', '/']);
    if trimmed.is_empty() {
        return PathBuf::from("_vektor");
    }
    PathBuf::from(format!("{trimmed}_vektor"))
}

pub fn max_workers() -> usize {
    kvtrace_core::batch::max_workers()
}

pub fn default_workers() -> usize {
    kvtrace_core::batch::default_workers()
}

pub fn build_trace_options(
    detail: DetailMode,
    custom: &CustomSettings,
    extra_kv: &str,
) -> Result<(TraceOptions, bool), String> {
    let mut opts = TraceOptions::clean_ai();
    match detail {
        DetailMode::CleanAi => Ok((opts, true)),
        DetailMode::Custom => {
            let mut c = custom.clone();
            c.clamp_all();
            opts.tol = c.tol;
            opts.flat_min = c.flat_min;
            opts.halo = c.halo;
            opts.white_snap = c.white_snap;
            opts.line_tol = c.line_tol;
            opts.snap = c.snap;
            opts.fill_holes = c.fill_holes;
            if !extra_kv.trim().is_empty() {
                opts.apply_kv(extra_kv).map_err(|e| e.to_string())?;
            }
            Ok((opts, c.refine))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_v1_settings_with_utf8_bom_and_custom_mapping() {
        let dir = std::env::temp_dir().join("kvtrace_gui_settings_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("settings.json");

        let v1_json = "\u{feff}{\n\
            \"input\": \"C:\\\\images\",\n\
            \"output\": \"C:\\\\images_vektor\",\n\
            \"workers\": 2,\n\
            \"force\": true,\n\
            \"detail\": \"Custom\",\n\
            \"kv\": \"n_colors=48\",\n\
            \"custom\": {\n\
                \"tol\": 0.5,\n\
                \"flat_min\": 3.0,\n\
                \"halo\": 1.0,\n\
                \"white_snap\": 80.0,\n\
                \"line_tol\": 0.1,\n\
                \"snap\": 0.5,\n\
                \"fill_holes\": false,\n\
                \"refine\": false\n\
            },\n\
            \"app\": \"1.0.0\"\n\
        }";
        fs::write(&file, v1_json).unwrap();
        let clean = fs::read_to_string(&file).unwrap();
        let parsed: AppSettings =
            serde_json::from_str(clean.trim_start_matches('\u{feff}')).unwrap();

        assert_eq!(parsed.detail, DetailMode::Custom);
        assert!(parsed.force);
        assert_eq!(parsed.kv, "n_colors=48");

        let (opts, refine) = build_trace_options(parsed.detail, &parsed.custom, &parsed.kv).unwrap();
        assert!(!refine);
        assert_eq!(opts.n_colors, 48);
        assert!((opts.tol - 0.5).abs() < 1e-9);
        assert!((opts.flat_min - 3.0).abs() < 1e-9);
        assert!((opts.halo - 1.0).abs() < 1e-9);
        assert!((opts.white_snap - 80.0).abs() < 1e-9);
        assert!((opts.line_tol - 0.1).abs() < 1e-9);
        assert!((opts.snap - 0.5).abs() < 1e-9);
        assert!(!opts.fill_holes);

        let err = build_trace_options(DetailMode::Custom, &CustomSettings::default(), "bad_key=1")
            .unwrap_err();
        assert!(err.contains("Unknown kvtrace option"));

        let reset = CustomSettings::default();
        let (opts_reset, refine_reset) =
            build_trace_options(DetailMode::Custom, &reset, "").unwrap();
        let preset = TraceOptions::clean_ai();
        assert!(refine_reset);
        assert!((opts_reset.tol - preset.tol).abs() < 1e-9);
        assert!((opts_reset.white_snap - preset.white_snap).abs() < 1e-9);

        let _ = fs::remove_dir_all(&dir);
    }
}
