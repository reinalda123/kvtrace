use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Exact mirror of `kvtrace.DEFAULTS` in `src/kvtrace.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceOptions {
    pub n_colors: usize,
    pub scale: usize,
    pub tol: f64,
    pub sigma: f64,
    pub overlap: f64,
    pub min_area: f64,
    pub bg_thresh: i32,
    pub merge_de: f64,
    pub thin_px: f64,
    pub blend_de: f64,
    pub blend_rgb: f64,
    pub edge_grad: f64,
    pub edge_frac: f64,
    pub corner_deg: f64,
    pub step: f64,
    pub seg: String,
    pub flat_grad: f64,
    pub seed_de: f64,
    pub seed_area: f64,
    pub valley_x: f64,
    pub label_smooth: f64,

    pub ink: bool,
    pub ink_l: f64,
    pub ink_keep_l: f64,
    pub ink_min_frac: f64,
    pub ink_max_frac: f64,
    pub ink_zone: i32,
    pub ink_contrast: f64,
    pub ink_group: f64,
    pub ink_rim: f64,
    pub ink_smooth: f64,
    pub ink_kwin: i32,
    pub ink_wide: f64,
    pub ink_wide_pad: i32,
    pub ink_chroma: f64,
    pub ink_hole: i32,
    pub ink_snap: f64,

    pub region: bool,
    pub region_small: f64,
    pub region_mid: f64,
    pub region_de_small: f64,
    pub region_de_mid: f64,
    pub region_passes: usize,
    pub region_group_de: f64,
    pub halo: f64,
    pub halo_glow: f64,
    pub snap: f64,
    pub snap_min: f64,
    pub snap_max: f64,
    pub snap_vmax: usize,
    pub snap_dev: f64,
    pub snap_pdev: f64,
    pub snap_keep: f64,
    pub halo_t: f64,
    pub white_snap: f64,
    pub edge_split: usize,
    pub white_fix: f64,
    pub white_snap_pre: bool,
    pub flat_min: f64,
    pub flat_dark: f64,
    pub snap_fast: bool,
    pub palette: usize,
    pub palette_cap: f64,
    pub palette_keep: f64,
    pub palette_slack: f64,

    pub reduce: bool,
    pub line_tol: f64,
    pub fill_holes: bool,
    pub csmooth: f64,
    pub hide_tol: f64,
    pub corner_gap: f64,
    pub err_max: f64,
    pub palette_labels: bool,
    pub tan_k: usize,
    pub reparam: usize,
    pub fit_greedy: usize,
    pub region_bg: bool,
    pub palette_light: bool,
    pub ink_sigma: f64,
    pub ink_restore: i32,
    pub ink_hyst: f64,
    pub ink_whole: f64,
    pub thin_dark: f64,
    pub speck_family: f64,
    pub thin_family: f64,
    pub smooth_family: f64,
    pub family_l: f64,
    pub line_tophat: f64,
    pub line_width: i32,
    pub line_min: i32,
    pub line_family: f64,
    pub line_max_l: f64,
    pub line_keep_l: f64,
    pub palette_big: f64,
    pub palette_big_de: f64,
    pub region_band: f64,
    pub flat_core: f64,
    pub flat_core_add: f64,
    pub flat_blend: f64,
    pub flat_blend_w: f64,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            n_colors: 32,
            scale: 3,
            tol: 0.4,
            sigma: 0.6,
            overlap: 1.5,
            min_area: 4.0,
            bg_thresh: 10,
            merge_de: 4.0,
            thin_px: 1.0,
            blend_de: 10.0,
            blend_rgb: 28.0,
            edge_grad: 12.0,
            edge_frac: 1.01,
            corner_deg: 55.0,
            step: 0.5,
            seg: "kmeans".to_string(),
            flat_grad: 3.0,
            seed_de: 12.0,
            seed_area: 2.0,
            valley_x: 12.0,
            label_smooth: 0.7,

            ink: true,
            ink_l: 28.0,
            ink_keep_l: 80.0,
            ink_min_frac: 0.002,
            ink_max_frac: 0.25,
            ink_zone: 2,
            ink_contrast: 60.0,
            ink_group: 24.0,
            ink_rim: 1.0,
            ink_smooth: 0.35,
            ink_kwin: 3,
            ink_wide: 5.0,
            ink_wide_pad: 2,
            ink_chroma: 28.0,
            ink_hole: 40,
            ink_snap: 8.0,

            region: true,
            region_small: 60.0,
            region_mid: 600.0,
            region_de_small: 10.0,
            region_de_mid: 5.0,
            region_passes: 4,
            region_group_de: 2.5,
            halo: 0.0,
            halo_glow: 0.0,
            snap: 0.0,
            snap_min: 6.0,
            snap_max: 400.0,
            snap_vmax: 4,
            snap_dev: 0.75,
            snap_pdev: 0.75,
            snap_keep: 0.0,
            halo_t: 0.5,
            white_snap: 0.0,
            edge_split: 0,
            white_fix: 0.0,
            white_snap_pre: false,
            flat_min: 0.0,
            flat_dark: 35.0,
            snap_fast: false,
            palette: 32,
            palette_cap: 10.0,
            palette_keep: 0.7,
            palette_slack: 3.0,

            reduce: false,
            line_tol: 0.0,
            fill_holes: false,
            csmooth: 0.0,
            hide_tol: 0.0,
            corner_gap: 0.0,
            err_max: 0.0,
            palette_labels: false,
            tan_k: 1,
            reparam: 4,
            fit_greedy: 0,
            region_bg: true,
            palette_light: false,
            ink_sigma: 0.5,
            ink_restore: 0,
            ink_hyst: 0.0,
            ink_whole: 0.0,
            thin_dark: 0.0,
            speck_family: 0.0,
            thin_family: 0.0,
            smooth_family: 0.0,
            family_l: 55.0,
            line_tophat: 0.0,
            line_width: 3,
            line_min: 12,
            line_family: 12.0,
            line_max_l: 60.0,
            line_keep_l: 90.0,
            palette_big: 0.005,
            palette_big_de: 3.0,
            region_band: 1.5,
            flat_core: 0.0,
            flat_core_add: 0.0,
            flat_blend: 0.0,
            flat_blend_w: 1.5,
        }
    }
}

impl TraceOptions {
    /// Preset matching `DETAIL_AI` in `src/app.py` (`Clean + AI`).
    pub fn clean_ai() -> Self {
        let mut opts = Self {
            ink: false,
            ..Self::default()
        };
        opts.apply_kv(
            "halo=1.5,halo_glow=6,reduce=1,line_tol=0.25,fill_holes=1,snap=0.80,snap_pdev=1.5,snap_keep=4,white_snap=96,flat_min=2,tol=0.8",
        )
        .expect("DETAIL_AI preset must parse cleanly");
        opts
    }

    pub fn apply_kv(&mut self, text: &str) -> Result<(), KvParseError> {
        parse_kv_into(text, self)
    }
}

#[derive(Debug, Error)]
pub enum KvParseError {
    #[error("Unknown kvtrace option: {0}")]
    UnknownOption(String),
    #[error("Option {key} has no value, for example: {key}={example}")]
    MissingValue { key: String, example: String },
    #[error("Value {key}={value} is not valid (must be {expected})")]
    InvalidValue {
        key: String,
        value: String,
        expected: &'static str,
    },
}

fn parse_bool(key: &str, v: &str) -> bool {
    let _ = key;
    matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes")
}

fn parse_f64(key: &str, v: &str) -> Result<f64, KvParseError> {
    v.parse::<f64>().map_err(|_| KvParseError::InvalidValue {
        key: key.to_string(),
        value: v.to_string(),
        expected: "float",
    })
}

fn parse_i32(key: &str, v: &str) -> Result<i32, KvParseError> {
    v.parse::<i32>().map_err(|_| KvParseError::InvalidValue {
        key: key.to_string(),
        value: v.to_string(),
        expected: "int",
    })
}

fn parse_usize(key: &str, v: &str) -> Result<usize, KvParseError> {
    v.parse::<usize>().map_err(|_| KvParseError::InvalidValue {
        key: key.to_string(),
        value: v.to_string(),
        expected: "int",
    })
}

pub fn parse_kv(text: &str) -> Result<TraceOptions, KvParseError> {
    let mut opts = TraceOptions::default();
    parse_kv_into(text, &mut opts)?;
    Ok(opts)
}

pub fn parse_kv_into(text: &str, opts: &mut TraceOptions) -> Result<(), KvParseError> {
    for raw in text.split(',') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        let Some((k_raw, v_raw)) = part.split_once('=') else {
            let k = part.trim();
            if k.is_empty() {
                continue;
            }
            return Err(KvParseError::MissingValue {
                key: k.to_string(),
                example: default_example(k)?,
            });
        };
        let k = k_raw.trim();
        let v = v_raw.trim();
        if v.is_empty() {
            return Err(KvParseError::MissingValue {
                key: k.to_string(),
                example: default_example(k)?,
            });
        }
        match k {
            "n_colors" => opts.n_colors = parse_usize(k, v)?,
            "scale" => opts.scale = parse_usize(k, v)?,
            "tol" => opts.tol = parse_f64(k, v)?,
            "sigma" => opts.sigma = parse_f64(k, v)?,
            "overlap" => opts.overlap = parse_f64(k, v)?,
            "min_area" => opts.min_area = parse_f64(k, v)?,
            "bg_thresh" => opts.bg_thresh = parse_i32(k, v)?,
            "merge_de" => opts.merge_de = parse_f64(k, v)?,
            "thin_px" => opts.thin_px = parse_f64(k, v)?,
            "blend_de" => opts.blend_de = parse_f64(k, v)?,
            "blend_rgb" => opts.blend_rgb = parse_f64(k, v)?,
            "edge_grad" => opts.edge_grad = parse_f64(k, v)?,
            "edge_frac" => opts.edge_frac = parse_f64(k, v)?,
            "corner_deg" => opts.corner_deg = parse_f64(k, v)?,
            "step" => opts.step = parse_f64(k, v)?,
            "seg" => opts.seg = v.to_string(),
            "flat_grad" => opts.flat_grad = parse_f64(k, v)?,
            "seed_de" => opts.seed_de = parse_f64(k, v)?,
            "seed_area" => opts.seed_area = parse_f64(k, v)?,
            "valley_x" => opts.valley_x = parse_f64(k, v)?,
            "label_smooth" => opts.label_smooth = parse_f64(k, v)?,
            "ink" => opts.ink = parse_bool(k, v),
            "ink_L" => opts.ink_l = parse_f64(k, v)?,
            "ink_keep_L" => opts.ink_keep_l = parse_f64(k, v)?,
            "ink_min_frac" => opts.ink_min_frac = parse_f64(k, v)?,
            "ink_max_frac" => opts.ink_max_frac = parse_f64(k, v)?,
            "ink_zone" => opts.ink_zone = parse_i32(k, v)?,
            "ink_contrast" => opts.ink_contrast = parse_f64(k, v)?,
            "ink_group" => opts.ink_group = parse_f64(k, v)?,
            "ink_rim" => opts.ink_rim = parse_f64(k, v)?,
            "ink_smooth" => opts.ink_smooth = parse_f64(k, v)?,
            "ink_kwin" => opts.ink_kwin = parse_i32(k, v)?,
            "ink_wide" => opts.ink_wide = parse_f64(k, v)?,
            "ink_wide_pad" => opts.ink_wide_pad = parse_i32(k, v)?,
            "ink_chroma" => opts.ink_chroma = parse_f64(k, v)?,
            "ink_hole" => opts.ink_hole = parse_i32(k, v)?,
            "ink_snap" => opts.ink_snap = parse_f64(k, v)?,
            "region" => opts.region = parse_bool(k, v),
            "region_small" => opts.region_small = parse_f64(k, v)?,
            "region_mid" => opts.region_mid = parse_f64(k, v)?,
            "region_de_small" => opts.region_de_small = parse_f64(k, v)?,
            "region_de_mid" => opts.region_de_mid = parse_f64(k, v)?,
            "region_passes" => opts.region_passes = parse_usize(k, v)?,
            "region_group_de" => opts.region_group_de = parse_f64(k, v)?,
            "halo" => opts.halo = parse_f64(k, v)?,
            "halo_glow" => opts.halo_glow = parse_f64(k, v)?,
            "snap" => opts.snap = parse_f64(k, v)?,
            "snap_min" => opts.snap_min = parse_f64(k, v)?,
            "snap_max" => opts.snap_max = parse_f64(k, v)?,
            "snap_vmax" => opts.snap_vmax = parse_usize(k, v)?,
            "snap_dev" => opts.snap_dev = parse_f64(k, v)?,
            "snap_pdev" => opts.snap_pdev = parse_f64(k, v)?,
            "snap_keep" => opts.snap_keep = parse_f64(k, v)?,
            "halo_t" => opts.halo_t = parse_f64(k, v)?,
            "white_snap" => opts.white_snap = parse_f64(k, v)?,
            "edge_split" => opts.edge_split = parse_usize(k, v)?,
            "white_fix" => opts.white_fix = parse_f64(k, v)?,
            "white_snap_pre" => opts.white_snap_pre = parse_bool(k, v),
            "flat_min" => opts.flat_min = parse_f64(k, v)?,
            "flat_dark" => opts.flat_dark = parse_f64(k, v)?,
            "snap_fast" => opts.snap_fast = parse_bool(k, v),
            "palette" => opts.palette = parse_usize(k, v)?,
            "palette_cap" => opts.palette_cap = parse_f64(k, v)?,
            "palette_keep" => opts.palette_keep = parse_f64(k, v)?,
            "palette_slack" => opts.palette_slack = parse_f64(k, v)?,
            "reduce" => opts.reduce = parse_bool(k, v),
            "line_tol" => opts.line_tol = parse_f64(k, v)?,
            "fill_holes" => opts.fill_holes = parse_bool(k, v),
            "csmooth" => opts.csmooth = parse_f64(k, v)?,
            "hide_tol" => opts.hide_tol = parse_f64(k, v)?,
            "corner_gap" => opts.corner_gap = parse_f64(k, v)?,
            "err_max" => opts.err_max = parse_f64(k, v)?,
            "palette_labels" => opts.palette_labels = parse_bool(k, v),
            "tan_k" => opts.tan_k = parse_usize(k, v)?,
            "reparam" => opts.reparam = parse_usize(k, v)?,
            "fit_greedy" => opts.fit_greedy = parse_usize(k, v)?,
            "region_bg" => opts.region_bg = parse_bool(k, v),
            "palette_light" => opts.palette_light = parse_bool(k, v),
            "ink_sigma" => opts.ink_sigma = parse_f64(k, v)?,
            "ink_restore" => opts.ink_restore = parse_i32(k, v)?,
            "ink_hyst" => opts.ink_hyst = parse_f64(k, v)?,
            "ink_whole" => opts.ink_whole = parse_f64(k, v)?,
            "thin_dark" => opts.thin_dark = parse_f64(k, v)?,
            "speck_family" => opts.speck_family = parse_f64(k, v)?,
            "thin_family" => opts.thin_family = parse_f64(k, v)?,
            "smooth_family" => opts.smooth_family = parse_f64(k, v)?,
            "family_L" => opts.family_l = parse_f64(k, v)?,
            "line_tophat" => opts.line_tophat = parse_f64(k, v)?,
            "line_width" => opts.line_width = parse_i32(k, v)?,
            "line_min" => opts.line_min = parse_i32(k, v)?,
            "line_family" => opts.line_family = parse_f64(k, v)?,
            "line_maxL" => opts.line_max_l = parse_f64(k, v)?,
            "line_keepL" => opts.line_keep_l = parse_f64(k, v)?,
            "palette_big" => opts.palette_big = parse_f64(k, v)?,
            "palette_big_de" => opts.palette_big_de = parse_f64(k, v)?,
            "region_band" => opts.region_band = parse_f64(k, v)?,
            "flat_core" => opts.flat_core = parse_f64(k, v)?,
            "flat_core_add" => opts.flat_core_add = parse_f64(k, v)?,
            "flat_blend" => opts.flat_blend = parse_f64(k, v)?,
            "flat_blend_w" => opts.flat_blend_w = parse_f64(k, v)?,
            _ => return Err(KvParseError::UnknownOption(k.to_string())),
        }
    }
    Ok(())
}

fn default_example(k: &str) -> Result<String, KvParseError> {
    let s = match k {
        "n_colors" => "32",
        "scale" => "3",
        "tol" => "0.4",
        "halo" => "0.0",
        "halo_glow" => "0.0",
        "flat_min" => "0.0",
        "snap" => "0.0",
        "white_snap" => "0.0",
        _ => return Err(KvParseError::UnknownOption(k.to_string())),
    };
    Ok(s.to_string())
}
