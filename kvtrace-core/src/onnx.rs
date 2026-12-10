use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use ort::environment::Environment;
use ort::ep;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::TensorRef;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Debug, Clone, Copy)]
pub struct TilingConfig {
    pub tile_core: usize,
    pub halo: usize,
}

impl Default for TilingConfig {
    fn default() -> Self {
        Self {
            tile_core: 384,
            halo: 80,
        }
    }
}

fn dev_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    #[cfg(debug_assertions)]
    if let Some(ws_root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent() {
        if !roots.iter().any(|r| r == ws_root) {
            roots.push(ws_root.to_path_buf());
        }
    }
    roots
}

fn find_ort_dylib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join("onnxruntime.dll");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("onnxruntime.dll");
        if cand.is_file() {
            return Some(cand);
        }
    }
    if std::env::var_os("KVTRACE_NO_DEV_FALLBACK").is_none() {
        for root in dev_search_roots() {
            for rel in [
                "onnxruntime.dll",
                "models/onnxruntime.dll",
                "dist/kvtrace/onnxruntime.dll",
                ".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll",
            ] {
                let cand = root.join(rel);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Initializes the `ort` dynamic runtime once per process and returns the shared `Environment`.
pub fn ensure_ort_initialized() -> Result<Environment> {
    let res = ORT_ENV.get_or_init(|| {
        let dylib = find_ort_dylib().ok_or_else(|| {
            "onnxruntime.dll not found (checked ORT_DYLIB_PATH, exe dir, and workspace dir)"
                .to_string()
        })?;
        ort::init_from(dylib)
            .map_err(|e| format!("ort::init_from failed: {e}"))?
            .build()
            .map_err(|e| format!("ort environment build failed: {e}"))
    });
    match res {
        Ok(env) => Ok(env.clone()),
        Err(msg) => bail!("{msg}"),
    }
}

/// Resolves `flat3x.onnx` using explicit path, env var, exe-adjacent `models/`, AppData, or workspace reference.
pub fn resolve_model_path(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("Model file not found at {}", p.display());
    }
    if let Ok(p) = std::env::var("KVTRACE_MODEL_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["models/flat3x.onnx", "flat3x.onnx"] {
                let cand = dir.join(rel);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        let cand = PathBuf::from(local_app_data)
            .join("kvtrace-app")
            .join("models")
            .join("flat3x.onnx");
        if cand.is_file() {
            return Ok(cand);
        }
    }
    if std::env::var_os("KVTRACE_NO_DEV_FALLBACK").is_none() {
        for root in dev_search_roots() {
            for rel in ["models/flat3x.onnx", "flat3x.onnx", "ml/flat3x.onnx"] {
                let cand = root.join(rel);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
    }
    bail!("AI model flat3x.onnx not found")
}

pub struct FlatModel {
    session: Session,
}

impl FlatModel {
    pub fn load(model_path: &Path, intra_threads: usize) -> Result<Self> {
        let env = ensure_ort_initialized()?;
        let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
        let mut builder = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("create ort SessionBuilder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("set ORT Level3 optimization: {e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow::anyhow!("disable ORT memory pattern: {e}"))?
            .with_execution_providers([cpu_ep])
            .map_err(|e| anyhow::anyhow!("configure CPU EP without arena: {e}"))?;
        if intra_threads > 0 {
            builder = builder
                .with_intra_threads(intra_threads)
                .map_err(|e| anyhow::anyhow!("set ORT intra_op_num_threads: {e}"))?;
        }
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("load ONNX model from {}: {e}", model_path.display()))?;
        Ok(Self { session })
    }

    /// Runs zero-seam tiled inference on an `H x W x 3` RGB u8 image, returning a `3H x 3W x 3` u8 flat map.
    pub fn infer_tiled(
        &mut self,
        src_rgb: &[u8],
        w: usize,
        h: usize,
        cfg: TilingConfig,
    ) -> Result<Vec<u8>> {
        self.infer_tiled_cancellable(src_rgb, w, h, cfg, None)?
            .ok_or_else(|| anyhow::anyhow!("inference cancelled"))
    }

    /// Cancellable variant of [`Self::infer_tiled`]; returns `Ok(None)` if `cancel` is set between tiles.
    pub fn infer_tiled_cancellable(
        &mut self,
        src_rgb: &[u8],
        w: usize,
        h: usize,
        cfg: TilingConfig,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Vec<u8>>> {
        if w == 0 || h == 0 {
            bail!("image dimensions must be non-zero");
        }
        if src_rgb.len() != w * h * 3 {
            bail!(
                "source buffer size {} does not match {}x{}x3",
                src_rgb.len(),
                w,
                h
            );
        }
        if cfg.tile_core == 0 || cfg.tile_core % 8 != 0 || cfg.halo % 8 != 0 {
            bail!(
                "tile_core ({}) and halo ({}) must be multiples of 8",
                cfg.tile_core,
                cfg.halo
            );
        }

        let hp = h + ((8 - (h % 8)) % 8);
        let wp = w + ((8 - (w % 8)) % 8);
        let h3 = h * 3;
        let w3 = w * 3;

        let max_th = (cfg.tile_core + 2 * cfg.halo).min(hp);
        let max_tw = (cfg.tile_core + 2 * cfg.halo).min(wp);
        let mut tile_buf = vec![0.0_f32; 3 * max_th * max_tw];
        let mut out = vec![0_u8; h3 * w3 * 3];

        for y0 in (0..hp).step_by(cfg.tile_core) {
            let y1 = (y0 + cfg.tile_core).min(hp);
            let iy0 = y0.saturating_sub(cfg.halo);
            let iy1 = (y1 + cfg.halo).min(hp);
            let th = iy1 - iy0;

            for x0 in (0..wp).step_by(cfg.tile_core) {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Ok(None);
                }
                let x1 = (x0 + cfg.tile_core).min(wp);
                let ix0 = x0.saturating_sub(cfg.halo);
                let ix1 = (x1 + cfg.halo).min(wp);
                let tw = ix1 - ix0;

                let plane_in = th * tw;
                let tile_slice = &mut tile_buf[..3 * plane_in];
                for ty in 0..th {
                    let sy = (iy0 + ty).min(h - 1);
                    let src_row = sy * w * 3;
                    let dst_row = ty * tw;
                    for tx in 0..tw {
                        let sx = (ix0 + tx).min(w - 1);
                        let si = src_row + sx * 3;
                        let di = dst_row + tx;
                        tile_slice[di] = src_rgb[si] as f32 / 255.0_f32;
                        tile_slice[plane_in + di] = src_rgb[si + 1] as f32 / 255.0_f32;
                        tile_slice[2 * plane_in + di] = src_rgb[si + 2] as f32 / 255.0_f32;
                    }
                }

                let input = TensorRef::from_array_view(([1_usize, 3, th, tw], tile_slice))
                    .context("wrap tile TensorRef")?;
                let outputs = self
                    .session
                    .run(ort::inputs!["x" => input])
                    .context("run Flat3x ONNX tile")?;
                let (out_shape, y_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .context("extract Flat3x output tensor")?;
                let oh = out_shape[2] as usize;
                let ow = out_shape[3] as usize;
                let plane_out = oh * ow;

                let oy_end = (y1 * 3).min(h3);
                let ox_end = (x1 * 3).min(w3);
                let iy0_3 = iy0 * 3;
                let ix0_3 = ix0 * 3;

                for oy in (y0 * 3)..oy_end {
                    let ty = oy - iy0_3;
                    let out_row = oy * w3 * 3;
                    let y_row = ty * ow;
                    for ox in (x0 * 3)..ox_end {
                        let tx = ox - ix0_3;
                        let yi = y_row + tx;
                        let oi = out_row + ox * 3;
                        out[oi] = (y_data[yi] * 255.0_f32)
                            .round_ties_even()
                            .clamp(0.0, 255.0) as u8;
                        out[oi + 1] = (y_data[plane_out + yi] * 255.0_f32)
                            .round_ties_even()
                            .clamp(0.0, 255.0) as u8;
                        out[oi + 2] = (y_data[2 * plane_out + yi] * 255.0_f32)
                            .round_ties_even()
                            .clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }

        Ok(Some(out))
    }
}
