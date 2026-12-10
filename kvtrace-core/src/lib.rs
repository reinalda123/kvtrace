pub mod batch;
pub mod bezier;
pub mod color;
pub mod contour;
pub mod dt;
pub mod export;
pub mod onnx;
pub mod options;
pub mod palette;
pub mod raster;
pub mod refiner;
pub mod region;
pub mod shape;
pub mod snap;
pub mod trace;

use std::path::Path;

use anyhow::{Context, Result};
use image::ImageReader;

pub use batch::{
    BatchRunConfig, BatchRunSummary, BelowNormalPriorityGuard, FileJobResult, collect_inputs,
    default_intra_op_threads, default_workers, default_workers_for, is_image_file, list_images,
    logical_cpus, max_workers, max_workers_for, memory_info_gb, output_paths, process_mem_mb,
    run_batch, sweep_part_files,
};
pub use export::{EPS_MAX_BYTES, EPS_MAX_MP, EPS_MIN_MP, ExportStats, write_outputs, write_outputs_atomic};
pub use onnx::{FlatModel, TilingConfig, resolve_model_path};
pub use options::{TraceOptions, parse_kv};
pub use raster::{render_shapes, score_rendered, trace_score};
pub use refiner::{RefineResult, RefineSettings, refine_shapes, refine_shapes_cancellable, refine_trace};
pub use region::{RegionMap, prepare_regions_flat};
pub use shape::{FillRule, PathOp, Shape, TraceOutput, count_segments, white_rect};
pub use trace::{trace_flat, trace_from_regions};

/// Loads an RGB image from disk, guessing format from magic bytes (handles JPEG files named `.png`).
pub fn load_rgb8(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("open image {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("guess image format {}", path.display()))?;
    let rgb = reader
        .decode()
        .with_context(|| format!("decode image {}", path.display()))?
        .to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    Ok((rgb.into_raw(), w, h))
}
