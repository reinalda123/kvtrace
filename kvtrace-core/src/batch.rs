use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::export::{EPS_MAX_BYTES, EPS_MAX_MP, EPS_MIN_MP, write_outputs_atomic};
use crate::load_rgb8;
use crate::onnx::{FlatModel, TilingConfig, resolve_model_path};
use crate::options::TraceOptions;
use crate::raster::trace_score;
use crate::refiner::{RefineSettings, refine_shapes_cancellable};
use crate::region::prepare_regions_flat;
use crate::shape::{count_segments, white_rect};
use crate::trace::trace_from_regions;

/// Returns the number of logical CPUs available to the process (at least 1).
pub fn logical_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .max(1)
}

/// Returns `(total_physical_gb, available_physical_gb)` on Windows.
#[cfg(windows)]
pub fn memory_info_gb() -> Option<(f64, f64)> {
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
    }
    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
    if ok != 0 {
        let gb = 1024.0 * 1024.0 * 1024.0;
        Some((
            ms.ull_total_phys as f64 / gb,
            ms.ull_avail_phys as f64 / gb,
        ))
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn memory_info_gb() -> Option<(f64, f64)> {
    None
}

/// Returns the maximum parallel worker count allowed for a given logical CPU count.
pub fn max_workers_for(logical_cpus: usize) -> usize {
    (logical_cpus / 2).clamp(1, 8)
}

/// Returns the maximum parallel worker count allowed on the current machine.
pub fn max_workers() -> usize {
    max_workers_for(logical_cpus())
}

/// Computes smart default parallel workers from CPU cores and total/available RAM.
pub fn default_workers_for(logical_cpus: usize, total_ram_gb: f64, avail_ram_gb: f64) -> usize {
    let by_cpu = if logical_cpus >= 8 {
        (logical_cpus.saturating_sub(2) / 4).max(2)
    } else {
        (logical_cpus.saturating_sub(2) / 4).max(1)
    };
    let by_avail = ((avail_ram_gb - 0.8).max(0.5) / 0.65).floor().max(1.0) as usize;
    let by_total = ((total_ram_gb - 2.0).max(1.0) / 2.0).floor().max(1.0) as usize;
    by_cpu
        .min(by_avail)
        .min(by_total)
        .min(max_workers_for(logical_cpus))
        .clamp(1, 6)
}

/// Computes the smart default worker count for the current host.
pub fn default_workers() -> usize {
    let cpus = logical_cpus();
    let (total_gb, avail_gb) = memory_info_gb().unwrap_or((8.0, 4.0));
    default_workers_for(cpus, total_gb, avail_gb)
}

/// Computes `intra_op_num_threads = max(1, (logical_cpus - 2) / workers)` so 2 CPUs stay free.
pub fn default_intra_op_threads(logical_cpus: usize, workers: usize) -> usize {
    (logical_cpus.saturating_sub(2).max(1) / workers.max(1)).max(1)
}

/// Returns `((working_set_mb, commit_mb), (peak_working_set_mb, peak_commit_mb))`.
#[cfg(windows)]
pub fn process_mem_mb() -> ((f64, f64), (f64, f64)) {
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmemcounters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut pmc = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        ..Default::default()
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok != 0 {
        let mb = 1024.0 * 1024.0;
        (
            (
                pmc.working_set_size as f64 / mb,
                pmc.pagefile_usage as f64 / mb,
            ),
            (
                pmc.peak_working_set_size as f64 / mb,
                pmc.peak_pagefile_usage as f64 / mb,
            ),
        )
    } else {
        ((0.0, 0.0), (0.0, 0.0))
    }
}

#[cfg(not(windows))]
pub fn process_mem_mb() -> ((f64, f64), (f64, f64)) {
    ((0.0, 0.0), (0.0, 0.0))
}

/// Reference-counted guard that keeps the Windows process at `BELOW_NORMAL_PRIORITY_CLASS` (`0x4000`)
/// while one or more batch jobs are active, restoring the original priority on drop.
pub struct BelowNormalPriorityGuard;

#[cfg(windows)]
static PRIORITY_STATE: OnceLock<Mutex<(usize, u32)>> = OnceLock::new();

impl BelowNormalPriorityGuard {
    #[cfg(windows)]
    pub fn enter() -> Self {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn GetPriorityClass(hProcess: *mut core::ffi::c_void) -> u32;
            fn SetPriorityClass(hProcess: *mut core::ffi::c_void, dwPriorityClass: u32) -> i32;
        }
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

        let lock = PRIORITY_STATE.get_or_init(|| Mutex::new((0, NORMAL_PRIORITY_CLASS)));
        if let Ok(mut state) = lock.lock() {
            if state.0 == 0 {
                unsafe {
                    let proc = GetCurrentProcess();
                    let prev = GetPriorityClass(proc);
                    state.1 = if prev != 0 { prev } else { NORMAL_PRIORITY_CLASS };
                    let _ = SetPriorityClass(proc, BELOW_NORMAL_PRIORITY_CLASS);
                }
            }
            state.0 += 1;
        }
        Self
    }

    #[cfg(not(windows))]
    pub fn enter() -> Self {
        Self
    }
}

impl Drop for BelowNormalPriorityGuard {
    #[cfg(windows)]
    fn drop(&mut self) {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetPriorityClass(hProcess: *mut core::ffi::c_void, dwPriorityClass: u32) -> i32;
        }
        const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

        if let Some(lock) = PRIORITY_STATE.get() {
            if let Ok(mut state) = lock.lock() {
                if state.0 > 0 {
                    state.0 -= 1;
                    if state.0 == 0 {
                        let restore = if state.1 != 0 {
                            state.1
                        } else {
                            NORMAL_PRIORITY_CLASS
                        };
                        unsafe {
                            let _ = SetPriorityClass(GetCurrentProcess(), restore);
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(windows))]
    fn drop(&mut self) {}
}

pub fn is_image_file(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg")
}

/// Lists sorted PNG/JPG filenames directly inside `folder`.
pub fn list_images(folder: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_image_file(p))
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(ToOwned::to_owned))
        .collect();
    names.sort();
    names
}

/// Collects input image path(s) from a file or directory, optionally filtering by case-insensitive substring.
pub fn collect_inputs(input: &Path, only: Option<&str>) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        bail!("Input path not found: {}", input.display());
    }
    let mut files: Vec<PathBuf> = fs::read_dir(input)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_image_file(p))
        .collect();
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    if let Some(sub) = only {
        let sub_low = sub.to_ascii_lowercase();
        files.retain(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.to_ascii_lowercase().contains(&sub_low))
                .unwrap_or(false)
        });
    }
    if files.is_empty() {
        bail!("No PNG/JPG images found in {}", input.display());
    }
    Ok(files)
}

/// Returns `(svg_path, eps_path)` for `filename` under `out_dir/{svg,eps}`.
pub fn output_paths(out_dir: &Path, filename: &str) -> (PathBuf, PathBuf) {
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    (
        out_dir.join("svg").join(format!("{stem}.svg")),
        out_dir.join("eps").join(format!("{stem}.eps")),
    )
}

/// Removes any leftover `.part` temporary files in `<out_dir>/svg` and `<out_dir>/eps`.
pub fn sweep_part_files(out_dir: &Path) {
    for sub in ["svg", "eps"] {
        let dir = out_dir.join(sub);
        if let Ok(rd) = fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("part") {
                    let _ = fs::remove_file(p);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileJobResult {
    pub name: String,
    pub svg: String,
    pub eps: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<usize>,
    #[serde(rename = "W", skip_serializing_if = "Option::is_none")]
    pub width: Option<usize>,
    #[serde(rename = "H", skip_serializing_if = "Option::is_none")]
    pub height: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eps_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flag: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BatchRunConfig {
    pub inputs: Vec<PathBuf>,
    pub output_dir: PathBuf,
    pub model_path: Option<PathBuf>,
    pub flat_dir: Option<PathBuf>,
    pub workers: usize,
    pub intra_threads: usize,
    pub opts: TraceOptions,
    pub refine: bool,
    pub force: bool,
    pub warn_score: f64,
    pub target_mp: f64,
    pub detail_label: String,
    pub tiling: TilingConfig,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchRunSummary {
    pub workers: usize,
    pub intra_threads: usize,
    pub wall_s: f64,
    pub ok_count: usize,
    pub flag_count: usize,
    pub skip_count: usize,
    pub fail_count: usize,
    pub cancel_count: usize,
    pub stopped: bool,
    pub peak_working_set_mb: f64,
    pub peak_commit_mb: f64,
    pub files: Vec<FileJobResult>,
}

fn cancelled_result(
    name: &str,
    svg_s: String,
    eps_s: String,
    seconds: f64,
    detail: &str,
) -> FileJobResult {
    FileJobResult {
        name: name.to_string(),
        svg: svg_s,
        eps: eps_s,
        status: "cancel".to_string(),
        score: None,
        layers: None,
        segments: None,
        width: None,
        height: None,
        eps_bytes: None,
        flag: None,
        error: None,
        seconds,
        detail: Some(detail.to_string()),
    }
}

fn process_single_file(
    cfg: &BatchRunConfig,
    img_path: &Path,
    name: &str,
    stem: &str,
    svg_path: &Path,
    eps_path: &Path,
    shared_model: &Mutex<Option<FlatModel>>,
    resolved_model_path: Option<&Path>,
    intra_threads: usize,
    cancel: Option<&AtomicBool>,
) -> (FileJobResult, bool) {
    let t0 = Instant::now();
    let svg_s = svg_path.display().to_string();
    let eps_s = eps_path.display().to_string();
    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

    let run = || -> Result<Option<FileJobResult>> {
        if is_cancelled() {
            return Ok(None);
        }
        let (raw_rgb, w, h) = load_rgb8(img_path).context("this file is not a readable image")?;
        if is_cancelled() {
            return Ok(None);
        }

        let flat = if let Some(ref fdir) = cfg.flat_dir {
            let raw_path = fdir.join(format!("{stem}.raw"));
            let bytes = fs::read(&raw_path)
                .with_context(|| format!("read flat map {}", raw_path.display()))?;
            let expected = w * cfg.opts.scale * h * cfg.opts.scale * 3;
            if bytes.len() != expected {
                bail!(
                    "flat map {} len {} != {}",
                    raw_path.display(),
                    bytes.len(),
                    expected
                );
            }
            bytes
        } else {
            let mp = resolved_model_path.context("AI model flat3x.onnx path missing")?;
            let mut guard = shared_model
                .lock()
                .map_err(|_| anyhow::anyhow!("model mutex poisoned"))?;
            if guard.is_none() {
                *guard = Some(FlatModel::load(mp, intra_threads)?);
            }
            let model = guard.as_mut().unwrap();
            match model.infer_tiled_cancellable(&raw_rgb, w, h, cfg.tiling, cancel)? {
                Some(v) => v,
                None => return Ok(None),
            }
        };

        if is_cancelled() {
            return Ok(None);
        }
        let region_map = prepare_regions_flat(&flat, w, h, &cfg.opts)?;
        drop(flat);

        if is_cancelled() {
            return Ok(None);
        }
        let mut out = trace_from_regions(region_map, &cfg.opts)?;
        if out.has_bg {
            out.shapes.insert(0, white_rect(w as f64, h as f64));
        }
        if out.shapes.len() <= usize::from(out.has_bg) {
            bail!("empty trace (0 paths)");
        }

        let target_1x = std::mem::take(&mut out.target_1x);
        if cfg.refine {
            match refine_shapes_cancellable(
                &out.shapes,
                &target_1x,
                Some(&raw_rgb),
                w,
                h,
                out.has_bg,
                &RefineSettings::default(),
                cancel,
            ) {
                Some(refined) => out.shapes = refined.shapes,
                None => return Ok(None),
            }
        }
        drop(target_1x);

        if is_cancelled() {
            return Ok(None);
        }

        let stats = write_outputs_atomic(
            w as f64,
            h as f64,
            &out.shapes,
            cfg.target_mp,
            svg_path,
            eps_path,
            "kvtrace",
        )?;
        if stats.eps_bytes > EPS_MAX_BYTES {
            bail!(
                "EPS {:.1} MB exceeds 45 MB limit",
                stats.eps_bytes as f64 / 1_000_000.0
            );
        }

        let layers = out.shapes.len();
        let segments = count_segments(&out.shapes);
        let score = trace_score(&raw_rgb, w, h, &out.shapes);
        let flag = score > cfg.warn_score;
        let status = if flag { "flag" } else { "ok" }.to_string();

        Ok(Some(FileJobResult {
            name: name.to_string(),
            svg: svg_s.clone(),
            eps: eps_s.clone(),
            status,
            score: Some(score),
            layers: Some(layers),
            segments: Some(segments),
            width: Some(stats.artboard_w),
            height: Some(stats.artboard_h),
            eps_bytes: Some(stats.eps_bytes),
            flag: Some(flag),
            error: None,
            seconds: t0.elapsed().as_secs_f64(),
            detail: Some(cfg.detail_label.clone()),
        }))
    };

    match run() {
        Ok(Some(res)) => (res, false),
        Ok(None) => (
            cancelled_result(name, svg_s, eps_s, t0.elapsed().as_secs_f64(), &cfg.detail_label),
            true,
        ),
        Err(e) => (
            FileJobResult {
                name: name.to_string(),
                svg: svg_s,
                eps: eps_s,
                status: "fail".to_string(),
                score: None,
                layers: None,
                segments: None,
                width: None,
                height: None,
                eps_bytes: None,
                flag: None,
                error: Some(format!("{e:#}")),
                seconds: t0.elapsed().as_secs_f64(),
                detail: Some(cfg.detail_label.clone()),
            },
            false,
        ),
    }
}

/// Runs a parallel batch of vectorization jobs on a bounded `rayon` thread pool,
/// sharing one `FlatModel` session across workers with scoped locking for ONNX inference.
pub fn run_batch<FStart, FFinish>(
    cfg: &BatchRunConfig,
    cancel: Option<&AtomicBool>,
    on_started: FStart,
    on_finished: FFinish,
) -> Result<BatchRunSummary>
where
    FStart: Fn(usize, &str) + Sync,
    FFinish: Fn(usize, &FileJobResult, bool) + Sync,
{
    if !(EPS_MIN_MP..=EPS_MAX_MP).contains(&cfg.target_mp) {
        bail!(
            "target_mp {} out of range ({}..={})",
            cfg.target_mp,
            EPS_MIN_MP,
            EPS_MAX_MP
        );
    }

    let svg_dir = cfg.output_dir.join("svg");
    let eps_dir = cfg.output_dir.join("eps");
    fs::create_dir_all(&svg_dir)?;
    fs::create_dir_all(&eps_dir)?;

    let effective_workers = cfg.workers.max(1).min(cfg.inputs.len().max(1));
    let intra_threads = if cfg.intra_threads > 0 {
        cfg.intra_threads
    } else {
        default_intra_op_threads(logical_cpus(), effective_workers)
    };

    let t_wall = Instant::now();
    if cfg.inputs.is_empty() {
        let (_, (peak_ws, peak_commit)) = process_mem_mb();
        return Ok(BatchRunSummary {
            workers: effective_workers,
            intra_threads,
            wall_s: t_wall.elapsed().as_secs_f64(),
            ok_count: 0,
            flag_count: 0,
            skip_count: 0,
            fail_count: 0,
            cancel_count: 0,
            stopped: cancel.is_some_and(|c| c.load(Ordering::Relaxed)),
            peak_working_set_mb: (peak_ws * 100.0).round() / 100.0,
            peak_commit_mb: (peak_commit * 100.0).round() / 100.0,
            files: Vec::new(),
        });
    }

    let needs_model = cfg.flat_dir.is_none();
    let mut resolved_model: Option<PathBuf> = None;

    let mut meta: Vec<(String, String, PathBuf, PathBuf)> = Vec::with_capacity(cfg.inputs.len());
    let mut all_skipped = true;
    for img_path in &cfg.inputs {
        let name = img_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("image.png")
            .to_string();
        let stem = img_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image")
            .to_string();
        let (svg_path, eps_path) = output_paths(&cfg.output_dir, &name);
        if cfg.force || !svg_path.is_file() || !eps_path.is_file() {
            all_skipped = false;
        }
        meta.push((name, stem, svg_path, eps_path));
    }

    if needs_model && !all_skipped {
        resolved_model = Some(resolve_model_path(cfg.model_path.as_deref())?);
    }

    let _prio = BelowNormalPriorityGuard::enter();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(effective_workers)
        .thread_name(|i| format!("kvtrace-rayon-{i}"))
        .build()
        .context("build rayon worker pool")?;

    let shared_model: Mutex<Option<FlatModel>> = Mutex::new(None);
    let next_idx = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<FileJobResult>>> =
        (0..cfg.inputs.len()).map(|_| Mutex::new(None)).collect();

    pool.install(|| {
        (0..effective_workers).into_par_iter().for_each(|_| {
            loop {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= cfg.inputs.len() {
                    break;
                }
                let img_path = &cfg.inputs[idx];
                let (ref name, ref stem, ref svg_path, ref eps_path) = meta[idx];

                if !cfg.force && svg_path.is_file() && eps_path.is_file() {
                    let res = FileJobResult {
                        name: name.clone(),
                        svg: svg_path.display().to_string(),
                        eps: eps_path.display().to_string(),
                        status: "skip".to_string(),
                        score: None,
                        layers: None,
                        segments: None,
                        width: None,
                        height: None,
                        eps_bytes: None,
                        flag: None,
                        error: None,
                        seconds: 0.0,
                        detail: Some(cfg.detail_label.clone()),
                    };
                    if let Ok(mut slot) = slots[idx].lock() {
                        *slot = Some(res.clone());
                    }
                    on_finished(idx, &res, false);
                    continue;
                }

                on_started(idx, name);
                let (res, is_cancelled) = process_single_file(
                    cfg,
                    img_path,
                    name,
                    stem,
                    svg_path,
                    eps_path,
                    &shared_model,
                    resolved_model.as_deref(),
                    intra_threads,
                    cancel,
                );
                if let Ok(mut slot) = slots[idx].lock() {
                    *slot = Some(res.clone());
                }
                on_finished(idx, &res, is_cancelled);
            }
        });
    });

    if let Ok(mut guard) = shared_model.lock() {
        *guard = None;
    }
    drop(shared_model);
    sweep_part_files(&cfg.output_dir);

    let stopped = cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    let mut files = Vec::with_capacity(cfg.inputs.len());
    let mut ok_count = 0_usize;
    let mut flag_count = 0_usize;
    let mut skip_count = 0_usize;
    let mut fail_count = 0_usize;
    let mut cancel_count = 0_usize;

    for (idx, slot_lock) in slots.into_iter().enumerate() {
        let taken = slot_lock.into_inner().ok().flatten();
        let res = match taken {
            Some(r) => r,
            None => {
                let (ref name, _, ref svg_path, ref eps_path) = meta[idx];
                let r = cancelled_result(
                    name,
                    svg_path.display().to_string(),
                    eps_path.display().to_string(),
                    0.0,
                    &cfg.detail_label,
                );
                on_finished(idx, &r, true);
                r
            }
        };
        match res.status.as_str() {
            "ok" => ok_count += 1,
            "flag" => flag_count += 1,
            "skip" => skip_count += 1,
            "fail" => fail_count += 1,
            "cancel" => cancel_count += 1,
            _ => {}
        }
        files.push(res);
    }

    let (_, (peak_ws, peak_commit)) = process_mem_mb();
    Ok(BatchRunSummary {
        workers: effective_workers,
        intra_threads,
        wall_s: t_wall.elapsed().as_secs_f64(),
        ok_count,
        flag_count,
        skip_count,
        fail_count,
        cancel_count,
        stopped,
        peak_working_set_mb: (peak_ws * 100.0).round() / 100.0,
        peak_commit_mb: (peak_commit * 100.0).round() / 100.0,
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn smart_worker_defaults_scale_with_cpu_and_available_ram() {
        assert_eq!(default_workers_for(12, 16.0, 12.0), 2);
        assert_eq!(default_workers_for(12, 16.0, 1.0), 1);
        assert_eq!(default_workers_for(16, 32.0, 16.0), 3);
        assert_eq!(default_workers_for(4, 8.0, 6.0), 1);
        assert_eq!(default_intra_op_threads(12, 1), 10);
        assert_eq!(default_intra_op_threads(12, 2), 5);
        assert_eq!(default_intra_op_threads(12, 4), 2);
        assert_eq!(default_intra_op_threads(2, 4), 1);
    }

    fn write_synthetic_pair(
        in_dir: &Path,
        flat_dir: &Path,
        stem: &str,
        idx: usize,
        w: usize,
        h: usize,
    ) -> PathBuf {
        let color: [u8; 3] = match idx % 4 {
            0 => [210, 45, 45],
            1 => [35, 130, 200],
            2 => [40, 155, 85],
            _ => [180, 95, 30],
        };
        let cx = (w / 2) as isize + ((idx as isize % 3) - 1) * 10;
        let cy = (h / 2) as isize;
        let rad2 = (38 + (idx as isize) * 2).pow(2);

        let mut img_1x = vec![255_u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let dx = x as isize - cx;
                let dy = y as isize - cy;
                if dx * dx + dy * dy <= rad2 {
                    let i = (y * w + x) * 3;
                    img_1x[i] = color[0];
                    img_1x[i + 1] = color[1];
                    img_1x[i + 2] = color[2];
                }
            }
        }
        let png_path = in_dir.join(format!("{stem}.png"));
        let buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_raw(w as u32, h as u32, img_1x).unwrap();
        buf.save(&png_path).unwrap();

        let w3 = w * 3;
        let h3 = h * 3;
        let cx3 = cx * 3 + 1;
        let cy3 = cy * 3 + 1;
        let rad3_2 = rad2 * 9;
        let mut flat_3x = vec![255_u8; w3 * h3 * 3];
        for y in 0..h3 {
            for x in 0..w3 {
                let dx = x as isize - cx3;
                let dy = y as isize - cy3;
                if dx * dx + dy * dy <= rad3_2 {
                    let i = (y * w3 + x) * 3;
                    flat_3x[i] = color[0];
                    flat_3x[i + 1] = color[1];
                    flat_3x[i + 2] = color[2];
                }
            }
        }
        fs::write(flat_dir.join(format!("{stem}.raw")), &flat_3x).unwrap();
        png_path
    }

    #[test]
    fn parallel_rayon_batch_workers_2_and_4_on_8_synthetic_images_and_cancel_cleanup() {
        let base = std::env::temp_dir().join("kvtrace_core_rayon_batch_test");
        let _ = fs::remove_dir_all(&base);
        let in_dir = base.join("in");
        let flat_dir = base.join("flat");
        let out_w2 = base.join("out_w2");
        let out_w4 = base.join("out_w4");
        let out_cancel = base.join("out_cancel");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&flat_dir).unwrap();

        let mut inputs = Vec::with_capacity(8);
        for i in 0..8 {
            inputs.push(write_synthetic_pair(
                &in_dir,
                &flat_dir,
                &format!("img_{i:02}"),
                i,
                192,
                192,
            ));
        }

        let make_cfg = |workers: usize, output_dir: PathBuf| BatchRunConfig {
            inputs: inputs.clone(),
            output_dir,
            model_path: None,
            flat_dir: Some(flat_dir.clone()),
            workers,
            intra_threads: 0,
            opts: TraceOptions::clean_ai(),
            refine: true,
            force: true,
            warn_score: 7.0,
            target_mp: 16.0,
            detail_label: "Clean + AI".to_string(),
            tiling: TilingConfig::default(),
        };

        let started_w2 = AtomicUsize::new(0);
        let finished_w2 = AtomicUsize::new(0);
        let sum_w2 = run_batch(
            &make_cfg(2, out_w2.clone()),
            None,
            |_, _| {
                started_w2.fetch_add(1, Ordering::Relaxed);
            },
            |_, _, _| {
                finished_w2.fetch_add(1, Ordering::Relaxed);
            },
        )
        .expect("run_batch w=2");

        let sum_w4 = run_batch(&make_cfg(4, out_w4.clone()), None, |_, _| {}, |_, _, _| {})
            .expect("run_batch w=4");

        assert_eq!(started_w2.load(Ordering::Relaxed), 8);
        assert_eq!(finished_w2.load(Ordering::Relaxed), 8);
        assert_eq!(sum_w2.workers, 2);
        assert_eq!(sum_w4.workers, 4);
        assert_eq!(sum_w2.fail_count, 0);
        assert_eq!(sum_w4.fail_count, 0);
        assert_eq!(sum_w2.ok_count + sum_w2.flag_count, 8);
        assert_eq!(sum_w4.ok_count + sum_w4.flag_count, 8);
        assert_eq!(sum_w2.files.len(), 8);
        assert_eq!(sum_w4.files.len(), 8);

        for (i, (r2, r4)) in sum_w2.files.iter().zip(sum_w4.files.iter()).enumerate() {
            assert_eq!(r2.name, format!("img_{i:02}.png"));
            assert_eq!(r4.name, format!("img_{i:02}.png"));
            assert_eq!(r2.layers, r4.layers);
            assert_eq!(r2.segments, r4.segments);
            assert!(Path::new(&r2.svg).is_file());
            assert!(Path::new(&r2.eps).is_file());
            assert!(Path::new(&r4.svg).is_file());
            assert!(Path::new(&r4.eps).is_file());
        }

        // Verify zero .part leftovers in both output trees
        for out_dir in [&out_w2, &out_w4] {
            for sub in ["svg", "eps"] {
                for entry in fs::read_dir(out_dir.join(sub)).unwrap().flatten() {
                    assert_ne!(
                        entry.path().extension().and_then(|e| e.to_str()),
                        Some("part"),
                        "unexpected .part file left behind: {}",
                        entry.path().display()
                    );
                }
            }
        }

        // Verify skip when force=false
        let mut cfg_skip = make_cfg(2, out_w2.clone());
        cfg_skip.force = false;
        let sum_skip = run_batch(&cfg_skip, None, |_, _| {}, |_, _, _| {}).expect("run_batch skip");
        assert_eq!(sum_skip.skip_count, 8);

        // Verify pre-set cancellation and automatic sweep of stale .part files
        fs::create_dir_all(out_cancel.join("svg")).unwrap();
        fs::create_dir_all(out_cancel.join("eps")).unwrap();
        fs::write(out_cancel.join("svg").join("stale.svg.part"), b"partial").unwrap();
        fs::write(out_cancel.join("eps").join("stale.eps.part"), b"partial").unwrap();
        let cancel = AtomicBool::new(true);
        let sum_cancel = run_batch(
            &make_cfg(4, out_cancel.clone()),
            Some(&cancel),
            |_, _| {},
            |_, _, _| {},
        )
        .expect("run_batch cancel");
        assert!(sum_cancel.stopped);
        assert_eq!(sum_cancel.cancel_count, 8);
        assert!(!out_cancel.join("svg").join("stale.svg.part").exists());
        assert!(!out_cancel.join("eps").join("stale.eps.part").exists());

        let _ = fs::remove_dir_all(&base);
    }
}
