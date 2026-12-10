#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod settings;
mod theme;
mod viewer;
mod worker;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use kvtrace_core::batch::{
    BatchRunConfig, FileJobResult, collect_inputs, default_workers, process_mem_mb, run_batch,
};
use kvtrace_core::color::downsample_box;
use kvtrace_core::export::write_outputs_atomic;
use kvtrace_core::onnx::{FlatModel, TilingConfig, resolve_model_path};
use kvtrace_core::options::TraceOptions;
use kvtrace_core::refiner::{RefineSettings, refine_shapes};
use kvtrace_core::region::{count_small_islands_3x, prepare_regions_flat};
use kvtrace_core::shape::Shape;
use kvtrace_core::{EPS_MAX_MP, EPS_MIN_MP, load_rgb8};
use serde::{Deserialize, Serialize};

use crate::app::{GuiLaunchArgs, KvtraceApp};
use crate::settings::{APP_NAME, APP_VERSION};

#[derive(Parser)]
#[command(
    name = "kvtrace",
    version = APP_VERSION,
    about = "kvtrace v2.0 desktop & command-line vector tracer"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Command>,

    /// Input image file or folder containing .png / .jpg / .jpeg files.
    #[arg(long)]
    input: Option<PathBuf>,

    /// Base output folder (writes <output>/svg/<stem>.svg and <output>/eps/<stem>.eps).
    #[arg(long)]
    output: Option<PathBuf>,

    /// Optional explicit path to flat3x.onnx.
    #[arg(long)]
    model: Option<PathBuf>,

    /// Number of parallel rayon workers (default: smart CPU/RAM auto).
    #[arg(long)]
    workers: Option<usize>,

    /// ORT intra-op threads per ONNX session (0 = smart auto: max(1, (cpus - 2) / workers)).
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Overwrite existing SVG/EPS outputs.
    #[arg(long)]
    force: bool,

    /// Skip curve refinement (unrefined Clean + AI mode).
    #[arg(long)]
    no_refit: bool,

    /// Extra kvtrace options as comma-separated name=value pairs.
    #[arg(long)]
    kv: Option<String>,

    /// Headless batch compatibility flag (starts immediately).
    #[arg(long)]
    start: bool,

    /// Headless batch compatibility flag (exits after finishing).
    #[arg(long)]
    quit: bool,

    /// Force launching the desktop GUI window even when --input and --output are supplied.
    #[arg(long)]
    gui: bool,

    /// Force running in headless CLI mode without opening a window.
    #[arg(long)]
    headless: bool,

    /// Optional JSON report output path.
    #[arg(long)]
    report: Option<PathBuf>,

    /// Target EPS artboard size in megapixels (15..65).
    #[arg(long, default_value_t = 16.0)]
    target_mp: f64,

    /// Diff score threshold above which a file is flagged for visual check.
    #[arg(long, default_value_t = 7.0)]
    warn_score: f64,

    /// Only process files whose filename contains this substring (case-insensitive).
    #[arg(long)]
    only: Option<String>,

    /// Optional directory containing precomputed `<stem>.raw` 3Hx3Wx3 RGB flat maps.
    #[arg(long)]
    flat_dir: Option<PathBuf>,

    /// Measure idle GUI memory after startup and dump JSON to this path.
    #[arg(long)]
    dump_idle_ram: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Run tiled ONNX inference on an image and report exact OS Peak RAM.
    BenchOnnx {
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 384)]
        tile: usize,
        #[arg(long, default_value_t = 80)]
        halo: usize,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long)]
        dump_flat: Option<PathBuf>,
    },
    /// Compare tiled ONNX output vs Python reference flat map and run 1:1 region pipeline.
    Parity1a {
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        ref_flat: PathBuf,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 384)]
        tile: usize,
        #[arg(long, default_value_t = 80)]
        halo: usize,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long)]
        kv: Option<String>,
    },
    /// Run isolated curve refiner on pre-refit shapes JSON + 3x flat map + source RGB.
    Parity2 {
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        flat: PathBuf,
        #[arg(long)]
        in_shapes: PathBuf,
        #[arg(long)]
        out_json: PathBuf,
        #[arg(long)]
        out_svg: Option<PathBuf>,
        #[arg(long)]
        out_eps: Option<PathBuf>,
        #[arg(long, default_value_t = 16.0)]
        target_mp: f64,
    },
}

#[derive(Serialize)]
struct BenchOnnxReport {
    image: String,
    width: usize,
    height: usize,
    flat_width: usize,
    flat_height: usize,
    tile_core: usize,
    halo: usize,
    load_ms: f64,
    onnx_ms: f64,
    peak_working_set_mb: f64,
    peak_commit_mb: f64,
}

#[derive(Serialize)]
struct Parity1aReport {
    image: String,
    width: usize,
    height: usize,
    total_pixels: usize,
    zero_diff_pixels: usize,
    pct_zero_diff_pixels: f64,
    zero_diff_channels: usize,
    pct_zero_diff_channels: f64,
    max_abs_diff: u8,
    diff_gt1_channels: usize,
    seam_max_diff: u8,
    has_bg: bool,
    bg_pixel_pct: f64,
    num_groups: usize,
    small_islands: usize,
    onnx_ms: f64,
    region_ms: f64,
    peak_working_set_mb: f64,
    peak_commit_mb: f64,
}

#[derive(Deserialize)]
struct Parity2Input {
    has_bg: bool,
    shapes: Vec<Shape>,
}

#[derive(Serialize)]
struct Parity2Output {
    refine_ms: f64,
    l0: f32,
    img_final: f32,
    n_halo: [Option<usize>; 2],
    points_final: Vec<[f32; 2]>,
    shapes: Vec<Shape>,
    peak_working_set_mb: f64,
    peak_commit_mb: f64,
}

#[derive(Serialize)]
struct HeadlessBatchReport {
    app: &'static str,
    engine: &'static str,
    workers: usize,
    intra_threads: usize,
    detail: String,
    no_refit: bool,
    wall_s: f64,
    peak_working_set_mb: f64,
    peak_commit_mb: f64,
    files: Vec<FileJobResult>,
}

#[cfg(windows)]
fn attach_parent_console_if_needed() {
    if std::env::args_os().len() <= 1 {
        return;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(nStdHandle: u32) -> *mut core::ffi::c_void;
        fn AttachConsole(dwProcessId: u32) -> i32;
    }
    const STD_OUTPUT_HANDLE: u32 = (-11_i32) as u32;
    const STD_ERROR_HANDLE: u32 = (-12_i32) as u32;
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    let invalid = (-1_isize) as *mut core::ffi::c_void;

    unsafe {
        let out_h = GetStdHandle(STD_OUTPUT_HANDLE);
        let err_h = GetStdHandle(STD_ERROR_HANDLE);
        let has_out = !out_h.is_null() && out_h != invalid;
        let has_err = !err_h.is_null() && err_h != invalid;
        if !has_out && !has_err {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(not(windows))]
fn attach_parent_console_if_needed() {}

fn run_headless_batch(cli: &Cli) -> Result<i32> {
    let input = cli
        .input
        .as_ref()
        .context("--input is required for headless batch mode")?;
    let output = cli
        .output
        .as_ref()
        .context("--output is required for headless batch mode")?;
    if !(EPS_MIN_MP..=EPS_MAX_MP).contains(&cli.target_mp) {
        bail!(
            "--target-mp {} out of range ({}..={})",
            cli.target_mp,
            EPS_MIN_MP,
            EPS_MAX_MP
        );
    }

    let _ = (cli.start, cli.quit);
    let mut opts = TraceOptions::clean_ai();
    if let Some(ref kv_str) = cli.kv {
        opts.apply_kv(kv_str)?;
    }

    let files = collect_inputs(input, cli.only.as_deref())?;
    let workers = cli.workers.unwrap_or_else(default_workers).max(1);
    let detail = if cli.no_refit {
        "Clean + AI (--no-refit)".to_string()
    } else {
        "Clean + AI".to_string()
    };

    let cfg = BatchRunConfig {
        inputs: files.clone(),
        output_dir: output.clone(),
        model_path: cli.model.clone(),
        flat_dir: cli.flat_dir.clone(),
        workers,
        intra_threads: cli.threads,
        opts,
        refine: !cli.no_refit,
        force: cli.force,
        warn_score: cli.warn_score,
        target_mp: cli.target_mp,
        detail_label: detail.clone(),
        tiling: TilingConfig::default(),
    };

    let total = files.len();
    let done = AtomicUsize::new(0);
    let warn_score = cli.warn_score;
    let summary = run_batch(
        &cfg,
        None,
        |_idx, _name| {},
        |_idx, res, _cancelled| {
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            match res.status.as_str() {
                "skip" => {
                    println!("[{n}/{total}] SKIP {}", res.name);
                }
                "fail" => {
                    println!(
                        "[{n}/{total}] FAILED {}: {}",
                        res.name,
                        res.error.as_deref().unwrap_or("unknown")
                    );
                }
                "ok" | "flag" => {
                    let flag_note = if res.flag.unwrap_or(false) {
                        format!(
                            "  CHECK_VISUALLY (diff {:.2} > {:.1})",
                            res.score.unwrap_or(0.0),
                            warn_score
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "[{n}/{total}] OK {}  {} layers  {} seg  {}x{}  {:.0} KB  diff {:.2}  {:.2}s{}",
                        res.name,
                        res.layers.unwrap_or(0),
                        res.segments.unwrap_or(0),
                        res.width.unwrap_or(0),
                        res.height.unwrap_or(0),
                        res.eps_bytes.unwrap_or(0) as f64 / 1024.0,
                        res.score.unwrap_or(0.0),
                        res.seconds,
                        flag_note
                    );
                }
                other => {
                    println!("[{n}/{total}] {} {}", other.to_ascii_uppercase(), res.name);
                }
            }
        },
    )?;

    println!(
        "DONE in {:.2}s (workers={}, intra_threads={}). Success: {}, Failed: {}, Skipped: {}, Peak WS: {:.2} MB, Peak Commit: {:.2} MB",
        summary.wall_s,
        summary.workers,
        summary.intra_threads,
        summary.ok_count + summary.flag_count,
        summary.fail_count,
        summary.skip_count,
        summary.peak_working_set_mb,
        summary.peak_commit_mb
    );

    if let Some(ref rep_path) = cli.report {
        if let Some(p) = rep_path.parent() {
            fs::create_dir_all(p)?;
        }
        let batch = HeadlessBatchReport {
            app: APP_VERSION,
            engine: "rust-2.0",
            workers: summary.workers,
            intra_threads: summary.intra_threads,
            detail,
            no_refit: cli.no_refit,
            wall_s: summary.wall_s,
            peak_working_set_mb: summary.peak_working_set_mb,
            peak_commit_mb: summary.peak_commit_mb,
            files: summary.files,
        };
        fs::write(rep_path, serde_json::to_string_pretty(&batch)?)?;
    }

    Ok(if summary.fail_count > 0 { 1 } else { 0 })
}

fn run_subcommand(cmd: &Command) -> Result<()> {
    match cmd {
        Command::BenchOnnx {
            image,
            model,
            tile,
            halo,
            threads,
            dump_flat,
        } => {
            let (raw_rgb, w, h) = load_rgb8(image)?;
            let model_path = resolve_model_path(model.as_deref())?;
            let t_load = Instant::now();
            let mut net = FlatModel::load(&model_path, *threads)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let t_inf = Instant::now();
            let flat = net.infer_tiled(
                &raw_rgb,
                w,
                h,
                TilingConfig {
                    tile_core: *tile,
                    halo: *halo,
                },
            )?;
            let onnx_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

            if let Some(out_path) = dump_flat {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out_path, &flat)?;
            }

            let (_, (peak_ws, peak_commit)) = process_mem_mb();
            let report = BenchOnnxReport {
                image: image.display().to_string(),
                width: w,
                height: h,
                flat_width: w * 3,
                flat_height: h * 3,
                tile_core: *tile,
                halo: *halo,
                load_ms,
                onnx_ms,
                peak_working_set_mb: (peak_ws * 100.0).round() / 100.0,
                peak_commit_mb: (peak_commit * 100.0).round() / 100.0,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Parity1a {
            image,
            ref_flat,
            model,
            tile,
            halo,
            threads,
            kv,
        } => {
            let (raw_rgb, w, h) = load_rgb8(image)?;
            let ref_bytes = fs::read(ref_flat)
                .with_context(|| format!("read reference flat {}", ref_flat.display()))?;
            let expected_len = w * 3 * h * 3 * 3;
            if ref_bytes.len() != expected_len {
                bail!(
                    "ref_flat length {} does not match {}x{}x3 ({})",
                    ref_bytes.len(),
                    w * 3,
                    h * 3,
                    expected_len
                );
            }

            let model_path = resolve_model_path(model.as_deref())?;
            let mut net = FlatModel::load(&model_path, *threads)?;
            let t_inf = Instant::now();
            let flat = net.infer_tiled(
                &raw_rgb,
                w,
                h,
                TilingConfig {
                    tile_core: *tile,
                    halo: *halo,
                },
            )?;
            let onnx_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

            let w3 = w * 3;
            let h3 = h * 3;
            let total_pixels = w3 * h3;
            let total_channels = total_pixels * 3;
            let mut zero_diff_pixels = 0_usize;
            let mut zero_diff_channels = 0_usize;
            let mut max_abs_diff = 0_u8;
            let mut diff_gt1_channels = 0_usize;
            let mut seam_max_diff = 0_u8;
            let tile3 = tile * 3;

            for y in 0..h3 {
                let near_y_seam = (tile3..h3).step_by(tile3).any(|sy| y.abs_diff(sy) <= 2);
                for x in 0..w3 {
                    let near_x_seam = (tile3..w3).step_by(tile3).any(|sx| x.abs_diff(sx) <= 2);
                    let idx = (y * w3 + x) * 3;
                    let mut pix_eq = true;
                    for c in 0..3 {
                        let d = flat[idx + c].abs_diff(ref_bytes[idx + c]);
                        if d == 0 {
                            zero_diff_channels += 1;
                        } else {
                            pix_eq = false;
                            if d > max_abs_diff {
                                max_abs_diff = d;
                            }
                            if d > 1 {
                                diff_gt1_channels += 1;
                            }
                            if (near_x_seam || near_y_seam) && d > seam_max_diff {
                                seam_max_diff = d;
                            }
                        }
                    }
                    if pix_eq {
                        zero_diff_pixels += 1;
                    }
                }
            }

            let mut opts = TraceOptions::clean_ai();
            if let Some(kv_str) = kv {
                opts.apply_kv(kv_str)?;
            }
            let t_reg = Instant::now();
            let region_map = prepare_regions_flat(&flat, w, h, &opts)?;
            let region_ms = t_reg.elapsed().as_secs_f64() * 1000.0;

            let bg_cnt = region_map
                .labels_3x
                .iter()
                .filter(|&&v| v == region_map.bg_label)
                .count();
            let bg_pixel_pct = (bg_cnt as f64) * 100.0 / (total_pixels as f64);
            let small_islands = count_small_islands_3x(&region_map, opts.snap_min, opts.snap_max);
            let (_, (peak_ws, peak_commit)) = process_mem_mb();

            let report = Parity1aReport {
                image: image.display().to_string(),
                width: w,
                height: h,
                total_pixels,
                zero_diff_pixels,
                pct_zero_diff_pixels: (zero_diff_pixels as f64) * 100.0 / (total_pixels as f64),
                zero_diff_channels,
                pct_zero_diff_channels: (zero_diff_channels as f64) * 100.0
                    / (total_channels as f64),
                max_abs_diff,
                diff_gt1_channels,
                seam_max_diff,
                has_bg: region_map.has_bg,
                bg_pixel_pct: (bg_pixel_pct * 100.0).round() / 100.0,
                num_groups: region_map.active_labels.len(),
                small_islands,
                onnx_ms,
                region_ms,
                peak_working_set_mb: (peak_ws * 100.0).round() / 100.0,
                peak_commit_mb: (peak_commit * 100.0).round() / 100.0,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Parity2 {
            image,
            flat,
            in_shapes,
            out_json,
            out_svg,
            out_eps,
            target_mp,
        } => {
            let (raw_rgb, w, h) = load_rgb8(image)?;
            let flat_bytes = fs::read(flat)
                .with_context(|| format!("read flat map {}", flat.display()))?;
            let expected = w * 3 * h * 3 * 3;
            if flat_bytes.len() != expected {
                bail!(
                    "flat map {} len {} != {}",
                    flat.display(),
                    flat_bytes.len(),
                    expected
                );
            }
            let target_1x = downsample_box(&flat_bytes, w, h, 3);
            drop(flat_bytes);

            let shapes_txt = fs::read_to_string(in_shapes)
                .with_context(|| format!("read shapes {}", in_shapes.display()))?;
            let inp: Parity2Input = serde_json::from_str(&shapes_txt)
                .with_context(|| format!("parse shapes json {}", in_shapes.display()))?;

            let t0 = Instant::now();
            let res = refine_shapes(
                &inp.shapes,
                &target_1x,
                Some(&raw_rgb),
                w,
                h,
                inp.has_bg,
                &RefineSettings::default(),
            );
            let refine_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if let (Some(svg), Some(eps)) = (out_svg.as_deref(), out_eps.as_deref()) {
                write_outputs_atomic(
                    w as f64,
                    h as f64,
                    &res.shapes,
                    *target_mp,
                    svg,
                    eps,
                    "kvtrace",
                )?;
            }

            let (_, (peak_ws, peak_commit)) = process_mem_mb();
            let out = Parity2Output {
                refine_ms,
                l0: res.l0,
                img_final: res.img_final,
                n_halo: res.n_halo,
                points_final: res.points_final,
                shapes: res.shapes,
                peak_working_set_mb: (peak_ws * 100.0).round() / 100.0,
                peak_commit_mb: (peak_commit * 100.0).round() / 100.0,
            };
            if let Some(p) = out_json.parent() {
                fs::create_dir_all(p)?;
            }
            fs::write(out_json, serde_json::to_string(&out)?)?;
        }
    }
    Ok(())
}

fn launch_gui(cli: Cli) -> eframe::Result<()> {
    let launch = GuiLaunchArgs {
        input: cli.input,
        output: cli.output,
        model: cli.model,
        report: cli.report,
        start: cli.start,
        quit: cli.quit,
        force: cli.force,
        no_refit: cli.no_refit,
        kv: cli.kv,
        workers: cli.workers,
        threads: cli.threads,
        dump_idle_ram: cli.dump_idle_ram,
    };

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Glow,
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title(format!("{APP_NAME} {APP_VERSION}"))
            .with_inner_size([1320.0, 860.0])
            .with_min_inner_size([860.0, 540.0]),
        ..Default::default()
    };

    eframe::run_native(
        &format!("{APP_NAME} {APP_VERSION}"),
        options,
        Box::new(move |cc| Ok(Box::new(KvtraceApp::new(&cc.egui_ctx, launch)))),
    )
}

fn main() {
    attach_parent_console_if_needed();
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            let code = e.exit_code();
            let _ = e.print();
            std::process::exit(code);
        }
    };

    if let Some(ref cmd) = cli.cmd {
        if let Err(e) = run_subcommand(cmd) {
            eprintln!("error: {e:#}");
            std::process::exit(1);
        }
        return;
    }

    let want_gui = cli.gui
        || cli.dump_idle_ram.is_some()
        || (!cli.headless && !cli.quit && (cli.input.is_none() || cli.output.is_none()));

    if want_gui {
        if let Err(e) = launch_gui(cli) {
            eprintln!("GUI error: {e}");
            std::process::exit(1);
        }
    } else {
        match run_headless_batch(&cli) {
            Ok(code) if code != 0 => std::process::exit(code),
            Ok(_) => {}
            Err(e) => {
                eprintln!("error: {e:#}");
                std::process::exit(1);
            }
        }
    }
}
