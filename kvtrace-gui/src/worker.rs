use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;

use eframe::egui;
use kvtrace_core::batch::{BatchRunConfig, run_batch};
use kvtrace_core::onnx::TilingConfig;
use kvtrace_core::options::TraceOptions;

pub use kvtrace_core::batch::{FileJobResult, list_images, output_paths, sweep_part_files};

pub enum BatchEvent {
    JobStarted {
        run_id: u64,
        name: String,
    },
    JobFinished {
        run_id: u64,
        result: FileJobResult,
        cancelled: bool,
    },
    BatchFinished {
        run_id: u64,
        stopped: bool,
    },
}

#[derive(Clone)]
pub struct BatchConfig {
    pub run_id: u64,
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub model_path: PathBuf,
    pub todo: Vec<String>,
    pub workers: usize,
    pub intra_threads: usize,
    pub opts: TraceOptions,
    pub refine: bool,
    pub warn_score: f64,
    pub target_mp: f64,
    pub detail_label: String,
}

pub fn spawn_batch(
    cfg: BatchConfig,
    cancel: Arc<AtomicBool>,
    tx: Sender<BatchEvent>,
    ctx: Option<egui::Context>,
) {
    std::thread::spawn(move || {
        let inputs: Vec<PathBuf> = cfg.todo.iter().map(|n| cfg.input_dir.join(n)).collect();
        let run_cfg = BatchRunConfig {
            inputs,
            output_dir: cfg.output_dir.clone(),
            model_path: Some(cfg.model_path.clone()),
            flat_dir: None,
            workers: cfg.workers,
            intra_threads: cfg.intra_threads,
            opts: cfg.opts,
            refine: cfg.refine,
            force: true,
            warn_score: cfg.warn_score,
            target_mp: cfg.target_mp,
            detail_label: cfg.detail_label,
            tiling: TilingConfig::default(),
        };

        let run_id = cfg.run_id;
        let stopped = match run_batch(
            &run_cfg,
            Some(&cancel),
            |_idx, name| {
                let _ = tx.send(BatchEvent::JobStarted {
                    run_id,
                    name: name.to_string(),
                });
                notify(&ctx);
            },
            |_idx, res, cancelled| {
                let _ = tx.send(BatchEvent::JobFinished {
                    run_id,
                    result: res.clone(),
                    cancelled,
                });
                notify(&ctx);
            },
        ) {
            Ok(summary) => summary.stopped,
            Err(_) => {
                sweep_part_files(&cfg.output_dir);
                true
            }
        };

        let _ = tx.send(BatchEvent::BatchFinished { run_id, stopped });
        notify(&ctx);
    });
}

fn notify(ctx: &Option<egui::Context>) {
    if let Some(c) = ctx {
        c.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Instant;

    use kvtrace_core::refiner::{RefineSettings, refine_shapes_cancellable};
    use kvtrace_core::shape::white_rect;

    #[test]
    fn cancel_hook_aborts_refiner_quickly_and_sweeps_parts() {
        let dir = std::env::temp_dir().join("kvtrace_gui_cancel_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("svg")).unwrap();
        fs::create_dir_all(dir.join("eps")).unwrap();
        fs::write(dir.join("svg").join("orphan.svg.part"), b"partial").unwrap();
        fs::write(dir.join("eps").join("orphan.eps.part"), b"partial").unwrap();
        sweep_part_files(&dir);
        assert!(!dir.join("svg").join("orphan.svg.part").exists());
        assert!(!dir.join("eps").join("orphan.eps.part").exists());

        let shapes = vec![white_rect(64.0, 64.0)];
        let target = vec![255_u8; 64 * 64 * 3];
        let cancel = AtomicBool::new(true);
        let t0 = Instant::now();
        let res = refine_shapes_cancellable(
            &shapes,
            &target,
            Some(&target),
            64,
            64,
            true,
            &RefineSettings::default(),
            Some(&cancel),
        );
        assert!(res.is_none());
        assert!(t0.elapsed().as_secs_f64() < 1.0);

        let _ = fs::remove_dir_all(&dir);
    }
}
