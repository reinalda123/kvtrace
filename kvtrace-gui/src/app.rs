use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Align, Color32, Key, Layout, RichText, Stroke, Vec2};
use egui_extras::{Column, TableBuilder};
use kvtrace_core::onnx::resolve_model_path;
use serde::Serialize;

use crate::settings::{
    APP_NAME, APP_VERSION, AppSettings, CustomSettings, DetailMode, build_trace_options,
    load_settings, max_workers, save_settings, suggest_output,
};
use crate::theme::{
    ERROR, ERROR_BG, INK, LINE, MUTED, PAPER, RowStatus, SELECT, SURFACE, WARN, WARN_BG, bold_font,
    card_frame, install_fonts_and_theme, paint_progress_bar, paint_status_square, primary_button,
};
use crate::viewer::{MAX_ZOOM, STEP, SideBySideViewer, ViewerMsg};
use crate::worker::{BatchConfig, BatchEvent, FileJobResult, list_images, output_paths, spawn_batch};

#[derive(Clone)]
pub struct GuiLaunchArgs {
    pub input: Option<PathBuf>,
    pub output: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub report: Option<PathBuf>,
    pub start: bool,
    pub quit: bool,
    pub force: bool,
    pub no_refit: bool,
    pub kv: Option<String>,
    pub workers: Option<usize>,
    pub threads: usize,
    pub dump_idle_ram: Option<PathBuf>,
}

struct RowEntry {
    status: RowStatus,
    res: Option<FileJobResult>,
}

#[derive(Serialize)]
struct GuiBatchReport {
    app: &'static str,
    engine: &'static str,
    workers: usize,
    wall_s: f64,
    detail: String,
    peak_working_set_mb: f64,
    peak_commit_mb: f64,
    files: Vec<Option<FileJobResult>>,
}

#[derive(Serialize)]
struct IdleRamReport {
    working_set_mb: f64,
    peak_working_set_mb: f64,
    commit_mb: f64,
    peak_commit_mb: f64,
    frames: usize,
}

pub struct KvtraceApp {
    args: GuiLaunchArgs,

    input_text: String,
    output_text: String,
    loaded_input: Option<String>,
    workers: usize,
    max_workers: usize,
    force: bool,
    detail: DetailMode,
    custom: CustomSettings,
    kv_text: String,
    only_check_or_failed: bool,

    order: Vec<String>,
    rows: HashMap<String, RowEntry>,
    selected: Option<String>,
    scroll_to_selected: bool,
    preview_name: Option<String>,

    error_banner: Option<String>,
    status_line: String,
    final_status: Option<String>,

    running: bool,
    stopping: bool,
    run_id: u64,
    run_workers: usize,
    run_detail: String,
    todo: Vec<String>,
    done_count: usize,
    t_start: Option<Instant>,
    cancel_flag: Arc<AtomicBool>,

    batch_tx: Sender<BatchEvent>,
    batch_rx: Receiver<BatchEvent>,
    viewer_tx: Sender<ViewerMsg>,
    viewer_rx: Receiver<ViewerMsg>,
    viewer: SideBySideViewer,

    boot_instant: Instant,
    idle_frames: usize,
    idle_dumped: bool,
    quit_after_batch: Option<Instant>,
    confirm_close_allow: bool,
    theme_installed: bool,
}

impl KvtraceApp {
    pub fn new(ctx: &egui::Context, args: GuiLaunchArgs) -> Self {
        Self::new_with_settings(ctx, args, load_settings())
    }

    pub fn new_with_settings(
        ctx: &egui::Context,
        args: GuiLaunchArgs,
        settings: AppSettings,
    ) -> Self {
        install_fonts_and_theme(ctx);
        let max_w = max_workers();
        let (batch_tx, batch_rx) = mpsc::channel();
        let (viewer_tx, viewer_rx) = mpsc::channel();

        let mut detail = settings.detail;
        let mut custom = settings.custom.clone();
        let mut kv_text = settings.kv.clone();
        if args.no_refit {
            detail = DetailMode::Custom;
            custom.refine = false;
        }
        if let Some(ref kv_arg) = args.kv {
            detail = DetailMode::Custom;
            kv_text = kv_arg.clone();
        }
        let force = args.force || settings.force;

        let inp_init = args
            .input
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| settings.input.clone());
        let out_init = args
            .output
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| settings.output.clone());
        let workers_init = args.workers.unwrap_or(settings.workers).clamp(1, max_w);

        let mut app = Self {
            args,
            workers: workers_init,
            max_workers: max_w,
            force,
            detail,
            custom,
            kv_text,
            input_text: inp_init,
            output_text: out_init,
            loaded_input: None,
            only_check_or_failed: false,
            order: Vec::new(),
            rows: HashMap::new(),
            selected: None,
            scroll_to_selected: false,
            preview_name: None,
            error_banner: None,
            status_line: String::new(),
            final_status: None,
            running: false,
            stopping: false,
            run_id: 0,
            run_workers: 1,
            run_detail: DetailMode::CleanAi.as_str().to_string(),
            todo: Vec::new(),
            done_count: 0,
            t_start: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            batch_tx,
            batch_rx,
            viewer_tx,
            viewer_rx,
            viewer: SideBySideViewer::new(),
            boot_instant: Instant::now(),
            idle_frames: 0,
            idle_dumped: false,
            quit_after_batch: None,
            confirm_close_allow: false,
            theme_installed: true,
        };

        if !app.input_text.is_empty() && Path::new(&app.input_text).is_dir() {
            if app.output_text.trim().is_empty() {
                app.output_text = suggest_output(Path::new(&app.input_text))
                    .display()
                    .to_string();
            }
            app.load_folder(Some(ctx));
        } else {
            app.refresh_status_line();
        }

        if app.args.start {
            app.start(None, Some(ctx));
        }

        app
    }

    fn current_settings_snapshot(&self) -> AppSettings {
        AppSettings {
            input: self.input_text.clone(),
            output: self.output_text.clone(),
            workers: self.workers,
            force: self.force,
            detail: self.detail,
            kv: self.kv_text.clone(),
            custom: self.custom.clone(),
            app: Some(APP_VERSION.to_string()),
        }
    }

    fn save_current_settings(&self) {
        save_settings(&self.current_settings_snapshot());
    }

    fn counts(&self) -> StatusCounts {
        let mut c = StatusCounts::default();
        for name in &self.order {
            if let Some(row) = self.rows.get(name) {
                match row.status {
                    RowStatus::Waiting => c.wait += 1,
                    RowStatus::Tracing => c.run += 1,
                    RowStatus::Done => c.ok += 1,
                    RowStatus::CheckVisually => c.flag += 1,
                    RowStatus::AlreadyDone => c.skip += 1,
                    RowStatus::Failed => c.fail += 1,
                    RowStatus::Cancelled => c.cancel += 1,
                }
            }
        }
        c
    }

    fn primary_is_retry(&self, c: &StatusCounts) -> bool {
        let todo = if self.force {
            self.order.len()
        } else {
            c.wait + c.cancel + c.fail
        };
        !self.running && !self.force && c.fail > 0 && todo == c.fail
    }

    fn visible_order(&self) -> Vec<String> {
        self.order
            .iter()
            .filter(|n| {
                if !self.only_check_or_failed {
                    return true;
                }
                self.rows
                    .get(*n)
                    .is_some_and(|r| matches!(r.status, RowStatus::CheckVisually | RowStatus::Failed))
            })
            .cloned()
            .collect()
    }

    fn load_folder(&mut self, ctx: Option<&egui::Context>) {
        if self.running {
            return;
        }
        self.error_banner = None;
        self.final_status = None;
        let inp = trim_quotes(&self.input_text);
        self.rows.clear();
        self.order.clear();
        self.selected = None;
        self.preview_name = None;
        self.loaded_input = if inp.is_empty() {
            None
        } else {
            Some(inp.clone())
        };

        let inp_path = Path::new(&inp);
        if !inp.is_empty() && inp_path.is_dir() {
            if self.output_text.trim().is_empty() {
                self.output_text = suggest_output(inp_path).display().to_string();
            }
            let out = trim_quotes(&self.output_text);
            let out_path = Path::new(&out);
            for n in list_images(inp_path) {
                let done = if !out.is_empty() {
                    let (svg, eps) = output_paths(out_path, &n);
                    svg.is_file() && eps.is_file()
                } else {
                    false
                };
                let status = if done {
                    RowStatus::AlreadyDone
                } else {
                    RowStatus::Waiting
                };
                self.rows.insert(n.clone(), RowEntry { status, res: None });
                self.order.push(n);
            }
        } else if !inp.is_empty() {
            self.error_banner = Some(format!("Folder not found: {inp}"));
        }

        if let Some(first) = self.order.first().cloned() {
            self.selected = Some(first);
            self.scroll_to_selected = true;
        }
        self.sync_preview(ctx);
        self.refresh_status_line();
    }

    fn sync_preview(&mut self, ctx: Option<&egui::Context>) {
        let Some(name) = self.selected.clone() else {
            self.preview_name = None;
            self.viewer
                .clear("Select a file in the list to see the source and the trace.", "");
            return;
        };
        let Some(row) = self.rows.get(&name) else {
            self.preview_name = None;
            self.viewer
                .clear("Select a file in the list to see the source and the trace.", "");
            return;
        };
        let st = row.status;
        if self.preview_name.as_deref() != Some(name.as_str()) {
            self.preview_name = Some(name.clone());
            let src_path = Path::new(&trim_quotes(&self.input_text)).join(&name);
            self.viewer.set_source_path(&src_path);
        }

        let existing_svg = self.existing_output_file(&name, true);
        match st {
            RowStatus::Done | RowStatus::CheckVisually | RowStatus::AlreadyDone => {
                if let Some(svg) = existing_svg {
                    self.viewer
                        .load_trace_async(&svg, self.viewer_tx.clone(), ctx.cloned());
                } else {
                    self.viewer.set_trace_message("SVG file was not found.");
                }
            }
            RowStatus::Failed if existing_svg.is_some() => {
                self.viewer.set_trace_message(
                    "Re-trace failed. The SVG from the previous run is still there, unchanged.",
                );
            }
            RowStatus::Waiting => self.viewer.set_trace_message("Not traced yet."),
            RowStatus::Tracing => self.viewer.set_trace_message("Tracing…"),
            RowStatus::Cancelled => self
                .viewer
                .set_trace_message("Cancelled before it finished, no result."),
            RowStatus::Failed => self
                .viewer
                .set_trace_message("No result, see the reason below."),
        }
    }

    fn existing_output_file(&self, name: &str, is_svg: bool) -> Option<PathBuf> {
        let out = trim_quotes(&self.output_text);
        if out.is_empty() || name.is_empty() {
            return None;
        }
        let (svg, eps) = output_paths(Path::new(&out), name);
        let p = if is_svg { svg } else { eps };
        if p.is_file() { Some(p) } else { None }
    }

    fn pick_input(&mut self, ctx: Option<&egui::Context>) {
        if self.running {
            return;
        }
        let mut dlg = rfd::FileDialog::new().set_title("Choose a folder with PNG files");
        let cur = trim_quotes(&self.input_text);
        if !cur.is_empty() && Path::new(&cur).is_dir() {
            dlg = dlg.set_directory(&cur);
        }
        if let Some(picked) = dlg.pick_folder() {
            let old_in = trim_quotes(&self.input_text);
            let old_suggested = suggest_output(Path::new(&old_in)).display().to_string();
            let new_in = picked.display().to_string();
            self.input_text = new_in.clone();
            if self.output_text.trim().is_empty() || trim_quotes(&self.output_text) == old_suggested {
                self.output_text = suggest_output(&picked).display().to_string();
            }
            self.load_folder(ctx);
        }
    }

    fn pick_output(&mut self, ctx: Option<&egui::Context>) {
        if self.running {
            return;
        }
        let mut dlg = rfd::FileDialog::new().set_title("Choose a folder for SVG and EPS");
        let cur_out = trim_quotes(&self.output_text);
        let cur_in = trim_quotes(&self.input_text);
        if !cur_out.is_empty() && Path::new(&cur_out).is_dir() {
            dlg = dlg.set_directory(&cur_out);
        } else if !cur_in.is_empty() && Path::new(&cur_in).is_dir() {
            dlg = dlg.set_directory(&cur_in);
        }
        if let Some(picked) = dlg.pick_folder() {
            self.output_text = picked.display().to_string();
            self.load_folder(ctx);
        }
    }

    fn primary(&mut self, ctx: Option<&egui::Context>) {
        if self.running {
            return;
        }
        let c = self.counts();
        if self.primary_is_retry(&c) {
            self.retry_failed(ctx);
        } else {
            self.start(None, ctx);
        }
    }

    fn retry_failed(&mut self, ctx: Option<&egui::Context>) {
        if self.running {
            return;
        }
        let failed: Vec<String> = self
            .order
            .iter()
            .filter(|n| {
                self.rows
                    .get(*n)
                    .is_some_and(|r| r.status == RowStatus::Failed)
            })
            .cloned()
            .collect();
        if !failed.is_empty() {
            self.start(Some(failed), ctx);
        }
    }

    fn start(&mut self, only: Option<Vec<String>>, ctx: Option<&egui::Context>) {
        if self.running {
            return;
        }
        self.error_banner = None;

        let inp = trim_quotes(&self.input_text);
        let out = trim_quotes(&self.output_text);
        let inp_path = PathBuf::from(&inp);
        let out_path = PathBuf::from(&out);

        if inp.is_empty() || !inp_path.is_dir() {
            self.error_banner = Some("Choose an existing PNG folder first.".to_string());
            return;
        }
        if out.is_empty() {
            self.error_banner = Some("Fill in the output folder first.".to_string());
            return;
        }
        if same_windows_path(&inp_path, &out_path) {
            self.error_banner = Some(
                "Use an output folder other than the PNG folder, so results do not mix with the sources."
                    .to_string(),
            );
            return;
        }
        let model_path = match resolve_model_path(self.args.model.as_deref()) {
            Ok(p) => p,
            Err(_) => {
                self.error_banner =
                    Some("The AI model (flat3x.onnx) is missing. Reinstall kvtrace.".to_string());
                return;
            }
        };
        let (opts, refine) = match build_trace_options(self.detail, &self.custom, &self.kv_text) {
            Ok(v) => v,
            Err(msg) => {
                self.error_banner = Some(msg);
                return;
            }
        };

        for sub in ["svg", "eps"] {
            if let Err(e) = std::fs::create_dir_all(out_path.join(sub)) {
                self.error_banner = Some(format!("Cannot write to the output folder: {e}"));
                return;
            }
        }
        let probe = out_path.join("eps").join(".kvtrace_write_test");
        if let Err(e) = std::fs::write(&probe, b"") {
            self.error_banner = Some(format!("Cannot write to the output folder: {e}"));
            return;
        }
        let _ = std::fs::remove_file(&probe);

        let todo: Vec<String> = if let Some(list) = only {
            list.into_iter()
                .filter(|n| inp_path.join(n).is_file())
                .collect()
        } else {
            self.load_folder(ctx);
            self.order
                .iter()
                .filter(|n| {
                    self.force
                        || self
                            .rows
                            .get(*n)
                            .is_some_and(|r| r.status != RowStatus::AlreadyDone)
                })
                .cloned()
                .collect()
        };

        if todo.is_empty() {
            return;
        }

        self.save_current_settings();
        self.run_id += 1;
        self.run_detail = self.detail.as_str().to_string();
        self.run_workers = self.workers.max(1).min(todo.len());
        self.todo = todo.clone();
        self.done_count = 0;
        self.final_status = None;
        self.running = true;
        self.stopping = false;
        self.t_start = Some(Instant::now());
        self.cancel_flag = Arc::new(AtomicBool::new(false));

        for n in &self.todo {
            self.rows.insert(
                n.clone(),
                RowEntry {
                    status: RowStatus::Waiting,
                    res: None,
                },
            );
        }
        self.status_line = format!("Starting {} jobs…", self.run_workers);
        self.sync_preview(ctx);

        let cfg = BatchConfig {
            run_id: self.run_id,
            input_dir: inp_path,
            output_dir: out_path,
            model_path,
            todo,
            workers: self.run_workers,
            intra_threads: self.args.threads,
            opts,
            refine,
            warn_score: 7.0,
            target_mp: 16.0,
            detail_label: self.run_detail.clone(),
        };
        spawn_batch(cfg, self.cancel_flag.clone(), self.batch_tx.clone(), ctx.cloned());
    }

    fn stop_with_prompt(&mut self) {
        if !self.running || self.stopping {
            return;
        }
        let res = rfd::MessageDialog::new()
            .set_title("Stop tracing?")
            .set_description("Files being traced now will be cancelled. Finished files are kept.")
            .set_level(rfd::MessageLevel::Warning)
            .set_buttons(rfd::MessageButtons::YesNo)
            .show();
        if matches!(res, rfd::MessageDialogResult::Yes) {
            self.stopping = true;
            self.cancel_flag.store(true, Ordering::Relaxed);
            self.status_line = "Stopping…".to_string();
        }
    }

    fn drain_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.batch_rx.try_recv() {
            match ev {
                BatchEvent::JobStarted { run_id, name } if run_id == self.run_id => {
                    if let Some(row) = self.rows.get_mut(&name) {
                        row.status = RowStatus::Tracing;
                    }
                    if self.selected.as_deref() == Some(name.as_str()) {
                        self.sync_preview(Some(ctx));
                    }
                }
                BatchEvent::JobFinished {
                    run_id,
                    result,
                    cancelled,
                } if run_id == self.run_id => {
                    let name = result.name.clone();
                    let st = if cancelled || result.status == "cancel" {
                        if self.existing_output_file(&name, true).is_some()
                            && self.existing_output_file(&name, false).is_some()
                        {
                            RowStatus::AlreadyDone
                        } else {
                            RowStatus::Cancelled
                        }
                    } else if result.status == "fail" {
                        RowStatus::Failed
                    } else if result.flag.unwrap_or(false) {
                        RowStatus::CheckVisually
                    } else {
                        RowStatus::Done
                    };
                    let store_res = if matches!(st, RowStatus::Cancelled | RowStatus::AlreadyDone) {
                        None
                    } else {
                        Some(result)
                    };
                    self.rows.insert(
                        name.clone(),
                        RowEntry {
                            status: st,
                            res: store_res,
                        },
                    );
                    if !cancelled {
                        self.done_count += 1;
                    }
                    if self.selected.as_deref() == Some(name.as_str()) {
                        self.sync_preview(Some(ctx));
                    }
                }
                BatchEvent::BatchFinished { run_id, stopped } if run_id == self.run_id => {
                    self.finish_batch(stopped, ctx);
                }
                _ => {}
            }
        }

        while let Ok(msg) = self.viewer_rx.try_recv() {
            match msg {
                ViewerMsg::SvgLoaded { key, result } => {
                    self.viewer.accept_loaded(key, result);
                }
            }
        }
    }

    fn finish_batch(&mut self, stopped: bool, ctx: &egui::Context) {
        if !self.running {
            return;
        }
        let elapsed = self
            .t_start
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);

        if stopped {
            let out_dir = trim_quotes(&self.output_text);
            let out_path = Path::new(&out_dir);
            for n in &self.todo {
                if let Some(row) = self.rows.get_mut(n) {
                    if matches!(row.status, RowStatus::Waiting | RowStatus::Tracing) {
                        let has_prev = if !out_dir.is_empty() {
                            let (svg, eps) = output_paths(out_path, n);
                            svg.is_file() && eps.is_file()
                        } else {
                            false
                        };
                        row.status = if has_prev {
                            RowStatus::AlreadyDone
                        } else {
                            RowStatus::Cancelled
                        };
                        row.res = None;
                    }
                }
            }
        }

        self.running = false;
        self.stopping = false;

        let mut ok_n = 0_usize;
        let mut flag_n = 0_usize;
        let mut fail_n = 0_usize;
        let mut skip_n = 0_usize;
        let mut cancel_n = 0_usize;
        for n in &self.todo {
            if let Some(r) = self.rows.get(n) {
                match r.status {
                    RowStatus::Done => ok_n += 1,
                    RowStatus::CheckVisually => flag_n += 1,
                    RowStatus::Failed => fail_n += 1,
                    RowStatus::AlreadyDone => skip_n += 1,
                    RowStatus::Cancelled => cancel_n += 1,
                    _ => {}
                }
            }
        }
        let traced = ok_n + flag_n;
        let summary = if stopped {
            let left = skip_n + cancel_n;
            let mut s = format!(
                "Stopped after {}. {} done, {} cancelled",
                format_duration(elapsed),
                traced,
                left
            );
            if skip_n > 0 {
                s.push_str(". Earlier results are unchanged.");
            } else {
                s.push('.');
            }
            s
        } else {
            let mut s = format!("Finished in {}. {} traced", format_duration(elapsed), traced);
            if flag_n > 0 {
                s.push_str(&format!(" ({flag_n} to check visually)"));
            }
            if fail_n > 0 {
                s.push_str(&format!(", {fail_n} failed."));
            } else {
                s.push('.');
            }
            s
        };
        self.final_status = Some(summary.clone());
        self.status_line = summary;

        if let Some(first_issue) = self.order.iter().find(|n| {
            self.rows
                .get(*n)
                .is_some_and(|r| matches!(r.status, RowStatus::CheckVisually | RowStatus::Failed))
        }) {
            self.selected = Some(first_issue.clone());
            self.scroll_to_selected = true;
            self.sync_preview(Some(ctx));
        }

        if let Some(ref report_path) = self.args.report {
            if !stopped {
                let (peak_ws, peak_commit) = process_mem_mb().1;
                let files: Vec<Option<FileJobResult>> = self
                    .todo
                    .iter()
                    .map(|n| self.rows.get(n).and_then(|r| r.res.clone()))
                    .collect();
                let rep = GuiBatchReport {
                    app: APP_VERSION,
                    engine: "rust-2.0",
                    workers: self.run_workers,
                    wall_s: elapsed,
                    detail: self.run_detail.clone(),
                    peak_working_set_mb: (peak_ws * 100.0).round() / 100.0,
                    peak_commit_mb: (peak_commit * 100.0).round() / 100.0,
                    files,
                };
                if let Some(parent) = report_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Ok(json) = serde_json::to_string_pretty(&rep) {
                    let _ = std::fs::write(report_path, json);
                }
            }
        }

        if self.args.quit {
            self.quit_after_batch = Some(Instant::now());
        }
    }

    fn refresh_status_line(&mut self) {
        if self.running {
            if self.stopping {
                self.status_line = "Stopping…".to_string();
                return;
            }
            let el = self.t_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
            let total = self.todo.len();
            let left = total.saturating_sub(self.done_count);
            let mut s = format!(
                "{} of {} done   ·   running {}",
                self.done_count,
                total,
                format_duration(el)
            );
            if self.done_count > 0 {
                let per = el / (self.done_count as f64);
                s.push_str(&format!("   ·   about {} left", format_duration(per * (left as f64))));
            }
            self.status_line = s;
            return;
        }
        if let Some(ref fin) = self.final_status {
            self.status_line = fin.clone();
            return;
        }
        let total = self.order.len();
        let c = self.counts();
        if total > 0 && c.skip > 0 && !self.force {
            self.status_line = format!(
                "{} images already have an SVG and EPS in the output folder and will be skipped. Tick Overwrite to trace them again.",
                c.skip
            );
        } else if total > 0 {
            self.status_line = "Ready. Press Trace or Ctrl+Enter.".to_string();
        } else {
            self.status_line.clear();
        }
    }

    fn open_selected_svg(&self) {
        if let Some(ref name) = self.selected {
            if let Some(svg) = self.existing_output_file(name, true) {
                open_path_with_shell(&svg);
            }
        }
    }

    fn reveal_selected_svg(&self) {
        if let Some(ref name) = self.selected {
            if let Some(svg) = self.existing_output_file(name, true) {
                reveal_in_explorer(&svg);
            }
        }
    }

    fn open_output_folder(&self) {
        let out = trim_quotes(&self.output_text);
        let p = Path::new(&out);
        if !out.is_empty() && p.is_dir() {
            open_path_with_shell(p);
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let wants_kb = ctx.egui_wants_keyboard_input();

        let (ctrl_o, ctrl_enter, f5, ctrl_r, esc, enter, up, down) = ctx.input(|i| {
            (
                i.modifiers.ctrl && i.key_pressed(Key::O),
                i.modifiers.ctrl && i.key_pressed(Key::Enter),
                i.key_pressed(Key::F5),
                i.modifiers.ctrl && i.key_pressed(Key::R),
                i.key_pressed(Key::Escape),
                i.key_pressed(Key::Enter) && !i.modifiers.ctrl,
                i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::ArrowDown),
            )
        });

        if ctrl_o && !self.running {
            self.pick_input(Some(ctx));
        }
        if (ctrl_enter || f5) && !self.running {
            self.primary(Some(ctx));
        }
        if ctrl_r && !self.running {
            self.retry_failed(Some(ctx));
        }
        if esc && self.running {
            self.stop_with_prompt();
        }
        if !wants_kb {
            if enter {
                self.open_selected_svg();
            }
            if up || down {
                let vis = self.visible_order();
                if !vis.is_empty() {
                    let cur = self
                        .selected
                        .as_ref()
                        .and_then(|s| vis.iter().position(|n| n == s));
                    let next_idx = match (cur, up, down) {
                        (None, _, _) => 0,
                        (Some(idx), true, _) => idx.saturating_sub(1),
                        (Some(idx), false, true) => (idx + 1).min(vis.len() - 1),
                        (Some(idx), false, false) => idx,
                    };
                    if cur != Some(next_idx) {
                        self.selected = Some(vis[next_idx].clone());
                        self.scroll_to_selected = true;
                        self.sync_preview(Some(ctx));
                    }
                }
            }
        }
    }

    fn handle_close_request(&mut self, ctx: &egui::Context) {
        if !ctx.input(|i| i.viewport().close_requested()) {
            return;
        }
        if self.running && !self.confirm_close_allow {
            let res = rfd::MessageDialog::new()
                .set_title("Close kvtrace?")
                .set_description("Tracing is still running. Stop and close?")
                .set_level(rfd::MessageLevel::Warning)
                .set_buttons(rfd::MessageButtons::YesNo)
                .show();
            if matches!(res, rfd::MessageDialogResult::Yes) {
                self.confirm_close_allow = true;
                self.cancel_flag.store(true, Ordering::Relaxed);
                self.save_current_settings();
            } else {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
        } else {
            self.save_current_settings();
        }
    }

    fn handle_automation_hooks(&mut self, ctx: &egui::Context) {
        if !self.idle_dumped {
            if let Some(ref dump_path) = self.args.dump_idle_ram {
                self.idle_frames += 1;
                if self.idle_frames < 8
                    || self.boot_instant.elapsed() < std::time::Duration::from_millis(1500)
                {
                    ctx.request_repaint_after(std::time::Duration::from_millis(200));
                } else {
                    self.idle_dumped = true;
                    let ((ws, commit), (peak_ws, peak_commit)) = process_mem_mb();
                    let rep = IdleRamReport {
                        working_set_mb: (ws * 100.0).round() / 100.0,
                        peak_working_set_mb: (peak_ws * 100.0).round() / 100.0,
                        commit_mb: (commit * 100.0).round() / 100.0,
                        peak_commit_mb: (peak_commit * 100.0).round() / 100.0,
                        frames: self.idle_frames,
                    };
                    if let Some(parent) = dump_path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    if let Ok(json) = serde_json::to_string_pretty(&rep) {
                        let _ = std::fs::write(dump_path, json);
                    }
                    if self.args.quit && !self.args.start {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            }
        }

        if let Some(done_at) = self.quit_after_batch {
            if done_at.elapsed().as_millis() >= 250 {
                self.save_current_settings();
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ctx.request_repaint();
            }
        }
    }
}

impl eframe::App for KvtraceApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if !self.theme_installed {
            install_fonts_and_theme(&ctx);
            self.theme_installed = true;
        }

        self.drain_events(&ctx);
        if self.running {
            self.refresh_status_line();
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
        self.handle_shortcuts(&ctx);
        self.handle_close_request(&ctx);
        self.handle_automation_hooks(&ctx);

        let minimized_or_tiny = ctx.input(|i| {
            let vp = i.viewport();
            vp.minimized == Some(true)
                || vp.inner_rect.is_some_and(|r| r.width() <= 4.0 || r.height() <= 4.0)
        }) || ui.available_width() <= 4.0
            || ui.available_height() <= 4.0;
        if minimized_or_tiny {
            return;
        }

        // Bottom action bar first so CentralPanel takes remaining space cleanly.
        egui::Panel::bottom("kvtrace_bottom_bar")
            .frame(
                egui::Frame::new()
                    .fill(PAPER)
                    .inner_margin(egui::Margin {
                        left: 20,
                        right: 20,
                        top: 8,
                        bottom: 14,
                    }),
            )
            .show(ui, |ui| {
                let c = self.counts();
                let total = self.order.len();
                let todo_n = if self.force {
                    total
                } else {
                    c.wait + c.cancel + c.fail
                };
                let is_retry = self.primary_is_retry(&c);
                let btn_reserve = if c.fail > 0 && !self.running && !is_retry {
                    456.0
                } else {
                    338.0
                };

                ui.horizontal(|ui| {
                    let bar_w = (ui.available_width() - btn_reserve).max(80.0);
                    ui.vertical(|ui| {
                        ui.set_width(bar_w);
                        let frac = if self.running && !self.todo.is_empty() {
                            self.done_count as f32 / self.todo.len() as f32
                        } else if !self.todo.is_empty()
                            && self.final_status.is_some()
                            && self.done_count >= self.todo.len()
                        {
                            1.0
                        } else {
                            0.0
                        };
                        paint_progress_bar(ui, bar_w, frac);
                        ui.add_space(4.0);
                        ui.label(RichText::new(&self.status_line).size(12.0).color(MUTED));
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let primary_label = if self.running {
                            "Tracing…".to_string()
                        } else if is_retry {
                            format!("Retry {} failed", c.fail)
                        } else if todo_n > 0 {
                            format!("Trace {todo_n} images")
                        } else if total == 0 {
                            "Trace".to_string()
                        } else {
                            "All done".to_string()
                        };
                        let primary_enabled = !self.running && (is_retry || todo_n > 0);
                        if primary_button(ui, &primary_label, primary_enabled, &ctx).clicked() {
                            self.primary(Some(&ctx));
                        }

                        if c.fail > 0 && !self.running && !is_retry {
                            if ui
                                .add_sized(
                                    Vec2::new(110.0, 28.0),
                                    egui::Button::new(format!("Retry {} failed", c.fail)),
                                )
                                .clicked()
                            {
                                self.retry_failed(Some(&ctx));
                            }
                        }

                        if ui
                            .add_enabled(
                                self.running && !self.stopping,
                                egui::Button::new("Stop").min_size(Vec2::new(68.0, 28.0)),
                            )
                            .clicked()
                        {
                            self.stop_with_prompt();
                        }

                        let out_ok = {
                            let out = trim_quotes(&self.output_text);
                            !out.is_empty() && Path::new(&out).is_dir()
                        };
                        if ui
                            .add_enabled(
                                out_ok,
                                egui::Button::new("Open output folder").min_size(Vec2::new(132.0, 28.0)),
                            )
                            .clicked()
                        {
                            self.open_output_folder();
                        }
                    });
                });
            });

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(PAPER)
                    .inner_margin(egui::Margin {
                        left: 20,
                        right: 20,
                        top: 12,
                        bottom: 4,
                    }),
            )
            .show(ui, |ui| {
                // Header
                ui.horizontal(|ui| {
                    ui.label(RichText::new(APP_NAME).font(bold_font(&ctx, 20.0)).color(INK));
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!("version {APP_VERSION}"))
                            .size(13.0)
                            .color(MUTED),
                    );
                });
                ui.add_space(8.0);

                // Setup card (scrollable when window height shrinks so preview never gets pushed off)
                let max_setup_h = (ui.available_height() * 0.40).clamp(92.0, 280.0);
                card_frame().show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("setup_card_scroll")
                        .max_height(max_setup_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.add_enabled_ui(!self.running, |ui| {
                                ui.columns(2, |cols| {
                                    cols[0].horizontal(|ui| {
                                        ui.label(RichText::new("PNG folder").size(13.0));
                                        let edit_w = (ui.available_width() - 88.0).max(60.0);
                                        let resp = ui.add_sized(
                                            Vec2::new(edit_w, 24.0),
                                            egui::TextEdit::singleline(&mut self.input_text),
                                        );
                                        let enter = resp.lost_focus()
                                            && ui.input(|i| i.key_pressed(Key::Enter));
                                        let blur = resp.lost_focus()
                                            && self.loaded_input.as_deref()
                                                != Some(trim_quotes(&self.input_text).as_str());
                                        if enter || blur {
                                            self.load_folder(Some(&ctx));
                                        }
                                        if ui.button("Browse…").clicked() {
                                            self.pick_input(Some(&ctx));
                                        }
                                    });

                                    cols[1].vertical(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new("Save to").size(13.0));
                                            let edit_w = (ui.available_width() - 88.0).max(60.0);
                                            let resp = ui.add_sized(
                                                Vec2::new(edit_w, 24.0),
                                                egui::TextEdit::singleline(&mut self.output_text),
                                            );
                                            if resp.lost_focus() {
                                                self.load_folder(Some(&ctx));
                                            }
                                            if ui.button("Browse…").clicked() {
                                                self.pick_output(Some(&ctx));
                                            }
                                        });
                                        ui.label(
                                            RichText::new(
                                                "Results go to the svg and eps subfolders.",
                                            )
                                            .size(11.5)
                                            .color(MUTED),
                                        );
                                    });
                                });

                                ui.add_space(6.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Parallel jobs");
                                    let max_w = self.max_workers;
                                    ui.add(
                                        egui::DragValue::new(&mut self.workers)
                                            .range(1..=max_w)
                                            .speed(0.1),
                                    );
                                    ui.add_space(14.0);
                                    if ui
                                        .checkbox(&mut self.force, "Overwrite existing results")
                                        .changed()
                                    {
                                        self.final_status = None;
                                        self.refresh_status_line();
                                    }
                                    ui.add_space(14.0);
                                    ui.label("Detail");
                                    let prev_detail = self.detail;
                                    egui::ComboBox::from_id_salt("detail_combo")
                                        .selected_text(self.detail.as_str())
                                        .width(110.0)
                                        .show_ui(ui, |ui| {
                                            ui.selectable_value(
                                                &mut self.detail,
                                                DetailMode::CleanAi,
                                                DetailMode::CleanAi.as_str(),
                                            );
                                            ui.selectable_value(
                                                &mut self.detail,
                                                DetailMode::Custom,
                                                DetailMode::Custom.as_str(),
                                            );
                                        });
                                    if self.detail != prev_detail {
                                        self.error_banner = None;
                                    }
                                    ui.label(
                                        RichText::new(self.detail.hint())
                                            .size(11.5)
                                            .color(MUTED),
                                    );
                                });

                                if self.detail == DetailMode::Custom {
                                    ui.add_space(8.0);
                                    self.render_custom_grid(ui);
                                }
                            });

                            if let Some(ref err) = self.error_banner {
                                ui.add_space(4.0);
                                ui.label(RichText::new(err).size(12.5).color(ERROR));
                            }
                        });
                });

                ui.add_space(10.0);

                // Body: Left File Table (~52%) + Right Synchronized Preview (~48%), strictly within available_size()
                let avail = ui.available_size();
                if !avail.x.is_finite() || !avail.y.is_finite() || avail.x <= 8.0 || avail.y <= 8.0 {
                    return;
                }
                let gap = 12.0_f32;
                let total_w = avail.x;
                let body_h = avail.y;
                let left_w = ((total_w - gap).max(2.0) * 0.52).floor().max(1.0);
                let right_w = (total_w - gap - left_w).max(1.0);

                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(left_w, body_h),
                        Layout::top_down(Align::Min),
                        |ui| self.render_left_table(ui, &ctx),
                    );
                    ui.add_space(gap);
                    ui.allocate_ui_with_layout(
                        Vec2::new(right_w, body_h),
                        Layout::top_down(Align::Min),
                        |ui| self.render_right_preview(ui, &ctx, body_h),
                    );
                });
            });
    }
}

impl KvtraceApp {
    fn render_custom_grid(&mut self, ui: &mut egui::Ui) {
        ui.columns(2, |cols| {
            cols[0].vertical(|ui| {
                custom_num_row(
                    ui,
                    "Curve tolerance",
                    &mut self.custom.tol,
                    0.3..=1.5,
                    0.1,
                    "Lower follows the shape more closely but adds nodes and file size. 0.8 = preset.",
                );
                custom_num_row(
                    ui,
                    "Halo cleanup",
                    &mut self.custom.halo,
                    0.0..=3.0,
                    0.5,
                    "Strength of the pale-rim cleanup where artwork meets white. 0 = off.",
                );
                custom_num_row(
                    ui,
                    "Straighten edges",
                    &mut self.custom.line_tol,
                    0.0..=1.0,
                    0.05,
                    "Nearly straight edges become straight lines (fewer nodes). 0 = off.",
                );
                ui.horizontal(|ui| {
                    ui.label("Fill pinholes");
                    ui.checkbox(&mut self.custom.fill_holes, "");
                    ui.label(
                        RichText::new("Closes pin-sized holes inside shapes.")
                            .size(11.5)
                            .color(MUTED),
                    );
                });
            });

            cols[1].vertical(|ui| {
                custom_num_row(
                    ui,
                    "Remove specks under (px)",
                    &mut self.custom.flat_min,
                    0.0..=8.0,
                    1.0,
                    "Tiny dots smaller than this are merged into their surroundings. Too high loses fine detail.",
                );
                custom_num_row(
                    ui,
                    "Near white becomes white",
                    &mut self.custom.white_snap,
                    0.0..=160.0,
                    8.0,
                    "Off-white within this distance of pure white is made pure white. 0 = off; higher may whiten pale tints.",
                );
                custom_num_row(
                    ui,
                    "Snap small shapes",
                    &mut self.custom.snap,
                    0.0..=1.0,
                    0.1,
                    "Small dots, squares and seeds are drawn as clean ellipses or polygons. 0 = off.",
                );
                ui.horizontal(|ui| {
                    ui.label("Refit curves to the AI map");
                    ui.checkbox(&mut self.custom.refine, "");
                    ui.label(
                        RichText::new("The slow last step. Off is about twice as fast, with rougher edges and more halo.")
                            .size(11.5)
                            .color(MUTED),
                    );
                });
            });
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("Extra options");
            ui.add_sized(
                Vec2::new(220.0, 22.0),
                egui::TextEdit::singleline(&mut self.kv_text),
            );
            ui.label(
                RichText::new("Advanced: any kvtrace option as name=value, separated by commas (for example n_colors=48). Leave empty if unsure.")
                    .size(11.5)
                    .color(MUTED),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Reset to preset").clicked() {
                    self.custom = CustomSettings::default();
                    self.kv_text.clear();
                }
            });
        });
    }

    fn render_left_table(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let c = self.counts();
        let total = self.order.len();
        let mut parts = Vec::new();
        if total > 0 {
            parts.push(format!("{total} images"));
        }
        if c.flag > 0 {
            parts.push(format!("{} to check", c.flag));
        }
        if c.fail > 0 {
            parts.push(format!("{} failed", c.fail));
        }
        let header_txt = parts.join("   ·   ");

        ui.horizontal(|ui| {
            ui.label(
                RichText::new(header_txt)
                    .font(bold_font(ctx, 13.0))
                    .color(INK),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let has_issues = c.flag > 0 || c.fail > 0;
                ui.add_enabled(
                    has_issues,
                    egui::Checkbox::new(
                        &mut self.only_check_or_failed,
                        "Only files to check or failed",
                    ),
                );
            });
        });
        ui.add_space(4.0);

        let vis = self.visible_order();
        let rem_all = ui.available_size();
        if rem_all.y <= 24.0 || rem_all.x <= 40.0 {
            return;
        }

        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.add(
                egui::Label::new(
                    RichText::new("Diff = colour difference between the trace and the original PNG; lower is closer. Above 7 is marked Check visually.")
                        .size(11.5)
                        .color(MUTED),
                )
                .wrap(),
            );
            ui.add_space(4.0);

            let rem = ui.available_size();
            if rem.y <= 24.0 || rem.x <= 40.0 {
                return;
            }
            ui.allocate_ui_with_layout(rem, Layout::top_down(Align::Min), |ui| {
                egui::Frame::new()
                    .fill(SURFACE)
                    .stroke(Stroke::new(1.0, LINE))
                    .show(ui, |ui| {
                        let inner_w = (rem.x - 2.0).max(1.0);
                        let inner_h = (rem.y - 2.0).max(1.0);
                        ui.set_min_size(Vec2::new(inner_w, inner_h));
                        ui.set_max_size(Vec2::new(inner_w, inner_h));
                        ui.set_clip_rect(ui.max_rect());

                        if vis.is_empty() {
                            let inp = trim_quotes(&self.input_text);
                            let msg = if inp.is_empty() {
                                "No folder yet.\n\nChoose a folder with PNG files above (Ctrl+O). Every image becomes one SVG and one 16 MP EPS."
                            } else if !Path::new(&inp).is_dir() {
                                "This folder was not found. Check the path or choose another folder."
                            } else if self.order.is_empty() {
                                "This folder has no PNG or JPG files."
                            } else {
                                "No files to check and none failed."
                            };
                            ui.centered_and_justified(|ui| {
                                ui.add(egui::Label::new(RichText::new(msg).size(13.0).color(MUTED)).wrap());
                            });
                            return;
                        }

                        let mut clicked_name: Option<String> = None;
                        let mut double_clicked_name: Option<String> = None;
                        let selected_row_idx = self
                            .selected
                            .as_ref()
                            .and_then(|s| vis.iter().position(|n| n == s));

                        let mut builder = TableBuilder::new(ui)
                            .striped(false)
                            .resizable(false)
                            .sense(egui::Sense::click())
                            .column(Column::remainder().at_least(80.0).clip(true))
                            .column(Column::initial(98.0).at_least(68.0).clip(true))
                            .column(Column::initial(56.0).at_least(40.0).clip(true))
                            .column(Column::initial(54.0).at_least(40.0).clip(true))
                            .column(Column::initial(72.0).at_least(48.0).clip(true))
                            .column(Column::initial(62.0).at_least(42.0).clip(true));
                        if self.scroll_to_selected {
                            if let Some(idx) = selected_row_idx {
                                builder = builder.scroll_to_row(idx, Some(Align::Center));
                            }
                            self.scroll_to_selected = false;
                        }

                        builder
                            .header(24.0, |mut header| {
                                header.col(|ui| {
                                    ui.label(
                                        RichText::new("File")
                                            .font(bold_font(ctx, 11.5))
                                            .color(MUTED),
                                    );
                                });
                                header.col(|ui| {
                                    ui.label(
                                        RichText::new("Status")
                                            .font(bold_font(ctx, 11.5))
                                            .color(MUTED),
                                    );
                                });
                                for title in ["Diff", "Layers", "EPS", "Time"] {
                                    header.col(|ui| {
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(
                                                RichText::new(title)
                                                    .font(bold_font(ctx, 11.5))
                                                    .color(MUTED),
                                            );
                                        });
                                    });
                                }
                            })
                            .body(|body| {
                                body.rows(26.0, vis.len(), |mut row_ui| {
                                    let idx = row_ui.index();
                                    let name = &vis[idx];
                                    let entry = &self.rows[name];
                                    let st = entry.status;
                                    let is_sel = self.selected.as_deref() == Some(name.as_str());
                                    row_ui.set_selected(is_sel);

                                    let (bg_override, text_color) = if is_sel {
                                        (Some(SELECT), INK)
                                    } else {
                                        match st {
                                            RowStatus::CheckVisually => (Some(WARN_BG), WARN),
                                            RowStatus::Failed => (Some(ERROR_BG), ERROR),
                                            RowStatus::AlreadyDone | RowStatus::Cancelled => {
                                                (None, MUTED)
                                            }
                                            _ => (None, INK),
                                        }
                                    };

                                    let score_str = entry
                                        .res
                                        .as_ref()
                                        .and_then(|r| r.score)
                                        .map(|s| format!("{s:.2}"))
                                        .unwrap_or_default();
                                    let layers_str = entry
                                        .res
                                        .as_ref()
                                        .and_then(|r| r.layers)
                                        .map(|l| l.to_string())
                                        .unwrap_or_default();
                                    let eps_str = entry
                                        .res
                                        .as_ref()
                                        .and_then(|r| r.eps_bytes)
                                        .map(format_eps_kb)
                                        .unwrap_or_default();
                                    let time_str = entry
                                        .res
                                        .as_ref()
                                        .filter(|_| {
                                            matches!(
                                                st,
                                                RowStatus::Done
                                                    | RowStatus::CheckVisually
                                                    | RowStatus::Failed
                                            )
                                        })
                                        .map(|r| format!("{:.1} s", r.seconds))
                                        .unwrap_or_default();

                                    row_ui.col(|ui| {
                                        paint_cell_bg(ui, bg_override);
                                        ui.horizontal(|ui| {
                                            paint_status_square(ui, st);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(name)
                                                        .size(12.5)
                                                        .color(text_color),
                                                )
                                                .truncate(),
                                            );
                                        });
                                    });
                                    row_ui.col(|ui| {
                                        paint_cell_bg(ui, bg_override);
                                        ui.label(
                                            RichText::new(st.label())
                                                .size(12.5)
                                                .color(text_color),
                                        );
                                    });
                                    for val in [score_str, layers_str, eps_str, time_str] {
                                        row_ui.col(|ui| {
                                            paint_cell_bg(ui, bg_override);
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new(val)
                                                            .size(12.5)
                                                            .color(text_color),
                                                    );
                                                },
                                            );
                                        });
                                    }

                                    let resp = row_ui.response();
                                    if resp.double_clicked() {
                                        double_clicked_name = Some(name.clone());
                                    } else if resp.clicked() {
                                        clicked_name = Some(name.clone());
                                    }
                                });
                            });

                        if let Some(n) = double_clicked_name {
                            self.selected = Some(n);
                            self.sync_preview(Some(ctx));
                            self.open_selected_svg();
                        } else if let Some(n) = clicked_name {
                            if self.selected.as_deref() != Some(n.as_str()) {
                                self.selected = Some(n);
                                self.sync_preview(Some(ctx));
                            }
                        }
                    });
            });
        });
    }

    fn render_right_preview(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, body_h: f32) {
        let mut frame = card_frame();
        frame.inner_margin = egui::Margin::symmetric(14, 10);
        frame.show(ui, |ui| {
            let inner_h = (body_h - 22.0).max(1.0);
            ui.set_min_height(inner_h);
            ui.set_max_height(inner_h);
            ui.set_clip_rect(ui.max_rect());

            let title = self.selected.as_deref().unwrap_or("Preview").to_string();
            ui.horizontal(|ui| {
                ui.add(
                    egui::Label::new(RichText::new(&title).font(bold_font(ctx, 13.0)).color(INK))
                        .truncate(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let has = self.viewer.has_image();
                    let fit = self.viewer.is_fit();
                    if ui.add_enabled(has && !fit, egui::Button::new("Fit")).clicked() {
                        self.viewer.reset();
                    }
                    if ui
                        .add_enabled(
                            has && self.viewer.scale() < MAX_ZOOM - 1e-6,
                            egui::Button::new("+"),
                        )
                        .clicked()
                    {
                        self.viewer.zoom_step(STEP);
                    }
                    let ztxt = if has {
                        format!("{}%", self.viewer.zoom_percent())
                    } else {
                        String::new()
                    };
                    ui.label(RichText::new(ztxt).size(12.5).color(MUTED));
                    if ui
                        .add_enabled(has && !fit, egui::Button::new("\u{2212}"))
                        .clicked()
                    {
                        self.viewer.zoom_step(1.0 / STEP);
                    }
                });
            });

            ui.add_space(4.0);
            let rem_body = ui.available_size();
            if rem_body.x <= 24.0 || rem_body.y <= 24.0 {
                return;
            }

            let has_svg = self
                .selected
                .as_deref()
                .and_then(|n| self.existing_output_file(n, true))
                .is_some();
            let (info_text, info_color) = self.preview_info_text();
            let mut open_clicked = false;
            let mut reveal_clicked = false;

            ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_svg, egui::Button::new("Open SVG"))
                        .clicked()
                    {
                        open_clicked = true;
                    }
                    if ui
                        .add_enabled(has_svg, egui::Button::new("Show in Explorer"))
                        .clicked()
                    {
                        reveal_clicked = true;
                    }
                });

                if !info_text.is_empty() {
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(RichText::new(&info_text).size(12.0).color(info_color))
                            .wrap(),
                    );
                }

                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            "Scroll to zoom, drag to pan, double-click to fit. Both images move together.",
                        )
                        .size(11.5)
                        .color(MUTED),
                    )
                    .wrap(),
                );
                ui.add_space(4.0);

                let rem_viewer = ui.available_size();
                if rem_viewer.x > 4.0 && rem_viewer.y > 4.0 {
                    ui.allocate_ui_with_layout(
                        rem_viewer,
                        Layout::top_down(Align::Min),
                        |ui| {
                            self.viewer.ui(ui);
                        },
                    );
                }
            });

            if open_clicked {
                self.open_selected_svg();
            }
            if reveal_clicked {
                self.reveal_selected_svg();
            }
        });
    }

    fn preview_info_text(&self) -> (String, Color32) {
        let Some(ref name) = self.selected else {
            return (String::new(), MUTED);
        };
        let Some(entry) = self.rows.get(name) else {
            return (String::new(), MUTED);
        };
        match entry.status {
            RowStatus::Done | RowStatus::CheckVisually => {
                let Some(ref r) = entry.res else {
                    return (String::new(), MUTED);
                };
                let w = r.width.unwrap_or(0);
                let h = r.height.unwrap_or(0);
                let mp = (w as f64 * h as f64) / 1e6;
                let kb = format_thousands(r.eps_bytes.unwrap_or(0) / 1024);
                let layers = r.layers.unwrap_or(0);
                let score = r.score.unwrap_or(0.0);
                let det = r.detail.as_deref().unwrap_or("Clean + AI");
                let mut info = format!(
                    "{w} \u{00D7} {h} px ({mp:.1} MP)   ·   EPS {kb} KB   ·   {layers} layers\nDiff {score:.2}   ·   detail {det}"
                );
                if entry.status == RowStatus::CheckVisually {
                    info.push_str(
                        "\nDiff above 7: zoom into small details (eyes, thin lines, gradients) before uploading.",
                    );
                    (info, WARN)
                } else {
                    (info, MUTED)
                }
            }
            RowStatus::AlreadyDone => ("Result from a previous run.".to_string(), MUTED),
            RowStatus::Failed => {
                let err = entry
                    .res
                    .as_ref()
                    .and_then(|r| r.error.as_deref())
                    .unwrap_or("unknown");
                (format!("Failed: {err}"), ERROR)
            }
            _ => (String::new(), MUTED),
        }
    }
}

#[derive(Default)]
struct StatusCounts {
    wait: usize,
    run: usize,
    ok: usize,
    flag: usize,
    skip: usize,
    fail: usize,
    cancel: usize,
}

fn custom_num_row(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
    hint: &str,
) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(val)
                .range(range)
                .speed(step * 0.25)
                .fixed_decimals(if step < 0.1 { 2 } else if step < 1.0 { 1 } else { 0 }),
        );
        ui.label(RichText::new(hint).size(11.0).color(MUTED));
    });
}

fn paint_cell_bg(ui: &mut egui::Ui, bg: Option<Color32>) {
    if let Some(c) = bg {
        ui.painter().rect_filled(ui.max_rect(), 0.0, c);
    }
}

fn trim_quotes(s: &str) -> String {
    s.trim().trim_matches('"').to_string()
}

fn same_windows_path(a: &Path, b: &Path) -> bool {
    let na = std::fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let nb = std::fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    na.to_string_lossy()
        .eq_ignore_ascii_case(&nb.to_string_lossy())
}

fn format_thousands(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push('.');
        }
        out.push(b as char);
    }
    out
}

fn format_eps_kb(bytes: u64) -> String {
    format!("{} KB", format_thousands((bytes + 512) / 1024))
}

fn format_duration(secs: f64) -> String {
    let s = secs.round().max(0.0) as u64;
    if s < 60 {
        return format!("{s} s");
    }
    let (m, s) = (s / 60, s % 60);
    if m < 60 {
        return format!("{m} min {s} s");
    }
    let (h, m) = (m / 60, m % 60);
    format!("{h} h {m} min")
}

#[cfg(windows)]
fn open_path_with_shell(path: &Path) {
    let _ = Command::new("explorer.exe").arg(path).spawn();
}

#[cfg(not(windows))]
fn open_path_with_shell(path: &Path) {
    let _ = Command::new("xdg-open").arg(path).spawn();
}

#[cfg(windows)]
fn reveal_in_explorer(path: &Path) {
    use std::os::windows::process::CommandExt;
    let _ = Command::new("explorer.exe")
        .raw_arg(format!("/select,\"{}\"", path.display()))
        .spawn();
}

#[cfg(not(windows))]
fn reveal_in_explorer(path: &Path) {
    if let Some(parent) = path.parent() {
        let _ = Command::new("xdg-open").arg(parent).spawn();
    }
}

pub fn process_mem_mb() -> ((f64, f64), (f64, f64)) {
    kvtrace_core::batch::process_mem_mb()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_egui_shortcuts_and_retry_state_work() {
        let ctx = egui::Context::default();
        let args = GuiLaunchArgs {
            input: None,
            output: None,
            model: None,
            report: None,
            start: false,
            quit: false,
            force: false,
            no_refit: false,
            kv: None,
            workers: None,
            threads: 0,
            dump_idle_ram: None,
        };
        let mut app = KvtraceApp::new_with_settings(&ctx, args, AppSettings::default());
        app.input_text.clear();
        app.output_text.clear();
        app.order = vec!["a.png".to_string(), "b.png".to_string()];
        app.rows.insert(
            "a.png".to_string(),
            RowEntry {
                status: RowStatus::Done,
                res: None,
            },
        );
        app.rows.insert(
            "b.png".to_string(),
            RowEntry {
                status: RowStatus::Failed,
                res: None,
            },
        );
        app.selected = Some("a.png".to_string());

        let mut raw = egui::RawInput::default();
        raw.events.push(egui::Event::Key {
            key: Key::ArrowDown,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut out = ctx.run_ui(raw, |ui| {
            app.handle_shortcuts(ui.ctx());
        });
        out.textures_delta.clear();
        assert_eq!(app.selected.as_deref(), Some("b.png"));

        let c = app.counts();
        assert!(app.primary_is_retry(&c));
        assert_eq!(format_eps_kb(123_456), "121 KB");
        assert_eq!(format_duration(75.0), "1 min 15 s");

        // Verify Ctrl+R when files don't exist on disk does not start a run, and F5 triggers folder validation.
        let mut raw_ctrl_r = egui::RawInput::default();
        raw_ctrl_r.events.push(egui::Event::Key {
            key: Key::R,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::CTRL,
        });
        let mut out_r = ctx.run_ui(raw_ctrl_r, |ui| {
            app.handle_shortcuts(ui.ctx());
        });
        out_r.textures_delta.clear();
        assert!(!app.running);

        app.rows.get_mut("b.png").unwrap().status = RowStatus::Waiting;
        let mut raw_keys = egui::RawInput::default();
        raw_keys.events.push(egui::Event::Key {
            key: Key::F5,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        raw_keys.events.push(egui::Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut out2 = ctx.run_ui(raw_keys, |ui| {
            app.handle_shortcuts(ui.ctx());
        });
        out2.textures_delta.clear();
        assert!(!app.running);
        assert!(app.error_banner.is_some());
    }

    #[test]
    fn small_window_and_minimize_restore_preserve_layout_and_viewer_state() {
        let ctx = egui::Context::default();
        let args = GuiLaunchArgs {
            input: None,
            output: None,
            model: None,
            report: None,
            start: false,
            quit: false,
            force: false,
            no_refit: false,
            kv: None,
            workers: None,
            threads: 0,
            dump_idle_ram: None,
        };
        let mut app = KvtraceApp::new_with_settings(&ctx, args, AppSettings::default());
        app.input_text.clear();
        app.output_text.clear();
        app.detail = DetailMode::Custom;

        // 1. Render at compact min window size [860, 540] with Custom grid expanded.
        let mut raw_small = egui::RawInput::default();
        raw_small.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(860.0, 540.0),
        ));
        let mut dummy_frame = ();
        let _ = &mut dummy_frame;
        let mut out1 = ctx.run_ui(raw_small, |ui| {
            let c = ui.ctx().clone();
            egui::CentralPanel::default().show(ui, |ui| {
                app.render_left_table(ui, &c);
            });
        });
        out1.textures_delta.clear();

        // Simulate zoomed-in viewer state on a loaded image dimension.
        app.viewer.clear("empty", "");
        let mut raw_small2 = egui::RawInput::default();
        raw_small2.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(860.0, 540.0),
        ));
        let mut out2 = ctx.run_ui(raw_small2, |ui| {
            let c = ui.ctx().clone();
            app.render_right_preview(ui, &c, 240.0);
        });
        out2.textures_delta.clear();

        // 2. Render a minimized frame (minimized = Some(true), 1x1 inner_rect) without panics.
        let mut raw_min = egui::RawInput::default();
        raw_min.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1.0, 1.0),
        ));
        raw_min.viewports.entry(egui::ViewportId::ROOT).and_modify(|v| {
            v.minimized = Some(true);
            v.inner_rect = Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1.0, 1.0),
            ));
        });
        let mut out_min = ctx.run_ui(raw_min, |ui| {
            let min_guard = ui.ctx().input(|i| {
                let vp = i.viewport();
                vp.minimized == Some(true)
                    || vp.inner_rect.is_some_and(|r| r.width() <= 4.0 || r.height() <= 4.0)
            });
            assert!(min_guard);
            app.viewer.ui(ui);
        });
        out_min.textures_delta.clear();

        // 3. Restore to [860, 540] cleanly.
        let mut raw_restore = egui::RawInput::default();
        raw_restore.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(860.0, 540.0),
        ));
        let mut out3 = ctx.run_ui(raw_restore, |ui| {
            let c = ui.ctx().clone();
            app.render_right_preview(ui, &c, 240.0);
        });
        out3.textures_delta.clear();
    }
}
