use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::SystemTime;

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, Layout, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use resvg::{tiny_skia, usvg};

use crate::theme::{LINE, MUTED, PAPER};

pub const STEP: f32 = 1.18;
pub const WHEEL_STEP: f32 = 1.18;
pub const TRACKPAD_POINTS_PER_NOTCH: f32 = 60.0;
pub const MAX_NOTCHES_PER_FRAME: f32 = 2.0;
pub const MAX_ZOOM: f32 = 32.0;

#[derive(Clone)]
pub struct ParsedSvg {
    pub tree: usvg::Tree,
    pub viewbox_w: f32,
    pub viewbox_h: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SvgKey {
    pub path: PathBuf,
    pub mtime: Option<SystemTime>,
}

impl SvgKey {
    pub fn from_path(path: &Path) -> Self {
        let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        Self {
            path: path.to_path_buf(),
            mtime,
        }
    }
}

pub struct SourceRaster {
    pub rgb: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

#[derive(Clone, PartialEq, Eq)]
struct RenderKey {
    doc_id: u64,
    pw: usize,
    ph: usize,
    cx_bits: u32,
    cy_bits: u32,
    scale_bits: u32,
}

pub enum ViewerMsg {
    SvgLoaded {
        key: SvgKey,
        result: Result<Arc<ParsedSvg>, String>,
    },
}

pub struct SideBySideViewer {
    src: Option<SourceRaster>,
    src_id: u64,
    src_msg: String,

    doc: Option<Arc<ParsedSvg>>,
    doc_id: u64,
    out_msg: String,

    loading_key: Option<SvgKey>,
    cache: VecDeque<(SvgKey, Arc<ParsedSvg>)>,

    size: Option<(f32, f32)>,
    cx: f32,
    cy: f32,
    scale: f32,
    fit: bool,

    last_dims: (f32, f32),
    src_tex: Option<(RenderKey, TextureHandle)>,
    out_tex: Option<(RenderKey, TextureHandle)>,
    rgba_scratch: Vec<u8>,
    next_id: u64,
}

impl Default for SideBySideViewer {
    fn default() -> Self {
        Self::new()
    }
}

impl SideBySideViewer {
    pub fn new() -> Self {
        Self {
            src: None,
            src_id: 0,
            src_msg: "Select a file in the list to see the source and the trace.".to_string(),
            doc: None,
            doc_id: 0,
            out_msg: String::new(),
            loading_key: None,
            cache: VecDeque::with_capacity(4),
            size: None,
            cx: 0.0,
            cy: 0.0,
            scale: 1.0,
            fit: true,
            last_dims: (240.0, 180.0),
            src_tex: None,
            out_tex: None,
            rgba_scratch: Vec::new(),
            next_id: 1,
        }
    }

    pub fn has_image(&self) -> bool {
        self.size.is_some()
    }

    pub fn is_fit(&self) -> bool {
        self.fit
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn zoom_percent(&self) -> i32 {
        (self.scale * 100.0).round() as i32
    }

    pub fn clear(&mut self, src_msg: &str, out_msg: &str) {
        self.src = None;
        self.doc = None;
        self.size = None;
        self.loading_key = None;
        self.src_msg = src_msg.to_string();
        self.out_msg = out_msg.to_string();
        self.src_tex = None;
        self.out_tex = None;
    }

    pub fn set_source_path(&mut self, path: &Path) {
        match kvtrace_core::load_rgb8(path) {
            Ok((rgb, w, h)) => {
                self.src = Some(SourceRaster { rgb, w, h });
                self.src_id = self.bump_id();
                self.src_msg.clear();
                self.size = Some((w as f32, h as f32));
                self.src_tex = None;
                self.reset();
            }
            Err(_) => {
                self.src = None;
                self.src_msg = "This file cannot be opened as an image.".to_string();
                self.size = None;
                self.src_tex = None;
            }
        }
    }

    pub fn set_trace_message(&mut self, msg: &str) {
        self.doc = None;
        self.loading_key = None;
        self.out_msg = msg.to_string();
        self.out_tex = None;
    }

    pub fn load_trace_async(
        &mut self,
        svg_path: &Path,
        tx: Sender<ViewerMsg>,
        ctx: Option<egui::Context>,
    ) {
        let key = SvgKey::from_path(svg_path);
        if self.loading_key.as_ref() == Some(&key)
            && (self.doc.is_some() || self.out_msg == "Loading the trace…")
        {
            return;
        }
        self.loading_key = Some(key.clone());
        if let Some((_, cached)) = self.cache.iter().find(|(k, _)| k == &key) {
            let doc = cached.clone();
            self.accept_loaded(key, Ok(doc));
            return;
        }
        self.doc = None;
        self.out_tex = None;
        self.out_msg = "Loading the trace…".to_string();

        std::thread::spawn(move || {
            let res = parse_svg_file(&key.path);
            let _ = tx.send(ViewerMsg::SvgLoaded { key, result: res });
            if let Some(c) = ctx {
                c.request_repaint();
            }
        });
    }

    pub fn accept_loaded(&mut self, key: SvgKey, result: Result<Arc<ParsedSvg>, String>) {
        if self.loading_key.as_ref() != Some(&key) {
            return;
        }
        match result {
            Ok(parsed) => {
                if !self.cache.iter().any(|(k, _)| k == &key) {
                    if self.cache.len() >= 4 {
                        self.cache.pop_front();
                    }
                    self.cache.push_back((key, parsed.clone()));
                }
                if self.size.is_none() {
                    self.size = Some((parsed.viewbox_w, parsed.viewbox_h));
                    self.reset();
                }
                self.doc = Some(parsed);
                self.doc_id = self.bump_id();
                self.out_msg.clear();
                self.out_tex = None;
            }
            Err(_) => {
                self.doc = None;
                self.out_msg = "This SVG cannot be drawn here. Open the SVG to view it.".to_string();
                self.out_tex = None;
            }
        }
    }

    pub fn fit_scale(&self) -> f32 {
        let Some((w, h)) = self.size else {
            return 1.0;
        };
        let (lw, lh) = self.last_dims;
        (lw / w).min(lh / h).max(0.01)
    }

    pub fn min_scale(&self) -> f32 {
        self.fit_scale().min(MAX_ZOOM)
    }

    pub fn reset(&mut self) {
        self.fit = true;
        if let Some((w, h)) = self.size {
            self.cx = w * 0.5;
            self.cy = h * 0.5;
            self.scale = self.fit_scale();
        }
    }

    pub fn zoom_step(&mut self, factor: f32) {
        let (lw, lh) = self.last_dims;
        self.zoom_by(factor, None, lw, lh);
    }

    pub fn zoom_by(&mut self, factor: f32, anchor_rel: Option<(f32, f32)>, lw: f32, lh: f32) {
        if self.size.is_none()
            || !lw.is_finite()
            || !lh.is_finite()
            || lw <= 1.0
            || lh <= 1.0
            || !factor.is_finite()
            || factor <= 0.0
        {
            return;
        }
        self.last_dims = (lw, lh);
        let fit_s = self.fit_scale();
        let old_s = if self.fit { fit_s } else { self.scale };
        let new_s = (old_s * factor).clamp(self.min_scale(), MAX_ZOOM);
        if (new_s - old_s).abs() < 1e-7 {
            return;
        }
        let (mx, my) = anchor_rel.unwrap_or((lw * 0.5, lh * 0.5));
        let px = self.cx + (mx - lw * 0.5) / old_s;
        let py = self.cy + (my - lh * 0.5) / old_s;
        self.scale = new_s;
        self.cx = px - (mx - lw * 0.5) / new_s;
        self.cy = py - (my - lh * 0.5) / new_s;
        if new_s <= fit_s + 1e-6 {
            self.reset();
        } else {
            self.fit = false;
            self.clamp();
        }
    }

    pub fn pan_points(&mut self, dx: f32, dy: f32) {
        if self.size.is_none() || self.fit || !dx.is_finite() || !dy.is_finite() {
            return;
        }
        self.cx -= dx / self.scale;
        self.cy -= dy / self.scale;
        self.clamp();
    }

    fn clamp(&mut self) {
        let Some((w, h)) = self.size else {
            return;
        };
        let (lw, lh) = self.last_dims;
        if !lw.is_finite() || !lh.is_finite() || lw <= 1.0 || lh <= 1.0 || self.scale <= 0.0 {
            return;
        }
        let vw = lw / self.scale;
        let vh = lh / self.scale;
        self.cx = if vw >= w {
            w * 0.5
        } else {
            self.cx.clamp(vw * 0.5, w - vw * 0.5)
        };
        self.cy = if vh >= h {
            h * 0.5
        } else {
            self.cy.clamp(vh * 0.5, h - vh * 0.5)
        };
    }

    fn bump_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        if !avail.x.is_finite() || !avail.y.is_finite() || avail.x <= 4.0 || avail.y <= 4.0 {
            return;
        }

        let ctx = ui.ctx().clone();
        let ppp = ctx.pixels_per_point();
        let col_gap = 8.0_f32;
        let pane_w = ((avail.x - col_gap).max(2.0) * 0.5).floor().max(1.0);

        let mut resp_src_opt: Option<egui::Response> = None;
        let mut resp_out_opt: Option<egui::Response> = None;

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = col_gap;
            ui.allocate_ui_with_layout(
                Vec2::new(pane_w, avail.y),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("Source (PNG)")
                                .size(11.5)
                                .color(MUTED),
                        )
                        .truncate(),
                    );
                    let pane_h = ui.available_height().floor().max(0.0);
                    if pane_h > 2.0 && pane_w > 2.0 {
                        resp_src_opt = Some(self.allocate_pane(ui, pane_w, pane_h));
                    }
                },
            );
            ui.allocate_ui_with_layout(
                Vec2::new(pane_w, avail.y),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("Trace, redrawn from its vectors")
                                .size(11.5)
                                .color(MUTED),
                        )
                        .truncate(),
                    );
                    let pane_h = ui.available_height().floor().max(0.0);
                    if pane_h > 2.0 && pane_w > 2.0 {
                        resp_out_opt = Some(self.allocate_pane(ui, pane_w, pane_h));
                    }
                },
            );
        });

        let (Some(resp_src), Some(resp_out)) = (resp_src_opt, resp_out_opt) else {
            return;
        };
        let inner_src = resp_src.rect.shrink(1.0);
        let inner_out = resp_out.rect.shrink(1.0);
        if inner_src.width() <= 1.0
            || inner_src.height() <= 1.0
            || inner_out.width() <= 1.0
            || inner_out.height() <= 1.0
        {
            return;
        }

        self.last_dims = (inner_src.width(), inner_src.height());
        if self.fit && self.size.is_some() {
            self.scale = self.fit_scale();
            if let Some((w, h)) = self.size {
                self.cx = w * 0.5;
                self.cy = h * 0.5;
            }
        }

        self.handle_pair_input(ui, &resp_src, inner_src, &resp_out, inner_out);
        self.clamp();

        self.paint_source_pane(ui, &ctx, resp_src.rect, ppp);
        self.paint_trace_pane(ui, &ctx, resp_out.rect, ppp);
    }

    fn allocate_pane(&self, ui: &mut egui::Ui, width: f32, height: f32) -> egui::Response {
        let (rect, resp) =
            ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
        let clipped = ui.painter().with_clip_rect(rect);
        clipped.rect_filled(rect, CornerRadius::ZERO, PAPER);
        clipped.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, LINE),
            egui::StrokeKind::Inside,
        );
        resp
    }

    fn handle_pair_input(
        &mut self,
        ui: &mut egui::Ui,
        resp_src: &egui::Response,
        inner_src: Rect,
        resp_out: &egui::Response,
        inner_out: Rect,
    ) {
        if self.size.is_none() {
            return;
        }
        if resp_src.double_clicked() || resp_out.double_clicked() {
            self.reset();
            return;
        }
        if resp_src.dragged() {
            let delta = resp_src.drag_delta();
            if delta.length_sq() > 0.0 {
                self.pan_points(delta.x, delta.y);
            }
        } else if resp_out.dragged() {
            let delta = resp_out.drag_delta();
            if delta.length_sq() > 0.0 {
                self.pan_points(delta.x, delta.y);
            }
        }

        let pointer_pos = ui.input(|i| i.pointer.hover_pos().or_else(|| i.pointer.latest_pos()));
        let active_inner = if resp_src.hovered()
            || pointer_pos.is_some_and(|p| resp_src.rect.contains(p))
        {
            Some(inner_src)
        } else if resp_out.hovered()
            || pointer_pos.is_some_and(|p| resp_out.rect.contains(p))
        {
            Some(inner_out)
        } else {
            None
        };

        if let Some(inner) = active_inner {
            let (notches, pinch) = ui.input(extract_scroll_notches);
            if notches.abs() > 1e-4 || (pinch - 1.0).abs() > 1e-4 {
                let factor = WHEEL_STEP.powf(notches) * pinch;
                let anchor = pointer_pos.map(|p| {
                    (
                        (p.x - inner.min.x).clamp(0.0, inner.width()),
                        (p.y - inner.min.y).clamp(0.0, inner.height()),
                    )
                });
                self.zoom_by(factor, anchor, inner.width(), inner.height());
                ui.input_mut(|i| {
                    i.smooth_scroll_delta = Vec2::ZERO;
                });
            }
            if !self.fit {
                ui.ctx().set_cursor_icon(
                    if resp_src.dragged() || resp_out.dragged() {
                        egui::CursorIcon::Grabbing
                    } else {
                        egui::CursorIcon::Grab
                    },
                );
            }
        }
    }

    fn paint_source_pane(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, rect: Rect, ppp: f32) {
        let inner = rect.shrink(1.0);
        if inner.width() <= 1.0 || inner.height() <= 1.0 {
            return;
        }
        let pw = (inner.width() * ppp).round() as usize;
        let ph = (inner.height() * ppp).round() as usize;
        if pw <= 1 || ph <= 1 {
            return;
        }
        let painter = ui.painter().with_clip_rect(inner);
        if self.src.is_none() || !self.src_msg.is_empty() {
            paint_centered_message(&painter, inner, &self.src_msg);
            return;
        }

        let phys_scale = self.scale * ppp;
        let key = RenderKey {
            doc_id: self.src_id,
            pw,
            ph,
            cx_bits: self.cx.to_bits(),
            cy_bits: self.cy.to_bits(),
            scale_bits: phys_scale.to_bits(),
        };
        let needs_redraw = self.src_tex.as_ref().is_none_or(|(k, _)| k != &key);
        if needs_redraw {
            let src = self.src.as_ref().unwrap();
            let lw = inner.width();
            let lh = inner.height();
            let x0 = self.cx - (lw * 0.5) / self.scale;
            let y0 = self.cy - (lh * 0.5) / self.scale;
            render_source_viewport(src, pw, ph, x0, y0, phys_scale, &mut self.rgba_scratch);
            let img = ColorImage::from_rgba_unmultiplied([pw, ph], &self.rgba_scratch);
            let tex = match &mut self.src_tex {
                Some((_, existing)) => {
                    existing.set(img, TextureOptions::NEAREST);
                    existing.clone()
                }
                None => ctx.load_texture("kvtrace_src_view", img, TextureOptions::NEAREST),
            };
            self.src_tex = Some((key, tex));
        }

        if let Some((_, tex)) = &self.src_tex {
            painter.image(
                tex.id(),
                inner,
                Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }

    fn paint_trace_pane(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, rect: Rect, ppp: f32) {
        let inner = rect.shrink(1.0);
        if inner.width() <= 1.0 || inner.height() <= 1.0 {
            return;
        }
        let pw = (inner.width() * ppp).round() as usize;
        let ph = (inner.height() * ppp).round() as usize;
        if pw <= 1 || ph <= 1 {
            return;
        }
        let painter = ui.painter().with_clip_rect(inner);
        if self.doc.is_none() || !self.out_msg.is_empty() {
            paint_centered_message(&painter, inner, &self.out_msg);
            return;
        }

        let phys_scale = self.scale * ppp;
        let key = RenderKey {
            doc_id: self.doc_id,
            pw,
            ph,
            cx_bits: self.cx.to_bits(),
            cy_bits: self.cy.to_bits(),
            scale_bits: phys_scale.to_bits(),
        };
        let needs_redraw = self.out_tex.as_ref().is_none_or(|(k, _)| k != &key);
        if needs_redraw {
            let doc = self.doc.as_ref().unwrap();
            let lw = inner.width();
            let lh = inner.height();
            let x0 = self.cx - (lw * 0.5) / self.scale;
            let y0 = self.cy - (lh * 0.5) / self.scale;
            let (doc_w, doc_h) = self.size.unwrap_or((doc.viewbox_w, doc.viewbox_h));
            if let Some(rgba) = render_svg_viewport(doc, doc_w, doc_h, pw, ph, x0, y0, phys_scale) {
                let img = ColorImage::from_rgba_unmultiplied([pw, ph], &rgba);
                let tex = match &mut self.out_tex {
                    Some((_, existing)) => {
                        existing.set(img, TextureOptions::NEAREST);
                        existing.clone()
                    }
                    None => ctx.load_texture("kvtrace_out_view", img, TextureOptions::NEAREST),
                };
                self.out_tex = Some((key, tex));
            }
        }

        if let Some((_, tex)) = &self.out_tex {
            painter.image(
                tex.id(),
                inner,
                Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }
}

fn extract_scroll_notches(i: &egui::InputState) -> (f32, f32) {
    let mut notches = 0.0_f32;
    for ev in &i.events {
        if let egui::Event::MouseWheel { unit, delta, .. } = ev {
            notches += match unit {
                egui::MouseWheelUnit::Line => delta.y,
                egui::MouseWheelUnit::Point => delta.y / TRACKPAD_POINTS_PER_NOTCH,
                egui::MouseWheelUnit::Page => delta.y * 3.0,
            };
        }
    }
    let pinch = i.zoom_delta();
    (
        notches.clamp(-MAX_NOTCHES_PER_FRAME, MAX_NOTCHES_PER_FRAME),
        pinch.clamp(0.75, 1.35),
    )
}

fn paint_centered_message(painter: &egui::Painter, rect: Rect, text: &str) {
    if text.is_empty() {
        return;
    }
    let wrap_w = (rect.width() - 16.0).max(16.0);
    let galley = painter.layout(
        text.to_string(),
        egui::FontId::proportional(12.0),
        MUTED,
        wrap_w,
    );
    let pos = egui::pos2(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(pos, galley, MUTED);
}

pub fn parse_svg_file(path: &Path) -> Result<Arc<ParsedSvg>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read svg: {e}"))?;
    parse_svg_bytes(&bytes)
}

pub fn parse_svg_bytes(bytes: &[u8]) -> Result<Arc<ParsedSvg>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("utf8 svg: {e}"))?;
    let (vw, vh) = parse_viewbox(text).ok_or_else(|| "SVG missing viewBox".to_string())?;
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_data(bytes, &opt).map_err(|e| format!("usvg parse: {e}"))?;
    Ok(Arc::new(ParsedSvg {
        tree,
        viewbox_w: vw,
        viewbox_h: vh,
    }))
}

fn parse_viewbox(text: &str) -> Option<(f32, f32)> {
    let idx = text.find("viewBox=\"")?;
    let rest = &text[idx + 9..];
    let end = rest.find('"')?;
    let parts: Vec<f32> = rest[..end]
        .split_whitespace()
        .filter_map(|s| s.parse::<f32>().ok())
        .collect();
    if parts.len() >= 4 && parts[2] > 0.0 && parts[3] > 0.0 {
        Some((parts[2], parts[3]))
    } else {
        None
    }
}

pub fn render_source_viewport(
    src: &SourceRaster,
    pw: usize,
    ph: usize,
    x0: f32,
    y0: f32,
    phys_scale: f32,
    out_rgba: &mut Vec<u8>,
) {
    out_rgba.resize(pw * ph * 4, 255);
    let bg_r = PAPER.r();
    let bg_g = PAPER.g();
    let bg_b = PAPER.b();
    for px in out_rgba.chunks_exact_mut(4) {
        px[0] = bg_r;
        px[1] = bg_g;
        px[2] = bg_b;
        px[3] = 255;
    }

    let nearest = phys_scale > 1.0;
    for vy in 0..ph {
        let sy0 = y0 + (vy as f32) / phys_scale;
        let sy1 = y0 + (vy as f32 + 1.0) / phys_scale;
        if sy1 <= 0.0 || sy0 >= src.h as f32 {
            continue;
        }
        let row_out = vy * pw * 4;
        if nearest {
            let iy = (y0 + (vy as f32 + 0.5) / phys_scale).floor() as isize;
            if iy < 0 || iy >= src.h as isize {
                continue;
            }
            let row_src = (iy as usize) * src.w * 3;
            for vx in 0..pw {
                let ix = (x0 + (vx as f32 + 0.5) / phys_scale).floor() as isize;
                if ix < 0 || ix >= src.w as isize {
                    continue;
                }
                let si = row_src + (ix as usize) * 3;
                let di = row_out + vx * 4;
                out_rgba[di] = src.rgb[si];
                out_rgba[di + 1] = src.rgb[si + 1];
                out_rgba[di + 2] = src.rgb[si + 2];
                out_rgba[di + 3] = 255;
            }
        } else {
            let y_a = sy0.floor().max(0.0) as usize;
            let y_b = (sy1.ceil() as usize).min(src.h);
            for vx in 0..pw {
                let sx0 = x0 + (vx as f32) / phys_scale;
                let sx1 = x0 + (vx as f32 + 1.0) / phys_scale;
                if sx1 <= 0.0 || sx0 >= src.w as f32 {
                    continue;
                }
                let x_a = sx0.floor().max(0.0) as usize;
                let x_b = (sx1.ceil() as usize).min(src.w);
                let mut sr = 0_u32;
                let mut sg = 0_u32;
                let mut sb = 0_u32;
                let mut cnt = 0_u32;
                for yy in y_a..y_b {
                    let row_src = yy * src.w * 3;
                    for xx in x_a..x_b {
                        let si = row_src + xx * 3;
                        sr += src.rgb[si] as u32;
                        sg += src.rgb[si + 1] as u32;
                        sb += src.rgb[si + 2] as u32;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let di = row_out + vx * 4;
                    out_rgba[di] = (sr / cnt) as u8;
                    out_rgba[di + 1] = (sg / cnt) as u8;
                    out_rgba[di + 2] = (sb / cnt) as u8;
                    out_rgba[di + 3] = 255;
                }
            }
        }
    }
}

pub fn render_svg_viewport(
    doc: &ParsedSvg,
    src_w: f32,
    src_h: f32,
    pw: usize,
    ph: usize,
    x0: f32,
    y0: f32,
    phys_scale: f32,
) -> Option<Vec<u8>> {
    let mut pixmap = tiny_skia::Pixmap::new(pw as u32, ph as u32)?;
    pixmap.fill(tiny_skia::Color::from_rgba8(
        PAPER.r(),
        PAPER.g(),
        PAPER.b(),
        255,
    ));

    let ax0 = (-x0 * phys_scale).round().max(0.0);
    let ay0 = (-y0 * phys_scale).round().max(0.0);
    let ax1 = ((src_w - x0) * phys_scale).round().min(pw as f32);
    let ay1 = ((src_h - y0) * phys_scale).round().min(ph as f32);
    if ax1 > ax0 && ay1 > ay0 {
        if let Some(art_rect) = tiny_skia::Rect::from_ltrb(ax0, ay0, ax1, ay1) {
            let mut paint = tiny_skia::Paint::default();
            paint.set_color_rgba8(255, 255, 255, 255);
            pixmap.fill_rect(art_rect, &paint, tiny_skia::Transform::identity(), None);
        }
    }

    let tree_sz = doc.tree.size();
    let sx_t = phys_scale * (src_w / tree_sz.width().max(1e-3));
    let sy_t = phys_scale * (src_h / tree_sz.height().max(1e-3));
    let transform = tiny_skia::Transform::from_row(
        sx_t,
        0.0,
        0.0,
        sy_t,
        -x0 * phys_scale,
        -y0 * phys_scale,
    );
    resvg::render(&doc.tree, transform, &mut pixmap.as_mut());

    // Convert premultiplied RGBA to unmultiplied RGBA (opaque canvas so RGB values stay exact).
    let mut out = pixmap.take();
    for px in out.chunks_exact_mut(4) {
        px[3] = 255;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_zoom_1600_aligns_nearest_source_and_smooth_vector() {
        let w = 20_usize;
        let h = 20_usize;
        let mut rgb = vec![255_u8; w * h * 3];
        // Paint a 10x10 red square at [5..15, 5..15].
        for y in 5..15 {
            for x in 5..15 {
                let i = (y * w + x) * 3;
                rgb[i] = 220;
                rgb[i + 1] = 20;
                rgb[i + 2] = 20;
            }
        }
        let src = SourceRaster { rgb, w, h };

        // kvtrace-style SVG: large physical width/height (16 MP equivalent) + viewBox in source px.
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="4000" height="4000" viewBox="0 0 20 20">
<path d="M5 5L15 5L15 15L5 15Z" fill="#dc1414"/>
</svg>"##;
        let doc = parse_svg_bytes(svg).expect("parse svg");

        let pw = 160_usize;
        let ph = 160_usize;
        let scale = 16.0_f32;
        let x0 = 5.0_f32; // Top-left of viewport is exact corner (5, 5).
        let y0 = 5.0_f32;

        let mut src_rgba = Vec::new();
        render_source_viewport(&src, pw, ph, x0, y0, scale, &mut src_rgba);
        let out_rgba = render_svg_viewport(&doc, 20.0, 20.0, pw, ph, x0, y0, scale).unwrap();

        // Pixel (0, 0) in viewport is inside [5..15, 5..15] -> red in both source & vector.
        assert_eq!(&src_rgba[0..3], &[220, 20, 20]);
        assert!((out_rgba[0] as i32 - 220).abs() <= 2);
        assert!((out_rgba[1] as i32 - 20).abs() <= 2);

        // Pixel (159, 159) corresponds to source (5 + 159/16 = 14.9375) -> still inside red square.
        let last_idx = (159 * pw + 159) * 4;
        assert_eq!(&src_rgba[last_idx..last_idx + 3], &[220, 20, 20]);
        assert!((out_rgba[last_idx] as i32 - 220).abs() <= 2);

        let mut viewer = SideBySideViewer::new();
        viewer.src = Some(src);
        viewer.size = Some((20.0, 20.0));
        viewer.last_dims = (160.0, 160.0);
        viewer.reset();
        viewer.zoom_by(2.0, None, 160.0, 160.0);
        assert!(!viewer.is_fit());
        assert!((viewer.scale() - 16.0).abs() < 0.05);
        assert_eq!(viewer.zoom_percent(), 1600);
        let cx_before = viewer.cx;
        viewer.pan_points(32.0, 0.0);
        assert!((viewer.cx - (cx_before - 2.0)).abs() < 1e-4);
        viewer.reset();
        assert!(viewer.is_fit());

        // Diagonal vector test at 1600%: source pixel [0..16, 0..16] is uniform nearest-neighbour,
        // while resvg re-rasterizes smooth sub-pixel anti-aliased transitions along the diagonal.
        let mut diag_rgb = vec![255_u8; w * h * 3];
        let diag_src_idx = 0; // pixel (0, 0) in source is pure red
        diag_rgb[diag_src_idx] = 220;
        diag_rgb[diag_src_idx + 1] = 20;
        diag_rgb[diag_src_idx + 2] = 20;
        let diag_src = SourceRaster { rgb: diag_rgb, w, h };
        let diag_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="4000" height="4000" viewBox="0 0 20 20">
<path d="M0 0L20 0L20 20Z" fill="#dc1414"/>
</svg>"##;
        let diag_doc = parse_svg_bytes(diag_svg).expect("parse diag svg");
        let mut diag_src_rgba = Vec::new();
        render_source_viewport(&diag_src, 16, 16, 0.0, 0.0, 16.0, &mut diag_src_rgba);
        let diag_out_rgba =
            render_svg_viewport(&diag_doc, 20.0, 20.0, 16, 16, 0.0, 0.0, 16.0).unwrap();
        // Nearest-neighbour source block [0..16, 0..16] is 100% uniform red.
        assert!(diag_src_rgba.chunks_exact(4).all(|px| px[0..3] == [220, 20, 20]));
        // Vector render has red above diagonal (x=15, y=0) and white below diagonal (x=0, y=15),
        // plus anti-aliased mid-tone along the diagonal (x=8, y=8).
        let top_right = (0 * 16 + 15) * 4;
        let bot_left = (15 * 16 + 0) * 4;
        let on_diag = (8 * 16 + 8) * 4;
        assert_eq!(&diag_out_rgba[top_right..top_right + 3], &[220, 20, 20]);
        assert_eq!(&diag_out_rgba[bot_left..bot_left + 3], &[255, 255, 255]);
        assert!(diag_out_rgba[on_diag + 1] > 20 && diag_out_rgba[on_diag + 1] < 255);
    }

    #[test]
    fn wheel_zoom_normalizes_line_and_trackpad_deltas_clamps_spikes_and_locks_cursor() {
        let ctx = egui::Context::default();

        // 1. Single MouseWheelUnit::Line notch -> 1.18x (within 1.15..=1.20), ignoring huge smooth_scroll_delta.
        let mut raw_line = egui::RawInput::default();
        raw_line.events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: egui::Modifiers::NONE,
        });
        let mut line_notches = 0.0;
        let mut out = ctx.run_ui(raw_line, |ui| {
            line_notches = ui.input(extract_scroll_notches).0;
        });
        out.textures_delta.clear();
        assert!((line_notches - 1.0).abs() < 1e-6);
        let line_factor = WHEEL_STEP.powf(line_notches);
        assert!((1.15..=1.20).contains(&line_factor));

        // 2. Trackpad Point delta = 30.0 (half-notch) -> ~1.086x smooth zoom.
        let mut raw_pt = egui::RawInput::default();
        raw_pt.events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, 30.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Trackpad,
            modifiers: egui::Modifiers::NONE,
        });
        let mut pt_notches = 0.0;
        let mut out2 = ctx.run_ui(raw_pt, |ui| {
            pt_notches = ui.input(extract_scroll_notches).0;
        });
        out2.textures_delta.clear();
        assert!((pt_notches - 0.5).abs() < 1e-6);
        let pt_factor = WHEEL_STEP.powf(pt_notches);
        assert!((pt_factor - 1.086).abs() < 0.01);

        // 3. Extreme spike (50 lines in 1 frame) clamped to MAX_NOTCHES_PER_FRAME (<= 1.40x).
        let mut raw_spike = egui::RawInput::default();
        raw_spike.events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, 50.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: egui::Modifiers::NONE,
        });
        let mut spike_notches = 0.0;
        let mut out3 = ctx.run_ui(raw_spike, |ui| {
            spike_notches = ui.input(extract_scroll_notches).0;
        });
        out3.textures_delta.clear();
        assert!((spike_notches - MAX_NOTCHES_PER_FRAME).abs() < 1e-6);
        assert!(WHEEL_STEP.powf(spike_notches) <= 1.40);

        // 4. Cursor-lock invariant: source point under off-center (mx, my) stays identical after zoom.
        let mut viewer = SideBySideViewer::new();
        viewer.size = Some((200.0, 100.0));
        viewer.last_dims = (200.0, 100.0);
        viewer.reset();
        let (lw, lh) = (200.0_f32, 100.0_f32);
        let (mx, my) = (45.0_f32, 72.0_f32);
        let px_before = viewer.cx + (mx - lw * 0.5) / viewer.scale;
        let py_before = viewer.cy + (my - lh * 0.5) / viewer.scale;
        viewer.zoom_by(WHEEL_STEP, Some((mx, my)), lw, lh);
        let px_after = viewer.cx + (mx - lw * 0.5) / viewer.scale;
        let py_after = viewer.cy + (my - lh * 0.5) / viewer.scale;
        assert!((px_before - px_after).abs() < 1e-3);
        assert!((py_before - py_after).abs() < 1e-3);
    }

    #[test]
    fn minimized_or_tiny_viewport_preserves_zoom_and_pan() {
        let mut viewer = SideBySideViewer::new();
        viewer.size = Some((200.0, 100.0));
        viewer.last_dims = (200.0, 100.0);
        viewer.reset();
        viewer.zoom_by(4.0, Some((100.0, 50.0)), 200.0, 100.0);
        viewer.pan_points(24.0, -12.0);
        let saved = (viewer.scale, viewer.cx, viewer.cy, viewer.fit);
        assert!(!saved.3);

        // Tiny / zero dims in zoom_by must be ignored.
        viewer.zoom_by(1.5, None, 1.0, 1.0);
        viewer.zoom_by(1.5, None, 0.0, 100.0);
        assert_eq!((viewer.scale, viewer.cx, viewer.cy, viewer.fit), saved);

        // Running viewer.ui inside a 1x1 minimized rect must not corrupt camera state.
        let ctx = egui::Context::default();
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1.0, 1.0)));
        let mut out = ctx.run_ui(raw, |ui| {
            viewer.ui(ui);
        });
        out.textures_delta.clear();
        assert_eq!((viewer.scale, viewer.cx, viewer.cy, viewer.fit), saved);
    }
}
