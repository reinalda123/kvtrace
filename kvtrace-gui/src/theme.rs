use std::sync::Arc;

use eframe::egui::{self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Rect, Stroke, StrokeKind, Vec2, Visuals};

pub const PAPER: Color32 = Color32::from_rgb(0xF3, 0xF2, 0xEE);
pub const SURFACE: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
pub const LINE: Color32 = Color32::from_rgb(0xD6, 0xD3, 0xCB);
pub const BTN_BORDER: Color32 = Color32::from_rgb(0xBD, 0xB9, 0xAF);
pub const BTN_HOVER: Color32 = Color32::from_rgb(0xEC, 0xEA, 0xE4);
pub const INK: Color32 = Color32::from_rgb(0x1C, 0x1F, 0x23);
pub const MUTED: Color32 = Color32::from_rgb(0x57, 0x5D, 0x66);
pub const ACCENT: Color32 = Color32::from_rgb(0x0E, 0x6B, 0x62);
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(0x0B, 0x5A, 0x52);
pub const ACCENT_PRESS: Color32 = Color32::from_rgb(0x09, 0x4A, 0x44);
pub const ACCENT_DISABLED: Color32 = Color32::from_rgb(0xA9, 0xC4, 0xC0);
pub const ACCENT_DISABLED_TEXT: Color32 = Color32::from_rgb(0xF4, 0xF7, 0xF6);
pub const SELECT: Color32 = Color32::from_rgb(0xE2, 0xE0, 0xD9);
pub const WARN: Color32 = Color32::from_rgb(0x7F, 0x4C, 0x00);
pub const WARN_BG: Color32 = Color32::from_rgb(0xFB, 0xF0, 0xDB);
pub const FLAG_ICON: Color32 = Color32::from_rgb(0xC7, 0x7A, 0x00);
pub const ERROR: Color32 = Color32::from_rgb(0xA8, 0x23, 0x1B);
pub const ERROR_BG: Color32 = Color32::from_rgb(0xFB, 0xE7, 0xE5);
pub const SKIP_ICON: Color32 = Color32::from_rgb(0x9A, 0xA0, 0xA6);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowStatus {
    Waiting,
    Tracing,
    Done,
    CheckVisually,
    AlreadyDone,
    Failed,
    Cancelled,
}

impl RowStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Waiting => "Waiting",
            Self::Tracing => "Tracing",
            Self::Done => "Done",
            Self::CheckVisually => "Check visually",
            Self::AlreadyDone => "Already done",
            Self::Failed => "Failed",
            Self::Cancelled => "Cancelled",
        }
    }
}

pub fn install_fonts_and_theme(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
        fonts.font_data.insert(
            "segoe_ui".to_owned(),
            Arc::new(FontData::from_owned(bytes)),
        );
        fonts.font_data.remove("Ubuntu-Light");
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
            fam.retain(|name| name != "Ubuntu-Light");
            fam.insert(0, "segoe_ui".to_owned());
        }
    }
    let bold_bytes = std::fs::read(r"C:\Windows\Fonts\seguisb.ttf")
        .or_else(|_| std::fs::read(r"C:\Windows\Fonts\segoeuib.ttf"));
    if let Ok(bytes) = bold_bytes {
        fonts.font_data.insert(
            "segoe_ui_bold".to_owned(),
            Arc::new(FontData::from_owned(bytes)),
        );
        let mut fam = vec!["segoe_ui_bold".to_owned()];
        if let Some(prop) = fonts.families.get(&FontFamily::Proportional) {
            fam.extend(prop.iter().cloned());
        }
        fonts
            .families
            .insert(FontFamily::Name("SegoeBold".into()), fam);
    }
    ctx.set_fonts(fonts);

    let mut visuals = Visuals::light();
    visuals.panel_fill = PAPER;
    visuals.window_fill = SURFACE;
    visuals.faint_bg_color = PAPER;
    visuals.extreme_bg_color = SURFACE;
    visuals.override_text_color = Some(INK);
    visuals.window_stroke = Stroke::new(1.0, LINE);
    visuals.window_corner_radius = CornerRadius::same(2);

    visuals.selection.bg_fill = SELECT;
    visuals.selection.stroke = Stroke::new(1.0, INK);

    let cr = CornerRadius::same(2);
    visuals.widgets.noninteractive.bg_fill = PAPER;
    visuals.widgets.noninteractive.weak_bg_fill = PAPER;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, INK);
    visuals.widgets.noninteractive.corner_radius = cr;

    visuals.widgets.inactive.bg_fill = SURFACE;
    visuals.widgets.inactive.weak_bg_fill = SURFACE;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BTN_BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, INK);
    visuals.widgets.inactive.corner_radius = cr;

    visuals.widgets.hovered.bg_fill = BTN_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BTN_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, BTN_BORDER);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, INK);
    visuals.widgets.hovered.corner_radius = cr;

    visuals.widgets.active.bg_fill = SELECT;
    visuals.widgets.active.weak_bg_fill = SELECT;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, INK);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, INK);
    visuals.widgets.active.corner_radius = cr;

    visuals.widgets.open.bg_fill = SURFACE;
    visuals.widgets.open.weak_bg_fill = SURFACE;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, INK);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, INK);
    visuals.widgets.open.corner_radius = cr;

    ctx.set_theme(egui::Theme::Light);
    ctx.set_visuals_of(egui::Theme::Light, visuals);
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(12.0, 5.0);
    });
}

pub fn bold_font(ctx: &egui::Context, size: f32) -> egui::FontId {
    let has_bold = ctx.fonts(|f| {
        f.families()
            .into_iter()
            .any(|fam| fam == FontFamily::Name("SegoeBold".into()))
    });
    if has_bold {
        egui::FontId::new(size, FontFamily::Name("SegoeBold".into()))
    } else {
        egui::FontId::new(size, FontFamily::Proportional)
    }
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0, LINE))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(egui::Margin::symmetric(16, 12))
}

pub fn paint_status_square(ui: &mut egui::Ui, status: RowStatus) {
    let size = Vec2::splat(10.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let (color, hollow) = match status {
        RowStatus::Waiting => (MUTED, true),
        RowStatus::Tracing => (ACCENT, true),
        RowStatus::Done => (INK, false),
        RowStatus::CheckVisually => (FLAG_ICON, false),
        RowStatus::AlreadyDone => (SKIP_ICON, false),
        RowStatus::Failed => (ERROR, false),
        RowStatus::Cancelled => (SKIP_ICON, true),
    };
    let sq = Rect::from_center_size(rect.center(), Vec2::splat(9.0));
    if hollow {
        ui.painter()
            .rect_stroke(sq, CornerRadius::ZERO, Stroke::new(1.8, color), StrokeKind::Inside);
    } else {
        ui.painter().rect_filled(sq, CornerRadius::ZERO, color);
    }
}

pub fn primary_button(
    ui: &mut egui::Ui,
    text: &str,
    enabled: bool,
    ctx: &egui::Context,
) -> egui::Response {
    let fill = if enabled { ACCENT } else { ACCENT_DISABLED };
    let fg = if enabled {
        Color32::WHITE
    } else {
        ACCENT_DISABLED_TEXT
    };
    let rich = egui::RichText::new(text)
        .font(bold_font(ctx, 13.0))
        .color(fg);
    let btn = egui::Button::new(rich)
        .fill(fill)
        .stroke(Stroke::new(1.0, fill))
        .min_size(Vec2::new(112.0, 32.0));
    let resp = ui.add_enabled(enabled, btn);
    if enabled && resp.hovered() {
        let hover_fill = if resp.is_pointer_button_down_on() {
            ACCENT_PRESS
        } else {
            ACCENT_HOVER
        };
        let painter = ui.painter();
        painter.rect_filled(resp.rect, CornerRadius::same(2), hover_fill);
        painter.text(
            resp.rect.center(),
            egui::Align2::CENTER_CENTER,
            text,
            bold_font(ctx, 13.0),
            Color32::WHITE,
        );
    }
    resp
}

pub fn paint_progress_bar(ui: &mut egui::Ui, width: f32, fraction: f32) {
    let desired = Vec2::new(width.max(40.0), 6.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(1), SELECT);
    let clamped = fraction.clamp(0.0, 1.0);
    if clamped > 0.0 {
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width() * clamped, rect.height()));
        painter.rect_filled(fill_rect, CornerRadius::same(1), ACCENT);
    }
}
