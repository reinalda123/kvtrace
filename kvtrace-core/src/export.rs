use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::shape::{FillRule, PathOp, Shape};

pub const EPS_MIN_MP: f64 = 15.0;
pub const EPS_MAX_MP: f64 = 65.0;
pub const EPS_MAX_BYTES: u64 = 45_000_000;

#[derive(Debug, Clone, Copy)]
pub struct ExportStats {
    pub artboard_w: usize,
    pub artboard_h: usize,
    pub eps_bytes: u64,
}

/// Formats a float to `nd` decimal places, stripping trailing zeros and decimal point,
/// matching `vectorize.fmt(v, nd)`.
pub fn fmt_num(v: f64, nd: usize) -> String {
    let mut s = format!("{v:.nd$}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s.is_empty() || s == "-0" {
        "0".to_string()
    } else {
        s
    }
}

/// Computes EPS/SVG artboard `(W, H, k, Hf)` for `target_mp`.
pub fn artboard_dims(w: f64, h: f64, target_mp: f64) -> (usize, usize, f64, f64) {
    let scale = (target_mp * 1_000_000.0 / (w * h)).sqrt();
    let art_w = (w * scale).round_ties_even() as usize;
    let k = art_w as f64 / w;
    let hf = h * k;
    let art_h = (hf - 1e-6).ceil().max(1.0) as usize;
    (art_w, art_h, k, hf)
}

/// Writes `.svg` and `.eps` files directly (non-atomic).
pub fn write_outputs(
    w: f64,
    h: f64,
    shapes: &[Shape],
    target_mp: f64,
    svg_path: &Path,
    eps_path: &Path,
    creator: &str,
) -> Result<ExportStats> {
    if !(EPS_MIN_MP..=EPS_MAX_MP).contains(&target_mp) {
        bail!(
            "target_mp {} out of range ({}..={})",
            target_mp,
            EPS_MIN_MP,
            EPS_MAX_MP
        );
    }
    if let Some(p) = svg_path.parent() {
        fs::create_dir_all(p)?;
    }
    if let Some(p) = eps_path.parent() {
        fs::create_dir_all(p)?;
    }

    let (art_w, art_h, k, hf) = artboard_dims(w, h, target_mp);

    // 1. Write EPSF-3.0
    {
        let file = File::create(eps_path)
            .with_context(|| format!("create EPS {}", eps_path.display()))?;
        let mut out = BufWriter::with_capacity(256 * 1024, file);
        writeln!(out, "%!PS-Adobe-3.0 EPSF-3.0")?;
        writeln!(out, "%%BoundingBox: 0 0 {art_w} {art_h}")?;
        writeln!(
            out,
            "%%HiResBoundingBox: 0 0 {art_w} {}",
            fmt_num(hf, 3)
        )?;
        writeln!(out, "%%Creator: {creator}")?;
        writeln!(out, "%%LanguageLevel: 2")?;
        writeln!(out, "%%Pages: 1")?;
        writeln!(out, "%%EndComments")?;
        writeln!(out, "%%EndProlog")?;
        writeln!(out, "%%Page: 1 1")?;

        for sh in shapes {
            writeln!(out, "newpath")?;
            for &op in &sh.ops {
                match op {
                    PathOp::M(x, y) => {
                        writeln!(
                            out,
                            "{} {} moveto",
                            fmt_num(x * k, 1),
                            fmt_num((h - y) * k, 1)
                        )?;
                    }
                    PathOp::L(x, y) => {
                        writeln!(
                            out,
                            "{} {} lineto",
                            fmt_num(x * k, 1),
                            fmt_num((h - y) * k, 1)
                        )?;
                    }
                    PathOp::C(x1, y1, x2, y2, x, y) => {
                        writeln!(
                            out,
                            "{} {} {} {} {} {} curveto",
                            fmt_num(x1 * k, 1),
                            fmt_num((h - y1) * k, 1),
                            fmt_num(x2 * k, 1),
                            fmt_num((h - y2) * k, 1),
                            fmt_num(x * k, 1),
                            fmt_num((h - y) * k, 1)
                        )?;
                    }
                    PathOp::Z => {
                        writeln!(out, "closepath")?;
                    }
                }
            }
            writeln!(
                out,
                "{:.4} {:.4} {:.4} setrgbcolor",
                sh.rgb[0] as f64 / 255.0,
                sh.rgb[1] as f64 / 255.0,
                sh.rgb[2] as f64 / 255.0
            )?;
            writeln!(
                out,
                "{}",
                match sh.fill_rule {
                    FillRule::EvenOdd => "eofill",
                    FillRule::NonZero => "fill",
                }
            )?;
        }

        writeln!(out, "showpage")?;
        writeln!(out, "%%PageTrailer")?;
        writeln!(out, "%%Trailer")?;
        writeln!(out, "%%EOF")?;
        out.flush()?;
    }

    let eps_bytes = fs::metadata(eps_path)?.len();
    if eps_bytes > EPS_MAX_BYTES {
        bail!(
            "EPS {:.1} MB exceeds 45 MB limit",
            eps_bytes as f64 / 1_000_000.0
        );
    }

    // 2. Write SVG
    {
        let file = File::create(svg_path)
            .with_context(|| format!("create SVG {}", svg_path.display()))?;
        let mut out = BufWriter::with_capacity(256 * 1024, file);
        writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{art_w}\" height=\"{art_h}\" viewBox=\"0 0 {} {}\">",
            fmt_num(w, 3),
            fmt_num(h, 3)
        )?;
        for sh in shapes {
            write!(out, "<path d=\"")?;
            for &op in &sh.ops {
                match op {
                    PathOp::M(x, y) => write!(out, "M{} {}", fmt_num(x, 2), fmt_num(y, 2))?,
                    PathOp::L(x, y) => write!(out, "L{} {}", fmt_num(x, 2), fmt_num(y, 2))?,
                    PathOp::C(x1, y1, x2, y2, x, y) => write!(
                        out,
                        "C{} {} {} {} {} {}",
                        fmt_num(x1, 2),
                        fmt_num(y1, 2),
                        fmt_num(x2, 2),
                        fmt_num(y2, 2),
                        fmt_num(x, 2),
                        fmt_num(y, 2)
                    )?,
                    PathOp::Z => write!(out, "Z")?,
                }
            }
            let fr = match sh.fill_rule {
                FillRule::EvenOdd => " fill-rule=\"evenodd\"",
                FillRule::NonZero => "",
            };
            writeln!(
                out,
                "\" fill=\"#{:02x}{:02x}{:02x}\"{fr}/>",
                sh.rgb[0], sh.rgb[1], sh.rgb[2]
            )?;
        }
        writeln!(out, "</svg>")?;
        out.flush()?;
    }

    Ok(ExportStats {
        artboard_w: art_w,
        artboard_h: art_h,
        eps_bytes,
    })
}

fn part_path(p: &Path) -> PathBuf {
    let mut os = p.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

/// Atomically writes SVG and EPS via `.part` temporary files and renames on success.
pub fn write_outputs_atomic(
    w: f64,
    h: f64,
    shapes: &[Shape],
    target_mp: f64,
    svg_path: &Path,
    eps_path: &Path,
    creator: &str,
) -> Result<ExportStats> {
    let tmp_svg = part_path(svg_path);
    let tmp_eps = part_path(eps_path);
    let res = (|| -> Result<ExportStats> {
        let stats = write_outputs(w, h, shapes, target_mp, &tmp_svg, &tmp_eps, creator)?;
        fs::rename(&tmp_svg, svg_path)
            .with_context(|| format!("rename {} -> {}", tmp_svg.display(), svg_path.display()))?;
        fs::rename(&tmp_eps, eps_path)
            .with_context(|| format!("rename {} -> {}", tmp_eps.display(), eps_path.display()))?;
        Ok(stats)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_svg);
        let _ = fs::remove_file(&tmp_eps);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::white_rect;

    #[test]
    fn fmt_num_matches_python() {
        assert_eq!(fmt_num(-0.0001, 2), "0");
        assert_eq!(fmt_num(12.500, 3), "12.5");
        assert_eq!(fmt_num(10.0, 2), "10");
        assert_eq!(fmt_num(1.2345, 2), "1.23");
    }

    #[test]
    fn write_outputs_atomic_produces_valid_svg_and_eps() {
        let dir = std::env::temp_dir().join("kvtrace_export_test");
        let _ = fs::remove_dir_all(&dir);
        let svg = dir.join("svg").join("test.svg");
        let eps = dir.join("eps").join("test.eps");
        let shapes = vec![white_rect(1376.0, 768.0)];
        let stats = write_outputs_atomic(
            1376.0,
            768.0,
            &shapes,
            16.0,
            &svg,
            &eps,
            "kvtrace",
        )
        .expect("export");
        assert!(svg.is_file());
        assert!(eps.is_file());
        assert!(!part_path(&svg).exists());
        assert!(!part_path(&eps).exists());
        let mp = (stats.artboard_w * stats.artboard_h) as f64 / 1_000_000.0;
        assert!((15.5..=16.5).contains(&mp), "unexpected MP: {mp}");
        let eps_txt = fs::read_to_string(&eps).unwrap();
        assert!(eps_txt.starts_with("%!PS-Adobe-3.0 EPSF-3.0"));
        assert!(eps_txt.contains("%%Creator: kvtrace"));
        let svg_txt = fs::read_to_string(&svg).unwrap();
        assert!(svg_txt.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg_txt.ends_with("</svg>\n"));
        let _ = fs::remove_dir_all(&dir);
    }
}
