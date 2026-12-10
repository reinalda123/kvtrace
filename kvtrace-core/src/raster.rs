use crate::color::downsample_box;
use crate::shape::{Shape, flatten_ops};

/// Converts float polygons into `shift=4` (`1/16` px) integer polygons with optional `-0.5` offset.
pub fn to_shift4_polys(polys: &[Vec<[f64; 2]>], sub_half: bool) -> Vec<Vec<[i32; 2]>> {
    let off = if sub_half { 0.5_f64 } else { 0.0_f64 };
    polys
        .iter()
        .map(|poly| {
            poly.iter()
                .map(|&[x, y]| {
                    [
                        ((x - off) * 16.0).round_ties_even() as i32,
                        ((y - off) * 16.0).round_ties_even() as i32,
                    ]
                })
                .collect()
        })
        .collect()
}

/// Compute overall Y-pixel span `[y_min_px, y_max_px_excl)` overlapped by `polys` (`shift=4` coords),
/// including boundary `Line2` rows (`round(y)` inclusive).
fn polys_y_bounds(polys: &[Vec<[i32; 2]>]) -> Option<(i32, i32)> {
    let mut ymin = i32::MAX;
    let mut ymax = i32::MIN;
    for poly in polys {
        for &[_, y] in poly {
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    if ymin > ymax {
        return None;
    }
    let y_start = (ymin + 8).div_euclid(16);
    let y_end = (ymax + 8).div_euclid(16) + 1;
    Some((y_start, y_end))
}

#[inline]
fn round_shift4(v: i32) -> i32 {
    (v + 8).div_euclid(16)
}

/// Exact OpenCV `cv2.fillPoly(..., lineType=cv2.LINE_8, shift=4)` scanline + boundary rasterizer
/// over rows `[y_start..y_end)`. Calls `paint_span(y_px, x_start_incl, x_end_excl)` for every span
/// clipped to `0..w`.
fn fill_poly_shift4<F>(
    w: usize,
    y_start: usize,
    y_end: usize,
    polys: &[Vec<[i32; 2]>],
    mut paint_span: F,
) where
    F: FnMut(usize, usize, usize),
{
    if w == 0 || y_start >= y_end || polys.is_empty() {
        return;
    }
    let wi = w as i32;
    let ys_i = y_start as i32;
    let ye_i = y_end as i32;

    // 1. Collect non-horizontal PolyEdges (in integer rounded row space y0_px < y1_px)
    //    and simultaneously draw the 8-connected boundary segments (`Line2`) within [y_start..y_end).
    struct Edge {
        y0: i32,
        y1: i32,
        x0_s4: i64,
        y0_s4: i64,
        dx_s4: i64,
        dy_s4: i64,
    }
    let mut edges: Vec<Edge> = Vec::new();

    for poly in polys {
        let n = poly.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let [x0, y0] = poly[i];
            let [x1, y1] = poly[(i + 1) % n];

            // Boundary `Line2` pass in shift=4.
            let adx = (x1 - x0).abs();
            let ady = (y1 - y0).abs();
            let steps = ((adx.max(ady) + 8) / 16).max(1) as i64;
            let dx = (x1 - x0) as i64;
            let dy = (y1 - y0) as i64;
            for k in 0..=steps {
                let xk = round_shift4((x0 as i64 + (dx * k + steps / 2) / steps) as i32);
                let yk = round_shift4((y0 as i64 + (dy * k + steps / 2) / steps) as i32);
                if yk >= ys_i && yk < ye_i && xk >= 0 && xk < wi {
                    paint_span(yk as usize, xk as usize, xk as usize + 1);
                }
            }

            // Scanline edge pass (`y0_px != y1_px`).
            let y0_px = round_shift4(y0);
            let y1_px = round_shift4(y1);
            if y0_px == y1_px {
                continue;
            }
            if y0_px < y1_px {
                edges.push(Edge {
                    y0: y0_px,
                    y1: y1_px,
                    x0_s4: x0 as i64,
                    y0_s4: y0 as i64,
                    dx_s4: (x1 - x0) as i64,
                    dy_s4: (y1 - y0) as i64,
                });
            } else {
                edges.push(Edge {
                    y0: y1_px,
                    y1: y0_px,
                    x0_s4: x1 as i64,
                    y0_s4: y1 as i64,
                    dx_s4: (x0 - x1) as i64,
                    dy_s4: (y0 - y1) as i64,
                });
            }
        }
    }

    if edges.is_empty() {
        return;
    }

    let mut xs = Vec::<i32>::with_capacity(64);
    for y_px in y_start..y_end {
        let yi = y_px as i32;
        let y_sub = yi as i64 * 16 + 8;
        xs.clear();

        for e in &edges {
            if yi < e.y0 || yi >= e.y1 {
                continue;
            }
            let num = (y_sub - e.y0_s4) * e.dx_s4;
            let x_s4 = e.x0_s4 + (num as f64 / e.dy_s4 as f64).round_ties_even() as i64;
            xs.push(x_s4 as i32);
        }

        if xs.len() < 2 {
            continue;
        }
        xs.sort_unstable();
        for pair in xs.chunks_exact(2) {
            let x_start = round_shift4(pair[0]).max(0);
            let x_end = round_shift4(pair[1]).min(wi - 1);
            if x_start <= x_end {
                paint_span(y_px, x_start as usize, (x_end + 1) as usize);
            }
        }
    }
}

/// Fills a `bool` mask (`h x w`) using `shift=4` fixed-point polygons (used by `_snap_shapes`).
pub fn fill_poly_shift4_mask(mask: &mut [bool], w: usize, h: usize, polys: &[Vec<[i32; 2]>]) {
    assert_eq!(mask.len(), w * h);
    let Some((yb0, yb1)) = polys_y_bounds(polys) else {
        return;
    };
    let y_start = yb0.max(0) as usize;
    let y_end = (yb1.max(0) as usize).min(h);
    fill_poly_shift4(w, y_start, y_end, polys, |y, x0, x1| {
        let row = y * w;
        mask[row + x0..row + x1].fill(true);
    });
}

/// Fills a `u16` buffer (`h x w`) with `val` using `shift=4` fixed-point polygons (used by `_index_map`).
pub fn fill_poly_shift4_u16(
    buf: &mut [u16],
    w: usize,
    h: usize,
    polys: &[Vec<[i32; 2]>],
    val: u16,
) {
    assert_eq!(buf.len(), w * h);
    let Some((yb0, yb1)) = polys_y_bounds(polys) else {
        return;
    };
    let y_start = yb0.max(0) as usize;
    let y_end = (yb1.max(0) as usize).min(h);
    fill_poly_shift4(w, y_start, y_end, polys, |y, x0, x1| {
        let row = y * w;
        buf[row + x0..row + x1].fill(val);
    });
}

/// Paints `rgb` into a supersampled horizontal RGB strip covering `[y_ss_start .. y_ss_start + strip_h_ss)`.
pub fn fill_poly_shift4_rgb_strip(
    strip: &mut [u8],
    w_ss: usize,
    y_ss_start: usize,
    strip_h_ss: usize,
    polys: &[Vec<[i32; 2]>],
    rgb: [u8; 3],
) {
    let Some((yb0, yb1)) = polys_y_bounds(polys) else {
        return;
    };
    let strip_end = y_ss_start + strip_h_ss;
    let y_start = (yb0.max(0) as usize).max(y_ss_start);
    let y_end = (yb1.max(0) as usize).min(strip_end);
    if y_start >= y_end {
        return;
    }
    fill_poly_shift4(w_ss, y_start, y_end, polys, |y, x0, x1| {
        let row = (y - y_ss_start) * w_ss * 3;
        for x in x0..x1 {
            let p = row + x * 3;
            strip[p] = rgb[0];
            strip[p + 1] = rgb[1];
            strip[p + 2] = rgb[2];
        }
    });
}

/// Strip-based supersampled rasterizer matching `vectorize.render_shapes(w, h, shapes, ss=6)`.
/// Uses a bounded horizontal strip buffer to keep Peak RAM low on high-resolution images.
pub fn render_shapes(w: usize, h: usize, shapes: &[Shape], ss: usize) -> Vec<u8> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let ss = ss.max(1);
    let w_ss = w * ss;

    struct PreShape {
        rgb: [u8; 3],
        polys: Vec<Vec<[i32; 2]>>,
        y0: usize,
        y1: usize,
    }

    let h_ss = h * ss;
    let mut prepared = Vec::with_capacity(shapes.len());
    for s in shapes {
        let flat = flatten_ops(&s.ops, ss as f64, 8);
        if flat.is_empty() {
            continue;
        }
        let polys = to_shift4_polys(&flat, true);
        let Some((yb0, yb1)) = polys_y_bounds(&polys) else {
            continue;
        };
        let y0 = yb0.max(0) as usize;
        let y1 = (yb1.max(0) as usize).min(h_ss);
        if y0 < y1 {
            prepared.push(PreShape {
                rgb: s.rgb,
                polys,
                y0,
                y1,
            });
        }
    }

    const STRIP_OUT_ROWS: usize = 64;
    let max_strip_ss = STRIP_OUT_ROWS.min(h) * ss;
    let mut strip = vec![255_u8; max_strip_ss * w_ss * 3];
    let mut out = vec![255_u8; h * w * 3];

    for oy0 in (0..h).step_by(STRIP_OUT_ROWS) {
        let oy1 = (oy0 + STRIP_OUT_ROWS).min(h);
        let oh = oy1 - oy0;
        let y_ss_start = oy0 * ss;
        let y_ss_end = oy1 * ss;
        let strip_h_ss = y_ss_end - y_ss_start;
        let strip_slice = &mut strip[..strip_h_ss * w_ss * 3];
        strip_slice.fill(255);

        for ps in &prepared {
            if ps.y1 <= y_ss_start || ps.y0 >= y_ss_end {
                continue;
            }
            fill_poly_shift4_rgb_strip(strip_slice, w_ss, y_ss_start, strip_h_ss, &ps.polys, ps.rgb);
        }

        let down = downsample_box(strip_slice, w, oh, ss);
        let dst_start = oy0 * w * 3;
        let dst_end = oy1 * w * 3;
        out[dst_start..dst_end].copy_from_slice(&down);
    }

    out
}

/// Exact port of `engine._score(src, img)`:
/// `mean_abs_channel_diff + pct_pixels_with_max_channel_diff_gt_40`.
pub fn score_rendered(src_rgb: &[u8], rendered_rgb: &[u8]) -> f64 {
    assert_eq!(src_rgb.len(), rendered_rgb.len());
    if src_rgb.is_empty() {
        return 0.0;
    }
    let n_pix = src_rgb.len() / 3;
    let mut sum_abs = 0_u64;
    let mut bad_pix = 0_u64;

    for i in 0..n_pix {
        let p = i * 3;
        let d0 = src_rgb[p].abs_diff(rendered_rgb[p]);
        let d1 = src_rgb[p + 1].abs_diff(rendered_rgb[p + 1]);
        let d2 = src_rgb[p + 2].abs_diff(rendered_rgb[p + 2]);
        sum_abs += d0 as u64 + d1 as u64 + d2 as u64;
        if d0.max(d1).max(d2) > 40 {
            bad_pix += 1;
        }
    }

    let mean_abs = sum_abs as f64 / (n_pix as f64 * 3.0);
    let bad_pct = (bad_pix as f64 / n_pix as f64) * 100.0;
    mean_abs + bad_pct
}

/// Exact port of `vectorize.trace_score(src, w, h, shapes)` using `ss = 6`.
pub fn trace_score(src_rgb: &[u8], w: usize, h: usize, shapes: &[Shape]) -> f64 {
    let rendered = render_shapes(w, h, shapes, 6);
    score_rendered(src_rgb, &rendered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::white_rect;

    #[test]
    fn white_rect_and_adjacent_shapes_render_with_zero_gap() {
        let w = 20;
        let h = 10;
        let left = Shape {
            rgb: [200, 30, 30],
            ops: vec![
                crate::shape::PathOp::M(0.0, 0.0),
                crate::shape::PathOp::L(10.0, 0.0),
                crate::shape::PathOp::L(10.0, 10.0),
                crate::shape::PathOp::L(0.0, 10.0),
                crate::shape::PathOp::Z,
            ],
            fill_rule: crate::shape::FillRule::EvenOdd,
        };
        let right = Shape {
            rgb: [20, 40, 210],
            ops: vec![
                crate::shape::PathOp::M(10.0, 0.0),
                crate::shape::PathOp::L(20.0, 0.0),
                crate::shape::PathOp::L(20.0, 10.0),
                crate::shape::PathOp::L(10.0, 10.0),
                crate::shape::PathOp::Z,
            ],
            fill_rule: crate::shape::FillRule::EvenOdd,
        };
        let shapes = vec![white_rect(w as f64, h as f64), left, right];
        let img = render_shapes(w, h, &shapes, 6);
        assert_eq!(img.len(), w * h * 3);
        for y in 0..h {
            for x in 0..10 {
                let p = (y * w + x) * 3;
                assert_eq!(&img[p..p + 3], &[200, 30, 30], "gap/mismatch at ({x},{y})");
            }
            for x in 10..20 {
                let p = (y * w + x) * 3;
                assert_eq!(&img[p..p + 3], &[20, 40, 210], "gap/mismatch at ({x},{y})");
            }
        }
        assert_eq!(score_rendered(&img, &img), 0.0);
    }

    #[test]
    fn shift4_mask_matches_opencv_snapped_square_area() {
        let poly = vec![vec![
            [(19.0 * 16.0_f64).round_ties_even() as i32, (19.92849 * 16.0_f64).round_ties_even() as i32],
            [(9.07151 * 16.0_f64).round_ties_even() as i32, (19.0 * 16.0_f64).round_ties_even() as i32],
            [(10.0 * 16.0_f64).round_ties_even() as i32, (9.07151 * 16.0_f64).round_ties_even() as i32],
            [(19.92849 * 16.0_f64).round_ties_even() as i32, (10.0 * 16.0_f64).round_ties_even() as i32],
        ]];
        let mut mask = vec![false; 30 * 30];
        fill_poly_shift4_mask(&mut mask, 30, 30, &poly);
        let cnt = mask.iter().filter(|&&b| b).count();
        assert!((118..=126).contains(&cnt), "expected ~122 px like OpenCV, got {cnt}");
    }
}
