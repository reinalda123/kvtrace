use std::collections::VecDeque;

use anyhow::Result;

use crate::bezier::mask_to_ops;
use crate::options::TraceOptions;
use crate::palette::{apply_white_snap, reduce_labels, reduce_palette};
use crate::region::{RegionMap, prepare_regions_flat};
use crate::snap::{dilate_3x3, snap_shapes};
use crate::shape::{FillRule, Shape, TraceOutput};

fn dilate_ellipse(reg: &[bool], w: usize, h: usize, rad: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let mut dx_max = Vec::with_capacity(rad + 1);
    let r2 = (rad * rad) as f64;
    for dy in 0..=rad {
        let dx = (r2 - (dy * dy) as f64).max(0.0).sqrt().round_ties_even() as usize;
        dx_max.push(dx);
    }

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if !reg[row + x] {
                continue;
            }
            let dy_lo = y.saturating_sub(rad);
            let dy_hi = (y + rad).min(h - 1);
            for ny in dy_lo..=dy_hi {
                let d_y = y.abs_diff(ny);
                let d_x = dx_max[d_y];
                let nx_lo = x.saturating_sub(d_x);
                let nx_hi = (x + d_x).min(w - 1);
                let dst_row = ny * w;
                out[dst_row + nx_lo..=dst_row + nx_hi].fill(true);
            }
        }
    }
    out
}

fn fill_interior_holes_above_rank(
    shape: &mut [bool],
    rankmap_crop: &[u16],
    cw: usize,
    ch: usize,
    rank_v: u16,
) {
    let n = cw * ch;
    let mut vis = vec![false; n];
    let mut q = VecDeque::new();
    let mut comp = Vec::new();

    for start in 0..n {
        if shape[start] || vis[start] {
            continue;
        }
        vis[start] = true;
        q.push_back(start);
        comp.clear();
        let mut touches_border = false;
        let mut min_rank = u16::MAX;

        while let Some(idx) = q.pop_front() {
            comp.push(idx);
            let r = rankmap_crop[idx];
            if r < min_rank {
                min_rank = r;
            }
            let x = idx % cw;
            let y = idx / cw;
            if x == 0 || y == 0 || x + 1 == cw || y + 1 == ch {
                touches_border = true;
            }
            let nbrs = [
                (idx.wrapping_sub(1), x > 0),
                (idx + 1, x + 1 < cw),
                (idx.wrapping_sub(cw), y > 0),
                (idx + cw, y + 1 < ch),
            ];
            for (nidx, ok) in nbrs {
                if ok && !shape[nidx] && !vis[nidx] {
                    vis[nidx] = true;
                    q.push_back(nidx);
                }
            }
        }

        if !touches_border && min_rank > rank_v {
            for &idx in &comp {
                shape[idx] = true;
            }
        }
    }
}

/// Exact 1:1 port of the second half of `kvtrace.trace()` from `RegionMap` to vector `TraceOutput`.
pub fn trace_from_regions(mut map: RegionMap, o: &TraceOptions) -> Result<TraceOutput> {
    if o.palette_labels && o.palette > 0 {
        reduce_labels(&mut map, o);
    }

    let s = map.scale;
    let w_img = map.width;
    let h_img = map.height;
    let wu = w_img * s;
    let hu = h_img * s;
    let bg = map.bg_label;

    let mut snapped = if o.snap > 0.0 {
        snap_shapes(&mut map.labels_3x, wu, hu, bg, &map.active_labels, s, o)
    } else {
        Vec::new()
    };

    let bg_u = bg.max(0) as usize;
    let mut cnt_l = vec![0_usize; bg_u + 1];
    for &v in &map.labels_3x {
        if v >= 0 && (v as usize) <= bg_u {
            cnt_l[v as usize] += 1;
        }
    }

    let mut order: Vec<i32> = map
        .active_labels
        .iter()
        .copied()
        .filter(|&v| v >= 0 && (v as usize) < bg_u && cnt_l[v as usize] > 0)
        .collect();
    order.sort_by(|&a, &b| cnt_l[b as usize].cmp(&cnt_l[a as usize]));

    let mut rank = vec![0_u16; bg_u + 1];
    for (r_idx, &v) in order.iter().enumerate() {
        rank[v as usize] = (r_idx + 1) as u16;
    }
    let rankmap: Vec<u16> = map
        .labels_3x
        .iter()
        .map(|&v| {
            if v >= 0 && (v as usize) <= bg_u {
                rank[v as usize]
            } else {
                0
            }
        })
        .collect();

    let mut boxes: Vec<Option<[usize; 4]>> = vec![None; bg_u + 1];
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let v = map.labels_3x[row + x];
            if v >= 0 && (v as usize) <= bg_u {
                let u = v as usize;
                match &mut boxes[u] {
                    None => boxes[u] = Some([y, y + 1, x, x + 1]),
                    Some(b) => {
                        b[0] = b[0].min(y);
                        b[1] = b[1].max(y + 1);
                        b[2] = b[2].min(x);
                        b[3] = b[3].max(x + 1);
                    }
                }
            }
        }
    }

    let rad = 1_usize.max((o.overlap * s as f64).round_ties_even() as usize);
    let pad = rad + ((4.0 * o.sigma * s as f64).ceil() as usize) + 2;
    let mut shapes: Vec<Shape> = Vec::new();

    for &v in &order {
        let Some([by0, by1, bx0, bx1]) = boxes[v as usize] else {
            continue;
        };
        let x0 = bx0.saturating_sub(pad);
        let y0 = by0.saturating_sub(pad);
        let x1 = (bx1 + pad).min(wu);
        let y1 = (by1 + pad).min(hu);
        let cw = x1 - x0;
        let ch = y1 - y0;
        let rv = rank[v as usize];

        let mut reg = vec![false; cw * ch];
        let mut later = vec![false; cw * ch];
        let mut rk_crop = vec![0_u16; cw * ch];
        for y in y0..y1 {
            let src_row = y * wu;
            let dst_row = (y - y0) * cw;
            for x in x0..x1 {
                let si = src_row + x;
                let di = dst_row + (x - x0);
                reg[di] = map.labels_3x[si] == v;
                let r = rankmap[si];
                rk_crop[di] = r;
                later[di] = r > rv;
            }
        }

        let dil = dilate_ellipse(&reg, cw, ch, rad);
        let mut shape_mask: Vec<bool> = reg
            .iter()
            .zip(dil.iter())
            .zip(later.iter())
            .map(|((&r, &d), &l)| r || (d && l))
            .collect();

        if o.fill_holes {
            fill_interior_holes_above_rank(&mut shape_mask, &rk_crop, cw, ch, rv);
        }

        let cover = if o.hide_tol > o.tol {
            let d3 = dilate_3x3(&reg, cw, ch);
            Some(
                later
                    .iter()
                    .zip(d3.iter())
                    .map(|(&l, &d)| l && !d)
                    .collect::<Vec<bool>>(),
            )
        } else {
            None
        };

        let ops = mask_to_ops(
            &shape_mask,
            cw,
            ch,
            x0,
            y0,
            s,
            o,
            w_img,
            h_img,
            o.sigma,
            cover.as_deref(),
        );
        if !ops.is_empty() {
            shapes.push(Shape {
                rgb: map.colours[v as usize],
                ops,
                fill_rule: FillRule::EvenOdd,
            });
        }
    }

    snapped.sort_by(|a, b| b.area.cmp(&a.area));
    for sn in snapped {
        shapes.push(Shape {
            rgb: map.colours[sn.label as usize],
            ops: sn.ops,
            fill_rule: FillRule::NonZero,
        });
    }

    if o.white_snap > 0.0 && o.white_snap_pre {
        apply_white_snap(&mut shapes, o.white_snap);
    }
    if o.palette > 0 {
        reduce_palette(&mut shapes, w_img, h_img, o);
    }
    if o.white_snap > 0.0 {
        apply_white_snap(&mut shapes, o.white_snap);
    }

    Ok(TraceOutput {
        width: w_img,
        height: h_img,
        has_bg: map.has_bg,
        shapes,
        target_1x: map.f_1x,
    })
}

/// Runs the full 1:1 `flat` path (`prepare_regions_flat` -> `trace_from_regions`) on a `3H x 3W x 3` RGB flat map.
pub fn trace_flat(
    flat_3x: &[u8],
    w: usize,
    h: usize,
    o: &TraceOptions,
) -> Result<TraceOutput> {
    let map = prepare_regions_flat(flat_3x, w, h, o)?;
    trace_from_regions(map, o)
}
