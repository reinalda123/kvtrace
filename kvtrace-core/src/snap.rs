use std::collections::{HashMap, VecDeque};

use crate::contour::{gaussian_blur_f32, marching_squares_05_padded};
use crate::dt::chamfer_dist_l2_3x3;
use crate::options::TraceOptions;
use crate::raster::fill_poly_shift4_mask;
use crate::shape::PathOp;

#[derive(Debug, Clone)]
pub struct SnappedShape {
    pub label: i32,
    pub area: usize,
    pub ops: Vec<PathOp>,
}

fn erode_3x3_border_true(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut all = true;
            'outer: for dy in -1_isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let row = ny as usize * w;
                for dx in -1_isize..=1 {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= w as isize {
                        continue;
                    }
                    if !mask[row + nx as usize] {
                        all = false;
                        break 'outer;
                    }
                }
            }
            out[y * w + x] = all;
        }
    }
    out
}

pub fn dilate_3x3(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    out[row + nx] = true;
                }
            }
        }
    }
    out
}

fn has_interior_holes_4(comp: &[bool], w: usize, h: usize) -> bool {
    let mut vis = vec![false; w * h];
    let mut q = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            if (x == 0 || y == 0 || x + 1 == w || y + 1 == h) && !comp[y * w + x] {
                let idx = y * w + x;
                if !vis[idx] {
                    vis[idx] = true;
                    q.push_back(idx);
                }
            }
        }
    }
    while let Some(idx) = q.pop_front() {
        let x = idx % w;
        let y = idx / w;
        let nbrs = [
            (idx.wrapping_sub(1), x > 0),
            (idx + 1, x + 1 < w),
            (idx.wrapping_sub(w), y > 0),
            (idx + w, y + 1 < h),
        ];
        for (nidx, ok) in nbrs {
            if ok && !comp[nidx] && !vis[nidx] {
                vis[nidx] = true;
                q.push_back(nidx);
            }
        }
    }
    for i in 0..(w * h) {
        if !comp[i] && !vis[i] {
            return true;
        }
    }
    false
}

fn outline_dev(m: &[bool], comp: &[bool], w: usize, h: usize) -> f64 {
    let em = erode_3x3_border_true(m, w, h);
    let ec = erode_3x3_border_true(comp, w, h);
    let bm: Vec<bool> = m.iter().zip(em.iter()).map(|(&a, &b)| a && !b).collect();
    let bc: Vec<bool> = comp.iter().zip(ec.iter()).map(|(&a, &b)| a && !b).collect();
    if !bm.iter().any(|&v| v) || !bc.iter().any(|&v| v) {
        return 1.0e9;
    }
    let not_bm: Vec<bool> = bm.iter().map(|&v| !v).collect();
    let not_bc: Vec<bool> = bc.iter().map(|&v| !v).collect();
    let dm = chamfer_dist_l2_3x3(&not_bm, w, h);
    let dc = chamfer_dist_l2_3x3(&not_bc, w, h);
    let mut best = 0.0_f32;
    for i in 0..(w * h) {
        if bc[i] && dm[i] > best {
            best = dm[i];
        }
        if bm[i] && dc[i] > best {
            best = dc[i];
        }
    }
    best as f64
}

#[inline]
fn point_seg_dist2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-18 {
        let px = p[0] - a[0];
        let py = p[1] - a[1];
        px * px + py * py
    } else {
        let cross = (p[0] - a[0]) * dy - (p[1] - a[1]) * dx;
        (cross * cross) / len2
    }
}

fn rdp_open(pts: &[[f64; 2]], eps2: f64, keep: &mut [bool], i0: usize, i1: usize) {
    if i1 <= i0 + 1 {
        return;
    }
    let a = pts[i0];
    let b = pts[i1];
    let mut max_d2 = -1.0_f64;
    let mut max_i = i0;
    for i in (i0 + 1)..i1 {
        let d2 = point_seg_dist2(pts[i], a, b);
        if d2 > max_d2 {
            max_d2 = d2;
            max_i = i;
        }
    }
    if max_d2 > eps2 {
        keep[max_i] = true;
        rdp_open(pts, eps2, keep, i0, max_i);
        rdp_open(pts, eps2, keep, max_i, i1);
    }
}

/// Closed Ramer-Douglas-Peucker polygon simplification matching `cv2.approxPolyDP(..., eps, True)`.
pub fn approx_poly_dp_closed(pts_in: &[[f32; 2]], eps: f64) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> = pts_in.iter().map(|&[x, y]| [x as f64, y as f64]).collect();
    if pts.len() >= 2 {
        let f = pts[0];
        let l = pts[pts.len() - 1];
        if (f[0] - l[0]).hypot(f[1] - l[1]) < 1e-5 {
            pts.pop();
        }
    }
    let n = pts.len();
    if n < 3 {
        return pts;
    }

    // Find two well-separated anchor points (3-pass farthest-point search).
    let mut p0 = 0_usize;
    for _ in 0..3 {
        let mut best_d2 = -1.0_f64;
        let mut best_i = p0;
        let a = pts[p0];
        for (i, &b) in pts.iter().enumerate() {
            let d2 = (b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2);
            if d2 > best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        p0 = best_i;
    }
    let mut p1 = p0;
    {
        let mut best_d2 = -1.0_f64;
        let a = pts[p0];
        for (i, &b) in pts.iter().enumerate() {
            let d2 = (b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2);
            if d2 > best_d2 {
                best_d2 = d2;
                p1 = i;
            }
        }
    }
    if p0 == p1 {
        return vec![pts[0]];
    }
    let (s1, s2) = if p0 < p1 { (p0, p1) } else { (p1, p0) };

    let eps2 = eps * eps;
    let mut arc1 = Vec::with_capacity(s2 - s1 + 1);
    arc1.extend_from_slice(&pts[s1..=s2]);
    let mut keep1 = vec![false; arc1.len()];
    keep1[0] = true;
    keep1[arc1.len() - 1] = true;
    rdp_open(&arc1, eps2, &mut keep1, 0, arc1.len() - 1);

    let mut arc2 = Vec::with_capacity(n - s2 + s1 + 1);
    arc2.extend_from_slice(&pts[s2..]);
    arc2.extend_from_slice(&pts[..=s1]);
    let mut keep2 = vec![false; arc2.len()];
    keep2[0] = true;
    keep2[arc2.len() - 1] = true;
    rdp_open(&arc2, eps2, &mut keep2, 0, arc2.len() - 1);

    let mut out = Vec::new();
    for (i, &k) in keep1.iter().enumerate().take(arc1.len() - 1) {
        if k {
            out.push(arc1[i]);
        }
    }
    for (i, &k) in keep2.iter().enumerate().take(arc2.len() - 1) {
        if k {
            out.push(arc2[i]);
        }
    }

    // Prune collinear anchor points across the join points.
    let mut changed = true;
    while changed && out.len() > 3 {
        changed = false;
        let m = out.len();
        for i in 0..m {
            let prev = out[(i + m - 1) % m];
            let next = out[(i + 1) % m];
            if point_seg_dist2(out[i], prev, next) <= eps2 {
                out.remove(i);
                changed = true;
                break;
            }
        }
    }
    out
}

fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..N {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for c in col..N {
            a[col][c] *= inv;
        }
        b[col] *= inv;
        for r in 0..N {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f != 0.0 {
                for c in col..N {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    Some(b)
}

/// Least-squares conic ellipse fit matching OpenCV `cv2.fitEllipse` (`fitEllipseNoDirect`).
/// Returns `Some((ecx, ecy, ea, eb, angle_deg))` where `ea, eb` are full axis diameters.
pub fn fit_ellipse(pts_in: &[[f32; 2]]) -> Option<(f64, f64, f64, f64, f64)> {
    let mut n = pts_in.len();
    if n >= 2 {
        let f = pts_in[0];
        let l = pts_in[n - 1];
        if (f[0] - l[0]).hypot(f[1] - l[1]) < 1e-5 {
            n -= 1;
        }
    }
    if n < 5 {
        return None;
    }

    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for p in &pts_in[..n] {
        mx += p[0] as f64;
        my += p[1] as f64;
    }
    mx /= n as f64;
    my /= n as f64;

    let mut ata = [[0.0_f64; 5]; 5];
    let mut atb = [0.0_f64; 5];
    for p in &pts_in[..n] {
        let x = p[0] as f64 - mx;
        let y = p[1] as f64 - my;
        let row = [x * x, x * y, y * y, x, y];
        for r in 0..5 {
            atb[r] += row[r];
            for c in 0..5 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    let coef = solve_linear(ata, atb)?;
    let (a, b, c, d, e) = (coef[0], coef[1], coef[2], coef[3], coef[4]);
    if 4.0 * a * c - b * b <= 1e-12 {
        return None;
    }

    // Center in shifted coords: [2a, b; b, 2c] [cx; cy] = [-d; -e]
    let cen = solve_linear([[2.0 * a, b], [b, 2.0 * c]], [-d, -e])?;
    let (cx_s, cy_s) = (cen[0], cen[1]);
    let ecx = mx + cx_s;
    let ecy = my + cy_s;

    // Re-solve centered quadratic A'(x-ecx)^2 + B'(x-ecx)(y-ecy) + C'(y-ecy)^2 = 1.
    let mut q_ata = [[0.0_f64; 3]; 3];
    let mut q_atb = [0.0_f64; 3];
    for p in &pts_in[..n] {
        let dx = p[0] as f64 - ecx;
        let dy = p[1] as f64 - ecy;
        let row = [dx * dx, dx * dy, dy * dy];
        for r in 0..3 {
            q_atb[r] += row[r];
            for col in 0..3 {
                q_ata[r][col] += row[r] * row[col];
            }
        }
    }
    let q = solve_linear(q_ata, q_atb)?;
    let (ap, bp, cp) = (q[0], q[1], q[2]);
    let theta = 0.5 * bp.atan2(ap - cp);
    let ct = theta.cos();
    let st = theta.sin();
    let l1 = ap * ct * ct + bp * ct * st + cp * st * st;
    let l2 = ap * st * st - bp * ct * st + cp * ct * ct;
    if l1 <= 1e-12 || l2 <= 1e-12 {
        return None;
    }
    let ea = 2.0 / l1.sqrt();
    let eb = 2.0 / l2.sqrt();
    Some((ecx, ecy, ea, eb, theta.to_degrees()))
}

fn ellipse_poly_shift4(ecx: f64, ecy: f64, ra: f64, rb: f64, ang_deg: f64) -> Vec<[i32; 2]> {
    const N: usize = 64;
    let th = ang_deg.to_radians();
    let ct = th.cos();
    let st = th.sin();
    let mut poly = Vec::with_capacity(N);
    for i in 0..N {
        let phi = (i as f64) * std::f64::consts::TAU / (N as f64);
        let lx = ra * phi.cos();
        let ly = rb * phi.sin();
        let px = ecx + lx * ct - ly * st;
        let py = ecy + lx * st + ly * ct;
        poly.push([
            (px * 16.0).round_ties_even() as i32,
            (py * 16.0).round_ties_even() as i32,
        ]);
    }
    poly
}

/// Exact 1:1 port of `_snap_shapes` in `src/kvtrace.py`.
///
/// Updates `lbl` in place (replacing snapped components with their surrounding region label)
/// while reading neighbors from the original unmodified `lbl` snapshot, and returns the
/// snapped `nonzero` shapes.
pub fn snap_shapes(
    lbl: &mut [i32],
    wu: usize,
    hu: usize,
    bg_label: i32,
    active_labels: &[i32],
    s: usize,
    o: &TraceOptions,
) -> Vec<SnappedShape> {
    let n_pix = wu * hu;
    let orig = lbl.to_vec();
    let max_lbl = bg_label.max(0) as usize;
    let mut boxes: Vec<Option<[usize; 4]>> = vec![None; max_lbl + 1];
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let v = orig[row + x];
            if v >= 0 && (v as usize) <= max_lbl {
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

    let pad = 3 * s;
    let ss = (s * s) as f64;
    let lo_a = o.snap_min * ss;
    let hi_a = o.snap_max * ss;
    let mut res = Vec::new();
    let mut queue = VecDeque::new();

    for &v in active_labels {
        if v < 0 || (v as usize) > max_lbl {
            continue;
        }
        let Some([by0, by1, bx0, bx1]) = boxes[v as usize] else {
            continue;
        };
        let ey0 = by0.saturating_sub(pad);
        let ey1 = (by1 + pad).min(hu);
        let ex0 = bx0.saturating_sub(pad);
        let ex1 = (bx1 + pad).min(wu);
        let ew = ex1 - ex0;
        let eh = ey1 - ey0;

        let mut cc = vec![0_u32; ew * eh];
        struct CompInfo {
            id: u32,
            area: usize,
            x0: usize,
            y0: usize,
            x1: usize,
            y1: usize,
        }
        let mut comps = Vec::new();
        for ly in 0..eh {
            for lx in 0..ew {
                let lidx = ly * ew + lx;
                if cc[lidx] != 0 || orig[(ey0 + ly) * wu + (ex0 + lx)] != v {
                    continue;
                }
                let cid = (comps.len() + 1) as u32;
                cc[lidx] = cid;
                queue.push_back((lx, ly));
                let mut area = 0_usize;
                let mut cx0 = ex0 + lx;
                let mut cy0 = ey0 + ly;
                let mut cx1 = cx0 + 1;
                let mut cy1 = cy0 + 1;
                while let Some((px, py)) = queue.pop_front() {
                    area += 1;
                    let gx = ex0 + px;
                    let gy = ey0 + py;
                    cx0 = cx0.min(gx);
                    cy0 = cy0.min(gy);
                    cx1 = cx1.max(gx + 1);
                    cy1 = cy1.max(gy + 1);
                    if px > 0 {
                        let ni = py * ew + (px - 1);
                        if cc[ni] == 0 && orig[gy * wu + (gx - 1)] == v {
                            cc[ni] = cid;
                            queue.push_back((px - 1, py));
                        }
                    }
                    if px + 1 < ew {
                        let ni = py * ew + (px + 1);
                        if cc[ni] == 0 && orig[gy * wu + (gx + 1)] == v {
                            cc[ni] = cid;
                            queue.push_back((px + 1, py));
                        }
                    }
                    if py > 0 {
                        let ni = (py - 1) * ew + px;
                        if cc[ni] == 0 && orig[(gy - 1) * wu + gx] == v {
                            cc[ni] = cid;
                            queue.push_back((px, py - 1));
                        }
                    }
                    if py + 1 < eh {
                        let ni = (py + 1) * ew + px;
                        if cc[ni] == 0 && orig[(gy + 1) * wu + gx] == v {
                            cc[ni] = cid;
                            queue.push_back((px, py + 1));
                        }
                    }
                }
                comps.push(CompInfo {
                    id: cid,
                    area,
                    x0: cx0,
                    y0: cy0,
                    x1: cx1,
                    y1: cy1,
                });
            }
        }

        for c in comps {
            let af = c.area as f64;
            if af < lo_a || af > hi_a {
                continue;
            }
            if c.x0 == 0 || c.y0 == 0 || c.x1 >= wu || c.y1 >= hu {
                continue;
            }
            let cw_box = c.x1 - c.x0;
            let ch_box = c.y1 - c.y0;
            if o.snap_fast
                && (af < 0.4 * (cw_box * ch_box) as f64
                    || cw_box.max(ch_box) > 4 * cw_box.min(ch_box))
            {
                continue;
            }

            let x0 = c.x0.saturating_sub(pad);
            let y0 = c.y0.saturating_sub(pad);
            let x1 = (c.x1 + pad).min(wu);
            let y1 = (c.y1 + pad).min(hu);
            let lw = x1 - x0;
            let lh = y1 - y0;

            let mut comp = vec![false; lw * lh];
            let mut lc = vec![0_i32; lw * lh];
            for gy in y0..y1 {
                let row_l = (gy - y0) * lw;
                let row_e = (gy - ey0) * ew;
                let row_o = gy * wu;
                for gx in x0..x1 {
                    let lidx = row_l + (gx - x0);
                    comp[lidx] = cc[row_e + (gx - ex0)] == c.id;
                    lc[lidx] = orig[row_o + gx];
                }
            }

            if has_interior_holes_4(&comp, lw, lh) {
                continue;
            }

            let dil = dilate_3x3(&comp, lw, lh);
            let mut ring_counts: HashMap<i32, usize> = HashMap::new();
            let mut ring_total = 0_usize;
            for i in 0..(lw * lh) {
                if dil[i] && !comp[i] {
                    *ring_counts.entry(lc[i]).or_insert(0) += 1;
                    ring_total += 1;
                }
            }
            if ring_total == 0 {
                continue;
            }
            let (&cont, &max_cnt) = ring_counts
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
                .unwrap();
            if (max_cnt as f64) < 0.85 * (ring_total as f64) {
                continue;
            }

            let fl_in: Vec<f32> = comp.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            let fl = gaussian_blur_f32(&fl_in, lw, lh, o.sigma.max(0.3) * s as f64);
            let cs = marching_squares_05_padded(&fl, lw, lh);
            if cs.len() != 1 || cs[0].len() < 8 {
                continue;
            }
            let p_pts: Vec<[f32; 2]> = cs[0]
                .iter()
                .map(|&[r, col]| [col - 1.0, r - 1.0])
                .collect();

            enum Cand {
                Poly {
                    iou: f64,
                    poly: Vec<[f64; 2]>,
                    m: Vec<bool>,
                },
                Ellipse {
                    geom: (f64, f64, f64, f64, f64),
                    m: Vec<bool>,
                },
            }
            let mut poly_cands: Vec<Cand> = Vec::new();
            let sf = s as f64;

            for eps in [0.5 * sf, 0.8 * sf, 1.2 * sf, 1.6 * sf] {
                let poly = approx_poly_dp_closed(&p_pts, eps);
                if !(3..=o.snap_vmax).contains(&poly.len()) {
                    continue;
                }
                let poly16: Vec<[i32; 2]> = poly
                    .iter()
                    .map(|&[px, py]| {
                        [
                            (px * 16.0).round_ties_even() as i32,
                            (py * 16.0).round_ties_even() as i32,
                        ]
                    })
                    .collect();
                let mut m = vec![false; lw * lh];
                fill_poly_shift4_mask(&mut m, lw, lh, &[poly16]);
                let mut inter = 0_usize;
                let mut uni = 0_usize;
                for i in 0..(lw * lh) {
                    if m[i] && comp[i] {
                        inter += 1;
                    }
                    if m[i] || comp[i] {
                        uni += 1;
                    }
                }
                let iou = inter as f64 / uni.max(1) as f64;
                if iou >= o.snap && outline_dev(&m, &comp, lw, lh) <= o.snap_pdev * sf {
                    poly_cands.push(Cand::Poly { iou, poly, m });
                }
            }

            let best = if !poly_cands.is_empty() {
                poly_cands.sort_by(|a, b| {
                    let ia = match a {
                        Cand::Poly { iou, .. } => *iou,
                        _ => 0.0,
                    };
                    let ib = match b {
                        Cand::Poly { iou, .. } => *iou,
                        _ => 0.0,
                    };
                    ib.partial_cmp(&ia).unwrap_or(std::cmp::Ordering::Equal)
                });
                poly_cands.into_iter().next()
            } else if let Some((ecx, ecy, ea, eb, eang)) = fit_ellipse(&p_pts) {
                if ea > 1.0 && eb > 1.0 {
                    let epoly = ellipse_poly_shift4(ecx, ecy, ea / 2.0, eb / 2.0, eang);
                    let mut m = vec![false; lw * lh];
                    fill_poly_shift4_mask(&mut m, lw, lh, &[epoly]);
                    let mut inter = 0_usize;
                    let mut uni = 0_usize;
                    for i in 0..(lw * lh) {
                        if m[i] && comp[i] {
                            inter += 1;
                        }
                        if m[i] || comp[i] {
                            uni += 1;
                        }
                    }
                    let iou = inter as f64 / uni.max(1) as f64;
                    let lim = o.snap_dev * sf;
                    if iou >= o.snap && outline_dev(&m, &comp, lw, lh) <= lim {
                        Some(Cand::Ellipse {
                            geom: (ecx, ecy, ea / 2.0, eb / 2.0, eang),
                            m,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let Some(chosen) = best else {
                continue;
            };
            let m_ref = match &chosen {
                Cand::Poly { m, .. } | Cand::Ellipse { m, .. } => m,
            };
            let mut spill = 0_usize;
            for i in 0..(lw * lh) {
                if m_ref[i] && !comp[i] && lc[i] != cont {
                    spill += 1;
                }
            }
            if (spill as f64) > 0.02 * af {
                continue;
            }

            let to_src = |px: f64, py: f64| -> (f64, f64) {
                ((px + x0 as f64 + 0.5) / sf, (py + y0 as f64 + 0.5) / sf)
            };

            let ops = match chosen {
                Cand::Poly { poly, .. } => {
                    let mut ops = Vec::with_capacity(poly.len() + 1);
                    let (sx, sy) = to_src(poly[0][0], poly[0][1]);
                    ops.push(PathOp::M(sx, sy));
                    for &[px, py] in &poly[1..] {
                        let (lx, ly) = to_src(px, py);
                        ops.push(PathOp::L(lx, ly));
                    }
                    ops.push(PathOp::Z);
                    ops
                }
                Cand::Ellipse {
                    geom: (cx, cy, ra, rb, ang),
                    ..
                } => {
                    let th = ang.to_radians();
                    let ux = th.cos() * ra;
                    let uy = th.sin() * ra;
                    let vx = -th.sin() * rb;
                    let vy = th.cos() * rb;
                    let kq = 0.5522847498_f64;
                    let q = [
                        (cx + ux, cy + uy),
                        (cx + vx, cy + vy),
                        (cx - ux, cy - uy),
                        (cx - vx, cy - vy),
                    ];
                    let tg = [(vx, vy), (-ux, -uy), (-vx, -vy), (ux, uy)];
                    let mut ops = Vec::with_capacity(6);
                    let (mx, my) = to_src(q[0].0, q[0].1);
                    ops.push(PathOp::M(mx, my));
                    for e in 0..4 {
                        let p0 = q[e];
                        let p1 = q[(e + 1) % 4];
                        let (c1x, c1y) = to_src(p0.0 + kq * tg[e].0, p0.1 + kq * tg[e].1);
                        let (c2x, c2y) = to_src(
                            p1.0 - kq * tg[(e + 1) % 4].0,
                            p1.1 - kq * tg[(e + 1) % 4].1,
                        );
                        let (ex, ey) = to_src(p1.0, p1.1);
                        ops.push(PathOp::C(c1x, c1y, c2x, c2y, ex, ey));
                    }
                    ops.push(PathOp::Z);
                    ops
                }
            };

            for gy in y0..y1 {
                let row_l = (gy - y0) * lw;
                let row_o = gy * wu;
                for gx in x0..x1 {
                    if comp[row_l + (gx - x0)] {
                        lbl[row_o + gx] = cont;
                    }
                }
            }
            res.push(SnappedShape {
                label: v,
                area: c.area,
                ops,
            });
        }
    }

    let _ = n_pix;
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snap_shapes_snaps_small_square_to_nonzero_polygon() {
        let wu = 48;
        let hu = 48;
        let s = 3;
        // Background label 1, small square label 0 of size 12x12 (144 px = 16 source px).
        let mut lbl = vec![1_i32; wu * hu];
        for y in 18..30 {
            for x in 18..30 {
                lbl[y * wu + x] = 0;
            }
        }
        let opts = TraceOptions::clean_ai();
        let snapped = snap_shapes(&mut lbl, wu, hu, 1, &[0], s, &opts);
        assert_eq!(snapped.len(), 1, "expected the square island to snap");
        assert!(lbl.iter().all(|&v| v == 1), "snapped island must be filled with bg label");
        let l_cnt = snapped[0]
            .ops
            .iter()
            .filter(|op| matches!(op, PathOp::L(_, _)))
            .count();
        assert_eq!(l_cnt, 3, "square polygon should have M + 3 L + Z = 4 vertices");
    }

    #[test]
    fn snap_shapes_snaps_small_circle_to_ellipse() {
        let wu = 60;
        let hu = 60;
        let s = 3;
        // Circle of radius 7.5 (diameter 15 -> area ~176 px = ~19.5 source px).
        let mut lbl = vec![1_i32; wu * hu];
        for y in 0..hu {
            for x in 0..wu {
                let dx = x as f64 - 30.0;
                let dy = y as f64 - 30.0;
                if dx * dx + dy * dy <= 7.5 * 7.5 {
                    lbl[y * wu + x] = 0;
                }
            }
        }
        let opts = TraceOptions::clean_ai();
        let snapped = snap_shapes(&mut lbl, wu, hu, 1, &[0], s, &opts);
        assert_eq!(snapped.len(), 1, "expected circle island to snap");
        let c_cnt = snapped[0]
            .ops
            .iter()
            .filter(|op| matches!(op, PathOp::C(_, _, _, _, _, _)))
            .count();
        assert_eq!(c_cnt, 4, "ellipse should emit 4 cubic Bezier segments");
    }
}
