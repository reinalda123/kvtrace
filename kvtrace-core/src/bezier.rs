use crate::contour::{
    gaussian_blur_f32, gaussian_filter1d_pts, marching_squares_05_padded, minimum_filter1d_wrap_bool,
};
use crate::options::TraceOptions;
use crate::shape::PathOp;

pub type Cubic = [[f64; 2]; 4];

#[derive(Debug, Clone, Copy)]
pub struct FitConfig {
    pub err_max: f64,
    pub tan_k: usize,
    pub reparam: usize,
}

impl From<&TraceOptions> for FitConfig {
    fn from(o: &TraceOptions) -> Self {
        Self {
            err_max: o.err_max,
            tan_k: o.tan_k,
            reparam: o.reparam,
        }
    }
}

#[inline]
fn unit(v: [f64; 2]) -> [f64; 2] {
    let n = v[0].hypot(v[1]);
    if n > 1e-12 {
        [v[0] / n, v[1] / n]
    } else {
        [1.0, 0.0]
    }
}

#[inline]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn add2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn mul2(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

#[inline]
fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn norm2(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}

#[inline]
fn eval_bez(b: &Cubic, u: f64) -> [f64; 2] {
    let mt = 1.0 - u;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * u;
    let b2 = 3.0 * mt * u * u;
    let b3 = u * u * u;
    [
        b0 * b[0][0] + b1 * b[1][0] + b2 * b[2][0] + b3 * b[3][0],
        b0 * b[0][1] + b1 * b[1][1] + b2 * b[2][1] + b3 * b[3][1],
    ]
}

fn chord_params(p: &[[f64; 2]]) -> Vec<f64> {
    let n = p.len();
    let mut d = Vec::with_capacity(n);
    d.push(0.0_f64);
    let mut acc = 0.0_f64;
    for i in 1..n {
        acc += norm2(sub2(p[i], p[i - 1]));
        d.push(acc);
    }
    if acc > 0.0 {
        for v in &mut d {
            *v /= acc;
        }
    } else if n > 1 {
        let denom = (n - 1) as f64;
        for (i, v) in d.iter_mut().enumerate() {
            *v = i as f64 / denom;
        }
    }
    d
}

fn gen_bezier(p: &[[f64; 2]], u: &[f64], t1: [f64; 2], t2: [f64; 2]) -> Cubic {
    let b0 = p[0];
    let b3 = p[p.len() - 1];
    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c11 = 0.0_f64;
    let mut x0 = 0.0_f64;
    let mut x1 = 0.0_f64;

    for (&pt, &ui) in p.iter().zip(u.iter()) {
        let mt = 1.0 - ui;
        let bb0 = mt * mt * mt;
        let bb1 = 3.0 * mt * mt * ui;
        let bb2 = 3.0 * mt * ui * ui;
        let bb3 = ui * ui * ui;

        let a1x = bb1 * t1[0];
        let a1y = bb1 * t1[1];
        let a2x = bb2 * t2[0];
        let a2y = bb2 * t2[1];

        c00 += a1x * a1x + a1y * a1y;
        c01 += a1x * a2x + a1y * a2y;
        c11 += a2x * a2x + a2y * a2y;

        let k0 = bb0 + bb1;
        let k3 = bb2 + bb3;
        let tmpx = pt[0] - (k0 * b0[0] + k3 * b3[0]);
        let tmpy = pt[1] - (k0 * b0[1] + k3 * b3[1]);

        x0 += a1x * tmpx + a1y * tmpy;
        x1 += a2x * tmpx + a2y * tmpy;
    }

    let det = c00 * c11 - c01 * c01;
    let seg = norm2(sub2(b3, b0));
    let (mut a1, mut a2) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (seg / 3.0, seg / 3.0)
    };
    let eps = 1e-6 * seg;
    if a1 < eps || a2 < eps || a1 > 4.0 * seg + 1.0 || a2 > 4.0 * seg + 1.0 {
        a1 = seg / 3.0;
        a2 = seg / 3.0;
    }
    [b0, add2(b0, mul2(t1, a1)), add2(b3, mul2(t2, a2)), b3]
}

fn reparam(p: &[[f64; 2]], u: &[f64], b: &Cubic) -> Vec<f64> {
    let d1_0 = mul2(sub2(b[1], b[0]), 3.0);
    let d1_1 = mul2(sub2(b[2], b[1]), 3.0);
    let d1_2 = mul2(sub2(b[3], b[2]), 3.0);

    let d2_0 = mul2(add2(sub2(b[2], mul2(b[1], 2.0)), b[0]), 6.0);
    let d2_1 = mul2(add2(sub2(b[3], mul2(b[2], 2.0)), b[1]), 6.0);

    let mut out = Vec::with_capacity(u.len());
    for (&pt, &ui) in p.iter().zip(u.iter()) {
        let q = eval_bez(b, ui);
        let mt = 1.0 - ui;
        let q1x = mt * mt * d1_0[0] + 2.0 * mt * ui * d1_1[0] + ui * ui * d1_2[0];
        let q1y = mt * mt * d1_0[1] + 2.0 * mt * ui * d1_1[1] + ui * ui * d1_2[1];
        let q2x = mt * d2_0[0] + ui * d2_1[0];
        let q2y = mt * d2_0[1] + ui * d2_1[1];
        let dx = q[0] - pt[0];
        let dy = q[1] - pt[1];
        let num = dx * q1x + dy * q1y;
        let den = q1x * q1x + q1y * q1y + dx * q2x + dy * q2y;
        let u2 = if den.abs() > 1e-12 { ui - num / den } else { ui };
        out.push(u2.clamp(0.0, 1.0));
    }
    out
}

fn max_err(p: &[[f64; 2]], b: &Cubic, u: &[f64], w: Option<&[f64]>, err_max: f64) -> (f64, usize) {
    let mut best_val = -1.0_f64;
    let mut best_i = 0_usize;
    let mut sum = 0.0_f64;
    for (i, (&pt, &ui)) in p.iter().zip(u.iter()).enumerate() {
        let q = eval_bez(b, ui);
        let dx = q[0] - pt[0];
        let dy = q[1] - pt[1];
        let mut d = dx * dx + dy * dy;
        if let Some(ws) = w {
            d *= ws[i];
        }
        sum += d;
        if d > best_val {
            best_val = d;
            best_i = i;
        }
    }
    if err_max > 0.0 {
        let mean = sum / p.len().max(1) as f64;
        let capped = best_val / (err_max * err_max);
        (mean.max(capped), best_i)
    } else {
        (best_val, best_i)
    }
}

fn fit_cubic(
    p: &[[f64; 2]],
    t1: [f64; 2],
    t2: [f64; 2],
    tol2: f64,
    depth: usize,
    off: usize,
    w: Option<&[f64]>,
    cfg: FitConfig,
) -> Vec<(Cubic, usize, usize)> {
    let n = p.len();
    if n == 2 || depth > 14 {
        let d = norm2(sub2(p[n - 1], p[0])) / 3.0;
        return vec![(
            [
                p[0],
                add2(p[0], mul2(t1, d)),
                add2(p[n - 1], mul2(t2, d)),
                p[n - 1],
            ],
            off,
            off + n - 1,
        )];
    }

    let mut u = chord_params(p);
    let mut b = gen_bezier(p, &u, t1, t2);
    let (mut err, mut split) = max_err(p, &b, &u, w, cfg.err_max);
    if err < tol2 {
        return vec![(b, off, off + n - 1)];
    }
    if err < tol2 * 16.0 {
        for _ in 0..cfg.reparam {
            u = reparam(p, &u, &b);
            b = gen_bezier(p, &u, t1, t2);
            let res = max_err(p, &b, &u, w, cfg.err_max);
            err = res.0;
            split = res.1;
            if err < tol2 {
                return vec![(b, off, off + n - 1)];
            }
        }
    }

    let split = split.clamp(1, n - 2);
    let kk = 1.max(cfg.tan_k.min(split).min(n - 1 - split));
    let tc = unit(sub2(p[split - kk], p[split + kk]));
    let neg_tc = [-tc[0], -tc[1]];
    let wa = w.map(|ws| &ws[..=split]);
    let wb = w.map(|ws| &ws[split..]);
    let mut left = fit_cubic(&p[..=split], t1, tc, tol2, depth + 1, off, wa, cfg);
    let right = fit_cubic(&p[split..], neg_tc, t2, tol2, depth + 1, off + split, wb, cfg);
    left.extend(right);
    left
}

fn fit_one(
    p: &[[f64; 2]],
    t1: [f64; 2],
    t2: [f64; 2],
    tol2: f64,
    w: Option<&[f64]>,
    cfg: FitConfig,
) -> Option<Cubic> {
    if p.len() < 3 {
        return None;
    }
    let mut u = chord_params(p);
    let mut b = gen_bezier(p, &u, t1, t2);
    let (mut err, _) = max_err(p, &b, &u, w, cfg.err_max);
    for _ in 0..6 {
        if err < tol2 {
            return Some(b);
        }
        u = reparam(p, &u, &b);
        b = gen_bezier(p, &u, t1, t2);
        err = max_err(p, &b, &u, w, cfg.err_max).0;
    }
    if err < tol2 { Some(b) } else { None }
}

fn merge_curves(
    seg: &[[f64; 2]],
    mut curves: Vec<(Cubic, usize, usize)>,
    tol2: f64,
    w: Option<&[f64]>,
    cfg: FitConfig,
) -> Vec<(Cubic, usize, usize)> {
    let mut changed = true;
    while changed && curves.len() > 1 {
        changed = false;
        let mut out = vec![curves[0]];
        for c in curves.into_iter().skip(1) {
            let (b0, i0, _) = *out.last().unwrap();
            let (b1, _, i1) = c;
            let t1 = sub2(b0[1], b0[0]);
            let t2 = sub2(b1[2], b1[3]);
            if norm2(t1) < 1e-9 || norm2(t2) < 1e-9 {
                out.push(c);
                continue;
            }
            let wsub = w.map(|ws| &ws[i0..=i1]);
            if let Some(m) = fit_one(&seg[i0..=i1], unit(t1), unit(t2), tol2, wsub, cfg) {
                *out.last_mut().unwrap() = (m, i0, i1);
                changed = true;
            } else {
                out.push(c);
            }
        }
        curves = out;
    }
    curves
}

fn fit_greedy(
    seg: &[[f64; 2]],
    t1: [f64; 2],
    t2: [f64; 2],
    tol2: f64,
    w: Option<&[f64]>,
    tk: usize,
    cfg: FitConfig,
) -> Vec<(Cubic, usize, usize)> {
    let n = seg.len();
    let last = n - 1;

    let tan_at = |j: usize| -> [f64; 2] {
        let a = j.saturating_sub(tk);
        let b = (j + tk).min(last);
        unit(sub2(seg[a], seg[b]))
    };

    let fits = |i: usize, j: usize, tin: [f64; 2]| -> Option<Cubic> {
        let tout = if j == last { t2 } else { tan_at(j) };
        let ww = w.map(|ws| &ws[i..=j]);
        fit_one(&seg[i..=j], tin, tout, tol2, ww, cfg)
    };

    let mut out = Vec::new();
    let mut i = 0_usize;
    let mut tin = t1;

    while i < last {
        if last - i >= 2 {
            if let Some(b) = fits(i, last, tin) {
                out.push((b, i, last));
                break;
            }
        }
        let mut lo = i + 1;
        let mut hi: Option<usize> = None;
        let mut best: Option<Cubic> = None;
        let mut step = 4_usize;
        loop {
            let j = (i + step).min(last);
            let bj = if j - i >= 2 { fits(i, j, tin) } else { None };
            if bj.is_none() {
                hi = Some(j);
                break;
            }
            lo = j;
            best = bj;
            if j == last {
                break;
            }
            step *= 2;
        }
        if let Some(mut hi_val) = hi {
            while hi_val - lo > 1 {
                let mid = (lo + hi_val) / 2;
                let bm = if mid - i >= 2 { fits(i, mid, tin) } else { None };
                if bm.is_some() {
                    lo = mid;
                    best = bm;
                } else {
                    hi_val = mid;
                }
            }
        }
        if let Some(b) = best {
            out.push((b, i, lo));
            let t = tan_at(lo);
            tin = [-t[0], -t[1]];
            i = lo;
        } else {
            let j = (i + 4).min(last);
            let tout = if j == last { t2 } else { tan_at(j) };
            let sub = fit_cubic(
                &seg[i..=j],
                tin,
                tout,
                tol2,
                0,
                i,
                w.map(|ws| &ws[i..=j]),
                cfg,
            );
            out.extend(sub);
            i = j;
            tin = [-tout[0], -tout[1]];
        }
    }
    out
}

fn line_dist(p: &[[f64; 2]], a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = sub2(b, a);
    let len = norm2(d);
    if len < 1e-9 {
        p.iter()
            .map(|&pt| norm2(sub2(pt, a)))
            .fold(0.0_f64, f64::max)
    } else {
        p.iter()
            .map(|&pt| ((pt[0] - a[0]) * d[1] - (pt[1] - a[1]) * d[0]).abs() / len)
            .fold(0.0_f64, f64::max)
    }
}

pub fn poly_area(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += p[i][0] * p[j][1] - p[i][1] * p[j][0];
    }
    0.5 * sum
}

pub fn resample_closed(p: &[[f64; 2]], step: f64) -> Option<Vec<[f64; 2]>> {
    let m = p.len();
    if m == 0 {
        return None;
    }
    let mut s = Vec::with_capacity(m + 1);
    s.push(0.0_f64);
    let mut total_len = 0.0_f64;
    for i in 0..m {
        let j = (i + 1) % m;
        total_len += norm2(sub2(p[j], p[i]));
        s.push(total_len);
    }
    if total_len < step * 6.0 {
        return None;
    }
    let n = 12_usize.max((total_len / step).round_ties_even() as usize);
    let mut out = Vec::with_capacity(n);
    let mut seg_idx = 0_usize;
    for k in 0..n {
        let target = total_len * (k as f64) / (n as f64);
        while seg_idx + 1 < m && s[seg_idx + 1] < target {
            seg_idx += 1;
        }
        let s0 = s[seg_idx];
        let s1 = s[seg_idx + 1];
        let denom = s1 - s0;
        let alpha = if denom > 0.0 {
            ((target - s0) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p0 = p[seg_idx];
        let p1 = p[(seg_idx + 1) % m];
        out.push([
            p0[0] + alpha * (p1[0] - p0[0]),
            p0[1] + alpha * (p1[1] - p0[1]),
        ]);
    }
    Some(out)
}

fn detect_corners(p: &[[f64; 2]], k: usize, turn_deg: f64) -> Vec<usize> {
    let n = p.len();
    if n == 0 {
        return Vec::new();
    }
    let k_mod = k % n;
    let mut turn = vec![0.0_f64; n];
    for i in 0..n {
        let prev = p[(i + n - k_mod) % n];
        let next = p[(i + k_mod) % n];
        let a = sub2(p[i], prev);
        let b = sub2(next, p[i]);
        let denom = (norm2(a) * norm2(b)).max(1e-12);
        let cos = (dot2(a, b) / denom).clamp(-1.0, 1.0);
        turn[i] = cos.acos().to_degrees();
    }

    let mut idx = Vec::new();
    for i in 0..n {
        if turn[i] <= turn_deg {
            continue;
        }
        let mut is_peak = true;
        for d in -(k as isize)..=(k as isize) {
            let j = (i as isize + d).rem_euclid(n as isize) as usize;
            if turn[j] > turn[i] {
                is_peak = false;
                break;
            }
        }
        if is_peak {
            idx.push(i);
        }
    }

    if idx.len() > 1 {
        let mut keep = vec![idx[0]];
        for &i in &idx[1..] {
            if i - *keep.last().unwrap() > k {
                keep.push(i);
            }
        }
        if keep.len() > 1 && keep[0] + n - *keep.last().unwrap() <= k {
            keep.pop();
        }
        idx = keep;
    }
    idx
}

fn smooth_spans(p: &[[f64; 2]], cs: &[usize], sig: f64) -> Vec<[f64; 2]> {
    let n = p.len();
    if sig <= 0.0 || n < 8 {
        return p.to_vec();
    }
    if cs.is_empty() {
        return gaussian_filter1d_pts(p, sig, true);
    }
    let mut out = p.to_vec();
    let m = cs.len();
    for j in 0..m {
        let a = cs[j];
        let b = cs[(j + 1) % m];
        let mut idx = Vec::new();
        if b > a {
            idx.extend(a..=b);
        } else {
            idx.extend(a..n);
            idx.extend(0..=b);
        }
        let len = idx.len();
        if len < 5 {
            continue;
        }
        let p0 = p[idx[0]];
        let p1 = p[idx[len - 1]];
        let mut dev = Vec::with_capacity(len);
        let mut base = Vec::with_capacity(len);
        for (pos, &pi) in idx.iter().enumerate() {
            let t = pos as f64 / (len - 1) as f64;
            let bx = p0[0] * (1.0 - t) + p1[0] * t;
            let by = p0[1] * (1.0 - t) + p1[1] * t;
            base.push([bx, by]);
            dev.push([p[pi][0] - bx, p[pi][1] - by]);
        }
        let mut pad = Vec::with_capacity(3 * len - 2);
        for r in (1..len).rev() {
            pad.push([-dev[r][0], -dev[r][1]]);
        }
        pad.extend_from_slice(&dev);
        for r in (0..len - 1).rev() {
            pad.push([-dev[r][0], -dev[r][1]]);
        }
        let sm_full = gaussian_filter1d_pts(&pad, sig.min(len as f64 / 4.0), false);
        let sm = &sm_full[(len - 1)..(2 * len - 1)];
        for pos in 1..(len - 1) {
            out[idx[pos]] = [base[pos][0] + sm[pos][0], base[pos][1] + sm[pos][1]];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn fit_closed(
    p_in: &[[f64; 2]],
    tol: f64,
    step: f64,
    turn_deg: f64,
    reduce: bool,
    line_tol: f64,
    csmooth: f64,
    ptol: Option<&[f64]>,
    corner_gap: f64,
    fit_mode: usize,
    cfg: FitConfig,
) -> Vec<(Cubic, bool)> {
    let n = p_in.len();
    let k = 2_usize.max((1.5 / step).round_ties_even() as usize);
    let mut cs = detect_corners(p_in, k, turn_deg);
    if let Some(pt) = ptol {
        cs.retain(|&c| pt[c] <= tol);
    }
    if corner_gap > 0.0 && cs.len() > 1 {
        let g = 1_usize.max((corner_gap / step).round_ties_even() as usize);
        let mut keep = vec![cs[0]];
        for &c in &cs[1..] {
            if c - *keep.last().unwrap() > g {
                keep.push(c);
            }
        }
        if keep.len() > 1 && keep[0] + n - *keep.last().unwrap() <= g {
            keep.pop();
        }
        cs = keep;
    }

    let p_owned;
    let p = if csmooth > 0.0 {
        p_owned = smooth_spans(p_in, &cs, csmooth / step);
        &p_owned[..]
    } else {
        p_in
    };

    let (w_vec, tol2) = if let Some(pt) = ptol {
        let w: Vec<f64> = pt.iter().map(|&v| 1.0 / v.max(1e-3).powi(2)).collect();
        (Some(w), 1.0_f64)
    } else {
        (None, tol * tol)
    };

    let smooth = cs.is_empty();
    let idx: Vec<usize> = if smooth { vec![0, n / 2] } else { cs };
    let m = idx.len();
    let mut curves = Vec::new();

    for j in 0..m {
        let a = idx[j];
        let b = idx[(j + 1) % m];
        let mut seg = Vec::new();
        let mut wseg_vec = Vec::new();
        if b > a {
            seg.extend_from_slice(&p[a..=b]);
            if let Some(ref w) = w_vec {
                wseg_vec.extend_from_slice(&w[a..=b]);
            }
        } else {
            seg.extend_from_slice(&p[a..]);
            seg.extend_from_slice(&p[..=b]);
            if let Some(ref w) = w_vec {
                wseg_vec.extend_from_slice(&w[a..]);
                wseg_vec.extend_from_slice(&w[..=b]);
            }
        }
        if seg.len() < 2 {
            continue;
        }
        let wseg = if w_vec.is_some() {
            Some(&wseg_vec[..])
        } else {
            None
        };

        let (t1, t2) = if smooth {
            (
                unit(sub2(p[(a + 1) % n], p[(a + n - 1) % n])),
                unit(sub2(p[(b + n - 1) % n], p[(b + 1) % n])),
            )
        } else {
            (
                unit(sub2(seg[k.min(seg.len() - 1)], seg[0])),
                unit(sub2(seg[seg.len().saturating_sub(1 + k)], seg[seg.len() - 1])),
            )
        };

        let mut cs_ = if fit_mode == 1 {
            fit_greedy(&seg, t1, t2, tol2, wseg, cfg.tan_k.max(1), cfg)
        } else {
            fit_cubic(&seg, t1, t2, tol2, 0, 0, wseg, cfg)
        };
        if reduce {
            cs_ = merge_curves(&seg, cs_, tol2, wseg, cfg);
        }

        let mut span: Vec<(Cubic, bool, usize)> = Vec::new();
        for (bz, i0, i1) in cs_ {
            let is_line = line_tol > 0.0
                && i1 >= i0 + 2
                && line_dist(&seg[i0..=i1], bz[0], bz[3]) < line_tol
                && line_dist(&bz[1..3], bz[0], bz[3]) < line_tol * 2.0;
            if is_line {
                if let Some(prev) = span.last_mut() {
                    if prev.1 && line_dist(&seg[prev.2..=i1], seg[prev.2], bz[3]) < line_tol {
                        prev.0[3] = bz[3];
                        continue;
                    }
                }
            }
            span.push((bz, is_line, i0));
        }
        for (bz, is_line, _) in span {
            curves.push((bz, is_line));
        }
    }

    curves
}

#[inline]
fn allclose2(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= 1e-8 + 1e-5 * b[0].abs()
        && (a[1] - b[1]).abs() <= 1e-8 + 1e-5 * b[1].abs()
}

/// Exact port of `_mask_to_ops` in `src/kvtrace.py`.
#[allow(clippy::too_many_arguments)]
pub fn mask_to_ops(
    mask: &[bool],
    cw: usize,
    ch: usize,
    x0: usize,
    y0: usize,
    s: usize,
    o: &TraceOptions,
    w_img: usize,
    h_img: usize,
    sigma: f64,
    cover: Option<&[bool]>,
) -> Vec<PathOp> {
    if cw == 0 || ch == 0 {
        return Vec::new();
    }
    let mut fl: Vec<f32> = mask.iter().map(|&b| if b { 1.0_f32 } else { 0.0_f32 }).collect();
    if sigma > 0.0 {
        fl = gaussian_blur_f32(&fl, cw, ch, sigma * s as f64);
    }

    let contours = marching_squares_05_padded(&fl, cw, ch);
    let mut ops = Vec::new();
    let wf = w_img as f64;
    let hf = h_img as f64;
    let sf = s as f64;
    let cl = |x: f64, y: f64| -> (f64, f64) { (x.clamp(0.0, wf), y.clamp(0.0, hf)) };
    let fit_cfg = FitConfig::from(o);

    for cnt in contours {
        if cnt.len() < 3 {
            continue;
        }
        let mut p: Vec<[f64; 2]> = cnt
            .iter()
            .map(|&[r, c]| {
                [
                    (c as f64 - 1.0 + x0 as f64 + 0.5) / sf,
                    (r as f64 - 1.0 + y0 as f64 + 0.5) / sf,
                ]
            })
            .collect();
        if p.len() >= 2 && allclose2(p[0], p[p.len() - 1]) {
            p.pop();
        }
        if p.len() < 3 || poly_area(&p).abs() < o.min_area {
            continue;
        }
        let Some(r_pts) = resample_closed(&p, o.step) else {
            continue;
        };

        let ptol = if let Some(cov) = cover {
            if o.hide_tol > o.tol {
                let mut hid = Vec::with_capacity(r_pts.len());
                for &[rx, ry] in &r_pts {
                    let cx = ((rx * sf - 0.5 - x0 as f64).round_ties_even() as isize)
                        .clamp(0, cw as isize - 1) as usize;
                    let cy = ((ry * sf - 0.5 - y0 as f64).round_ties_even() as isize)
                        .clamp(0, ch as isize - 1) as usize;
                    hid.push(cov[cy * cw + cx]);
                }
                let kk = 1_usize.max((1.0 / o.step).round_ties_even() as usize);
                let hid_m = minimum_filter1d_wrap_bool(&hid, 2 * kk + 1);
                if hid_m.iter().any(|&b| b) {
                    Some(
                        hid_m
                            .into_iter()
                            .map(|b| if b { o.hide_tol } else { o.tol })
                            .collect::<Vec<f64>>(),
                    )
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let curves = fit_closed(
            &r_pts,
            o.tol,
            o.step,
            o.corner_deg,
            o.reduce,
            o.line_tol,
            o.csmooth,
            ptol.as_deref(),
            o.corner_gap,
            o.fit_greedy,
            fit_cfg,
        );
        if curves.is_empty() {
            continue;
        }
        let (mx, my) = cl(curves[0].0[0][0], curves[0].0[0][1]);
        ops.push(PathOp::M(mx, my));
        for (b, is_line) in curves {
            if is_line {
                let (lx, ly) = cl(b[3][0], b[3][1]);
                ops.push(PathOp::L(lx, ly));
            } else {
                let (c1x, c1y) = cl(b[1][0], b[1][1]);
                let (c2x, c2y) = cl(b[2][0], b[2][1]);
                let (ex, ey) = cl(b[3][0], b[3][1]);
                ops.push(PathOp::C(c1x, c1y, c2x, c2y, ex, ey));
            }
        }
        ops.push(PathOp::Z);
    }

    ops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_to_ops_traces_square_with_straight_lines() {
        let mut opts = TraceOptions::clean_ai();
        opts.sigma = 0.0;
        let w = 30;
        let h = 30;
        let mut mask = vec![false; w * h];
        for y in 6..24 {
            for x in 6..24 {
                mask[y * w + x] = true;
            }
        }
        let ops = mask_to_ops(&mask, w, h, 0, 0, 3, &opts, 10, 10, 0.0, None);
        assert!(!ops.is_empty());
        assert!(matches!(ops.first(), Some(PathOp::M(_, _))));
        assert!(matches!(ops.last(), Some(PathOp::Z)));
        let line_cnt = ops.iter().filter(|op| matches!(op, PathOp::L(_, _))).count();
        assert!(line_cnt >= 3, "expected straightened lines on crisp square, got {ops:?}");
    }
}
