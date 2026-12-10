use std::collections::{HashMap, VecDeque};

use anyhow::{Result, bail};

use crate::color::{
    downsample_box, lab_dist, lab_dist2, lab_to_rgb_f32, rgb_f32_to_lab, rgb_u8_to_lab,
};
use crate::dt::{chamfer_dist_l2_3x3, exact_edt_refill};
use crate::options::TraceOptions;

#[derive(Debug, Clone)]
pub struct RegionMap {
    pub width: usize,
    pub height: usize,
    pub scale: usize,
    pub has_bg: bool,
    pub bg_label: i32,
    pub labels_3x: Vec<i32>,
    pub active_labels: Vec<i32>,
    pub colours: Vec<[u8; 3]>,
    pub f_1x: Vec<u8>,
}

/// Near-white region connected to the image border (fixed range from each seed).
/// Exact 1:1 port of `_border_background` in `src/kvtrace.py`.
pub fn border_background(f: &[u8], w: usize, h: usize, thresh: i32) -> Vec<bool> {
    let mut mask = vec![false; w * h];
    if w == 0 || h == 0 || thresh < 0 {
        return mask;
    }
    let seeds = [
        (0, 0),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
        (w / 2, 0),
        (w / 2, h - 1),
        (0, h / 2),
        (w - 1, h / 2),
    ];
    let mut queue = VecDeque::new();
    for (sx, sy) in seeds {
        let sidx = sy * w + sx;
        if mask[sidx] {
            continue;
        }
        let s0 = [f[sidx * 3], f[sidx * 3 + 1], f[sidx * 3 + 2]];
        if s0[0].min(s0[1]).min(s0[2]) < 245 {
            continue;
        }
        mask[sidx] = true;
        queue.push_back((sx, sy));
        while let Some((x, y)) = queue.pop_front() {
            let neighbors = [
                (x.wrapping_sub(1), y, x > 0),
                (x + 1, y, x + 1 < w),
                (x, y.wrapping_sub(1), y > 0),
                (x, y + 1, y + 1 < h),
            ];
            for (nx, ny, ok) in neighbors {
                if !ok {
                    continue;
                }
                let nidx = ny * w + nx;
                if mask[nidx] {
                    continue;
                }
                let p = [f[nidx * 3], f[nidx * 3 + 1], f[nidx * 3 + 2]];
                if (p[0] as i32 - s0[0] as i32).abs() <= thresh
                    && (p[1] as i32 - s0[1] as i32).abs() <= thresh
                    && (p[2] as i32 - s0[2] as i32).abs() <= thresh
                {
                    mask[nidx] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }
    mask
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn rand_f64(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64) * (1.0_f64 / ((1_u64 << 53) as f64))
}

fn sample_points_without_replacement(pts: &[[f32; 3]], max_n: usize, seed: u64) -> Vec<[f32; 3]> {
    if pts.len() <= max_n {
        return pts.to_vec();
    }
    // Algorithm R reservoir sampling gives uniform without-replacement subset of size `max_n`.
    let mut rng = seed;
    let mut res = pts[..max_n].to_vec();
    for (i, &pt) in pts.iter().enumerate().skip(max_n) {
        let j = (splitmix64(&mut rng) % ((i + 1) as u64)) as usize;
        if j < max_n {
            res[j] = pt;
        }
    }
    res
}

fn kmeans_pp_init(pts: &[[f32; 3]], k: usize, rng: &mut u64) -> Vec<[f32; 3]> {
    let n = pts.len();
    let mut centers = Vec::with_capacity(k);
    let first = (splitmix64(rng) as usize) % n;
    centers.push(pts[first]);

    let mut d2 = vec![f32::MAX; n];
    for i in 0..n {
        d2[i] = lab_dist2(pts[i], centers[0]);
    }

    for _ in 1..k {
        let total: f64 = d2.iter().map(|&v| v as f64).sum();
        if total <= 1e-12 {
            let idx = (splitmix64(rng) as usize) % n;
            centers.push(pts[idx]);
            continue;
        }
        // 3 local k-means++ trials (Arthur & Vassilvitskii 2007, matching OpenCV KMEANS_PP_CENTERS).
        let mut best_cand = 0_usize;
        let mut best_pot = f64::INFINITY;
        for _trial in 0..3 {
            let r = rand_f64(rng) * total;
            let mut acc = 0.0_f64;
            let mut chosen = n - 1;
            for (i, &val) in d2.iter().enumerate() {
                acc += val as f64;
                if acc >= r {
                    chosen = i;
                    break;
                }
            }
            let c = pts[chosen];
            let mut pot = 0.0_f64;
            for i in 0..n {
                pot += (d2[i].min(lab_dist2(pts[i], c))) as f64;
            }
            if pot < best_pot {
                best_pot = pot;
                best_cand = chosen;
            }
        }
        let c = pts[best_cand];
        centers.push(c);
        for i in 0..n {
            d2[i] = d2[i].min(lab_dist2(pts[i], c));
        }
    }
    centers
}

/// k-means++ in Lab + greedy closest-pair merge under `merge_de`.
/// Exact 1:1 port of `_palette` in `src/kvtrace.py`.
pub fn build_palette(
    lab_pts: &[[f32; 3]],
    k: usize,
    merge_de: f64,
    seed: u64,
) -> Vec<[f32; 3]> {
    if lab_pts.is_empty() || k == 0 {
        return Vec::new();
    }
    let pts = sample_points_without_replacement(lab_pts, 200_000, seed);
    let k = k.min(pts.len());
    let n = pts.len();
    let max_iter = 40;
    let eps2 = 0.2_f32 * 0.2_f32;

    let mut best_centers = Vec::new();
    let mut best_counts = Vec::new();
    let mut best_inertia = f64::INFINITY;
    let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);

    for _attempt in 0..2 {
        let mut centers = kmeans_pp_init(&pts, k, &mut rng);
        let mut labels = vec![0_usize; n];
        let mut counts = vec![0_u64; k];
        let mut sums = vec![[0.0_f64; 3]; k];

        for _iter in 0..max_iter {
            counts.fill(0);
            sums.fill([0.0_f64; 3]);
            for (pi, &pt) in pts.iter().enumerate() {
                let mut best_c = 0_usize;
                let mut best_d = f32::INFINITY;
                for (ci, &cen) in centers.iter().enumerate() {
                    let d = lab_dist2(pt, cen);
                    if d < best_d {
                        best_d = d;
                        best_c = ci;
                    }
                }
                labels[pi] = best_c;
                counts[best_c] += 1;
                sums[best_c][0] += pt[0] as f64;
                sums[best_c][1] += pt[1] as f64;
                sums[best_c][2] += pt[2] as f64;
            }

            let mut max_shift2 = 0.0_f32;
            for ci in 0..k {
                if counts[ci] > 0 {
                    let inv = 1.0_f64 / counts[ci] as f64;
                    let next = [
                        (sums[ci][0] * inv) as f32,
                        (sums[ci][1] * inv) as f32,
                        (sums[ci][2] * inv) as f32,
                    ];
                    max_shift2 = max_shift2.max(lab_dist2(centers[ci], next));
                    centers[ci] = next;
                }
            }
            if max_shift2 <= eps2 {
                break;
            }
        }

        let mut inertia = 0.0_f64;
        counts.fill(0);
        for &pt in &pts {
            let mut best_c = 0_usize;
            let mut best_d = f32::INFINITY;
            for (ci, &cen) in centers.iter().enumerate() {
                let d = lab_dist2(pt, cen);
                if d < best_d {
                    best_d = d;
                    best_c = ci;
                }
            }
            counts[best_c] += 1;
            inertia += best_d as f64;
        }

        if inertia < best_inertia {
            best_inertia = inertia;
            best_centers = centers;
            best_counts = counts;
        }
    }

    let mut centers = Vec::with_capacity(k);
    let mut counts = Vec::with_capacity(k);
    for (c, cnt) in best_centers.into_iter().zip(best_counts.into_iter()) {
        if cnt > 0 {
            centers.push(c);
            counts.push(cnt as f64);
        }
    }

    while centers.len() > 1 {
        let m = centers.len();
        let mut best_i = 0_usize;
        let mut best_j = 1_usize;
        let mut best_d = f64::INFINITY;
        for i in 0..m {
            for j in (i + 1)..m {
                let d = lab_dist(centers[i], centers[j]) as f64;
                if d < best_d {
                    best_d = d;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        if best_d >= merge_de {
            break;
        }
        let wi = counts[best_i];
        let wj = counts[best_j];
        let wsum = wi + wj;
        for c in 0..3 {
            centers[best_i][c] = ((centers[best_i][c] as f64 * wi
                + centers[best_j][c] as f64 * wj)
                / wsum) as f32;
        }
        counts[best_i] = wsum;
        centers.remove(best_j);
        counts.remove(best_j);
    }

    centers
}

/// 5x5 erosion matching `cv2.erode(mask, np.ones((5, 5), uint8))` where out-of-bounds pixels count as `true`.
fn erode_5x5_border_true(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut all = true;
            'outer: for dy in -2_isize..=2 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let row = ny as usize * w;
                for dx in -2_isize..=2 {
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

/// Single-pass 8-connected components on a binary mask. Returns `(num_labels_incl_0, cc_ids, areas)`.
fn connected_components_8_mask(mask: &[bool], w: usize, h: usize) -> (usize, Vec<u32>, Vec<u64>) {
    let mut cc = vec![0_u32; w * h];
    let mut areas = vec![0_u64];
    let mut queue = VecDeque::new();
    for start in 0..(w * h) {
        if !mask[start] || cc[start] != 0 {
            continue;
        }
        let cid = areas.len() as u32;
        cc[start] = cid;
        let mut area = 0_u64;
        queue.push_back(start);
        while let Some(idx) = queue.pop_front() {
            area += 1;
            let x = idx % w;
            let y = idx / w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nidx = row + nx;
                    if mask[nidx] && cc[nidx] == 0 {
                        cc[nidx] = cid;
                        queue.push_back(nidx);
                    }
                }
            }
        }
        areas.push(area);
    }
    (areas.len(), cc, areas)
}

#[derive(Clone, Copy)]
struct Comp4 {
    orig_lbl: u16,
    first_pos: usize,
    area: u64,
    suml: [f64; 3],
    ymin: usize,
    ymax: usize,
    xmin: usize,
    xmax: usize,
}

fn find_4connected_components(
    lbl: &[u16],
    up: &[u8],
    wu: usize,
    hu: usize,
) -> (Vec<u32>, Vec<Comp4>) {
    let n_pix = wu * hu;
    let mut raw_comp = vec![u32::MAX; n_pix];
    let mut raw_list: Vec<Comp4> = Vec::new();
    let mut queue = VecDeque::new();

    for start in 0..n_pix {
        if raw_comp[start] != u32::MAX {
            continue;
        }
        let cid = raw_list.len() as u32;
        let v = lbl[start];
        raw_comp[start] = cid;
        queue.push_back(start);
        let sy = start / wu;
        let sx = start % wu;
        let mut info = Comp4 {
            orig_lbl: v,
            first_pos: start,
            area: 0,
            suml: [0.0; 3],
            ymin: sy,
            ymax: sy + 1,
            xmin: sx,
            xmax: sx + 1,
        };
        while let Some(idx) = queue.pop_front() {
            let x = idx % wu;
            let y = idx / wu;
            let p3 = idx * 3;
            let lab = rgb_u8_to_lab([up[p3], up[p3 + 1], up[p3 + 2]]);
            info.area += 1;
            info.suml[0] += lab[0] as f64;
            info.suml[1] += lab[1] as f64;
            info.suml[2] += lab[2] as f64;
            if y < info.ymin {
                info.ymin = y;
            }
            if y + 1 > info.ymax {
                info.ymax = y + 1;
            }
            if x < info.xmin {
                info.xmin = x;
            }
            if x + 1 > info.xmax {
                info.xmax = x + 1;
            }

            if x > 0 {
                let n = idx - 1;
                if raw_comp[n] == u32::MAX && lbl[n] == v {
                    raw_comp[n] = cid;
                    queue.push_back(n);
                }
            }
            if x + 1 < wu {
                let n = idx + 1;
                if raw_comp[n] == u32::MAX && lbl[n] == v {
                    raw_comp[n] = cid;
                    queue.push_back(n);
                }
            }
            if y > 0 {
                let n = idx - wu;
                if raw_comp[n] == u32::MAX && lbl[n] == v {
                    raw_comp[n] = cid;
                    queue.push_back(n);
                }
            }
            if y + 1 < hu {
                let n = idx + wu;
                if raw_comp[n] == u32::MAX && lbl[n] == v {
                    raw_comp[n] = cid;
                    queue.push_back(n);
                }
            }
        }
        raw_list.push(info);
    }

    // Order components by (orig_lbl, first_pos) to match Python `for v in np.unique(lbl): connectedComponents(lbl==v)`.
    let mut order: Vec<usize> = (0..raw_list.len()).collect();
    order.sort_unstable_by_key(|&i| (raw_list[i].orig_lbl, raw_list[i].first_pos));

    let mut remap = vec![0_u32; raw_list.len()];
    let mut sorted_list = Vec::with_capacity(raw_list.len());
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id as u32;
        sorted_list.push(raw_list[old_id]);
    }
    for c in &mut raw_comp {
        *c = remap[*c as usize];
    }

    (raw_comp, sorted_list)
}

fn collect_undirected_edges(comp: &[u32], wu: usize, hu: usize) -> Vec<(u32, u32, u64)> {
    let mut pairs = Vec::new();
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let u = comp[row + x];
            if x + 1 < wu {
                let v = comp[row + x + 1];
                if u != v {
                    pairs.push(if u < v { (u, v) } else { (v, u) });
                }
            }
            if y + 1 < hu {
                let v = comp[row + wu + x];
                if u != v {
                    pairs.push(if u < v { (u, v) } else { (v, u) });
                }
            }
        }
    }
    pairs.sort_unstable();
    let mut unique = Vec::new();
    let mut i = 0;
    while i < pairs.len() {
        let (u, v) = pairs[i];
        let mut j = i + 1;
        while j < pairs.len() && pairs[j] == (u, v) {
            j += 1;
        }
        unique.push((u, v, (j - i) as u64));
        i = j;
    }
    unique
}

fn compute_root_bboxes(root: &[u32], n_labels: usize, wu: usize, hu: usize) -> Vec<Option<[usize; 4]>> {
    let mut boxes: Vec<Option<[usize; 4]>> = vec![None; n_labels];
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let r = root[row + x] as usize;
            match &mut boxes[r] {
                None => boxes[r] = Some([y, y + 1, x, x + 1]),
                Some(b) => {
                    if y < b[0] {
                        b[0] = y;
                    }
                    if y + 1 > b[1] {
                        b[1] = y + 1;
                    }
                    if x < b[2] {
                        b[2] = x;
                    }
                    if x + 1 > b[3] {
                        b[3] = x + 1;
                    }
                }
            }
        }
    }
    boxes
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Exact 1:1 port of `_merge_bands` in `src/kvtrace.py`.
fn merge_bands(
    root: Vec<u32>,
    n_labels: usize,
    up: &[u8],
    isbg: &[bool],
    o: &TraceOptions,
    wu: usize,
    hu: usize,
    s: usize,
) -> Vec<u32> {
    let n_pix = wu * hu;
    let mut cnt = vec![0.0_f64; n_labels];
    let mut sum_rgb = vec![[0.0_f64; 3]; n_labels];
    for i in 0..n_pix {
        let r = root[i] as usize;
        cnt[r] += 1.0;
        let p = i * 3;
        sum_rgb[r][0] += up[p] as f64;
        sum_rgb[r][1] += up[p + 1] as f64;
        sum_rgb[r][2] += up[p + 2] as f64;
    }
    let mut rgb = vec![[0.0_f64; 3]; n_labels];
    for r in 0..n_labels {
        let denom = cnt[r].max(1.0);
        rgb[r] = [
            sum_rgb[r][0] / denom,
            sum_rgb[r][1] / denom,
            sum_rgb[r][2] / denom,
        ];
    }

    let mut not_bd = vec![true; n_pix];
    let mut pairs = Vec::new();
    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let idx = row + x;
            let u = root[idx];
            if x + 1 < wu {
                let v = root[idx + 1];
                if u != v {
                    not_bd[idx] = false;
                    not_bd[idx + 1] = false;
                    pairs.push((u, v));
                    pairs.push((v, u));
                }
            }
            if y + 1 < hu {
                let v = root[idx + wu];
                if u != v {
                    not_bd[idx] = false;
                    not_bd[idx + wu] = false;
                    pairs.push((u, v));
                    pairs.push((v, u));
                }
            }
        }
    }

    let dist = chamfer_dist_l2_3x3(&not_bd, wu, hu);
    let thin_lim = (o.region_band * s as f64) as f32;
    let mut thin_cnt = vec![0.0_f64; n_labels];
    for i in 0..n_pix {
        if dist[i] <= thin_lim {
            thin_cnt[root[i] as usize] += 1.0;
        }
    }

    pairs.sort_unstable();
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n_labels];
    let mut pi = 0;
    while pi < pairs.len() {
        let (u, v) = pairs[pi];
        let mut pj = pi + 1;
        while pj < pairs.len() && pairs[pj] == (u, v) {
            pj += 1;
        }
        adj[u as usize].push((v as usize, (pj - pi) as u64));
        pi = pj;
    }

    let mut pend = Vec::new();
    for r in 0..n_labels {
        if cnt[r] < 1.0 || (r < isbg.len() && isbg[r]) {
            continue;
        }
        if thin_cnt[r] / cnt[r].max(1.0) < 0.9 {
            continue;
        }
        if adj[r].len() < 2 {
            continue;
        }
        let mut nbs = adj[r].clone();
        nbs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top0 = nbs[0].0;
        let top1 = nbs[1].0;
        let a = rgb[top0];
        let b = rgb[top1];
        let c = rgb[r];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ab2 = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).max(1e-9);
        let ca = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let tt = (ca[0] * ab[0] + ca[1] * ab[1] + ca[2] * ab[2]) / ab2;
        if !(0.08 < tt && tt < 0.92) {
            continue;
        }
        let proj = [
            c[0] - (a[0] + tt * ab[0]),
            c[1] - (a[1] + tt * ab[1]),
            c[2] - (a[2] + tt * ab[2]),
        ];
        if norm3(proj) > o.blend_rgb || norm3(ab) < 30.0 {
            continue;
        }
        let la = (a[0] + a[1] + a[2]) / 3.0;
        let lb = (b[0] + b[1] + b[2]) / 3.0;
        let lc = (c[0] + c[1] + c[2]) / 3.0;
        if !(la.min(lb) + 4.0 <= lc && lc <= la.max(lb) - 4.0) {
            continue;
        }
        if cnt[r] >= 4000.0 {
            continue;
        }
        let cb = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
        let tgt = if norm3(ca) <= norm3(cb) { top0 } else { top1 };
        pend.push((r, tgt as u32));
    }

    let mut parent: Vec<u32> = (0..n_labels as u32).collect();
    if !pend.is_empty() {
        let boxes = compute_root_bboxes(&root, n_labels, wu, hu);
        let lim = (o.region_band * s as f64 * 1.5) as f32;
        for (r, tgt) in pend {
            let Some([y0, y1, x0, x1]) = boxes[r] else {
                continue;
            };
            let mw = (x1 - x0) + 2;
            let mh = (y1 - y0) + 2;
            let mut m = vec![false; mw * mh];
            for y in y0..y1 {
                let src_row = y * wu;
                let dst_row = (y - y0 + 1) * mw + 1;
                for x in x0..x1 {
                    if root[src_row + x] == r as u32 {
                        m[dst_row + (x - x0)] = true;
                    }
                }
            }
            let dmax = chamfer_dist_l2_3x3(&m, mw, mh)
                .into_iter()
                .fold(0.0_f32, f32::max);
            if dmax > lim {
                continue;
            }
            parent[r] = tgt;
        }
    }

    for _ in 0..4 {
        let prev = parent.clone();
        for i in 0..n_labels {
            parent[i] = prev[prev[i] as usize];
        }
    }

    root.into_iter().map(|r| parent[r as usize]).collect()
}

/// Exact 1:1 port of `_split_bg_bands` in `src/kvtrace.py`.
fn split_bg_bands(
    mut root: Vec<u32>,
    n_labels: usize,
    up: &[u8],
    isbg: &[bool],
    o: &TraceOptions,
    wu: usize,
    hu: usize,
    s: usize,
) -> Vec<u32> {
    if isbg.len() < n_labels || !isbg.iter().any(|&b| b) {
        return root;
    }
    let white = [255.0_f64, 255.0, 255.0];
    let n_pix = wu * hu;

    for (mode_glow, raw_lim) in [(true, o.halo_glow), (false, o.halo)] {
        let lim_px = (raw_lim * s as f64) as f32;
        if lim_px <= 0.0 {
            continue;
        }
        let mut cnt = vec![0.0_f64; n_labels];
        let mut sum_rgb = vec![[0.0_f64; 3]; n_labels];
        for i in 0..n_pix {
            let r = root[i] as usize;
            cnt[r] += 1.0;
            let p = i * 3;
            sum_rgb[r][0] += up[p] as f64;
            sum_rgb[r][1] += up[p + 1] as f64;
            sum_rgb[r][2] += up[p + 2] as f64;
        }
        let mut rgb = vec![[0.0_f64; 3]; n_labels];
        let mut nearw = vec![false; n_labels];
        for r in 0..n_labels {
            let denom = cnt[r].max(1.0);
            rgb[r] = [
                sum_rgb[r][0] / denom,
                sum_rgb[r][1] / denom,
                sum_rgb[r][2] / denom,
            ];
            let lab = rgb_f32_to_lab([
                rgb[r][0].clamp(0.0, 255.0) as f32,
                rgb[r][1].clamp(0.0, 255.0) as f32,
                rgb[r][2].clamp(0.0, 255.0) as f32,
            ]);
            nearw[r] = lab[0] >= 97.0_f32 && lab[1].hypot(lab[2]) <= 15.0_f32;
        }

        let mut pairs = Vec::new();
        for y in 0..hu {
            let row = y * wu;
            for x in 0..wu {
                let u = root[row + x];
                if x + 1 < wu {
                    let v = root[row + x + 1];
                    if u != v {
                        pairs.push((u, v));
                        pairs.push((v, u));
                    }
                }
                if y + 1 < hu {
                    let v = root[row + wu + x];
                    if u != v {
                        pairs.push((u, v));
                        pairs.push((v, u));
                    }
                }
            }
        }
        pairs.sort_unstable();
        let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n_labels];
        let mut pi = 0;
        while pi < pairs.len() {
            let (u, v) = pairs[pi];
            let mut pj = pi + 1;
            while pj < pairs.len() && pairs[pj] == (u, v) {
                pj += 1;
            }
            adj[u as usize].push((v as usize, (pj - pi) as u64));
            pi = pj;
        }

        struct Pend {
            r: usize,
            obj: Option<usize>,
            bgid: usize,
            a: [f64; 3],
            ab: [f64; 3],
            l2: f64,
        }
        let mut pend = Vec::new();
        for r in 0..n_labels {
            if isbg[r] || cnt[r] <= 0.0 {
                continue;
            }
            let bg_best = adj[r]
                .iter()
                .filter(|&&(nb, _)| isbg[nb])
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some(&(bgid, _)) = bg_best else {
                continue;
            };
            if mode_glow {
                if nearw[r] {
                    pend.push(Pend {
                        r,
                        obj: None,
                        bgid,
                        a: [0.0; 3],
                        ab: [0.0; 3],
                        l2: 0.0,
                    });
                }
                continue;
            }
            if nearw[r] {
                continue;
            }
            let obj_best = adj[r]
                .iter()
                .filter(|&&(nb, _)| !isbg[nb] && !nearw[nb])
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some(&(obj, _)) = obj_best else {
                continue;
            };
            let a = rgb[obj];
            let c = rgb[r];
            let ab = [white[0] - a[0], white[1] - a[1], white[2] - a[2]];
            let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if l2 < 30.0 * 30.0 {
                continue;
            }
            let ca = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let t = (ca[0] * ab[0] + ca[1] * ab[1] + ca[2] * ab[2]) / l2;
            if !(0.3 < t && t <= 1.02) {
                continue;
            }
            let tc = t.min(1.0);
            let perp = [
                c[0] - (a[0] + tc * ab[0]),
                c[1] - (a[1] + tc * ab[1]),
                c[2] - (a[2] + tc * ab[2]),
            ];
            if norm3(perp) > o.blend_rgb {
                continue;
            }
            pend.push(Pend {
                r,
                obj: Some(obj),
                bgid,
                a,
                ab,
                l2,
            });
        }
        if pend.is_empty() {
            continue;
        }
        let boxes = compute_root_bboxes(&root, n_labels, wu, hu);
        let mut out = root.clone();
        for p in pend {
            let Some([y0, y1, x0, x1]) = boxes[p.r] else {
                continue;
            };
            let mw = (x1 - x0) + 2;
            let mh = (y1 - y0) + 2;
            let mut pad = vec![false; mw * mh];
            for y in y0..y1 {
                let src_row = y * wu;
                let dst_row = (y - y0 + 1) * mw + 1;
                for x in x0..x1 {
                    if root[src_row + x] == p.r as u32 {
                        pad[dst_row + (x - x0)] = true;
                    }
                }
            }
            let dmax = chamfer_dist_l2_3x3(&pad, mw, mh)
                .into_iter()
                .fold(0.0_f32, f32::max);
            if dmax > lim_px {
                continue;
            }
            for y in y0..y1 {
                let row = y * wu;
                for x in x0..x1 {
                    let idx = row + x;
                    if root[idx] != p.r as u32 {
                        continue;
                    }
                    if let Some(obj) = p.obj {
                        let q = idx * 3;
                        let px = [up[q] as f64, up[q + 1] as f64, up[q + 2] as f64];
                        let tp = ((px[0] - p.a[0]) * p.ab[0]
                            + (px[1] - p.a[1]) * p.ab[1]
                            + (px[2] - p.a[2]) * p.ab[2])
                            / p.l2;
                        out[idx] = if tp >= o.halo_t {
                            p.bgid as u32
                        } else {
                            obj as u32
                        };
                    } else {
                        out[idx] = p.bgid as u32;
                    }
                }
            }
        }
        root = out;
    }
    root
}

/// Exact 1:1 port of `_merge_regions` in `src/kvtrace.py`.
fn merge_regions(
    lbl: &[u16],
    bg: u16,
    up: &[u8],
    o: &TraceOptions,
    wu: usize,
    hu: usize,
    s: usize,
) -> (Vec<i32>, usize, Vec<[u8; 3]>) {
    let n_pix = wu * hu;
    let (comp, comps) = find_4connected_components(lbl, up, wu, hu);
    let n_comp = comps.len();
    let isbg: Vec<bool> = comps.iter().map(|c| c.orig_lbl == bg).collect();
    let area: Vec<f64> = comps.iter().map(|c| c.area as f64).collect();
    let suml: Vec<[f64; 3]> = comps.iter().map(|c| c.suml).collect();

    let edges = collect_undirected_edges(&comp, wu, hu);
    let ss = (s * s) as f64;

    let mut compact = vec![false; n_comp];
    if o.snap > 0.0 && o.snap_keep > 0.0 {
        let mut tot_border = vec![0_u64; n_comp];
        let mut max_border = vec![0_u64; n_comp];
        for &(u, v, cnt) in &edges {
            let ui = u as usize;
            let vi = v as usize;
            tot_border[ui] += cnt;
            tot_border[vi] += cnt;
            if cnt > max_border[ui] {
                max_border[ui] = cnt;
            }
            if cnt > max_border[vi] {
                max_border[vi] = cnt;
            }
        }
        for (i, c) in comps.iter().enumerate() {
            let a = area[i];
            if a < o.snap_min * ss || a >= o.region_small * ss {
                continue;
            }
            let tot = tot_border[i].max(1) as f64;
            if (max_border[i] as f64) / tot < 0.85 {
                continue;
            }
            let hh = c.ymax - c.ymin;
            let ww = c.xmax - c.xmin;
            let mmin = hh.min(ww);
            let mmax = hh.max(ww);
            if mmin >= 2 * s && mmax <= 3 * mmin && a >= 0.45 * (hh * ww) as f64 {
                compact[i] = true;
            }
        }
    }

    let mut parent: Vec<usize> = (0..n_comp).collect();
    let mut rarea = vec![0.0_f64; n_comp];
    let mut rsuml = vec![[0.0_f64; 3]; n_comp];
    let mut rmean = vec![[0.0_f64; 3]; n_comp];
    let mut best_target: Vec<Option<(f64, usize)>> = vec![None; n_comp];

    for _pass in 0..o.region_passes {
        rarea.fill(0.0);
        rsuml.fill([0.0; 3]);
        for i in 0..n_comp {
            let p = parent[i];
            rarea[p] += area[i];
            rsuml[p][0] += suml[i][0];
            rsuml[p][1] += suml[i][1];
            rsuml[p][2] += suml[i][2];
        }
        for i in 0..n_comp {
            let denom = rarea[i].max(1.0);
            rmean[i] = [
                rsuml[i][0] / denom,
                rsuml[i][1] / denom,
                rsuml[i][2] / denom,
            ];
        }

        best_target.fill(None);
        let mut any_ok = false;
        for &(eu, ev, _) in &edges {
            let ru = parent[eu as usize];
            let rv = parent[ev as usize];
            if ru == rv {
                continue;
            }
            let dl = rmean[ru][0] - rmean[rv][0];
            let da = rmean[ru][1] - rmean[rv][1];
            let db = rmean[ru][2] - rmean[rv][2];
            let de = (dl * dl + da * da + db * db).sqrt();
            let u_small = (rarea[ru] < rarea[rv]) || (rarea[ru] == rarea[rv] && ru < rv);
            let (sm, bg_) = if u_small { (ru, rv) } else { (rv, ru) };
            let asrc = rarea[sm] / ss;
            let mut thr = if asrc < o.region_small {
                o.region_de_small
            } else if asrc < o.region_mid {
                o.region_de_mid
            } else {
                0.0
            };
            if compact[sm] && parent[sm] == sm {
                thr = thr.min(o.snap_keep);
            }
            let ok = de < thr
                && !isbg[sm]
                && (!isbg[bg_] || (asrc < o.region_small && o.region_bg));
            if !ok {
                continue;
            }
            any_ok = true;
            match best_target[sm] {
                None => best_target[sm] = Some((de, bg_)),
                Some((cur_de, _)) if de < cur_de => best_target[sm] = Some((de, bg_)),
                _ => {}
            }
        }
        if !any_ok {
            break;
        }
        for (sm, slot) in best_target.iter().enumerate() {
            if let Some((_, tgt)) = *slot {
                parent[sm] = tgt;
            }
        }
        loop {
            let mut changed = false;
            let prev = parent.clone();
            for i in 0..n_comp {
                let nxt = prev[prev[i]];
                if nxt != parent[i] {
                    parent[i] = nxt;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut root: Vec<u32> = comp.iter().map(|&c| parent[c as usize] as u32).collect();
    if o.region_band > 0.0 {
        root = merge_bands(root, n_comp, up, &isbg, o, wu, hu, s);
    }
    if o.halo > 0.0 || o.halo_glow > 0.0 {
        root = split_bg_bands(root, n_comp, up, &isbg, o, wu, hu, s);
    }

    // Interior colour sampling (sh = 2 px inside root), fallback to all pixels.
    let mut cnt_all = vec![0.0_f64; n_comp];
    let mut sum_all = vec![[0.0_f64; 3]; n_comp];
    let mut cnt_in = vec![0.0_f64; n_comp];
    let mut sum_in = vec![[0.0_f64; 3]; n_comp];

    for y in 0..hu {
        let row = y * wu;
        for x in 0..wu {
            let idx = row + x;
            let r = root[idx] as usize;
            let p = idx * 3;
            let r_val = up[p] as f64;
            let g_val = up[p + 1] as f64;
            let b_val = up[p + 2] as f64;
            cnt_all[r] += 1.0;
            sum_all[r][0] += r_val;
            sum_all[r][1] += g_val;
            sum_all[r][2] += b_val;

            let is_inner = y >= 2
                && y + 2 < hu
                && x >= 2
                && x + 2 < wu
                && root[idx - 2 * wu] == root[idx]
                && root[idx + 2 * wu] == root[idx]
                && root[idx - 2] == root[idx]
                && root[idx + 2] == root[idx];
            if is_inner {
                cnt_in[r] += 1.0;
                sum_in[r][0] += r_val;
                sum_in[r][1] += g_val;
                sum_in[r][2] += b_val;
            }
        }
    }

    let mut rgb_r = vec![[0.0_f64; 3]; n_comp];
    for r in 0..n_comp {
        if cnt_in[r] >= 9.0 * ss {
            let d = cnt_in[r].max(1.0);
            rgb_r[r] = [sum_in[r][0] / d, sum_in[r][1] / d, sum_in[r][2] / d];
        } else {
            let d = cnt_all[r].max(1.0);
            rgb_r[r] = [sum_all[r][0] / d, sum_all[r][1] / d, sum_all[r][2] / d];
        }
    }

    let mut present = vec![false; n_comp];
    for &r in &root {
        present[r as usize] = true;
    }
    let mut roots: Vec<usize> = (0..n_comp).filter(|&r| present[r]).collect();
    roots.sort_by(|&a, &b| {
        cnt_all[b]
            .partial_cmp(&cnt_all[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    struct Group {
        orig_label: u16,
        lab: [f32; 3],
        rgb_sum: [f64; 3],
        weight: f64,
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut gid = vec![-1_i32; n_comp];
    for &r in &roots {
        if isbg[r] {
            continue;
        }
        let lab_i = rgb_f32_to_lab([
            rgb_r[r][0].clamp(0.0, 255.0) as f32,
            rgb_r[r][1].clamp(0.0, 255.0) as f32,
            rgb_r[r][2].clamp(0.0, 255.0) as f32,
        ]);
        let v = comps[r].orig_lbl;
        let mut matched = None;
        for (g, gr) in groups.iter_mut().enumerate() {
            if gr.orig_label == v && (lab_dist(gr.lab, lab_i) as f64) < o.region_group_de {
                matched = Some(g);
                gr.rgb_sum[0] += rgb_r[r][0] * cnt_all[r];
                gr.rgb_sum[1] += rgb_r[r][1] * cnt_all[r];
                gr.rgb_sum[2] += rgb_r[r][2] * cnt_all[r];
                gr.weight += cnt_all[r];
                break;
            }
        }
        if let Some(g) = matched {
            gid[r] = g as i32;
        } else {
            let g = groups.len();
            gid[r] = g as i32;
            groups.push(Group {
                orig_label: v,
                lab: lab_i,
                rgb_sum: [
                    rgb_r[r][0] * cnt_all[r],
                    rgb_r[r][1] * cnt_all[r],
                    rgb_r[r][2] * cnt_all[r],
                ],
                weight: cnt_all[r],
            });
        }
    }

    let g_count = groups.len();
    for r in 0..n_comp {
        if isbg[r] {
            gid[r] = g_count as i32;
        }
    }

    let mut out_lbl = vec![0_i32; n_pix];
    for i in 0..n_pix {
        out_lbl[i] = gid[root[i] as usize];
    }

    let mut colours = Vec::with_capacity(g_count + 1);
    for gr in &groups {
        let denom = gr.weight.max(1.0);
        colours.push([
            (gr.rgb_sum[0] / denom).round().clamp(0.0, 255.0) as u8,
            (gr.rgb_sum[1] / denom).round().clamp(0.0, 255.0) as u8,
            (gr.rgb_sum[2] / denom).round().clamp(0.0, 255.0) as u8,
        ]);
    }
    colours.push([255, 255, 255]);

    (out_lbl, g_count, colours)
}

fn apply_flat_blend(
    lbl: &mut [u16],
    bg: u16,
    up: &[u8],
    lab_c: &[[f32; 3]],
    rgb_c: &[[f32; 3]],
    o: &TraceOptions,
    wu: usize,
    hu: usize,
    s: usize,
) {
    let n_pix = wu * hu;
    let chroma_c: Vec<f32> = lab_c.iter().map(|c| c[1].hypot(c[2])).collect();
    let deep = (o.flat_blend_w * s as f64) as f32;
    let mut present = vec![false; bg as usize];
    for &v in lbl.iter() {
        if v < bg {
            present[v as usize] = true;
        }
    }

    for v in 0..bg {
        if !present[v as usize] {
            continue;
        }
        let m: Vec<bool> = lbl.iter().map(|&x| x == v).collect();
        let (n, cc, st) = connected_components_8_mask(&m, wu, hu);
        if n <= 1 {
            continue;
        }
        let dist = chamfer_dist_l2_3x3(&m, wu, hu);
        let mut thick = vec![false; n];
        for i in 0..n_pix {
            if dist[i] >= deep {
                thick[cc[i] as usize] = true;
            }
        }
        let mut boxes: Vec<Option<[usize; 4]>> = vec![None; n];
        for y in 0..hu {
            let row = y * wu;
            for x in 0..wu {
                let cid = cc[row + x] as usize;
                if cid == 0 {
                    continue;
                }
                match &mut boxes[cid] {
                    None => boxes[cid] = Some([y, y + 1, x, x + 1]),
                    Some(b) => {
                        b[0] = b[0].min(y);
                        b[1] = b[1].max(y + 1);
                        b[2] = b[2].min(x);
                        b[3] = b[3].max(x + 1);
                    }
                }
            }
        }
        for i in 1..n {
            if thick[i] || (st[i] as f64) >= 0.02 * (n_pix as f64) {
                continue;
            }
            let Some([by0, by1, bx0, bx1]) = boxes[i] else {
                continue;
            };
            let x0 = bx0.saturating_sub(1);
            let y0 = by0.saturating_sub(1);
            let x1 = (bx1 + 1).min(wu);
            let y1 = (by1 + 1).min(hu);
            let mut nb_cnt = vec![0_u64; bg as usize + 1];
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = y * wu + x;
                    if cc[idx] as usize == i {
                        continue;
                    }
                    // Check if 8-adjacent to component i.
                    let mut touches = false;
                    for dy in -1_isize..=1 {
                        let ny = y as isize + dy;
                        if ny < y0 as isize || ny >= y1 as isize {
                            continue;
                        }
                        for dx in -1_isize..=1 {
                            let nx = x as isize + dx;
                            if nx < x0 as isize || nx >= x1 as isize {
                                continue;
                            }
                            if cc[ny as usize * wu + nx as usize] as usize == i {
                                touches = true;
                                break;
                            }
                        }
                        if touches {
                            break;
                        }
                    }
                    if touches {
                        nb_cnt[lbl[idx] as usize] += 1;
                    }
                }
            }
            nb_cnt[v as usize] = 0;
            let mut nbs: Vec<(usize, u64)> = nb_cnt
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .map(|(k, &c)| (k, c))
                .collect();
            if nbs.len() < 2 {
                continue;
            }
            nbs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let a_ = nbs[0].0;
            let b_ = nbs[1].0;
            if lab_c[v as usize][0] < lab_c[a_][0].min(lab_c[b_][0]) - 5.0
                || chroma_c[v as usize] > chroma_c[a_].max(chroma_c[b_]) + 8.0
            {
                continue;
            }
            let ca = rgb_c[a_];
            let cb = rgb_c[b_];
            let cc_ = rgb_c[v as usize];
            let ab = [
                (cb[0] - ca[0]) as f64,
                (cb[1] - ca[1]) as f64,
                (cb[2] - ca[2]) as f64,
            ];
            let denom = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).max(1e-9);
            let t = ((cc_[0] - ca[0]) as f64 * ab[0]
                + (cc_[1] - ca[1]) as f64 * ab[1]
                + (cc_[2] - ca[2]) as f64 * ab[2])
                / denom;
            let perp = norm3([
                cc_[0] as f64 - (ca[0] as f64 + t * ab[0]),
                cc_[1] as f64 - (ca[1] as f64 + t * ab[1]),
                cc_[2] as f64 - (ca[2] as f64 + t * ab[2]),
            ]);
            if !(0.12 < t && t < 0.88) || perp >= o.flat_blend {
                continue;
            }
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = y * wu + x;
                    if cc[idx] as usize != i {
                        continue;
                    }
                    let p = idx * 3;
                    let px = rgb_u8_to_lab([up[p], up[p + 1], up[p + 2]]);
                    let da = lab_dist2(px, lab_c[a_]);
                    let db = lab_dist2(px, lab_c[b_]);
                    lbl[idx] = if da <= db { a_ as u16 } else { b_ as u16 };
                }
            }
        }
    }
}

fn edge_split(
    lbl: &mut [i32],
    bg: i32,
    colours: &[[u8; 3]],
    up: &[u8],
    o: &TraceOptions,
    wu: usize,
    hu: usize,
) {
    if colours.is_empty() || o.edge_split == 0 {
        return;
    }
    let white = [255.0_f64, 255.0, 255.0];
    let n_pix = wu * hu;
    for _ in 0..o.edge_split {
        let mut to_bg = Vec::new();
        for y in 0..hu {
            let row = y * wu;
            for x in 0..wu {
                let idx = row + x;
                let v = lbl[idx];
                if v == bg {
                    continue;
                }
                let mut touches_bg = false;
                'nbr: for dy in -1_isize..=1 {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= hu as isize {
                        continue;
                    }
                    for dx in -1_isize..=1 {
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= wu as isize {
                            continue;
                        }
                        if lbl[ny as usize * wu + nx as usize] == bg {
                            touches_bg = true;
                            break 'nbr;
                        }
                    }
                }
                if !touches_bg {
                    continue;
                }
                let ac = colours[v as usize];
                let a = [ac[0] as f64, ac[1] as f64, ac[2] as f64];
                let p = idx * 3;
                let c = [up[p] as f64, up[p + 1] as f64, up[p + 2] as f64];
                let ab = [white[0] - a[0], white[1] - a[1], white[2] - a[2]];
                let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                if l2 < 30.0 * 30.0 {
                    continue;
                }
                let t = ((c[0] - a[0]) * ab[0] + (c[1] - a[1]) * ab[1] + (c[2] - a[2]) * ab[2])
                    / l2.max(1e-9);
                if t < 0.5 {
                    continue;
                }
                let tc = t.clamp(0.0, 1.0);
                let perp = norm3([
                    c[0] - (a[0] + tc * ab[0]),
                    c[1] - (a[1] + tc * ab[1]),
                    c[2] - (a[2] + tc * ab[2]),
                ]);
                if perp <= o.blend_rgb {
                    to_bg.push(idx);
                }
            }
        }
        if to_bg.is_empty() || to_bg.len() == n_pix {
            break;
        }
        for idx in to_bg {
            lbl[idx] = bg;
        }
    }
}

/// 1:1 port of `kvtrace.py` `flat` path up to the clean region label map (before `_snap_shapes`).
pub fn prepare_regions_flat(
    flat_3x: &[u8],
    w: usize,
    h: usize,
    o: &TraceOptions,
) -> Result<RegionMap> {
    let s = o.scale;
    if w == 0 || h == 0 || s == 0 {
        bail!("invalid image dimensions {}x{} with scale {}", w, h, s);
    }
    let wu = w * s;
    let hu = h * s;
    if flat_3x.len() != wu * hu * 3 {
        bail!(
            "flat_3x length {} does not match {}x{}x3",
            flat_3x.len(),
            wu,
            hu
        );
    }

    // 1. Downsample 3x -> 1x box average (`f`), mimicking cv2.resize(flat, (W, H), INTER_AREA).
    let f = downsample_box(flat_3x, w, h, s);

    // 2. `_border_background`
    let bg1 = if o.bg_thresh > 0 {
        border_background(&f, w, h, o.bg_thresh)
    } else {
        vec![false; w * h]
    };
    let bg1_cnt = bg1.iter().filter(|&&b| b).count();
    let has_bg = (bg1_cnt as f64) / ((w * h) as f64) > 0.01;

    // 3. `_palette` (optional `flat_core` or standard 1x non-BG sampling)
    let mut centers: Option<Vec<[f32; 3]>> = None;
    if o.flat_core > 0.0 {
        let mut lab3 = vec![[0.0_f32; 3]; wu * hu];
        for i in 0..(wu * hu) {
            let p = i * 3;
            lab3[i] = rgb_u8_to_lab([flat_3x[p], flat_3x[p + 1], flat_3x[p + 2]]);
        }
        let mut core3 = vec![true; wu * hu];
        let thr = o.flat_core as f32;
        for y in 0..hu {
            let row = y * wu;
            for x in 0..wu {
                let idx = row + x;
                if y + 1 < hu && lab_dist(lab3[idx], lab3[idx + wu]) >= thr {
                    core3[idx] = false;
                    core3[idx + wu] = false;
                }
                if x + 1 < wu && lab_dist(lab3[idx], lab3[idx + 1]) >= thr {
                    core3[idx] = false;
                    core3[idx + 1] = false;
                }
                if has_bg && bg1[(y / s) * w + (x / s)] {
                    core3[idx] = false;
                }
            }
        }
        let core_pts: Vec<[f32; 3]> = lab3
            .iter()
            .zip(core3.iter())
            .filter_map(|(&pt, &ok)| if ok { Some(pt) } else { None })
            .collect();
        if core_pts.len() >= 1000 {
            let mut c = build_palette(&core_pts, o.n_colors, o.merge_de, 1);
            if o.flat_core_add > 0.0 && c.len() >= 2 {
                let mut f_pts = Vec::with_capacity(w * h);
                for i in 0..(w * h) {
                    if !has_bg || !bg1[i] {
                        let p = i * 3;
                        f_pts.push(rgb_u8_to_lab([f[p], f[p + 1], f[p + 2]]));
                    }
                }
                let old = build_palette(&f_pts, o.n_colors, o.merge_de, 1);
                let rgb_k: Vec<[f32; 3]> = c.iter().map(|&lab| lab_to_rgb_f32(lab)).collect();
                let rgb_o: Vec<[f32; 3]> = old.iter().map(|&lab| lab_to_rgb_f32(lab)).collect();
                let mut add = Vec::new();
                for (j, &old_j) in old.iter().enumerate() {
                    let min_d = c
                        .iter()
                        .map(|&ck| lab_dist(ck, old_j) as f64)
                        .fold(f64::INFINITY, f64::min);
                    if min_d < o.merge_de {
                        continue;
                    }
                    let ch_o = old_j[1].hypot(old_j[2]);
                    let mut blend = false;
                    'outer: for a_ in 0..c.len() {
                        for b_ in 0..c.len() {
                            if a_ == b_ {
                                continue;
                            }
                            let ab = [
                                rgb_k[b_][0] - rgb_k[a_][0],
                                rgb_k[b_][1] - rgb_k[a_][1],
                                rgb_k[b_][2] - rgb_k[a_][2],
                            ];
                            let den = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).max(1e-9);
                            let t = ((rgb_o[j][0] - rgb_k[a_][0]) * ab[0]
                                + (rgb_o[j][1] - rgb_k[a_][1]) * ab[1]
                                + (rgb_o[j][2] - rgb_k[a_][2]) * ab[2])
                                / den;
                            if !(0.12 < t && t < 0.88) {
                                continue;
                            }
                            let dist = ((rgb_o[j][0] - (rgb_k[a_][0] + t * ab[0])).powi(2)
                                + (rgb_o[j][1] - (rgb_k[a_][1] + t * ab[1])).powi(2)
                                + (rgb_o[j][2] - (rgb_k[a_][2] + t * ab[2])).powi(2))
                            .sqrt() as f64;
                            if dist >= o.flat_core_add {
                                continue;
                            }
                            if old_j[0] < c[a_][0].min(c[b_][0]) - 5.0 {
                                continue;
                            }
                            let ch_a = c[a_][1].hypot(c[a_][2]);
                            let ch_b = c[b_][1].hypot(c[b_][2]);
                            if ch_o > ch_a.max(ch_b) + 8.0 {
                                continue;
                            }
                            blend = true;
                            break 'outer;
                        }
                    }
                    if !blend {
                        add.push(old_j);
                    }
                }
                c.extend(add);
            }
            centers = Some(c);
        }
    }

    let mut centers = match centers {
        Some(c) => c,
        None => {
            let mut f_pts = Vec::with_capacity(w * h);
            for i in 0..(w * h) {
                if !has_bg || !bg1[i] {
                    let p = i * 3;
                    f_pts.push(rgb_u8_to_lab([f[p], f[p + 1], f[p + 2]]));
                }
            }
            build_palette(&f_pts, o.n_colors, o.merge_de, 1)
        }
    };

    if has_bg {
        centers.insert(0, [100.0_f32, 0.0, 0.0]);
    }
    let bg = centers.len() as u16;
    let mut lab_c = centers.clone();
    lab_c.push([100.0_f32, 0.0, 0.0]);
    let rgb_c: Vec<[f32; 3]> = lab_c.iter().map(|&l| lab_to_rgb_f32(l)).collect();

    // `_assign` on 3x `flat_3x` without storing full 3x Lab buffer.
    let c2: Vec<f32> = centers
        .iter()
        .map(|c| c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
        .collect();
    let n_pix = wu * hu;
    let mut lbl = vec![0_u16; n_pix];
    if !centers.is_empty() {
        for i in 0..n_pix {
            let p = i * 3;
            let x = rgb_u8_to_lab([flat_3x[p], flat_3x[p + 1], flat_3x[p + 2]]);
            let mut best_k = 0_usize;
            let mut best_s = f32::INFINITY;
            for (k, c) in centers.iter().enumerate() {
                let sc = c2[k] - 2.0_f32 * (x[0] * c[0] + x[1] * c[1] + x[2] * c[2]);
                if sc < best_s {
                    best_s = sc;
                    best_k = k;
                }
            }
            lbl[i] = best_k as u16;
        }
    }

    // Erode `bg1` (5x5), upscale nearest, and propagate 4-connected `(lbl == 0) | (lbl == BG)`.
    if has_bg {
        let core = erode_5x5_border_true(&bg1, w, h);
        let mut queue = VecDeque::new();
        for uy in 0..hu {
            let sy = uy / s;
            for ux in 0..wu {
                let sx = ux / s;
                if core[sy * w + sx] {
                    let idx = uy * wu + ux;
                    lbl[idx] = bg;
                    queue.push_back(idx);
                }
            }
        }
        while let Some(idx) = queue.pop_front() {
            let x = idx % wu;
            let y = idx / wu;
            let nbrs = [
                (idx.wrapping_sub(1), x > 0),
                (idx + 1, x + 1 < wu),
                (idx.wrapping_sub(wu), y > 0),
                (idx + wu, y + 1 < hu),
            ];
            for (nidx, ok) in nbrs {
                if ok && lbl[nidx] == 0 {
                    lbl[nidx] = bg;
                    queue.push_back(nidx);
                }
            }
        }
    }

    // 4. `flat_min` speck cleanup + dark hatching protection + dark edge anti-BG guard.
    if o.flat_min > 0.0 {
        let min_up = o.flat_min * (s * s) as f64;
        let keep_dk = if o.flat_dark > 0.0 {
            let dk_mask: Vec<bool> = lbl
                .iter()
                .map(|&v| v != bg && (lab_c[v as usize][0] as f64) < o.flat_dark)
                .collect();
            let (_, cc_d, st_d) = connected_components_8_mask(&dk_mask, wu, hu);
            Some(
                cc_d.into_iter()
                    .map(|cid| cid != 0 && (st_d[cid as usize] as f64) >= min_up)
                    .collect::<Vec<bool>>(),
            )
        } else {
            None
        };

        let mut visited = vec![false; n_pix];
        let mut unknown = vec![false; n_pix];
        let mut comp_buf = Vec::new();
        let mut queue = VecDeque::new();
        for start in 0..n_pix {
            let v = lbl[start];
            if v == bg || visited[start] {
                continue;
            }
            comp_buf.clear();
            visited[start] = true;
            queue.push_back(start);
            while let Some(idx) = queue.pop_front() {
                comp_buf.push(idx);
                let x = idx % wu;
                let y = idx / wu;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(hu - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(wu - 1);
                for ny in y0..=y1 {
                    let row = ny * wu;
                    for nx in x0..=x1 {
                        let nidx = row + nx;
                        if !visited[nidx] && lbl[nidx] == v {
                            visited[nidx] = true;
                            queue.push_back(nidx);
                        }
                    }
                }
            }
            if (comp_buf.len() as f64) < min_up {
                let is_dark_v = (lab_c[v as usize][0] as f64) < o.flat_dark;
                for &idx in &comp_buf {
                    if let Some(ref kdk) = keep_dk {
                        if is_dark_v && kdk[idx] {
                            continue;
                        }
                    }
                    unknown[idx] = true;
                }
            }
        }

        let any_unknown = unknown.iter().any(|&u| u);
        let all_unknown = unknown.iter().all(|&u| u);
        if any_unknown && !all_unknown {
            let mut new_lbl = exact_edt_refill(&unknown, &lbl, wu, hu);
            let mut has_dark = false;
            let mut has_src_art = false;
            let mut not_src_art = vec![true; n_pix];
            let mut dark_mask = vec![false; n_pix];
            for i in 0..n_pix {
                if !unknown[i] && lbl[i] != bg {
                    not_src_art[i] = false;
                    has_src_art = true;
                }
                if unknown[i] && (lab_c[lbl[i] as usize][0] as f64) < 85.0 && new_lbl[i] == bg {
                    dark_mask[i] = true;
                    has_dark = true;
                }
            }
            if has_dark && has_src_art {
                let art_lbl = exact_edt_refill(&not_src_art, &lbl, wu, hu);
                for i in 0..n_pix {
                    if dark_mask[i] {
                        new_lbl[i] = art_lbl[i];
                    }
                }
            }
            lbl = new_lbl;
        }
    }

    if o.flat_blend > 0.0 {
        apply_flat_blend(&mut lbl, bg, flat_3x, &lab_c, &rgb_c, o, wu, hu, s);
    }

    // 5. `_merge_regions` (with `_merge_bands` + `_split_bg_bands`).
    let (mut labels_3x, bg_label, mut colours) = if o.region {
        merge_regions(&lbl, bg, flat_3x, o, wu, hu, s)
    } else {
        let mut present = vec![false; bg as usize];
        for &v in &lbl {
            if v < bg {
                present[v as usize] = true;
            }
        }
        let active: Vec<u16> = (0..bg).filter(|&v| present[v as usize]).collect();
        let mut lbl1 = vec![0_u16; w * h];
        for y in 0..h {
            let sy = y * s + s / 2;
            for x in 0..w {
                let sx = x * s + s / 2;
                lbl1[y * w + x] = lbl[sy * wu + sx];
            }
        }
        let mut cols = vec![[255_u8, 255, 255]; bg as usize + 1];
        for &v in &active {
            let mut m1: Vec<bool> = lbl1.iter().map(|&x| x == v).collect();
            let sum1 = m1.iter().filter(|&&b| b).count();
            if sum1 >= 30 {
                let mut er = vec![false; w * h];
                for y in 0..h {
                    for x in 0..w {
                        let mut ok = true;
                        for dy in -1_isize..=1 {
                            let ny = y as isize + dy;
                            if ny < 0 || ny >= h as isize {
                                continue;
                            }
                            for dx in -1_isize..=1 {
                                let nx = x as isize + dx;
                                if nx < 0 || nx >= w as isize {
                                    continue;
                                }
                                if !m1[ny as usize * w + nx as usize] {
                                    ok = false;
                                }
                            }
                        }
                        er[y * w + x] = ok;
                    }
                }
                if er.iter().filter(|&&b| b).count() >= 15 {
                    m1 = er;
                }
            }
            let mut sum = [0.0_f64; 3];
            let mut cnt = 0_usize;
            for (i, &take) in m1.iter().enumerate() {
                if take {
                    let p = i * 3;
                    sum[0] += f[p] as f64;
                    sum[1] += f[p + 1] as f64;
                    sum[2] += f[p + 2] as f64;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                for (i, &lv) in lbl.iter().enumerate() {
                    if lv == v {
                        let p = i * 3;
                        sum[0] += flat_3x[p] as f64;
                        sum[1] += flat_3x[p + 1] as f64;
                        sum[2] += flat_3x[p + 2] as f64;
                        cnt += 1;
                    }
                }
            }
            let d = cnt.max(1) as f64;
            cols[v as usize] = [
                (sum[0] / d).round().clamp(0.0, 255.0) as u8,
                (sum[1] / d).round().clamp(0.0, 255.0) as u8,
                (sum[2] / d).round().clamp(0.0, 255.0) as u8,
            ];
        }
        (
            lbl.into_iter().map(|v| v as i32).collect(),
            bg as usize,
            cols,
        )
    };

    if o.white_fix > 0.0 && bg_label > 0 {
        let mut tot = vec![0.0_f64; bg_label + 1];
        let mut wht = vec![0.0_f64; bg_label + 1];
        for y in 0..h {
            let sy = y * s + s / 2;
            for x in 0..w {
                let sx = x * s + s / 2;
                let v = labels_3x[sy * wu + sx] as usize;
                tot[v] += 1.0;
                let p = (y * w + x) * 3;
                if f[p].min(f[p + 1]).min(f[p + 2]) >= 248 {
                    wht[v] += 1.0;
                }
            }
        }
        for v in 0..bg_label {
            let lab = rgb_u8_to_lab(colours[v]);
            if lab[0] >= 85.0
                && lab[1].hypot(lab[2]) <= 6.0
                && tot[v] > 0.0
                && (wht[v] / tot[v]) >= o.white_fix
            {
                colours[v] = [255, 255, 255];
            }
        }
    }

    if o.edge_split > 0 && has_bg {
        edge_split(
            &mut labels_3x,
            bg_label as i32,
            &colours,
            flat_3x,
            o,
            wu,
            hu,
        );
    }

    let mut counts = vec![0_usize; bg_label];
    for &v in &labels_3x {
        if v >= 0 && (v as usize) < bg_label {
            counts[v as usize] += 1;
        }
    }
    let active_labels: Vec<i32> = (0..bg_label)
        .filter(|&v| counts[v] > 0)
        .map(|v| v as i32)
        .collect();

    Ok(RegionMap {
        width: w,
        height: h,
        scale: s,
        has_bg,
        bg_label: bg_label as i32,
        labels_3x,
        active_labels,
        colours,
        f_1x: f,
    })
}

/// Counts compact island components (for test verification of lattice/dot preservation).
pub fn count_small_islands_3x(map: &RegionMap, min_area_1x: f64, max_area_1x: f64) -> usize {
    let wu = map.width * map.scale;
    let hu = map.height * map.scale;
    let ss = (map.scale * map.scale) as f64;
    let lo = min_area_1x * ss;
    let hi = max_area_1x * ss;
    let mut visited = vec![false; wu * hu];
    let mut queue = VecDeque::new();
    let mut count = 0_usize;

    for start in 0..(wu * hu) {
        let v = map.labels_3x[start];
        if v == map.bg_label || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut area = 0_usize;
        let mut touches_edge = false;
        let mut ring_nb: HashMap<i32, usize> = HashMap::new();
        while let Some(idx) = queue.pop_front() {
            area += 1;
            let x = idx % wu;
            let y = idx / wu;
            if x == 0 || y == 0 || x + 1 == wu || y + 1 == hu {
                touches_edge = true;
            }
            let nbrs = [
                (idx.wrapping_sub(1), x > 0),
                (idx + 1, x + 1 < wu),
                (idx.wrapping_sub(wu), y > 0),
                (idx + wu, y + 1 < hu),
            ];
            for (nidx, ok) in nbrs {
                if !ok {
                    continue;
                }
                let nv = map.labels_3x[nidx];
                if nv == v {
                    if !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back(nidx);
                    }
                } else {
                    *ring_nb.entry(nv).or_insert(0) += 1;
                }
            }
        }
        let af = area as f64;
        if !touches_edge && af >= lo && af <= hi {
            let tot: usize = ring_nb.values().sum();
            let best = ring_nb.values().copied().max().unwrap_or(0);
            if tot > 0 && (best as f64) / (tot as f64) >= 0.85 {
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_rect(
        buf: &mut [u8],
        w: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        rgb: [u8; 3],
    ) {
        for y in y0..y1 {
            for x in x0..x1 {
                let p = (y * w + x) * 3;
                buf[p..p + 3].copy_from_slice(&rgb);
            }
        }
    }

    #[test]
    fn border_background_distinguishes_outer_vs_enclosed_and_colored() {
        let w = 20;
        let h = 20;
        let mut img = vec![255_u8; w * h * 3];
        // Colored frame [4..16, 4..16] with pure white hole inside [7..13, 7..13].
        paint_rect(&mut img, w, 4, 4, 16, 16, [20, 80, 180]);
        paint_rect(&mut img, w, 7, 7, 13, 13, [255, 255, 255]);
        let bg = border_background(&img, w, h, 10);
        assert!(bg[0]);
        assert!(!bg[5 * w + 5]); // colored frame
        assert!(!bg[10 * w + 10]); // enclosed white hole is NOT background

        // Colored border -> no background.
        let img_dark = vec![30_u8; w * h * 3];
        let bg_dark = border_background(&img_dark, w, h, 10);
        assert!(bg_dark.iter().all(|&b| !b));
    }

    #[test]
    fn flat_min_removes_specks_and_protects_dark_hatching_and_dark_edges() {
        // 16x16 1x -> 48x48 3x image on pure white background.
        let w = 16;
        let h = 16;
        let s = 3;
        let wu = w * s;
        let hu = h * s;
        let mut flat = vec![255_u8; wu * hu * 3];

        // Main blue object [6..42, 6..42]
        paint_rect(&mut flat, wu, 6, 6, 42, 42, [30, 100, 210]);
        // Small red speck inside blue (2x2 in 3x = 4 px < flat_min*9 = 18) -> must be removed.
        paint_rect(&mut flat, wu, 20, 20, 22, 22, [220, 40, 40]);
        // Two touching dark hatching pieces (each 3x3 = 9 px < 18, combined = 18 >= 18) -> protected by flat_dark.
        paint_rect(&mut flat, wu, 12, 12, 15, 15, [10, 10, 10]);
        paint_rect(&mut flat, wu, 15, 15, 18, 18, [22, 22, 22]);
        // Small dark speck at outer edge of blue [4..6, 20..23] (6 px < 18, touches white BG) -> must NOT turn BG.
        paint_rect(&mut flat, wu, 4, 20, 6, 23, [15, 15, 15]);

        let mut opts = TraceOptions::clean_ai();
        opts.region = false;
        opts.halo = 0.0;
        opts.halo_glow = 0.0;
        opts.flat_min = 2.0;

        let map = prepare_regions_flat(&flat, w, h, &opts).unwrap();
        assert!(map.has_bg);
        // Red speck at (21, 21) should be gone (blue).
        let c_speck = map.colours[map.labels_3x[21 * wu + 21] as usize];
        assert!(c_speck[2] > 150 && c_speck[0] < 80, "red speck not refilled: {c_speck:?}");
        // Dark hatching at (13, 13) should survive.
        let c_hatch = map.colours[map.labels_3x[13 * wu + 13] as usize];
        assert!(c_hatch[0] < 50 && c_hatch[1] < 50 && c_hatch[2] < 50, "dark hatching lost: {c_hatch:?}");
        // Dark edge speck at (5, 21) should refill to artwork (blue), never BG.
        assert_ne!(map.labels_3x[21 * wu + 5], map.bg_label, "dark edge speck leaked to BG");
    }

    #[test]
    fn merge_regions_cleans_halo_and_preserves_compact_lattice_islands() {
        // 32x32 1x -> 96x96 3x synthetic image:
        // - White border background
        // - Thin 2px cream glow rim (L >= 97) outside object
        // - Thin 2px light-blue blend halo between object and white
        // - Warm brown/orange body containing 4 compact 4x4 (1x) = 12x12 (3x) lattice squares
        //   whose Lab dE to the body is ~7.5 (between snap_keep=4 and region_de_small=10!)
        let w = 32;
        let h = 32;
        let s = 3;
        let wu = w * s;
        let hu = h * s;
        let mut flat = vec![255_u8; wu * hu * 3];

        // Glow ring [16..80, 16..80] (near-white L >= 97)
        paint_rect(&mut flat, wu, 16, 16, 80, 80, [249, 249, 246]);
        // Blend halo [18..78, 18..78] (~60% toward white from body)
        paint_rect(&mut flat, wu, 18, 18, 78, 78, [232, 184, 152]);
        // Main orange-brown body [20..76, 20..76]
        let body = [195, 85, 35];
        paint_rect(&mut flat, wu, 20, 20, 76, 76, body);

        // 4 compact lattice squares of size 12x12 3x (16 1x px >= snap_min=6, < region_small=60),
        // colour close enough (dE ~ 8.5) that without `snap_keep=4` they would merge into `body`!
        let lattice_col = [165, 68, 26];
        let sqs = [(27, 27), (54, 27), (27, 54), (54, 54)];
        for &(x0, y0) in &sqs {
            paint_rect(&mut flat, wu, x0, y0, x0 + 12, y0 + 12, lattice_col);
        }

        let opts = TraceOptions::clean_ai();
        let map = prepare_regions_flat(&flat, w, h, &opts).unwrap();

        assert!(map.has_bg);
        assert!(
            map.active_labels.len() >= 2 && map.active_labels.len() <= 6,
            "unexpected group count: {}",
            map.active_labels.len()
        );
        // Outer glow pixel (16, 48) must become background.
        assert_eq!(map.labels_3x[48 * wu + 16], map.bg_label, "glow halo not removed");
        // All 4 compact lattice squares must remain distinct from the surrounding body!
        let body_lbl = map.labels_3x[22 * wu + 22];
        assert_ne!(body_lbl, map.bg_label);
        for &(x0, y0) in &sqs {
            let l_sq = map.labels_3x[(y0 + 5) * wu + (x0 + 5)];
            assert_ne!(l_sq, body_lbl, "compact lattice square at ({x0},{y0}) merged into body");
            assert_ne!(l_sq, map.bg_label);
        }
    }
}
