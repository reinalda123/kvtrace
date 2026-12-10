use std::collections::HashMap;

use crate::color::{lab_to_rgb_u8, rgb_u8_to_lab};
use crate::options::TraceOptions;
use crate::raster::{fill_poly_shift4_u16, to_shift4_polys};
use crate::region::RegionMap;
use crate::shape::{Shape, flatten_ops};

/// Which shape index (`1..=shapes.len()`, `0` = bare page) is visible at each `(ss*H) x (ss*W)` pixel.
pub fn index_map(w: usize, h: usize, shapes: &[Shape], ss: usize) -> Vec<u16> {
    let w_ss = w * ss;
    let h_ss = h * ss;
    let mut idx = vec![0_u16; w_ss * h_ss];
    for (i, sh) in shapes.iter().enumerate() {
        let flat = flatten_ops(&sh.ops, ss as f64, 8);
        if flat.is_empty() {
            continue;
        }
        let polys = to_shift4_polys(&flat, true);
        fill_poly_shift4_u16(&mut idx, w_ss, h_ss, &polys, (i + 1) as u16);
    }
    idx
}

/// Symmetric `n x n` shared 4-neighbor border-length matrix between color ids `0..n` (ignoring `n`).
pub fn border_matrix(cm: &[usize], w: usize, h: usize, n: usize) -> Vec<u64> {
    let stride = n + 1;
    let mut e = vec![0_u64; stride * stride];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let a = cm[row + x];
            if x + 1 < w {
                let b = cm[row + x + 1];
                if a != b {
                    e[a * stride + b] += 1;
                    e[b * stride + a] += 1;
                }
            }
            if y + 1 < h {
                let b = cm[row + w + x];
                if a != b {
                    e[a * stride + b] += 1;
                    e[b * stride + a] += 1;
                }
            }
        }
    }
    let mut out = vec![0_u64; n * n];
    for r in 0..n {
        for c in 0..n {
            out[r * n + c] = e[r * stride + c];
        }
    }
    out
}

#[inline]
fn dist_lab64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    (dl * dl + da * da + db * db).sqrt()
}

#[allow(clippy::too_many_arguments)]
pub fn ward_merge(
    uniq: &[[u8; 3]],
    wt: &[f64],
    e_mat: &[u64],
    k_target: usize,
    cap: f64,
    keep: f64,
    slack: f64,
    min_edge: f64,
    palette_light: bool,
    palette_big: f64,
    palette_big_de: f64,
) -> HashMap<[u8; 3], [u8; 3]> {
    let n = uniq.len();
    let mut nb: Vec<Vec<usize>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::new();
        for q in 0..n {
            if (e_mat[i * n + q] as f64) >= min_edge {
                row.push(q);
            }
        }
        nb.push(row);
    }

    let lc: Vec<[f64; 3]> = uniq
        .iter()
        .map(|&c| {
            let l = rgb_u8_to_lab(c);
            [l[0] as f64, l[1] as f64, l[2] as f64]
        })
        .collect();
    let mut cl: Vec<usize> = (0..n).collect();
    let mut cen = lc.clone();
    let mut cw = wt.to_vec();

    let mut capm = vec![cap; n];
    if palette_big > 0.0 {
        let tot_w: f64 = cw.iter().sum::<f64>().max(1e-9);
        for i in 0..n {
            if cw[i] / tot_w >= palette_big {
                capm[i] = cap.min(palette_big_de);
            }
        }
    }

    let mut alive = vec![true; n];
    let white: Vec<bool> = uniq.iter().map(|&c| c == [255, 255, 255]).collect();
    let mut mem: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();

    let contrast_ok = |a: usize,
                       b: usize,
                       c: [f64; 3],
                       cl: &[usize],
                       cen: &[[f64; 3]],
                       mem: &[Vec<usize>]|
     -> bool {
        for &m in mem[a].iter().chain(mem[b].iter()) {
            for &q in &nb[m] {
                let g = cl[q];
                let cq = if g == a || g == b { c } else { cen[g] };
                let d0 = dist_lab64(lc[m], lc[q]);
                let d1 = dist_lab64(c, cq);
                if d1 < keep * d0 && (d0 - d1) > slack {
                    return false;
                }
            }
        }
        true
    };

    let cap2 = cap * cap;
    let mut alive_cnt = n;
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();

    while alive_cnt > k_target {
        let ids: Vec<usize> = (0..n).filter(|&i| alive[i]).collect();
        cands.clear();
        for ii in 0..ids.len() {
            let a = ids[ii];
            if white[a] {
                continue;
            }
            for &b in &ids[(ii + 1)..] {
                if white[b] {
                    continue;
                }
                let dl = cen[a][0] - cen[b][0];
                let da = cen[a][1] - cen[b][1];
                let db = cen[a][2] - cen[b][2];
                let d2 = dl * dl + da * da + db * db;
                if d2 > cap2 {
                    continue;
                }
                let cost = d2 * (cw[a] * cw[b]) / (cw[a] + cw[b]);
                if cost.is_finite() {
                    cands.push((cost, a, b));
                }
            }
        }

        cands.sort_by(|x, y| {
            x.0.partial_cmp(&y.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| x.1.cmp(&y.1))
                .then_with(|| x.2.cmp(&y.2))
        });

        let mut chosen: Option<(usize, usize, [f64; 3])> = None;
        for &(_, a, b) in &cands {
            let wsum = cw[a] + cw[b];
            let c = [
                (cen[a][0] * cw[a] + cen[b][0] * cw[b]) / wsum,
                (cen[a][1] * cw[a] + cen[b][1] * cw[b]) / wsum,
                (cen[a][2] * cw[a] + cen[b][2] * cw[b]) / wsum,
            ];
            let mm_any_lt98 = mem[a]
                .iter()
                .chain(mem[b].iter())
                .any(|&m| lc[m][0] < 98.0);
            let light_ok = !(palette_light && c[0] >= 98.8 && mm_any_lt98);
            if !light_ok {
                continue;
            }
            let cap_ok = mem[a]
                .iter()
                .chain(mem[b].iter())
                .all(|&m| dist_lab64(lc[m], c) <= capm[m]);
            if !cap_ok {
                continue;
            }
            if contrast_ok(a, b, c, &cl, &cen, &mem) {
                chosen = Some((a, b, c));
                break;
            }
        }

        let Some((a, b, c)) = chosen else {
            break;
        };
        cen[a] = c;
        cw[a] += cw[b];
        for &m in &mem[b] {
            cl[m] = a;
        }
        let mb = std::mem::take(&mut mem[b]);
        mem[a].extend(mb);
        alive[b] = false;
        alive_cnt -= 1;
    }

    let mut remap = HashMap::with_capacity(n);
    for g in 0..n {
        if !alive[g] {
            continue;
        }
        let c = if mem[g].len() == 1 {
            uniq[g]
        } else {
            lab_to_rgb_u8([cen[g][0] as f32, cen[g][1] as f32, cen[g][2] as f32])
        };
        for &i in &mem[g] {
            remap.insert(uniq[i], c);
        }
    }
    remap
}

/// Exact port of `_reduce_palette` in `src/kvtrace.py`.
pub fn reduce_palette(shapes: &mut [Shape], w: usize, h: usize, o: &TraceOptions) {
    if o.palette == 0 || shapes.is_empty() {
        return;
    }
    let mut uniq: Vec<[u8; 3]> = shapes.iter().map(|s| s.rgb).collect();
    uniq.sort_unstable();
    uniq.dedup();
    let n = uniq.len();
    if n <= o.palette {
        return;
    }

    let mut pos = HashMap::with_capacity(n);
    for (i, &c) in uniq.iter().enumerate() {
        pos.insert(c, i);
    }

    let mut ci = Vec::with_capacity(shapes.len() + 1);
    ci.push(n);
    for sh in shapes.iter() {
        ci.push(pos[&sh.rgb]);
    }

    let ss = 2_usize;
    let idx = index_map(w, h, shapes, ss);
    let cm: Vec<usize> = idx.into_iter().map(|v| ci[v as usize]).collect();
    let mut counts = vec![0_u64; n + 1];
    for &c in &cm {
        counts[c] += 1;
    }
    let ss2 = (ss * ss) as f64;
    let wt: Vec<f64> = counts[..n]
        .iter()
        .map(|&cnt| cnt as f64 / ss2 + 0.25)
        .collect();
    let e_mat = border_matrix(&cm, w * ss, h * ss, n);
    let remap = ward_merge(
        &uniq,
        &wt,
        &e_mat,
        o.palette,
        o.palette_cap,
        o.palette_keep,
        o.palette_slack,
        8.0,
        o.palette_light,
        o.palette_big,
        o.palette_big_de,
    );
    for sh in shapes.iter_mut() {
        if let Some(&nc) = remap.get(&sh.rgb) {
            sh.rgb = nc;
        }
    }
}

/// Exact port of `_reduce_labels` in `src/kvtrace.py`.
pub fn reduce_labels(map: &mut RegionMap, o: &TraceOptions) {
    if o.palette == 0 || map.active_labels.is_empty() {
        return;
    }
    let mut uniq: Vec<[u8; 3]> = map
        .active_labels
        .iter()
        .map(|&v| map.colours[v as usize])
        .collect();
    uniq.sort_unstable();
    uniq.dedup();
    let n = uniq.len();
    if n <= o.palette {
        return;
    }

    let mut pos = HashMap::with_capacity(n);
    for (i, &c) in uniq.iter().enumerate() {
        pos.insert(c, i);
    }

    let bg = map.bg_label.max(0) as usize;
    let mut lut = vec![n; bg + 1];
    for &v in &map.active_labels {
        lut[v as usize] = pos[&map.colours[v as usize]];
    }
    let cm: Vec<usize> = map
        .labels_3x
        .iter()
        .map(|&v| lut[(v.max(0) as usize).min(bg)])
        .collect();
    let mut counts = vec![0_u64; n + 1];
    for &c in &cm {
        counts[c] += 1;
    }
    let ss2 = (map.scale * map.scale) as f64;
    let wt: Vec<f64> = counts[..n]
        .iter()
        .map(|&cnt| cnt as f64 / ss2 + 0.25)
        .collect();
    let wu = map.width * map.scale;
    let hu = map.height * map.scale;
    let e_mat = border_matrix(&cm, wu, hu, n);
    let remap = ward_merge(
        &uniq,
        &wt,
        &e_mat,
        o.palette,
        o.palette_cap,
        o.palette_keep,
        o.palette_slack,
        8.0 * map.scale as f64 / 2.0,
        o.palette_light,
        o.palette_big,
        o.palette_big_de,
    );

    let mut first: HashMap<[u8; 3], i32> = HashMap::new();
    let mut lut2: Vec<i32> = (0..=(bg as i32)).collect();
    let mut new_active = Vec::new();
    for &v in &map.active_labels {
        let c = remap[&map.colours[v as usize]];
        if let Some(&fv) = first.get(&c) {
            lut2[v as usize] = fv;
        } else {
            first.insert(c, v);
            new_active.push(v);
            map.colours[v as usize] = c;
        }
    }
    for lv in &mut map.labels_3x {
        if *lv >= 0 && (*lv as usize) <= bg {
            *lv = lut2[*lv as usize];
        }
    }
    map.active_labels = new_active;
}

/// Snaps near-white neutral fill colors (`Lab L >= ws && chroma <= 5.0`) to `[255, 255, 255]`.
pub fn apply_white_snap(shapes: &mut [Shape], ws: f64) {
    if ws <= 0.0 {
        return;
    }
    for sh in shapes.iter_mut() {
        let lab = rgb_u8_to_lab(sh.rgb);
        if (lab[0] as f64) >= ws && lab[1].hypot(lab[2]) <= 5.0_f32 {
            sh.rgb = [255, 255, 255];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ward_merge_preserves_white_and_merges_close_pairs() {
        let uniq = vec![[100, 50, 50], [102, 51, 51], [20, 120, 200], [255, 255, 255]];
        let wt = vec![100.0, 10.0, 200.0, 500.0];
        let e = vec![0_u64; 16];
        let remap = ward_merge(&uniq, &wt, &e, 3, 10.0, 0.7, 3.0, 8.0, false, 0.0, 0.0);
        assert_eq!(remap[&[255, 255, 255]], [255, 255, 255]);
        assert_eq!(remap[&[100, 50, 50]], remap[&[102, 51, 51]]);
        assert_eq!(remap[&[20, 120, 200]], [20, 120, 200]);
    }
}
