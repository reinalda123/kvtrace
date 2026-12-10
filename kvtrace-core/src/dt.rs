/// Exact 2D Euclidean Distance Transform nearest-site indices, matching
/// `scipy.ndimage.distance_transform_edt(query_mask, return_indices=True)`.
///
/// Pixels with `query_mask[i] == false` are 0-distance sites; pixels with
/// `query_mask[i] == true` receive the flat index `ny * w + nx` of the nearest `false` site.
pub fn exact_edt_indices(query_mask: &[bool], w: usize, h: usize) -> Vec<u32> {
    assert_eq!(query_mask.len(), w * h);
    let len = w * h;
    let mut col_ny = vec![u32::MAX; len];

    // Pass 1: 1D nearest `false` row per column.
    for x in 0..w {
        let mut last = u32::MAX;
        for y in 0..h {
            let idx = y * w + x;
            if !query_mask[idx] {
                last = y as u32;
            }
            col_ny[idx] = last;
        }
        let mut next = u32::MAX;
        for y in (0..h).rev() {
            let idx = y * w + x;
            if !query_mask[idx] {
                next = y as u32;
                col_ny[idx] = y as u32;
            } else if next != u32::MAX {
                let prev = col_ny[idx];
                if prev == u32::MAX || (next as usize - y) < (y - prev as usize) {
                    col_ny[idx] = next;
                }
            }
        }
    }

    // Pass 2: Felzenszwalb-Huttenlocher lower envelope of parabolas per row.
    let mut out = vec![0_u32; len];
    let mut v = Vec::<usize>::with_capacity(w);
    let mut g = Vec::<i64>::with_capacity(w);

    for y in 0..h {
        let row = y * w;
        v.clear();
        g.clear();
        for q in 0..w {
            let ny = col_ny[row + q];
            if ny == u32::MAX {
                continue;
            }
            let dy = y as i64 - ny as i64;
            let gq = dy * dy;
            let q2 = q as i64;
            while v.len() >= 2 {
                let m = v.len();
                let q1 = v[m - 1] as i64;
                let g1 = g[m - 1];
                let q0 = v[m - 2] as i64;
                let g0 = g[m - 2];
                // Pop (q1, g1) when s(q1, q2) <= s(q0, q1).
                let lhs = ((q2 * q2 + gq) - (q1 * q1 + g1)) * (q1 - q0);
                let rhs = ((q1 * q1 + g1) - (q0 * q0 + g0)) * (q2 - q1);
                if lhs <= rhs {
                    v.pop();
                    g.pop();
                } else {
                    break;
                }
            }
            v.push(q);
            g.push(gq);
        }

        if v.is_empty() {
            for x in 0..w {
                out[row + x] = (row + x) as u32;
            }
            continue;
        }

        let mut k = 0_usize;
        let m = v.len();
        for x in 0..w {
            let xi = x as i64;
            while k + 1 < m {
                let dx0 = xi - v[k] as i64;
                let dx1 = xi - v[k + 1] as i64;
                if dx1 * dx1 + g[k + 1] <= dx0 * dx0 + g[k] {
                    k += 1;
                } else {
                    break;
                }
            }
            let nx = v[k];
            let ny = col_ny[row + nx] as usize;
            out[row + x] = (ny * w + nx) as u32;
        }
    }

    out
}

/// Refill `src` at pixels where `query_mask[i] == true` from the exact Euclidean nearest `false` pixel.
pub fn exact_edt_refill<T: Copy>(query_mask: &[bool], src: &[T], w: usize, h: usize) -> Vec<T> {
    assert_eq!(src.len(), w * h);
    let idx = exact_edt_indices(query_mask, w, h);
    idx.into_iter().map(|p| src[p as usize]).collect()
}

/// Two-pass 3x3 chamfer L2 distance transform matching `cv2.distanceTransform(m, cv2.DIST_L2, 3)`.
///
/// Pixels with `nonzero_mask[i] == false` have distance `0.0`; pixels with `true` receive
/// the chamfer distance to the nearest `false` pixel using `HV = 0.955` and `DIAG = 1.3693`.
pub fn chamfer_dist_l2_3x3(nonzero_mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    assert_eq!(nonzero_mask.len(), w * h);
    const HV: f32 = 0.955_f32;
    const DIAG: f32 = 1.3693_f32;
    const INF: f32 = 1.0e9_f32;

    let mut d = vec![INF; w * h];
    for (i, &nz) in nonzero_mask.iter().enumerate() {
        if !nz {
            d[i] = 0.0_f32;
        }
    }
    if w == 0 || h == 0 {
        return d;
    }

    // Forward pass.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let mut v = d[idx];
            if v == 0.0 {
                continue;
            }
            if y > 0 {
                let prev = (y - 1) * w;
                if x > 0 {
                    v = v.min(d[prev + x - 1] + DIAG);
                }
                v = v.min(d[prev + x] + HV);
                if x + 1 < w {
                    v = v.min(d[prev + x + 1] + DIAG);
                }
            }
            if x > 0 {
                v = v.min(d[row + x - 1] + HV);
            }
            d[idx] = v;
        }
    }

    // Backward pass.
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let idx = row + x;
            let mut v = d[idx];
            if v == 0.0 {
                continue;
            }
            if y + 1 < h {
                let next = (y + 1) * w;
                if x + 1 < w {
                    v = v.min(d[next + x + 1] + DIAG);
                }
                v = v.min(d[next + x] + HV);
                if x > 0 {
                    v = v.min(d[next + x - 1] + DIAG);
                }
            }
            if x + 1 < w {
                v = v.min(d[row + x + 1] + HV);
            }
            d[idx] = v;
        }
    }

    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_edt_matches_bruteforce() {
        let w = 13;
        let h = 11;
        let mut mask = vec![true; w * h];
        let sites = [(2, 1), (10, 3), (5, 9), (0, 10), (12, 0)];
        for &(sx, sy) in &sites {
            mask[sy * w + sx] = false;
        }
        let got = exact_edt_indices(&mask, w, h);
        for y in 0..h {
            for x in 0..w {
                let g = got[y * w + x] as usize;
                let gx = g % w;
                let gy = g / w;
                assert!(!mask[g]);
                let gd2 = (gx as isize - x as isize).pow(2) + (gy as isize - y as isize).pow(2);
                let best_d2 = sites
                    .iter()
                    .map(|&(sx, sy)| {
                        (sx as isize - x as isize).pow(2) + (sy as isize - y as isize).pow(2)
                    })
                    .min()
                    .unwrap();
                assert_eq!(gd2, best_d2, "mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn chamfer_3x3_matches_opencv() {
        let w = 5;
        let h = 5;
        let mut m = vec![true; w * h];
        m[2 * w + 2] = false;
        let d = chamfer_dist_l2_3x3(&m, w, h);
        let expected = [
            [2.7386_f32, 2.3243, 1.91],
            [2.3243, 1.3693, 0.955],
            [1.91, 0.955, 0.0],
        ];
        for y in 0..3 {
            for x in 0..3 {
                assert!(
                    (d[y * w + x] - expected[y][x]).abs() < 1e-4,
                    "({x},{y}): got {}, expected {}",
                    d[y * w + x],
                    expected[y][x]
                );
            }
        }
    }
}
