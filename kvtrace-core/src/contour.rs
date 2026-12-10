use std::collections::HashMap;

#[inline]
fn reflect101(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = len as isize - 1;
    loop {
        if idx < 0 {
            idx = -idx;
        } else if idx > last {
            idx = 2 * last - idx;
        } else {
            return idx as usize;
        }
    }
}

/// Separable Gaussian blur matching `cv2.GaussianBlur(src, (0, 0), sigma)` on `CV_32F`
/// with `BORDER_REFLECT_101` and automatic kernel size `round(sigma * 8 + 1) | 1`.
pub fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    assert_eq!(src.len(), w * h);
    if sigma <= 0.0 || w == 0 || h == 0 {
        return src.to_vec();
    }

    let ksize = (((sigma * 8.0 + 1.0).round_ties_even() as usize) | 1).max(1);
    if ksize <= 1 {
        return src.to_vec();
    }
    let r = (ksize / 2) as isize;
    let inv_2s2 = -0.5_f64 / (sigma * sigma);
    let mut kernel = Vec::with_capacity(ksize);
    let mut ksum = 0.0_f64;
    for i in -r..=r {
        let w_val = ((i * i) as f64 * inv_2s2).exp();
        kernel.push(w_val);
        ksum += w_val;
    }
    let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / ksum) as f32).collect();

    let mut tmp = vec![0.0_f32; w * h];
    let mut out = vec![0.0_f32; w * h];

    // Horizontal pass.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel_f32.iter().enumerate() {
                let sx = reflect101(x as isize + (ki as isize - r), w);
                acc += src[row + sx] * kw;
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass.
    for y in 0..h {
        let out_row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel_f32.iter().enumerate() {
                let sy = reflect101(y as isize + (ki as isize - r), h);
                acc += tmp[sy * w + x] * kw;
            }
            out[out_row + x] = acc;
        }
    }

    out
}

/// 1D circular minimum filter matching `scipy.ndimage.minimum_filter1d(..., size, mode="wrap")`.
pub fn minimum_filter1d_wrap_bool(src: &[bool], size: usize) -> Vec<bool> {
    let n = src.len();
    if n == 0 || size <= 1 {
        return src.to_vec();
    }
    let half_lo = (size / 2) as isize;
    let half_hi = (size - 1 - size / 2) as isize;
    let mut out = vec![false; n];
    let ni = n as isize;
    for i in 0..n {
        let mut all = true;
        for d in -half_lo..=half_hi {
            let j = (i as isize + d).rem_euclid(ni) as usize;
            if !src[j] {
                all = false;
                break;
            }
        }
        out[i] = all;
    }
    out
}

/// 1D Gaussian filter matching `scipy.ndimage.gaussian_filter1d(src, sigma, axis=0, mode=...)`
/// for 2D point sequences `[f64; 2]`.
pub fn gaussian_filter1d_pts(src: &[[f64; 2]], sigma: f64, wrap: bool) -> Vec<[f64; 2]> {
    let n = src.len();
    if n == 0 || sigma <= 0.0 {
        return src.to_vec();
    }
    let lw = (4.0 * sigma + 0.5) as isize;
    if lw <= 0 {
        return src.to_vec();
    }
    let mut weights = Vec::with_capacity((2 * lw + 1) as usize);
    let sigma2 = sigma * sigma;
    let mut sum = 0.0_f64;
    for x in -lw..=lw {
        let w = (-0.5 * (x * x) as f64 / sigma2).exp();
        weights.push(w);
        sum += w;
    }
    for w in &mut weights {
        *w /= sum;
    }

    let mut out = vec![[0.0_f64; 2]; n];
    let ni = n as isize;
    for i in 0..n {
        let mut acc = [0.0_f64; 2];
        for (wi, &w) in weights.iter().enumerate() {
            let idx = i as isize + (wi as isize - lw);
            let s = if wrap {
                idx.rem_euclid(ni) as usize
            } else {
                idx.clamp(0, ni - 1) as usize
            };
            acc[0] += src[s][0] * w;
            acc[1] += src[s][1] * w;
        }
        out[i] = acc;
    }
    out
}

/// Sparse 2D marching squares at level `0.5` on a virtual `1`-pixel zero-padded `h x w` float grid.
///
/// Exact match to `skimage.measure.find_contours(np.pad(fl, 1), 0.5)` with
/// `fully_connected='low'` and `positive_orientation='low'`, returning `[row, col]` coordinates
/// in padded grid space (`row in 0..h+2`, `col in 0..w+2`).
pub fn marching_squares_05_padded(fl: &[f32], w: usize, h: usize) -> Vec<Vec<[f32; 2]>> {
    assert_eq!(fl.len(), w * h);
    if w == 0 || h == 0 {
        return Vec::new();
    }

    let rows = h + 2;
    let cols = w + 2;

    #[inline]
    fn sample_padded(fl: &[f32], w: usize, h: usize, r: usize, c: usize) -> f32 {
        if r == 0 || c == 0 || r > h || c > w {
            0.0_f32
        } else {
            fl[(r - 1) * w + (c - 1)]
        }
    }

    #[inline]
    fn edge_key_h(r: usize, c: usize) -> u64 {
        ((r as u64) << 31) | (c as u64)
    }

    #[inline]
    fn edge_key_v(r: usize, c: usize) -> u64 {
        (1_u64 << 62) | ((r as u64) << 31) | (c as u64)
    }

    #[inline]
    fn frac(a: f32, b: f32) -> f32 {
        (0.5_f32 - a) / (b - a)
    }

    struct Seg {
        start_key: u64,
        end_key: u64,
        start_pt: [f32; 2],
        end_pt: [f32; 2],
        used: bool,
    }

    let mut segs: Vec<Seg> = Vec::new();
    let mut start_map: HashMap<u64, usize> = HashMap::new();

    for r0 in 0..(rows - 1) {
        for c0 in 0..(cols - 1) {
            let ul = sample_padded(fl, w, h, r0, c0);
            let ur = sample_padded(fl, w, h, r0, c0 + 1);
            let ll = sample_padded(fl, w, h, r0 + 1, c0);
            let lr = sample_padded(fl, w, h, r0 + 1, c0 + 1);

            let mut sc = 0_u8;
            if ul > 0.5_f32 {
                sc |= 1;
            }
            if ur > 0.5_f32 {
                sc |= 2;
            }
            if ll > 0.5_f32 {
                sc |= 4;
            }
            if lr > 0.5_f32 {
                sc |= 8;
            }
            if sc == 0 || sc == 15 {
                continue;
            }

            let top = || (edge_key_h(r0, c0), [r0 as f32, c0 as f32 + frac(ul, ur)]);
            let bottom = || {
                (
                    edge_key_h(r0 + 1, c0),
                    [(r0 + 1) as f32, c0 as f32 + frac(ll, lr)],
                )
            };
            let left = || (edge_key_v(r0, c0), [r0 as f32 + frac(ul, ll), c0 as f32]);
            let right = || {
                (
                    edge_key_v(r0, c0 + 1),
                    [r0 as f32 + frac(ur, lr), (c0 + 1) as f32],
                )
            };

            let mut push_seg = |(sk, sp): (u64, [f32; 2]), (ek, ep): (u64, [f32; 2])| {
                let idx = segs.len();
                segs.push(Seg {
                    start_key: sk,
                    end_key: ek,
                    start_pt: sp,
                    end_pt: ep,
                    used: false,
                });
                start_map.insert(sk, idx);
            };

            match sc {
                1 => push_seg(top(), left()),
                2 => push_seg(right(), top()),
                3 => push_seg(right(), left()),
                4 => push_seg(left(), bottom()),
                5 => push_seg(top(), bottom()),
                6 => {
                    push_seg(right(), top());
                    push_seg(left(), bottom());
                }
                7 => push_seg(right(), bottom()),
                8 => push_seg(bottom(), right()),
                9 => {
                    push_seg(top(), left());
                    push_seg(bottom(), right());
                }
                10 => push_seg(bottom(), top()),
                11 => push_seg(bottom(), left()),
                12 => push_seg(left(), right()),
                13 => push_seg(top(), right()),
                14 => push_seg(left(), top()),
                _ => unreachable!(),
            }
        }
    }

    let mut contours = Vec::new();
    for i in 0..segs.len() {
        if segs[i].used {
            continue;
        }
        let mut pts = Vec::new();
        let first_key = segs[i].start_key;
        let mut cur_idx = i;
        loop {
            segs[cur_idx].used = true;
            pts.push(segs[cur_idx].start_pt);
            let next_key = segs[cur_idx].end_key;
            if next_key == first_key {
                pts.push(pts[0]);
                break;
            }
            match start_map.get(&next_key) {
                Some(&nxt) if !segs[nxt].used => cur_idx = nxt,
                _ => {
                    pts.push(segs[cur_idx].end_pt);
                    break;
                }
            }
        }
        contours.push(pts);
    }

    contours
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marching_squares_square_and_hole_produce_closed_contours() {
        // 6x6 mask with a 4x4 outer square [1..5, 1..5] and a 2x2 hole [2..4, 2..4].
        let w = 6;
        let h = 6;
        let mut fl = vec![0.0_f32; w * h];
        for y in 1..5 {
            for x in 1..5 {
                if !(2..4).contains(&y) || !(2..4).contains(&x) {
                    fl[y * w + x] = 1.0;
                }
            }
        }
        let cs = marching_squares_05_padded(&fl, w, h);
        assert_eq!(cs.len(), 2, "expected outer + inner hole contours");
        for c in &cs {
            assert_eq!(c.first(), c.last(), "contour must close identically");
            assert!(c.len() >= 9);
        }
    }

    #[test]
    fn gaussian_blur_preserves_constant_field() {
        let src = vec![0.75_f32; 16 * 12];
        let out = gaussian_blur_f32(&src, 16, 12, 1.8);
        for v in out {
            assert!((v - 0.75).abs() < 1e-5);
        }
    }
}
