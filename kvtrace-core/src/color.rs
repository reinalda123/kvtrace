use std::sync::OnceLock;

static SRGB_TO_LIN_LUT: OnceLock<[f32; 256]> = OnceLock::new();

#[inline]
fn srgb_lut() -> &'static [f32; 256] {
    SRGB_TO_LIN_LUT.get_or_init(|| {
        let mut lut = [0.0_f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v = i as f32 / 255.0_f32;
            *slot = if v <= 0.04045_f32 {
                v / 12.92_f32
            } else {
                ((v + 0.055_f32) / 1.055_f32).powf(2.4_f32)
            };
        }
        lut
    })
}

/// Box-average downsample of a `s*H x s*W x 3` RGB image to `H x W x 3`.
/// Matches `cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA)` (`(sum + 4) // 9` for `s = 3`).
pub fn downsample_box(flat: &[u8], w_out: usize, h_out: usize, s: usize) -> Vec<u8> {
    assert!(s >= 1);
    let w_in = w_out * s;
    assert_eq!(flat.len(), h_out * s * w_in * 3);

    let mut out = vec![0_u8; h_out * w_out * 3];
    if s == 1 {
        out.copy_from_slice(flat);
        return out;
    }

    if s == 3 {
        let row_stride = w_in * 3;
        for y in 0..h_out {
            let y0 = y * 3;
            let r0 = &flat[y0 * row_stride..(y0 + 1) * row_stride];
            let r1 = &flat[(y0 + 1) * row_stride..(y0 + 2) * row_stride];
            let r2 = &flat[(y0 + 2) * row_stride..(y0 + 3) * row_stride];
            let out_row = &mut out[y * w_out * 3..(y + 1) * w_out * 3];
            for x in 0..w_out {
                let b = x * 9;
                let o = x * 3;
                for c in 0..3 {
                    let sum = r0[b + c] as u32
                        + r0[b + 3 + c] as u32
                        + r0[b + 6 + c] as u32
                        + r1[b + c] as u32
                        + r1[b + 3 + c] as u32
                        + r1[b + 6 + c] as u32
                        + r2[b + c] as u32
                        + r2[b + 3 + c] as u32
                        + r2[b + 6 + c] as u32;
                    out_row[o + c] = ((sum + 4) / 9) as u8;
                }
            }
        }
        return out;
    }

    let area = (s * s) as u32;
    let half = area / 2;
    for y in 0..h_out {
        for x in 0..w_out {
            let mut sum = [0_u32; 3];
            for dy in 0..s {
                let row = ((y * s + dy) * w_in + x * s) * 3;
                for dx in 0..s {
                    let idx = row + dx * 3;
                    sum[0] += flat[idx] as u32;
                    sum[1] += flat[idx + 1] as u32;
                    sum[2] += flat[idx + 2] as u32;
                }
            }
            let dst = (y * w_out + x) * 3;
            out[dst] = ((sum[0] + half) / area) as u8;
            out[dst + 1] = ((sum[1] + half) / area) as u8;
            out[dst + 2] = ((sum[2] + half) / area) as u8;
        }
    }
    out
}

#[inline]
fn srgb_f32_to_linear(v: f32) -> f32 {
    if v <= 0.04045_f32 {
        v / 12.92_f32
    } else {
        ((v + 0.055_f32) / 1.055_f32).powf(2.4_f32)
    }
}

#[inline]
fn linear_to_srgb_f32(v: f32) -> f32 {
    let c = v.clamp(0.0_f32, 1.0_f32);
    if c <= 0.0031308_f32 {
        12.92_f32 * c
    } else {
        1.055_f32 * c.powf(1.0_f32 / 2.4_f32) - 0.055_f32
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    if t > 0.008856_f32 {
        t.cbrt()
    } else {
        7.787_f32 * t + 16.0_f32 / 116.0_f32
    }
}

#[inline]
fn linear_rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let x = (0.412453_f32 * r + 0.357580_f32 * g + 0.180423_f32 * b) / 0.950456_f32;
    let y = 0.212671_f32 * r + 0.715160_f32 * g + 0.072169_f32 * b;
    let z = (0.019334_f32 * r + 0.119193_f32 * g + 0.950227_f32 * b) / 1.088754_f32;

    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    let l = if y > 0.008856_f32 {
        116.0_f32 * fy - 16.0_f32
    } else {
        903.3_f32 * y
    };
    let a = 500.0_f32 * (fx - fy);
    let bb = 200.0_f32 * (fy - fz);
    [l, a, bb]
}

/// Exact OpenCV `cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)` for a `u8` RGB pixel.
#[inline]
pub fn rgb_u8_to_lab(rgb: [u8; 3]) -> [f32; 3] {
    let lut = srgb_lut();
    linear_rgb_to_lab(
        lut[rgb[0] as usize],
        lut[rgb[1] as usize],
        lut[rgb[2] as usize],
    )
}

/// Exact OpenCV `cv2.cvtColor(rgb_0_to_255 / 255.0, cv2.COLOR_RGB2Lab)` for float `[0..255]` RGB.
#[inline]
pub fn rgb_f32_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let r = srgb_f32_to_linear((rgb[0] / 255.0_f32).clamp(0.0, 1.0));
    let g = srgb_f32_to_linear((rgb[1] / 255.0_f32).clamp(0.0, 1.0));
    let b = srgb_f32_to_linear((rgb[2] / 255.0_f32).clamp(0.0, 1.0));
    linear_rgb_to_lab(r, g, b)
}

/// Exact OpenCV `cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0`.
#[inline]
pub fn lab_to_rgb_f32(lab: [f32; 3]) -> [f32; 3] {
    let fy = (lab[0] + 16.0_f32) / 116.0_f32;
    let fx = fy + lab[1] / 500.0_f32;
    let fz = fy - lab[2] / 200.0_f32;

    let inv = |t: f32| -> f32 {
        let t3 = t * t * t;
        if t3 > 0.008856_f32 {
            t3
        } else {
            (t - 16.0_f32 / 116.0_f32) / 7.787_f32
        }
    };

    let x = inv(fx) * 0.950456_f32;
    let y = inv(fy);
    let z = inv(fz) * 1.088754_f32;

    let r_lin = 3.240479_f32 * x - 1.537150_f32 * y - 0.498535_f32 * z;
    let g_lin = -0.969256_f32 * x + 1.875992_f32 * y + 0.041556_f32 * z;
    let b_lin = 0.055648_f32 * x - 0.204043_f32 * y + 1.057311_f32 * z;

    [
        linear_to_srgb_f32(r_lin) * 255.0_f32,
        linear_to_srgb_f32(g_lin) * 255.0_f32,
        linear_to_srgb_f32(b_lin) * 255.0_f32,
    ]
}

#[inline]
pub fn lab_to_rgb_u8(lab: [f32; 3]) -> [u8; 3] {
    let f = lab_to_rgb_f32(lab);
    [
        f[0].round_ties_even().clamp(0.0, 255.0) as u8,
        f[1].round_ties_even().clamp(0.0, 255.0) as u8,
        f[2].round_ties_even().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
pub fn lab_dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

#[inline]
pub fn lab_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    lab_dist2(a, b).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_box_3x_rounding_matches_cv2() {
        // 3x3 block with sum 4 -> (4+4)/9 = 0; sum 5 -> (5+4)/9 = 1; sum 13 -> (13+4)/9 = 1; sum 14 -> (14+4)/9 = 2
        let mut flat = vec![0_u8; 3 * 3 * 3];
        // Set 5 pixels R=1 -> sum=5 -> 1
        for p in 0..5 {
            flat[p * 3] = 1;
        }
        // Set G sums to 4 (four 1s) -> 0
        for p in 0..4 {
            flat[p * 3 + 1] = 1;
        }
        // Set B sums to 14 (seven 2s) -> 2
        for p in 0..7 {
            flat[p * 3 + 2] = 2;
        }
        let out = downsample_box(&flat, 1, 1, 3);
        assert_eq!(out, vec![1, 0, 2]);
    }

    #[test]
    fn lab_matches_opencv_float32_reference() {
        let cases: [([u8; 3], [f32; 3]); 5] = [
            ([0, 0, 0], [0.0, 0.0, 0.0]),
            ([255, 255, 255], [100.0, 0.0, 0.0]),
            ([180, 48, 21], [40.95459, 51.71875, 45.890625]),
            ([12, 200, 90], [70.86182, -64.75, 43.109375]),
            ([10, 10, 10], [2.8015137, 0.0, 0.0]),
        ];
        for (rgb, expected) in cases {
            let got = rgb_u8_to_lab(rgb);
            let de = lab_dist(got, expected);
            assert!(
                de < 0.2,
                "Lab mismatch for {rgb:?}: got {got:?}, expected {expected:?}, dE={de}"
            );
            let back = lab_to_rgb_u8(got);
            for c in 0..3 {
                assert!((back[c] as i32 - rgb[c] as i32).abs() <= 1);
            }
        }
    }
}
