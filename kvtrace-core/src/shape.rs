use serde::{Deserialize, Serialize};

/// Fill rule for SVG/EPS paths (`nonzero` for snapped shapes & background, `evenodd` for region contours).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FillRule {
    NonZero,
    EvenOdd,
}

impl FillRule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NonZero => "nonzero",
            Self::EvenOdd => "evenodd",
        }
    }
}

/// Vector path operation in source pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PathOp {
    M(f64, f64),
    L(f64, f64),
    C(f64, f64, f64, f64, f64, f64),
    Z,
}

/// One filled vector layer in painter's order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shape {
    pub rgb: [u8; 3],
    pub ops: Vec<PathOp>,
    pub fill_rule: FillRule,
}

/// Complete output of the vector tracer.
#[derive(Debug, Clone)]
pub struct TraceOutput {
    pub width: usize,
    pub height: usize,
    pub has_bg: bool,
    pub shapes: Vec<Shape>,
    pub target_1x: Vec<u8>,
}

/// Full white background rectangle (`nonzero` fill), painted first when `has_bg == true`.
pub fn white_rect(w: f64, h: f64) -> Shape {
    Shape {
        rgb: [255, 255, 255],
        ops: vec![
            PathOp::M(0.0, 0.0),
            PathOp::L(w, 0.0),
            PathOp::L(w, h),
            PathOp::L(0.0, h),
            PathOp::Z,
        ],
        fill_rule: FillRule::NonZero,
    }
}

/// Exact port of `vectorize._flatten` / `kvtrace._flat_polys`.
/// Subdivides each cubic Bezier into `n_bez` chords (`8` in Python) and scales coordinates by `k`.
pub fn flatten_ops(ops: &[PathOp], k: f64, n_bez: usize) -> Vec<Vec<[f64; 2]>> {
    let mut polys = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    let mut last = [0.0_f64, 0.0_f64];
    let n = n_bez.max(1);

    for &op in ops {
        match op {
            PathOp::M(x, y) => {
                if cur.len() > 2 {
                    polys.push(cur);
                }
                cur = vec![[x * k, y * k]];
                last = [x, y];
            }
            PathOp::L(x, y) => {
                cur.push([x * k, y * k]);
                last = [x, y];
            }
            PathOp::C(x1, y1, x2, y2, x, y) => {
                let [x0, y0] = last;
                for i in 1..=n {
                    let t = i as f64 / n as f64;
                    let u = 1.0 - t;
                    let a = u * u * u;
                    let b = 3.0 * u * u * t;
                    let c = 3.0 * u * t * t;
                    let d = t * t * t;
                    cur.push([
                        (a * x0 + b * x1 + c * x2 + d * x) * k,
                        (a * y0 + b * y1 + c * y2 + d * y) * k,
                    ]);
                }
                last = [x, y];
            }
            PathOp::Z => {
                if cur.len() > 2 {
                    polys.push(cur);
                }
                cur = Vec::new();
            }
        }
    }
    if cur.len() > 2 {
        polys.push(cur);
    }
    polys
}

/// Counts line and cubic Bezier segments across all shapes (matches `tidy.py`'s `seg` metric).
pub fn count_segments(shapes: &[Shape]) -> usize {
    shapes
        .iter()
        .flat_map(|s| s.ops.iter())
        .filter(|op| matches!(op, PathOp::L(_, _) | PathOp::C(_, _, _, _, _, _)))
        .count()
}
