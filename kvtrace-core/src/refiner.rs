use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::color::downsample_box;
use crate::raster::fill_poly_shift4_mask;
use crate::shape::{FillRule, PathOp, Shape};

const K: usize = 24;
const KC: usize = 4;
const BEND: bool = true;

#[derive(Debug, Clone, Copy)]
pub struct RefineSettings {
    pub iters: usize,
    pub iters2: usize,
    pub lr: f32,
    pub band: usize,
    pub every: usize,
    pub w_smooth: f32,
    pub w_pull: f32,
    pub w_white: f32,
    pub hard: f32,
    pub use_white: bool,
}

impl Default for RefineSettings {
    fn default() -> Self {
        Self {
            iters: 50,
            iters2: 40,
            lr: 0.04,
            band: 1,
            every: 5,
            w_smooth: 0.02,
            w_pull: 0.002,
            w_white: 16.0,
            hard: 200.0,
            use_white: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RefineResult {
    pub shapes: Vec<Shape>,
    pub l0: f32,
    pub img_final: f32,
    pub n_halo: [Option<usize>; 2],
    pub points_final: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Copy)]
struct Seg {
    a: usize,
    c1: usize,
    c2: usize,
    b: usize,
    /// `0` = cubic Bezier (`C`), `1` = fixed straight line (`L` on `nonzero`), `2` = bendable line (`L` on `evenodd`).
    kind: u8,
    contour_idx: usize,
}

#[derive(Debug, Clone)]
struct GeoShape {
    rgb: [u8; 3],
    rule: FillRule,
    contours: Vec<Vec<usize>>,
    seg_start: usize,
    seg_end: usize,
}

struct Geo {
    p0: Vec<[f32; 2]>,
    segs: Vec<Seg>,
    shapes: Vec<GeoShape>,
    joints: Vec<[usize; 3]>,
    bernstein: Vec<[f64; 4]>,
}

#[derive(Clone, Copy)]
enum SegSpec {
    L,
    C([f64; 2], [f64; 2]),
}

impl Geo {
    fn new(shapes: &[Shape]) -> Self {
        let mut pts: Vec<[f32; 2]> = Vec::new();
        let mut segs: Vec<Seg> = Vec::new();
        let mut geo_shapes: Vec<GeoShape> = Vec::with_capacity(shapes.len());

        for sh in shapes {
            let mut subs: Vec<(Vec<[f64; 2]>, Vec<SegSpec>)> = Vec::new();
            for &op in &sh.ops {
                match op {
                    PathOp::M(x, y) => subs.push((vec![[x, y]], Vec::new())),
                    PathOp::L(x, y) => {
                        if let Some((anchors, sc)) = subs.last_mut() {
                            sc.push(SegSpec::L);
                            anchors.push([x, y]);
                        }
                    }
                    PathOp::C(x1, y1, x2, y2, x, y) => {
                        if let Some((anchors, sc)) = subs.last_mut() {
                            sc.push(SegSpec::C([x1, y1], [x2, y2]));
                            anchors.push([x, y]);
                        }
                    }
                    PathOp::Z => {}
                }
            }

            let seg_start = segs.len();
            let mut contours: Vec<Vec<usize>> = Vec::new();
            for (mut anchors, mut sc) in subs {
                if sc.is_empty() {
                    continue;
                }
                let first = anchors[0];
                let last = *anchors.last().unwrap();
                if (last[0] - first[0]).hypot(last[1] - first[1]) < 1e-6 {
                    anchors.pop();
                } else {
                    sc.push(SegSpec::L);
                }
                let n = anchors.len();
                if n < 2 {
                    continue;
                }
                let base = pts.len();
                for &[ax, ay] in &anchors {
                    pts.push([ax as f32, ay as f32]);
                }
                let contour_idx = contours.len();
                let mut seg_ids = Vec::with_capacity(sc.len());
                for (j, s) in sc.into_iter().enumerate() {
                    let a = base + j;
                    let b = base + (j + 1) % n;
                    let sid = segs.len();
                    match s {
                        SegSpec::C(p1, p2) => {
                            let c1 = pts.len();
                            pts.push([p1[0] as f32, p1[1] as f32]);
                            let c2 = pts.len();
                            pts.push([p2[0] as f32, p2[1] as f32]);
                            segs.push(Seg {
                                a,
                                c1,
                                c2,
                                b,
                                kind: 0,
                                contour_idx,
                            });
                        }
                        SegSpec::L if BEND && sh.fill_rule == FillRule::EvenOdd => {
                            let [ax, ay] = anchors[j];
                            let [bx, by] = anchors[(j + 1) % n];
                            let c1 = pts.len();
                            pts.push([
                                (ax + (bx - ax) / 3.0) as f32,
                                (ay + (by - ay) / 3.0) as f32,
                            ]);
                            let c2 = pts.len();
                            pts.push([
                                (ax + 2.0 * (bx - ax) / 3.0) as f32,
                                (ay + 2.0 * (by - ay) / 3.0) as f32,
                            ]);
                            segs.push(Seg {
                                a,
                                c1,
                                c2,
                                b,
                                kind: 2,
                                contour_idx,
                            });
                        }
                        SegSpec::L => {
                            segs.push(Seg {
                                a,
                                c1: a,
                                c2: b,
                                b,
                                kind: 1,
                                contour_idx,
                            });
                        }
                    }
                    seg_ids.push(sid);
                }
                contours.push(seg_ids);
            }
            let seg_end = segs.len();
            geo_shapes.push(GeoShape {
                rgb: sh.rgb,
                rule: sh.fill_rule,
                contours,
                seg_start,
                seg_end,
            });
        }

        // Smooth joints: consecutive non-fixed segments sharing an anchor whose tangents agree within 20 deg (or 30 deg if bendable L).
        let mut joints = Vec::new();
        for sh in &geo_shapes {
            for c in &sh.contours {
                let m = c.len();
                for j in 0..m {
                    let prev = if j == 0 { m - 1 } else { j - 1 };
                    let s0 = segs[c[prev]];
                    let s1 = segs[c[j]];
                    if s0.kind != 1 && s1.kind != 1 && s0.b == s1.a {
                        let deg = if s0.kind == 2 || s1.kind == 2 {
                            30.0_f32
                        } else {
                            20.0_f32
                        };
                        let p_c2 = pts[s0.c2];
                        let p_anc = pts[s0.b];
                        let p_c1 = pts[s1.c1];
                        let ux = p_anc[0] - p_c2[0];
                        let uy = p_anc[1] - p_c2[1];
                        let vx = p_c1[0] - p_anc[0];
                        let vy = p_c1[1] - p_anc[1];
                        let un = (ux * ux + uy * uy).sqrt();
                        let vn = (vx * vx + vy * vy).sqrt();
                        let cs = (ux * vx + uy * vy) / (un * vn + 1e-9_f32);
                        if cs > deg.to_radians().cos() {
                            joints.push([s0.c2, s0.b, s1.c1]);
                        }
                    }
                }
            }
        }

        let mut bernstein = Vec::with_capacity(K + 1);
        for k in 0..=K {
            let t = k as f64 / K as f64;
            let u = 1.0 - t;
            bernstein.push([
                u * u * u,
                3.0 * u * u * t,
                3.0 * u * t * t,
                t * t * t,
            ]);
        }

        Self {
            p0: pts,
            segs,
            shapes: geo_shapes,
            joints,
            bernstein,
        }
    }

    fn edges_f64(&self, p: &[[f32; 2]]) -> Vec<[[f64; 2]; 2]> {
        let mut out = Vec::with_capacity(self.segs.len() * K);
        for seg in &self.segs {
            let a = [p[seg.a][0] as f64, p[seg.a][1] as f64];
            let b = [p[seg.b][0] as f64, p[seg.b][1] as f64];
            let (c1, c2) = if seg.kind != 0 {
                (
                    [a[0] + (b[0] - a[0]) / 3.0, a[1] + (b[1] - a[1]) / 3.0],
                    [
                        a[0] + 2.0 * (b[0] - a[0]) / 3.0,
                        a[1] + 2.0 * (b[1] - a[1]) / 3.0,
                    ],
                )
            } else {
                (
                    [p[seg.c1][0] as f64, p[seg.c1][1] as f64],
                    [p[seg.c2][0] as f64, p[seg.c2][1] as f64],
                )
            };
            let mut prev = a;
            for k in 1..=K {
                let [w0, w1, w2, w3] = self.bernstein[k];
                let cur = [
                    w0 * a[0] + w1 * c1[0] + w2 * c2[0] + w3 * b[0],
                    w0 * a[1] + w1 * c1[1] + w2 * c2[1] + w3 * b[1],
                ];
                out.push([prev, cur]);
                prev = cur;
            }
        }
        out
    }

    fn to_shapes(&self, p: &[[f32; 2]]) -> Vec<Shape> {
        let mut out = Vec::with_capacity(self.shapes.len());
        for sh in &self.shapes {
            let mut ops = Vec::new();
            for c in &sh.contours {
                let s0 = self.segs[c[0]];
                ops.push(PathOp::M(p[s0.a][0] as f64, p[s0.a][1] as f64));
                for (k, &sid) in c.iter().enumerate() {
                    let seg = self.segs[sid];
                    let is_line = match seg.kind {
                        0 => false,
                        1 => true,
                        _ => {
                            let ax = p[seg.a][0] as f64;
                            let ay = p[seg.a][1] as f64;
                            let bx = p[seg.b][0] as f64;
                            let by = p[seg.b][1] as f64;
                            let dx = bx - ax;
                            let dy = by - ay;
                            let d1 = (p[seg.c1][0] as f64 - ax - dx / 3.0)
                                .hypot(p[seg.c1][1] as f64 - ay - dy / 3.0);
                            let d2 = (p[seg.c2][0] as f64 - ax - 2.0 * dx / 3.0)
                                .hypot(p[seg.c2][1] as f64 - ay - 2.0 * dy / 3.0);
                            d1 < 0.1 && d2 < 0.1
                        }
                    };
                    if is_line {
                        if k + 1 == c.len() {
                            continue;
                        }
                        ops.push(PathOp::L(p[seg.b][0] as f64, p[seg.b][1] as f64));
                    } else {
                        ops.push(PathOp::C(
                            p[seg.c1][0] as f64,
                            p[seg.c1][1] as f64,
                            p[seg.c2][0] as f64,
                            p[seg.c2][1] as f64,
                            p[seg.b][0] as f64,
                            p[seg.b][1] as f64,
                        ));
                    }
                }
                ops.push(PathOp::Z);
            }
            out.push(Shape {
                rgb: sh.rgb,
                ops,
                fill_rule: sh.rule,
            });
        }
        out
    }
}

/// Balanced 2D KD-tree returning up to `KC` nearest point indices sorted by ascending squared distance.
struct KdTree2d {
    items: Vec<(u32, [f64; 2])>,
    nodes: Vec<KdNode>,
}

#[derive(Clone, Copy)]
struct KdNode {
    split_val: f64,
    axis: u8,
    start: u32,
    end: u32,
    left: u32,
    right: u32,
}

impl KdTree2d {
    fn build(pts: &[[f64; 2]]) -> Self {
        let mut items: Vec<(u32, [f64; 2])> =
            pts.iter().enumerate().map(|(i, &p)| (i as u32, p)).collect();
        let mut nodes = Vec::with_capacity((pts.len() / 4).max(1));
        if !items.is_empty() {
            Self::build_node(&mut items, &mut nodes, 0, pts.len());
        }
        Self { items, nodes }
    }

    fn build_node(
        items: &mut [(u32, [f64; 2])],
        nodes: &mut Vec<KdNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        if end - start <= 8 {
            nodes.push(KdNode {
                split_val: 0.0,
                axis: 0,
                start: start as u32,
                end: end as u32,
                left: u32::MAX,
                right: u32::MAX,
            });
            return node_idx;
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &(_, [x, y]) in &items[start..end] {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let axis = if (max_x - min_x) >= (max_y - min_y) {
            0_usize
        } else {
            1_usize
        };
        let mid = (start + end) / 2;
        items[start..end].select_nth_unstable_by(mid - start, |a, b| {
            a.1[axis]
                .partial_cmp(&b.1[axis])
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let split_val = items[mid].1[axis];
        nodes.push(KdNode {
            split_val,
            axis: axis as u8,
            start: start as u32,
            end: end as u32,
            left: u32::MAX,
            right: u32::MAX,
        });
        let left = Self::build_node(items, nodes, start, mid);
        let right = Self::build_node(items, nodes, mid, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        node_idx
    }

    fn query_kc(&self, q: [f64; 2]) -> [u32; KC] {
        let mut best = [(f64::INFINITY, u32::MAX); KC];
        if !self.nodes.is_empty() {
            self.search(0, q, &mut best);
        }
        let mut out = [best[0].1; KC];
        for k in 1..KC {
            out[k] = if best[k].1 != u32::MAX {
                best[k].1
            } else {
                best[0].1
            };
        }
        out
    }

    fn search(&self, node_idx: u32, q: [f64; 2], best: &mut [(f64, u32); KC]) {
        let node = self.nodes[node_idx as usize];
        if node.left == u32::MAX {
            for &(id, p) in &self.items[node.start as usize..node.end as usize] {
                let dx = q[0] - p[0];
                let dy = q[1] - p[1];
                let d2 = dx * dx + dy * dy;
                let last = best[KC - 1];
                if d2 < last.0 || (d2 == last.0 && id < last.1) {
                    best[KC - 1] = (d2, id);
                    let mut i = KC - 1;
                    while i > 0 {
                        let cur = best[i];
                        let prev = best[i - 1];
                        if cur.0 < prev.0 || (cur.0 == prev.0 && cur.1 < prev.1) {
                            best[i - 1] = cur;
                            best[i] = prev;
                            i -= 1;
                        } else {
                            break;
                        }
                    }
                }
            }
            return;
        }
        let axis = node.axis as usize;
        let diff = q[axis] - node.split_val;
        let (first, second) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.search(first, q, best);
        if diff * diff <= best[KC - 1].0 {
            self.search(second, q, best);
        }
    }
}

/// Rasterizes a closed `shift=4` polyline matching `cv2.polylines(bmask, [q], True, 1, thickness=2*band+1, lineType=cv2.LINE_8, shift=4)`.
fn draw_thick_closed_polyline_shift4(
    bmask: &mut [bool],
    w: usize,
    h: usize,
    q: &[[i32; 2]],
    band: usize,
) {
    let n = q.len();
    if n == 0 || w == 0 || h == 0 {
        return;
    }
    let thickness = 2 * band + 1;
    let r_cap = (thickness / 2 + usize::from(thickness >= 3 && thickness % 2 == 1)) as isize;
    let r_cap_sq = r_cap * r_cap;
    let r_quad_s4 = (thickness as f64) * 8.0;
    let mut quad_buf = [vec![[0_i32; 2]; 4]];

    for i in 0..n {
        let p0 = q[i];
        let p1 = q[(i + 1) % n];

        // OpenCV ThickLine rounds endpoints to integer pixels when thickness > 1.
        let vx = (p0[0] + 8).div_euclid(16) as isize;
        let vy = (p0[1] + 8).div_euclid(16) as isize;
        for oy in -r_cap..=r_cap {
            let py = vy + oy;
            if py < 0 || py >= h as isize {
                continue;
            }
            let row = py as usize * w;
            for ox in -r_cap..=r_cap {
                if ox * ox + oy * oy <= r_cap_sq {
                    let px = vx + ox;
                    if px >= 0 && px < w as isize {
                        bmask[row + px as usize] = true;
                    }
                }
            }
        }

        let p0x = (p0[0] + 8).div_euclid(16) * 16;
        let p0y = (p0[1] + 8).div_euclid(16) * 16;
        let p1x = (p1[0] + 8).div_euclid(16) * 16;
        let p1y = (p1[1] + 8).div_euclid(16) * 16;
        let dx = (p1x - p0x) as f64;
        let dy = (p1y - p0y) as f64;
        let len = dx.hypot(dy);
        if len > 0.0 {
            let nx = (-dy * r_quad_s4 / len).round_ties_even() as i32;
            let ny = (dx * r_quad_s4 / len).round_ties_even() as i32;
            quad_buf[0][0] = [p0x - nx, p0y - ny];
            quad_buf[0][1] = [p0x + nx, p0y + ny];
            quad_buf[0][2] = [p1x + nx, p1y + ny];
            quad_buf[0][3] = [p1x - nx, p1y - ny];
            // Rasterize each segment quad individually so overlapping chords OR-fill without even-odd XOR holes.
            fill_poly_shift4_mask(bmask, w, h, &quad_buf);
        }
    }
}

#[derive(Clone, Copy)]
struct PlanEntry {
    pos: u32,
    src: i32,
    lay: u32,
}

#[derive(Clone, Copy)]
struct PixelGroup {
    pos: u32,
    start: u32,
    end: u32,
}

struct SparsePlan {
    u: Vec<u32>,
    pc: Vec<[f32; 2]>,
    cand: Vec<[u32; KC]>,
    ori: Vec<[f32; KC]>,
    layer_cols: Vec<[f32; 3]>,
    e_src: Vec<i32>,
    e_lay: Vec<u32>,
    groups: Vec<PixelGroup>,
}

fn refresh(geo: &Geo, p: &[[f32; 2]], w: usize, h: usize, band: usize, has_bg: bool) -> SparsePlan {
    let edges = geo.edges_f64(p);
    let mut m_buf: Vec<bool> = Vec::new();
    let mut mask_buf: Vec<bool> = Vec::new();
    let mut bmask_buf: Vec<bool> = Vec::new();

    struct ShapeBandData {
        full_spans: Vec<(u16, u16, u16)>,
        band_xy: Vec<(u16, u16)>,
        off: usize,
        rgb: [u8; 3],
    }

    let mut shp_data: Vec<ShapeBandData> = Vec::with_capacity(geo.shapes.len());
    let mut pc_all: Vec<[f32; 2]> = Vec::new();
    let mut cand_all: Vec<[u32; KC]> = Vec::new();
    let mut ori_all: Vec<[f32; KC]> = Vec::new();
    let mut band_pix_all: Vec<u32> = Vec::new();

    for (si, sh) in geo.shapes.iter().enumerate() {
        let e_start = sh.seg_start * K;
        let e_end = sh.seg_end * K;
        if e_start == e_end || (has_bg && si == 0) {
            continue;
        }
        let e_slice = &edges[e_start..e_end];
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &[pa, pb] in e_slice {
            min_x = min_x.min(pa[0]).min(pb[0]);
            max_x = max_x.max(pa[0]).max(pb[0]);
            min_y = min_y.min(pa[1]).min(pb[1]);
            max_y = max_y.max(pa[1]).max(pb[1]);
        }
        let b_pad = band as isize;
        let x0 = (min_x.floor() as isize - b_pad - 1).max(0) as usize;
        let x1 = ((max_x.ceil() as isize + b_pad + 2).max(0) as usize).min(w);
        let y0 = (min_y.floor() as isize - b_pad - 1).max(0) as usize;
        let y1 = ((max_y.ceil() as isize + b_pad + 2).max(0) as usize).min(h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let ww = x1 - x0;
        let hh = y1 - y0;
        let n_box = ww * hh;
        m_buf.resize(n_box, false);
        mask_buf.resize(n_box, false);
        bmask_buf.resize(n_box, false);
        mask_buf[..n_box].fill(false);
        bmask_buf[..n_box].fill(false);

        let off_x = x0 as f64 + 0.5;
        let off_y = y0 as f64 + 0.5;
        for c in &sh.contours {
            let mut q: Vec<[i32; 2]> = Vec::with_capacity(c.len() * K);
            for &sid in c {
                let s_base = sid * K;
                for k in 0..K {
                    let pt = edges[s_base + k][0];
                    q.push([
                        ((pt[0] - off_x) * 16.0).round_ties_even() as i32,
                        ((pt[1] - off_y) * 16.0).round_ties_even() as i32,
                    ]);
                }
            }
            m_buf[..n_box].fill(false);
            fill_poly_shift4_mask(&mut m_buf[..n_box], ww, hh, std::slice::from_ref(&q));
            for i in 0..n_box {
                mask_buf[i] ^= m_buf[i];
            }
            draw_thick_closed_polyline_shift4(&mut bmask_buf[..n_box], ww, hh, &q, band);
        }

        let mut band_xy: Vec<(u16, u16)> = Vec::new();
        let mut full_spans: Vec<(u16, u16, u16)> = Vec::new();
        for ly in 0..hh {
            let row = ly * ww;
            let gy = (y0 + ly) as u16;
            let mut span_start: Option<u16> = None;
            for lx in 0..ww {
                let idx = row + lx;
                if bmask_buf[idx] {
                    band_xy.push(((x0 + lx) as u16, gy));
                    if let Some(sx0) = span_start.take() {
                        full_spans.push((gy, sx0, (x0 + lx) as u16));
                    }
                } else if mask_buf[idx] {
                    if span_start.is_none() {
                        span_start = Some((x0 + lx) as u16);
                    }
                } else if let Some(sx0) = span_start.take() {
                    full_spans.push((gy, sx0, (x0 + lx) as u16));
                }
            }
            if let Some(sx0) = span_start {
                full_spans.push((gy, sx0, (x0 + ww) as u16));
            }
        }
        if band_xy.is_empty() {
            continue;
        }

        let mids: Vec<[f64; 2]> = e_slice
            .iter()
            .map(|&[pa, pb]| [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])])
            .collect();
        let kdtree = KdTree2d::build(&mids);

        let n_band = band_xy.len();
        let mut local_nn: Vec<[u32; KC]> = Vec::with_capacity(n_band);
        let mut o_sum = vec![0.0_f64; sh.contours.len()];
        let off = pc_all.len();

        for &(gx, gy) in &band_xy {
            let lx = gx as usize - x0;
            let ly = gy as usize - y0;
            let px = gx as f64 + 0.5;
            let py = gy as f64 + 0.5;
            let nn = kdtree.query_kc([px, py]);
            let eid0 = nn[0] as usize;
            let [a, b] = e_slice[eid0];
            let cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
            let cr = if cross > 0.0 {
                1.0
            } else if cross < 0.0 {
                -1.0
            } else {
                0.0
            };
            let ms = if mask_buf[ly * ww + lx] { 1.0 } else { -1.0 };
            let sid0 = (e_start + eid0) / K;
            o_sum[geo.segs[sid0].contour_idx] += cr * ms;

            pc_all.push([px as f32, py as f32]);
            local_nn.push(nn);
            band_pix_all.push((gy as u32) * (w as u32) + (gx as u32));
        }

        let o_sign: Vec<f32> = o_sum
            .into_iter()
            .map(|v| if v >= 0.0 { 1.0_f32 } else { -1.0_f32 })
            .collect();

        for nn in local_nn {
            let mut cands = [0_u32; KC];
            let mut oris = [1.0_f32; KC];
            for k in 0..KC {
                let eid = e_start + nn[k] as usize;
                let sid = eid / K;
                cands[k] = eid as u32;
                oris[k] = o_sign[geo.segs[sid].contour_idx];
            }
            cand_all.push(cands);
            ori_all.push(oris);
        }

        shp_data.push(ShapeBandData {
            full_spans,
            band_xy,
            off,
            rgb: sh.rgb,
        });
    }

    band_pix_all.sort_unstable();
    band_pix_all.dedup();
    let u = band_pix_all;
    if shp_data.is_empty() || u.is_empty() {
        return SparsePlan {
            u,
            pc: Vec::new(),
            cand: Vec::new(),
            ori: Vec::new(),
            layer_cols: Vec::new(),
            e_src: Vec::new(),
            e_lay: Vec::new(),
            groups: Vec::new(),
        };
    }

    let mut posmap = vec![-1_i32; w * h];
    for (i, &pix) in u.iter().enumerate() {
        posmap[pix as usize] = i as i32;
    }

    let mut entries: Vec<PlanEntry> = Vec::with_capacity(pc_all.len() * 2);
    let mut layer_cols: Vec<[f32; 3]> = Vec::with_capacity(shp_data.len());
    for (li, s) in shp_data.iter().enumerate() {
        layer_cols.push([
            s.rgb[0] as f32 / 255.0_f32,
            s.rgb[1] as f32 / 255.0_f32,
            s.rgb[2] as f32 / 255.0_f32,
        ]);
        let lay = li as u32;
        for (k, &(gx, gy)) in s.band_xy.iter().enumerate() {
            let p = posmap[gy as usize * w + gx as usize];
            entries.push(PlanEntry {
                pos: p as u32,
                src: (s.off + k) as i32,
                lay,
            });
        }
        for &(gy, gx0, gx1) in &s.full_spans {
            let row = gy as usize * w;
            for gx in gx0..gx1 {
                let p = posmap[row + gx as usize];
                if p >= 0 {
                    entries.push(PlanEntry {
                        pos: p as u32,
                        src: -1,
                        lay,
                    });
                }
            }
        }
    }

    entries.sort_by_key(|e| e.pos);

    let mut e_src: Vec<i32> = Vec::with_capacity(entries.len());
    let mut e_lay: Vec<u32> = Vec::with_capacity(entries.len());
    let mut groups: Vec<PixelGroup> = Vec::with_capacity(u.len());

    let mut idx = 0_usize;
    while idx < entries.len() {
        let pos = entries[idx].pos;
        let mut end = idx + 1;
        while end < entries.len() && entries[end].pos == pos {
            end += 1;
        }
        let mut cut = idx;
        for i in (idx..end).rev() {
            if entries[i].src < 0 {
                cut = i;
                break;
            }
        }
        let g_start = e_src.len() as u32;
        for e in &entries[cut..end] {
            e_src.push(e.src);
            e_lay.push(e.lay);
        }
        let g_end = e_src.len() as u32;
        groups.push(PixelGroup {
            pos,
            start: g_start,
            end: g_end,
        });
        idx = end;
    }

    SparsePlan {
        u,
        pc: pc_all,
        cand: cand_all,
        ori: ori_all,
        layer_cols,
        e_src,
        e_lay,
        groups,
    }
}

trait FloatScalar: Copy {
    fn from_f32(v: f32) -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn zero() -> Self;
    fn one() -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn neg(self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn clamp_01(self) -> Self;
    fn gt(self, rhs: Self) -> bool;
    fn lt(self, rhs: Self) -> bool;
    fn le(self, rhs: Self) -> bool;
}

impl FloatScalar for f32 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    #[inline(always)]
    fn neg(self) -> Self {
        -self
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    #[inline(always)]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn clamp_01(self) -> Self {
        self.clamp(0.0, 1.0)
    }
    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        self > rhs
    }
    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        self < rhs
    }
    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }
}

impl FloatScalar for f64 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v as f64
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    #[inline(always)]
    fn neg(self) -> Self {
        -self
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    #[inline(always)]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn clamp_01(self) -> Self {
        self.clamp(0.0, 1.0)
    }
    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        self > rhs
    }
    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        self < rhs
    }
    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }
}

struct StepScratch<T: FloatScalar> {
    edges: Vec<[[T; 2]; 2]>,
    win_eid: Vec<u32>,
    win_s: Vec<T>,
    raw_al: Vec<T>,
    al: Vec<T>,
    c_buf: Vec<[T; 3]>,
    gc_buf: Vec<[T; 3]>,
    trans_above: Vec<f64>,
    rest_buf: Vec<f64>,
    grad_al: Vec<T>,
    grad_edges: Vec<[[T; 2]; 2]>,
    grad_p: Vec<[T; 2]>,
}

impl<T: FloatScalar> StepScratch<T> {
    fn new(n_pts: usize, n_edges: usize) -> Self {
        Self {
            edges: vec![[[T::zero(); 2]; 2]; n_edges],
            win_eid: Vec::new(),
            win_s: Vec::new(),
            raw_al: Vec::new(),
            al: Vec::new(),
            c_buf: Vec::new(),
            gc_buf: Vec::new(),
            trans_above: Vec::new(),
            rest_buf: Vec::new(),
            grad_al: Vec::new(),
            grad_edges: vec![[[T::zero(); 2]; 2]; n_edges],
            grad_p: vec![[T::zero(); 2]; n_pts],
        }
    }
}

struct StepEvalOut {
    img_loss: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    total_loss: f64,
    halo_cnt: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_step<T: FloatScalar>(
    geo: &Geo,
    p: &[[T; 2]],
    p0: &[[T; 2]],
    plan: &SparsePlan,
    tf_full: &[[f32; 3]],
    wf_full: &[f32],
    wm_full: &[bool],
    w: usize,
    h: usize,
    has_bg: bool,
    settings: &RefineSettings,
    phase2: bool,
    compute_grad: bool,
    img_det_override: Option<f64>,
    sc: &mut StepScratch<T>,
) -> StepEvalOut {
    let n_u = plan.u.len();
    let hw = (w * h) as f64;
    let norm = T::from_f64(hw * 3.0);

    // 1. Edges from P
    for (sid, seg) in geo.segs.iter().enumerate() {
        let a = p[seg.a];
        let b = p[seg.b];
        let (c1, c2) = if seg.kind != 0 {
            let three = T::from_f64(3.0);
            let two = T::from_f64(2.0);
            let dx = b[0].sub(a[0]).div(three);
            let dy = b[1].sub(a[1]).div(three);
            (
                [a[0].add(dx), a[1].add(dy)],
                [a[0].add(two.mul(dx)), a[1].add(two.mul(dy))],
            )
        } else {
            (p[seg.c1], p[seg.c2])
        };
        let mut prev = a;
        let base = sid * K;
        for k in 1..=K {
            let [w0, w1, w2, w3] = geo.bernstein[k];
            let bw0 = T::from_f64(w0);
            let bw1 = T::from_f64(w1);
            let bw2 = T::from_f64(w2);
            let bw3 = T::from_f64(w3);
            let cur = [
                bw0.mul(a[0])
                    .add(bw1.mul(c1[0]))
                    .add(bw2.mul(c2[0]))
                    .add(bw3.mul(b[0])),
                bw0.mul(a[1])
                    .add(bw1.mul(c1[1]))
                    .add(bw2.mul(c2[1]))
                    .add(bw3.mul(b[1])),
            ];
            sc.edges[base + k - 1] = [prev, cur];
            prev = cur;
        }
    }

    // 2. Band projection & winning candidate
    let nb = plan.pc.len();
    sc.win_eid.resize(nb, 0);
    sc.win_s.resize(nb, T::zero());
    sc.raw_al.resize(nb, T::zero());
    sc.al.resize(nb, T::zero());

    let eps_den = T::from_f64(1e-9);
    let eps_d = T::from_f64(1e-6);
    let half = T::from_f64(0.5);

    for i in 0..nb {
        let p_c = [T::from_f32(plan.pc[i][0]), T::from_f32(plan.pc[i][1])];
        let cands = plan.cand[i];
        let mut best_d = T::from_f64(f64::INFINITY);
        let mut best_j = 0_usize;
        for k in 0..KC {
            let [a, b] = sc.edges[cands[k] as usize];
            let abx = b[0].sub(a[0]);
            let aby = b[1].sub(a[1]);
            let pax = p_c[0].sub(a[0]);
            let pay = p_c[1].sub(a[1]);
            let den = abx.mul(abx).add(aby.mul(aby)).add(eps_den);
            let t = pax.mul(abx).add(pay.mul(aby)).div(den).clamp_01();
            let dx = pax.sub(t.mul(abx));
            let dy = pay.sub(t.mul(aby));
            let d = dx.mul(dx).add(dy.mul(dy)).sqrt().add(eps_d);
            if d.lt(best_d) {
                best_d = d;
                best_j = k;
            }
        }
        let eid = cands[best_j];
        let [an, bn] = sc.edges[eid as usize];
        let cr = bn[0]
            .sub(an[0])
            .mul(p_c[1].sub(an[1]))
            .sub(bn[1].sub(an[1]).mul(p_c[0].sub(an[0])));
        let cr_sign = if cr.gt(T::zero()) {
            T::one()
        } else if cr.lt(T::zero()) {
            T::one().neg()
        } else {
            T::zero()
        };
        let s = cr_sign.mul(T::from_f32(plan.ori[i][best_j]));
        let raw = half.add(s.mul(best_d));
        sc.win_eid[i] = eid;
        sc.win_s[i] = s;
        sc.raw_al[i] = raw;
        sc.al[i] = raw.clamp_01();
    }

    // 3. Painter's-order compositing per pixel group
    let bg_init = if has_bg { [T::one(); 3] } else { [T::zero(); 3] };
    sc.c_buf.resize(n_u, bg_init);
    sc.c_buf[..n_u].fill(bg_init);
    sc.trans_above.resize(plan.e_src.len(), 1.0);
    sc.rest_buf.resize(plan.groups.len(), 1.0);

    for (gi, g) in plan.groups.iter().enumerate() {
        let start = g.start as usize;
        let end = g.end as usize;
        let mut log_trans = 0.0_f64;
        let mut r = T::zero();
        let mut gg = T::zero();
        let mut b = T::zero();

        for e in (start..end).rev() {
            let trans = log_trans.exp();
            sc.trans_above[e] = trans;
            let src = plan.e_src[e];
            let a_e = if src >= 0 { sc.al[src as usize] } else { T::one() };
            let wt = a_e.mul(T::from_f64(trans));
            let col = plan.layer_cols[plan.e_lay[e] as usize];
            r = r.add(wt.mul(T::from_f32(col[0])));
            gg = gg.add(wt.mul(T::from_f32(col[1])));
            b = b.add(wt.mul(T::from_f32(col[2])));
            let one_minus_a = (1.0_f64 - a_e.to_f64()).max(1e-6_f64);
            log_trans += one_minus_a.ln();
        }
        if has_bg {
            let rest = log_trans.exp();
            sc.rest_buf[gi] = rest;
            let rt = T::from_f64(rest);
            r = r.add(rt);
            gg = gg.add(rt);
            b = b.add(rt);
        }
        sc.c_buf[g.pos as usize] = [r, gg, b];
    }

    // 4. Loss & gC (accumulate MSE sum in f64 to avoid sequential f32 drift on 150k+ band pixels)
    if compute_grad {
        sc.gc_buf.resize(n_u, [T::zero(); 3]);
    }
    let mut img_sum_f64 = 0.0_f64;
    let two = T::from_f64(2.0);
    let two_over_norm = two.div(norm);

    for u_idx in 0..n_u {
        let pix = plan.u[u_idx] as usize;
        let wt = T::from_f32(wf_full[pix]);
        let tf = tf_full[pix];
        let c = sc.c_buf[u_idx];
        let d0 = c[0].sub(T::from_f32(tf[0]));
        let d1 = c[1].sub(T::from_f32(tf[1]));
        let d2 = c[2].sub(T::from_f32(tf[2]));
        let d0_64 = d0.to_f64();
        let d1_64 = d1.to_f64();
        let d2_64 = d2.to_f64();
        img_sum_f64 += wt.to_f64() * (d0_64 * d0_64 + d1_64 * d1_64 + d2_64 * d2_64);
        if compute_grad {
            let factor = wt.mul(two_over_norm);
            sc.gc_buf[u_idx] = [factor.mul(d0), factor.mul(d1), factor.mul(d2)];
        }
    }

    let img_loss = T::from_f64(img_sum_f64 / (hw * 3.0));
    let mut total_loss = img_loss;
    let mut halo_cnt = 0_usize;

    if compute_grad {
        sc.grad_p.fill([T::zero(); 2]);
    }

    if !phase2 {
        let img_det = match img_det_override {
            Some(v) => T::from_f64(v),
            None => img_loss,
        };
        if !geo.joints.is_empty() && settings.w_smooth != 0.0 {
            let mut sm_sum = T::zero();
            let scale = T::from_f32(settings.w_smooth)
                .mul(img_det)
                .mul(T::from_f64(100.0))
                .div(T::from_f64(geo.joints.len() as f64));
            let eps_sm = T::from_f64(1e-6);
            for &[j0, j1, j2] in &geo.joints {
                let p_c2 = p[j0];
                let p_anc = p[j1];
                let p_c1 = p[j2];
                let ux = p_anc[0].sub(p_c2[0]);
                let uy = p_anc[1].sub(p_c2[1]);
                let vx = p_c1[0].sub(p_anc[0]);
                let vy = p_c1[1].sub(p_anc[1]);
                let nu = ux.mul(ux).add(uy.mul(uy)).sqrt();
                let nv = vx.mul(vx).add(vy.mul(vy)).sqrt();
                let den = nu.mul(nv).add(eps_sm);
                let dot = ux.mul(vx).add(uy.mul(vy));
                let cs = dot.div(den);
                sm_sum = sm_sum.add(T::one().sub(cs));

                if compute_grad {
                    let neg_s_over_den = scale.neg().div(den);
                    let gu = if nu.gt(T::zero()) {
                        let k_u = cs.mul(nv).div(nu);
                        [
                            neg_s_over_den.mul(vx.sub(k_u.mul(ux))),
                            neg_s_over_den.mul(vy.sub(k_u.mul(uy))),
                        ]
                    } else {
                        [neg_s_over_den.mul(vx), neg_s_over_den.mul(vy)]
                    };
                    let gv = if nv.gt(T::zero()) {
                        let k_v = cs.mul(nu).div(nv);
                        [
                            neg_s_over_den.mul(ux.sub(k_v.mul(vx))),
                            neg_s_over_den.mul(uy.sub(k_v.mul(vy))),
                        ]
                    } else {
                        [neg_s_over_den.mul(ux), neg_s_over_den.mul(uy)]
                    };
                    sc.grad_p[j0][0] = sc.grad_p[j0][0].sub(gu[0]);
                    sc.grad_p[j0][1] = sc.grad_p[j0][1].sub(gu[1]);
                    sc.grad_p[j1][0] = sc.grad_p[j1][0].add(gu[0].sub(gv[0]));
                    sc.grad_p[j1][1] = sc.grad_p[j1][1].add(gu[1].sub(gv[1]));
                    sc.grad_p[j2][0] = sc.grad_p[j2][0].add(gv[0]);
                    sc.grad_p[j2][1] = sc.grad_p[j2][1].add(gv[1]);
                }
            }
            total_loss = total_loss.add(scale.mul(sm_sum));
        }

        if !p.is_empty() && settings.w_pull != 0.0 {
            let mut pull_sum = T::zero();
            let scale_pull = T::from_f32(settings.w_pull)
                .mul(img_det)
                .div(T::from_f64(p.len() as f64));
            let two_scale_pull = two.mul(scale_pull);
            for i in 0..p.len() {
                let dx = p[i][0].sub(p0[i][0]);
                let dy = p[i][1].sub(p0[i][1]);
                pull_sum = pull_sum.add(dx.mul(dx).add(dy.mul(dy)));
                if compute_grad {
                    sc.grad_p[i][0] = sc.grad_p[i][0].add(two_scale_pull.mul(dx));
                    sc.grad_p[i][1] = sc.grad_p[i][1].add(two_scale_pull.mul(dy));
                }
            }
            total_loss = total_loss.add(scale_pull.mul(pull_sum));
        }
    } else if settings.hard > 0.0 {
        let thr = T::from_f64(4.0 / 255.0);
        let halo_thr = T::from_f64(12.0 / 255.0);
        let hard_over_hw = T::from_f32(settings.hard).div(T::from_f64(hw));
        let mut hinge_sum = T::zero();

        for u_idx in 0..n_u {
            if !wm_full[plan.u[u_idx] as usize] {
                continue;
            }
            let c = sc.c_buf[u_idx];
            let d0 = T::one().sub(c[0]);
            let d1 = T::one().sub(c[1]);
            let d2 = T::one().sub(c[2]);
            let mut dev = d0;
            if d1.gt(dev) {
                dev = d1;
            }
            if d2.gt(dev) {
                dev = d2;
            }
            if dev.gt(halo_thr) {
                halo_cnt += 1;
            }
            if dev.gt(thr) {
                let hinge = dev.sub(thr);
                hinge_sum = hinge_sum.add(hinge.mul(hinge));
                if compute_grad {
                    let ties = usize::from(!d0.lt(dev))
                        + usize::from(!d1.lt(dev))
                        + usize::from(!d2.lt(dev));
                    let g_dev = two
                        .mul(hard_over_hw)
                        .mul(hinge)
                        .div(T::from_f64(ties as f64));
                    if !d0.lt(dev) {
                        sc.gc_buf[u_idx][0] = sc.gc_buf[u_idx][0].sub(g_dev);
                    }
                    if !d1.lt(dev) {
                        sc.gc_buf[u_idx][1] = sc.gc_buf[u_idx][1].sub(g_dev);
                    }
                    if !d2.lt(dev) {
                        sc.gc_buf[u_idx][2] = sc.gc_buf[u_idx][2].sub(g_dev);
                    }
                }
            }
        }
        total_loss = total_loss.add(hard_over_hw.mul(hinge_sum));
    }

    if !compute_grad {
        return StepEvalOut {
            img_loss: img_loss.to_f64(),
            total_loss: total_loss.to_f64(),
            halo_cnt,
        };
    }

    // 5. Backward through compositing
    sc.grad_al.resize(nb, T::zero());
    sc.grad_al[..nb].fill(T::zero());

    for (gi, g) in plan.groups.iter().enumerate() {
        let start = g.start as usize;
        let end = g.end as usize;
        let gc = sc.gc_buf[g.pos as usize];
        let mut running_d_lg = if has_bg {
            sc.rest_buf[gi] * (gc[0].to_f64() + gc[1].to_f64() + gc[2].to_f64())
        } else {
            0.0_f64
        };

        for e in start..end {
            let col = plan.layer_cols[plan.e_lay[e] as usize];
            let dot = gc[0]
                .mul(T::from_f32(col[0]))
                .add(gc[1].mul(T::from_f32(col[1])))
                .add(gc[2].mul(T::from_f32(col[2])));
            let src = plan.e_src[e];
            let trans = sc.trans_above[e];
            let a_e = if src >= 0 { sc.al[src as usize] } else { T::one() };
            let term = a_e.to_f64() * trans * dot.to_f64();

            if src >= 0 {
                let d_direct = T::from_f64(trans).mul(dot);
                let one_minus_a = 1.0_f64 - a_e.to_f64();
                let d_via_lg = if one_minus_a >= 1e-6_f64 {
                    T::from_f64(-running_d_lg / one_minus_a)
                } else {
                    T::zero()
                };
                let si = src as usize;
                sc.grad_al[si] = sc.grad_al[si].add(d_direct).add(d_via_lg);
            }
            running_d_lg += term;
        }
    }

    // 6. Backward through distance projection to winning edges
    for g_e in &mut sc.grad_edges {
        *g_e = [[T::zero(); 2]; 2];
    }

    for i in 0..nb {
        let raw = sc.raw_al[i];
        if raw.lt(T::zero()) || raw.gt(T::one()) {
            continue;
        }
        let g_al = sc.grad_al[i];
        if g_al.abs().le(T::zero()) {
            continue;
        }
        let eid = sc.win_eid[i] as usize;
        let [a, b] = sc.edges[eid];
        let p_c = [T::from_f32(plan.pc[i][0]), T::from_f32(plan.pc[i][1])];
        let abx = b[0].sub(a[0]);
        let aby = b[1].sub(a[1]);
        let pax = p_c[0].sub(a[0]);
        let pay = p_c[1].sub(a[1]);
        let den = abx.mul(abx).add(aby.mul(aby)).add(eps_den);
        let t_raw = pax.mul(abx).add(pay.mul(aby)).div(den);
        let t = t_raw.clamp_01();
        let dx = pax.sub(t.mul(abx));
        let dy = pay.sub(t.mul(aby));
        let norm_d = dx.mul(dx).add(dy.mul(dy)).sqrt();
        if norm_d.le(T::from_f64(1e-12)) {
            continue;
        }

        let g_dn = g_al.mul(sc.win_s[i]);
        let g_proj_x = g_dn.mul(dx).div(norm_d).neg();
        let g_proj_y = g_dn.mul(dy).div(norm_d).neg();
        let one_minus_t = T::one().sub(t);

        let mut g_ax = one_minus_t.mul(g_proj_x);
        let mut g_ay = one_minus_t.mul(g_proj_y);
        let mut g_bx = t.mul(g_proj_x);
        let mut g_by = t.mul(g_proj_y);

        if t_raw.gt(T::zero()) && t_raw.lt(T::one()) {
            let g_t = g_proj_x.mul(abx).add(g_proj_y.mul(aby));
            let two_t = two.mul(t_raw);
            let gt_over_den = g_t.div(den);
            g_ax = g_ax.add(gt_over_den.mul(two_t.mul(abx).sub(abx).sub(pax)));
            g_ay = g_ay.add(gt_over_den.mul(two_t.mul(aby).sub(aby).sub(pay)));
            g_bx = g_bx.add(gt_over_den.mul(pax.sub(two_t.mul(abx))));
            g_by = g_by.add(gt_over_den.mul(pay.sub(two_t.mul(aby))));
        }

        sc.grad_edges[eid][0][0] = sc.grad_edges[eid][0][0].add(g_ax);
        sc.grad_edges[eid][0][1] = sc.grad_edges[eid][0][1].add(g_ay);
        sc.grad_edges[eid][1][0] = sc.grad_edges[eid][1][0].add(g_bx);
        sc.grad_edges[eid][1][1] = sc.grad_edges[eid][1][1].add(g_by);
    }

    // 7. Backward through Bernstein polyline & control points
    let third = T::from_f64(1.0 / 3.0);
    let two_thirds = T::from_f64(2.0 / 3.0);

    for (sid, seg) in geo.segs.iter().enumerate() {
        let base = sid * K;
        let mut ga = [T::zero(); 2];
        let mut gc1 = [T::zero(); 2];
        let mut gc2 = [T::zero(); 2];
        let mut gb = [T::zero(); 2];

        for k in 0..K {
            let [g0, g1] = sc.grad_edges[base + k];
            if g0[0].abs().le(T::zero())
                && g0[1].abs().le(T::zero())
                && g1[0].abs().le(T::zero())
                && g1[1].abs().le(T::zero())
            {
                continue;
            }
            let [w0_a, w1_a, w2_a, w3_a] = geo.bernstein[k];
            let [w0_b, w1_b, w2_b, w3_b] = geo.bernstein[k + 1];

            for c in 0..2 {
                ga[c] = ga[c]
                    .add(T::from_f64(w0_a).mul(g0[c]))
                    .add(T::from_f64(w0_b).mul(g1[c]));
                gc1[c] = gc1[c]
                    .add(T::from_f64(w1_a).mul(g0[c]))
                    .add(T::from_f64(w1_b).mul(g1[c]));
                gc2[c] = gc2[c]
                    .add(T::from_f64(w2_a).mul(g0[c]))
                    .add(T::from_f64(w2_b).mul(g1[c]));
                gb[c] = gb[c]
                    .add(T::from_f64(w3_a).mul(g0[c]))
                    .add(T::from_f64(w3_b).mul(g1[c]));
            }
        }

        if seg.kind != 0 {
            for c in 0..2 {
                sc.grad_p[seg.a][c] = sc.grad_p[seg.a][c]
                    .add(ga[c])
                    .add(two_thirds.mul(gc1[c]))
                    .add(third.mul(gc2[c]));
                sc.grad_p[seg.b][c] = sc.grad_p[seg.b][c]
                    .add(gb[c])
                    .add(third.mul(gc1[c]))
                    .add(two_thirds.mul(gc2[c]));
            }
        } else {
            for c in 0..2 {
                sc.grad_p[seg.a][c] = sc.grad_p[seg.a][c].add(ga[c]);
                sc.grad_p[seg.c1][c] = sc.grad_p[seg.c1][c].add(gc1[c]);
                sc.grad_p[seg.c2][c] = sc.grad_p[seg.c2][c].add(gc2[c]);
                sc.grad_p[seg.b][c] = sc.grad_p[seg.b][c].add(gb[c]);
            }
        }
    }

    StepEvalOut {
        img_loss: img_loss.to_f64(),
        total_loss: total_loss.to_f64(),
        halo_cnt,
    }
}

struct AdamState {
    m: Vec<[f32; 2]>,
    v: Vec<[f32; 2]>,
    step: i32,
}

impl AdamState {
    fn new(n: usize) -> Self {
        Self {
            m: vec![[0.0; 2]; n],
            v: vec![[0.0; 2]; n],
            step: 0,
        }
    }

    fn reset(&mut self) {
        self.m.fill([0.0; 2]);
        self.v.fill([0.0; 2]);
        self.step = 0;
    }

    fn step_and_clamp(&mut self, p: &mut [[f32; 2]], p0: &[[f32; 2]], grad: &[[f32; 2]], lr: f32) {
        self.step += 1;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let bc1 = 1.0_f32 - beta1.powi(self.step);
        let bc2 = 1.0_f32 - beta2.powi(self.step);

        for i in 0..p.len() {
            for c in 0..2 {
                let g = grad[i][c];
                let m_new = beta1 * self.m[i][c] + (1.0 - beta1) * g;
                let v_new = beta2 * self.v[i][c] + (1.0 - beta2) * g * g;
                self.m[i][c] = m_new;
                self.v[i][c] = v_new;
                let m_hat = m_new / bc1;
                let v_hat = v_new / bc2;
                p[i][c] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
            let dpx = p[i][0] - p0[i][0];
            let dpy = p[i][1] - p0[i][1];
            let n = (dpx * dpx + dpy * dpy).sqrt();
            let scale = (3.0_f32 / (n + 1e-9_f32)).min(1.0_f32);
            p[i][0] = p0[i][0] + dpx * scale;
            p[i][1] = p0[i][1] + dpy * scale;
        }
    }
}

/// Pure-Rust 1:1 port of `refine.refine()` (2-phase Adam with analytical gradients & 3 px projection).
pub fn refine_shapes(
    shapes: &[Shape],
    target_1x: &[u8],
    src_rgb: Option<&[u8]>,
    w: usize,
    h: usize,
    has_bg: bool,
    settings: &RefineSettings,
) -> RefineResult {
    refine_shapes_cancellable(shapes, target_1x, src_rgb, w, h, has_bg, settings, None)
        .expect("uncancelled refine_shapes")
}

/// Cancellable variant of [`refine_shapes`]; returns `None` if `cancel` is set between Adam steps.
#[allow(clippy::too_many_arguments)]
pub fn refine_shapes_cancellable(
    shapes: &[Shape],
    target_1x: &[u8],
    src_rgb: Option<&[u8]>,
    w: usize,
    h: usize,
    has_bg: bool,
    settings: &RefineSettings,
    cancel: Option<&AtomicBool>,
) -> Option<RefineResult> {
    assert_eq!(target_1x.len(), w * h * 3, "target_1x size mismatch");
    if let Some(src) = src_rgb {
        assert_eq!(src.len(), w * h * 3, "src_rgb size mismatch");
    }

    let geo = Geo::new(shapes);
    let mut p = geo.p0.clone();
    if p.is_empty() || w == 0 || h == 0 {
        return Some(RefineResult {
            shapes: geo.to_shapes(&p),
            l0: 0.0,
            img_final: 0.0,
            n_halo: [None, None],
            points_final: p,
        });
    }

    let n_pix = w * h;
    let mut tf_full = Vec::with_capacity(n_pix);
    let mut wf_full = vec![1.0_f32; n_pix];
    let mut wm_full = vec![false; n_pix];

    for i in 0..n_pix {
        let o = i * 3;
        tf_full.push([
            target_1x[o] as f32 / 255.0_f32,
            target_1x[o + 1] as f32 / 255.0_f32,
            target_1x[o + 2] as f32 / 255.0_f32,
        ]);
    }
    if settings.use_white {
        if let Some(src) = src_rgb {
            for i in 0..n_pix {
                let o = i * 3;
                if src[o].min(src[o + 1]).min(src[o + 2]) >= 250 {
                    wm_full[i] = true;
                    tf_full[i] = [1.0, 1.0, 1.0];
                    wf_full[i] = settings.w_white;
                }
            }
        }
    }

    let every = settings.every.max(1);
    let mut adam = AdamState::new(p.len());
    let mut sc = StepScratch::<f32>::new(p.len(), geo.segs.len() * K);
    let mut plan: Option<SparsePlan> = None;
    let mut l0 = None;
    let mut last_img = 0.0_f32;

    // Phase 1
    for it in 0..=settings.iters {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
            return None;
        }
        if it % every == 0 || plan.is_none() {
            drop(plan.take());
            plan = Some(refresh(&geo, &p, w, h, settings.band, has_bg));
        }
        let compute_grad = it < settings.iters;
        let out = eval_step(
            &geo,
            &p,
            &geo.p0,
            plan.as_ref().unwrap(),
            &tf_full,
            &wf_full,
            &wm_full,
            w,
            h,
            has_bg,
            settings,
            false,
            compute_grad,
            None,
            &mut sc,
        );
        last_img = out.img_loss as f32;
        if l0.is_none() {
            l0 = Some(last_img);
        }
        if !compute_grad {
            break;
        }
        adam.step_and_clamp(&mut p, &geo.p0, &sc.grad_p, settings.lr);
    }

    // Phase 2: Hard Halo Guard
    let mut n_halo = [None, None];
    if settings.use_white && src_rgb.is_some() && settings.hard > 0.0 {
        adam.reset();
        let lr2 = settings.lr * 0.5;
        for it in 0..=settings.iters2 {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                return None;
            }
            if it % every == 0 {
                drop(plan.take());
                plan = Some(refresh(&geo, &p, w, h, settings.band, has_bg));
            }
            let compute_grad = it < settings.iters2;
            let out = eval_step(
                &geo,
                &p,
                &geo.p0,
                plan.as_ref().unwrap(),
                &tf_full,
                &wf_full,
                &wm_full,
                w,
                h,
                has_bg,
                settings,
                true,
                compute_grad,
                None,
                &mut sc,
            );
            if it == 0 {
                n_halo[0] = Some(out.halo_cnt);
            }
            if !compute_grad {
                n_halo[1] = Some(out.halo_cnt);
                break;
            }
            last_img = out.img_loss as f32;
            adam.step_and_clamp(&mut p, &geo.p0, &sc.grad_p, lr2);
        }
    }

    Some(RefineResult {
        shapes: geo.to_shapes(&p),
        l0: l0.unwrap_or(0.0),
        img_final: last_img,
        n_halo,
        points_final: p,
    })
}

/// Convenience wrapper matching `refine.refine_trace(shapes, flat, src, has_bg)` from a `3H x 3W` flat map.
pub fn refine_trace(
    shapes: &[Shape],
    flat_3x: &[u8],
    src_rgb: &[u8],
    w: usize,
    h: usize,
    scale: usize,
    has_bg: bool,
) -> Vec<Shape> {
    let target_1x = downsample_box(flat_3x, w, h, scale);
    refine_shapes(
        shapes,
        &target_1x,
        Some(src_rgb),
        w,
        h,
        has_bg,
        &RefineSettings::default(),
    )
    .shapes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::white_rect;

    #[test]
    fn kdtree_2d_matches_bruteforce_sorted_knn() {
        let mut pts = Vec::with_capacity(300);
        let mut s = 0x1234_5678_9abc_def0_u64;
        let mut next_f = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 11) as f64) / ((1_u64 << 53) as f64) * 100.0
        };
        for _ in 0..300 {
            pts.push([next_f(), next_f()]);
        }
        let tree = KdTree2d::build(&pts);
        for qi in 0..40 {
            let q = [qi as f64 * 2.5, (39 - qi) as f64 * 2.4];
            let got = tree.query_kc(q);
            let mut bf: Vec<(f64, u32)> = pts
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let dx = q[0] - p[0];
                    let dy = q[1] - p[1];
                    (dx * dx + dy * dy, i as u32)
                })
                .collect();
            bf.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            let expected = [bf[0].1, bf[1].1, bf[2].1, bf[3].1];
            assert_eq!(got, expected, "KD-tree mismatch at query {qi}");
        }

        // Small tree (< KC) pads with nearest neighbor (matches cKDTree + np.repeat(nn[:, :1], KC - kq, 1))
        let small = vec![[1.0, 1.0], [10.0, 10.0]];
        let st = KdTree2d::build(&small);
        assert_eq!(st.query_kc([0.5, 0.5]), [0, 1, 0, 0]);
        assert_eq!(st.query_kc([9.5, 9.5]), [1, 0, 1, 1]);
    }

    fn build_synthetic_grad_scene() -> (usize, usize, Vec<Shape>, Vec<u8>, Vec<u8>) {
        let w = 24_usize;
        let h = 24_usize;
        let shapes = vec![
            white_rect(w as f64, h as f64),
            // EvenOdd shape with both cubic Beziers (smooth joint < 20 deg) and bendable L segment
            Shape {
                rgb: [210, 50, 40],
                ops: vec![
                    PathOp::M(4.2, 5.1),
                    PathOp::C(7.0, 4.7, 10.5, 4.8, 13.4, 5.6),
                    PathOp::C(16.1, 6.3, 18.2, 8.9, 17.8, 13.3),
                    PathOp::L(12.2, 16.4),
                    PathOp::C(8.3, 17.1, 4.5, 13.7, 4.2, 5.1),
                    PathOp::Z,
                ],
                fill_rule: FillRule::EvenOdd,
            },
            // Overlapping NonZero shape (fixed L segments, plus a corner shared with white border)
            Shape {
                rgb: [40, 120, 220],
                ops: vec![
                    PathOp::M(9.3, 8.4),
                    PathOp::L(19.7, 8.6),
                    PathOp::L(19.2, 18.3),
                    PathOp::L(9.5, 18.1),
                    PathOp::Z,
                ],
                fill_rule: FillRule::NonZero,
            },
        ];

        let mut target = vec![255_u8; w * h * 3];
        let mut src = vec![255_u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                if (6..=15).contains(&x) && (6..=14).contains(&y) {
                    target[p..p + 3].copy_from_slice(&[210, 50, 40]);
                    src[p..p + 3].copy_from_slice(&[210, 50, 40]);
                }
                if (11..=18).contains(&x) && (9..=17).contains(&y) {
                    target[p..p + 3].copy_from_slice(&[40, 120, 220]);
                    src[p..p + 3].copy_from_slice(&[40, 120, 220]);
                }
                // Gray near-edge pixel on white src to exercise tied-channel amax backward in Phase 2
                if x == 18 && y == 18 {
                    src[p..p + 3].copy_from_slice(&[253, 253, 253]);
                }
            }
        }
        (w, h, shapes, target, src)
    }

    #[test]
    fn analytical_gradient_matches_finite_difference_phase1_and_phase2() {
        let (w, h, shapes, target, src) = build_synthetic_grad_scene();
        let geo = Geo::new(&shapes);
        assert!(!geo.joints.is_empty(), "test scene must exercise smooth joints");
        let settings = RefineSettings::default();

        // Perturb P slightly so pull != 0, line kind=2 != straight, and pixels hit both Phase 1 and Phase 2 hinges
        let mut p_f32 = geo.p0.clone();
        for (i, pt) in p_f32.iter_mut().enumerate() {
            pt[0] += ((i % 3) as f32 - 1.0) * 0.13;
            pt[1] += (((i + 1) % 3) as f32 - 1.0) * 0.11;
        }
        let p_f64: Vec<[f64; 2]> = p_f32.iter().map(|&[x, y]| [x as f64, y as f64]).collect();
        let p0_f64: Vec<[f64; 2]> = geo.p0.iter().map(|&[x, y]| [x as f64, y as f64]).collect();

        let n_pix = w * h;
        let tf_full: Vec<[f32; 3]> = (0..n_pix)
            .map(|i| {
                let o = i * 3;
                let is_w = src[o].min(src[o + 1]).min(src[o + 2]) >= 250;
                if is_w {
                    [1.0, 1.0, 1.0]
                } else {
                    [
                        target[o] as f32 / 255.0,
                        target[o + 1] as f32 / 255.0,
                        target[o + 2] as f32 / 255.0,
                    ]
                }
            })
            .collect();
        let wm_full: Vec<bool> = (0..n_pix)
            .map(|i| {
                let o = i * 3;
                src[o].min(src[o + 1]).min(src[o + 2]) >= 250
            })
            .collect();
        let wf_full: Vec<f32> = wm_full
            .iter()
            .map(|&w_flag| if w_flag { settings.w_white } else { 1.0 })
            .collect();

        let plan = refresh(&geo, &p_f32, w, h, settings.band, true);

        for phase2 in [false, true] {
            let mut sc32 = StepScratch::<f32>::new(p_f32.len(), geo.segs.len() * K);
            let mut sc64 = StepScratch::<f64>::new(p_f64.len(), geo.segs.len() * K);

            let out32 = eval_step(
                &geo,
                &p_f32,
                &geo.p0,
                &plan,
                &tf_full,
                &wf_full,
                &wm_full,
                w,
                h,
                true,
                &settings,
                phase2,
                true,
                None,
                &mut sc32,
            );
            let out64 = eval_step(
                &geo,
                &p_f64,
                &p0_f64,
                &plan,
                &tf_full,
                &wf_full,
                &wm_full,
                w,
                h,
                true,
                &settings,
                phase2,
                true,
                None,
                &mut sc64,
            );
            assert!(out64.total_loss > 0.0);
            if phase2 {
                assert!(out64.total_loss > out64.img_loss, "Phase 2 must hit white halo hinge");
            }

            let eps = 1e-4_f64;
            let mut p_probe = p_f64.clone();
            let mut sc_probe = StepScratch::<f64>::new(p_f64.len(), geo.segs.len() * K);
            let mut checked_nonzero = 0_usize;
            let det_override = if phase2 { None } else { Some(out64.img_loss) };

            for i in 0..p_f64.len() {
                for c in 0..2 {
                    let orig = p_probe[i][c];
                    p_probe[i][c] = orig + eps;
                    let plus = eval_step(
                        &geo,
                        &p_probe,
                        &p0_f64,
                        &plan,
                        &tf_full,
                        &wf_full,
                        &wm_full,
                        w,
                        h,
                        true,
                        &settings,
                        phase2,
                        false,
                        det_override,
                        &mut sc_probe,
                    )
                    .total_loss;
                    p_probe[i][c] = orig - eps;
                    let minus = eval_step(
                        &geo,
                        &p_probe,
                        &p0_f64,
                        &plan,
                        &tf_full,
                        &wf_full,
                        &wm_full,
                        w,
                        h,
                        true,
                        &settings,
                        phase2,
                        false,
                        det_override,
                        &mut sc_probe,
                    )
                    .total_loss;
                    p_probe[i][c] = orig;

                    let fd = (plus - minus) / (2.0 * eps);
                    let ana64 = sc64.grad_p[i][c];
                    let ana32 = sc32.grad_p[i][c] as f64;
                    let denom = fd.abs().max(ana64.abs()).max(1e-7);
                    let rel_err = (ana64 - fd).abs() / denom;

                    if fd.abs() > 1e-6 || ana64.abs() > 1e-6 {
                        checked_nonzero += 1;
                    }
                    assert!(
                        rel_err < 1e-3 || (ana64 - fd).abs() < 1e-6,
                        "phase2={phase2} pt=({i},{c}): ana64={ana64:.6e}, fd={fd:.6e}, rel_err={rel_err:.6e}"
                    );
                    let f32_err = (ana32 - ana64).abs() / ana64.abs().max(1e-6);
                    assert!(
                        f32_err < 1e-3 || (ana32 - ana64).abs() < 1e-6,
                        "phase2={phase2} pt=({i},{c}): f32={ana32:.6e}, f64={ana64:.6e}"
                    );
                }
            }
            assert!(
                checked_nonzero >= 10,
                "expected >= 10 non-zero gradient components, got {checked_nonzero}"
            );
            assert!(out32.total_loss.is_finite());
        }
    }

    #[test]
    fn refiner_decreases_loss_monotonically_and_clears_white_halo() {
        let w = 28_usize;
        let h = 28_usize;
        // True object is [8..20, 8..20]; initial shape is shifted 1.6 px outward onto white src!
        let shapes = vec![
            white_rect(w as f64, h as f64),
            Shape {
                rgb: [190, 45, 30],
                ops: vec![
                    PathOp::M(6.4, 6.4),
                    PathOp::L(21.6, 6.4),
                    PathOp::L(21.6, 21.6),
                    PathOp::L(6.4, 21.6),
                    PathOp::Z,
                ],
                fill_rule: FillRule::EvenOdd,
            },
            Shape {
                rgb: [30, 90, 200],
                ops: vec![
                    PathOp::M(10.5, 10.5),
                    PathOp::L(17.5, 10.5),
                    PathOp::L(17.5, 17.5),
                    PathOp::L(10.5, 17.5),
                    PathOp::Z,
                ],
                fill_rule: FillRule::NonZero,
            },
        ];

        let mut target = vec![255_u8; w * h * 3];
        let mut src = vec![255_u8; w * h * 3];
        for y in 8..20 {
            for x in 8..20 {
                let p = (y * w + x) * 3;
                target[p..p + 3].copy_from_slice(&[190, 45, 30]);
                src[p..p + 3].copy_from_slice(&[190, 45, 30]);
            }
        }
        for y in 11..17 {
            for x in 11..17 {
                let p = (y * w + x) * 3;
                target[p..p + 3].copy_from_slice(&[30, 90, 200]);
                src[p..p + 3].copy_from_slice(&[30, 90, 200]);
            }
        }

        // Fixed-plan monotonic loss check (15 Adam steps)
        let geo = Geo::new(&shapes);
        let mut p = geo.p0.clone();
        let settings = RefineSettings::default();
        let plan = refresh(&geo, &p, w, h, settings.band, true);
        let n_pix = w * h;
        let tf_full: Vec<[f32; 3]> = (0..n_pix)
            .map(|i| {
                let o = i * 3;
                [
                    target[o] as f32 / 255.0,
                    target[o + 1] as f32 / 255.0,
                    target[o + 2] as f32 / 255.0,
                ]
            })
            .collect();
        let wm_full: Vec<bool> = (0..n_pix)
            .map(|i| {
                let o = i * 3;
                src[o].min(src[o + 1]).min(src[o + 2]) >= 250
            })
            .collect();
        let wf_full: Vec<f32> = wm_full
            .iter()
            .map(|&f| if f { settings.w_white } else { 1.0 })
            .collect();

        let mut sc = StepScratch::<f32>::new(p.len(), geo.segs.len() * K);
        let mut adam = AdamState::new(p.len());
        let mut prev_loss = f64::INFINITY;
        for _ in 0..15 {
            let out = eval_step(
                &geo,
                &p,
                &geo.p0,
                &plan,
                &tf_full,
                &wf_full,
                &wm_full,
                w,
                h,
                true,
                &settings,
                false,
                true,
                None,
                &mut sc,
            );
            assert!(
                out.img_loss < prev_loss,
                "expected monotonic loss decrease: {} -> {}",
                prev_loss,
                out.img_loss
            );
            prev_loss = out.img_loss;
            adam.step_and_clamp(&mut p, &geo.p0, &sc.grad_p, settings.lr);
        }

        // Verify Phase 2 hard halo guard reduces halo when entering Phase 2 with remaining halo
        let mut short_phase1 = settings;
        short_phase1.iters = 5;
        let res_p2 = refine_shapes(&shapes, &target, Some(&src), w, h, true, &short_phase1);
        let h0_p2 = res_p2.n_halo[0].unwrap();
        let h1_p2 = res_p2.n_halo[1].unwrap();
        assert!(h0_p2 > 0, "expected initial Phase 2 halo > 0 after short Phase 1");
        assert!(h1_p2 < h0_p2, "expected Phase 2 halo reduced: {h0_p2} -> {h1_p2}");

        // Full 2-phase refine_shapes check with default settings
        let res = refine_shapes(&shapes, &target, Some(&src), w, h, true, &settings);
        assert!(res.img_final < res.l0, "l0={} final={}", res.l0, res.img_final);
        let h1 = res.n_halo[1].unwrap();
        assert_eq!(h1, 0, "expected final halo cleared, got {h1}");

        for (pt, p0) in res.points_final.iter().zip(geo.p0.iter()) {
            let disp = (pt[0] - p0[0]).hypot(pt[1] - p0[1]);
            assert!(disp <= 3.0002, "exceeded 3 px ball: {disp}");
        }
        // Snapped NonZero polygon must keep only M/L/Z ops (never bend to C)
        assert_eq!(res.shapes[2].fill_rule, FillRule::NonZero);
        assert!(
            res.shapes[2]
                .ops
                .iter()
                .all(|op| !matches!(op, PathOp::C(_, _, _, _, _, _)))
        );
    }

    #[test]
    fn thick_polyline_overlapping_short_chords_has_no_xor_holes() {
        let w = 20;
        let h = 12;
        let mut bmask = vec![false; w * h];
        // Dense 24-point horizontal chord loop along y=5 (and return along y=8) to stress quad overlap
        let mut q = Vec::new();
        for i in 0..24 {
            let x = 4.0 + 12.0 * (i as f64 / 23.0);
            q.push([
                (x * 16.0).round_ties_even() as i32,
                (5.0_f64 * 16.0).round_ties_even() as i32,
            ]);
        }
        for i in 0..24 {
            let x = 16.0 - 12.0 * (i as f64 / 23.0);
            q.push([
                (x * 16.0).round_ties_even() as i32,
                (8.0_f64 * 16.0).round_ties_even() as i32,
            ]);
        }
        draw_thick_closed_polyline_shift4(&mut bmask, w, h, &q, 1);
        // Every pixel on y=4..=6 and x=4..=16 must be solidly covered with zero XOR holes
        for y in 4..=6 {
            for x in 4..=16 {
                assert!(bmask[y * w + x], "XOR hole in thick polyline at ({x},{y})");
            }
        }
    }
}
