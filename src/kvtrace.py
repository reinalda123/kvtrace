#!/usr/bin/env python3
"""kvtrace: raster-to-vector tracer for flat artwork.

Pipeline
  1. Light edge-preserving denoise (bilateral). Exported "PNG" files are often JPEG inside.
  2. Background: near-white pixels connected to the image border (flood fill), excluded from
     the palette so white artwork (fur, snow) keeps its own colour.
  3. Palette: k-means in Lab on the artwork pixels, then clusters closer than `merge_de` are
     merged.
  4. Labels are assigned on a `scale`x upscaled copy, so region borders fall between source
     pixels (sub-pixel accuracy) instead of on the pixel staircase.
  5. Cleanup: slivers narrower than 2*`thin_px` px (anti-aliasing blends) and specks smaller
     than `min_area` px are removed and refilled from the nearest surviving region.
  6. Stacked layers, painted largest first. Each layer reaches `overlap` px under the layers
     painted after it, so neighbouring colours never leave a gap, and every visible border is
     drawn by exactly one curve (the upper layer's).
  7. Each layer mask is lightly blurred and contoured with marching squares, then fitted with
     cubic Beziers (Schneider's algorithm) to `tol` px, keeping detected corners sharp.
  8. Palette reduction: the final fill colours are merged (Ward, weighted by visible area) down
     to about `palette` colours. No colour moves more than `palette_cap` dE, touching colours
     keep their contrast (`palette_keep`, `palette_slack`) and pure white never merges.
     Shapes keep their geometry, only colours change (palette=0 = off).

Output: (width, height, has_background, shapes) with shapes = [(rgb, ops, "evenodd"), ...] and
ops = ("M", x, y) / ("C", x1, y1, x2, y2, x, y) / ("Z",) in source pixel units.
"""
import math

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

DEFAULTS = dict(n_colors=32, scale=3, tol=0.4, sigma=0.6, overlap=1.5, min_area=4.0,
                bg_thresh=10, merge_de=4.0, thin_px=1.0, blend_de=10.0, blend_rgb=28.0, edge_grad=12.0,
                edge_frac=1.01, corner_deg=55.0, step=0.5, seg="kmeans", flat_grad=3.0,
                seed_de=12.0, seed_area=2.0, valley_x=12.0, label_smooth=0.7,
                ink=True, ink_L=28.0, ink_keep_L=80.0, ink_min_frac=0.002, ink_max_frac=0.25, ink_zone=2,
                ink_contrast=60.0, ink_group=24.0, ink_rim=1.0, ink_smooth=0.35, ink_kwin=3, ink_wide=5.0, ink_wide_pad=2, ink_chroma=28.0, ink_hole=40, ink_snap=8.0,
                region=True, region_small=60.0, region_mid=600.0, region_de_small=10.0, region_de_mid=5.0,
                region_passes=4, region_group_de=2.5, halo=0.0, halo_glow=0.0, snap=0.0, snap_min=6.0, snap_max=400.0, snap_vmax=4, snap_dev=0.75, snap_pdev=0.75, snap_keep=0.0, halo_t=0.5, white_snap=0.0, edge_split=0, white_fix=0.0, white_snap_pre=False, flat=None, flat_min=0.0, flat_dark=35.0, snap_fast=False, palette=32, palette_cap=10.0, palette_keep=0.7, palette_slack=3.0,
                reduce=False, line_tol=0.0, fill_holes=False, csmooth=0.0, hide_tol=0.0, corner_gap=0.0, err_max=0.0, palette_labels=False, tan_k=1, reparam=4, fit_greedy=0, region_bg=True, palette_light=False, ink_sigma=0.5, ink_restore=0, ink_hyst=0.0, ink_whole=0.0, thin_dark=0.0, speck_family=0.0, thin_family=0.0, smooth_family=0.0, family_L=55.0, line_tophat=0.0, line_width=3, line_min=12, line_family=12.0, line_maxL=60.0, line_keepL=90.0, palette_big=0.005, palette_big_de=3.0, region_band=1.5, flat_core=0.0, flat_core_add=0.0, flat_blend=0.0, flat_blend_w=1.5)


# ----------------------------------------------------------------------------- colour
def _lab(rgb_u8):
    return cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def _border_background(f, thresh):
    """Near-white region connected to the border (fixed range from each seed)."""
    h, w = f.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]
    flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    img = f.copy()
    for x, y in seeds:
        if img[y, x].min() >= 245 and mask[y + 1, x + 1] == 0:
            cv2.floodFill(img, mask, (x, y), (0, 0, 0), (thresh,) * 3, (thresh,) * 3, flags)
    return mask[1:-1, 1:-1] > 0


def _palette(lab, sample_mask, k, merge_de, seed=1):
    pts = lab[sample_mask]
    if len(pts) == 0:
        return np.zeros((0, 3), np.float32)
    rng = np.random.default_rng(seed)
    if len(pts) > 200_000:
        pts = pts[rng.choice(len(pts), 200_000, replace=False)]
    k = int(min(k, len(pts)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    cv2.setRNGSeed(seed)
    _, lbl, centers = cv2.kmeans(pts.astype(np.float32), k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lbl.ravel(), minlength=k).astype(np.float64)
    keep = counts > 0
    centers, counts = [c for c in centers[keep]], list(counts[keep])
    while len(centers) > 1:  # merge the closest pair while it is closer than merge_de
        C = np.array(centers)
        d = np.linalg.norm(C[:, None] - C[None], axis=2)
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] >= merge_de:
            break
        wsum = counts[i] + counts[j]
        centers[i] = (C[i] * counts[i] + C[j] * counts[j]) / wsum
        counts[i] = wsum
        del centers[j], counts[j]
    return np.array(centers, np.float32)


def _assign(lab_flat, centers, chunk=1_000_000):
    out = np.empty(len(lab_flat), np.uint8)
    c2 = (centers.astype(np.float32) ** 2).sum(1)
    ct = centers.T.astype(np.float32)
    for s in range(0, len(lab_flat), chunk):
        x = lab_flat[s:s + chunk]
        out[s:s + chunk] = (c2[None, :] - 2.0 * (x @ ct)).argmin(1)
    return out


# ----------------------------------------------------------------------------- curves
def _unit(v):
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _bez(b, u):
    mt = 1.0 - u
    return ((mt ** 3)[:, None] * b[0] + (3 * mt * mt * u)[:, None] * b[1]
            + (3 * mt * u * u)[:, None] * b[2] + (u ** 3)[:, None] * b[3])


def _chord(P):
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(P))


def _gen(P, u, t1, t2):
    b0, b3 = P[0], P[-1]
    mt = 1.0 - u
    B0, B1, B2, B3 = mt ** 3, 3 * mt * mt * u, 3 * mt * u * u, u ** 3
    A1 = B1[:, None] * t1
    A2 = B2[:, None] * t2
    c00, c01, c11 = (A1 * A1).sum(), (A1 * A2).sum(), (A2 * A2).sum()
    tmp = P - (np.outer(B0 + B1, b0) + np.outer(B2 + B3, b3))
    x0, x1 = (A1 * tmp).sum(), (A2 * tmp).sum()
    det = c00 * c11 - c01 * c01
    seg = float(np.linalg.norm(b3 - b0))
    if abs(det) > 1e-12:
        a1, a2 = (x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det
    else:
        a1 = a2 = seg / 3
    eps = 1e-6 * seg
    if a1 < eps or a2 < eps or a1 > 4 * seg + 1 or a2 > 4 * seg + 1:
        a1 = a2 = seg / 3
    return np.array([b0, b0 + a1 * t1, b3 + a2 * t2, b3])


def _reparam(P, u, b):
    q = _bez(b, u)
    d1 = 3 * np.array([b[1] - b[0], b[2] - b[1], b[3] - b[2]])
    d2 = 6 * np.array([b[2] - 2 * b[1] + b[0], b[3] - 2 * b[2] + b[1]])
    mt = 1.0 - u
    q1 = (mt * mt)[:, None] * d1[0] + (2 * mt * u)[:, None] * d1[1] + (u * u)[:, None] * d1[2]
    q2 = mt[:, None] * d2[0] + u[:, None] * d2[1]
    diff = q - P
    num = (diff * q1).sum(1)
    den = (q1 * q1).sum(1) + (diff * q2).sum(1)
    safe = np.abs(den) > 1e-12
    u2 = u.copy()
    u2[safe] = u[safe] - num[safe] / den[safe]
    return np.clip(u2, 0.0, 1.0)


_ERR_MAX = 0.0   # set by trace(): 0 = classic max-error test, k > 0 = RMS test with max capped at k*tol
_TAN_K = 1       # set by trace(): half-window (samples) for the tangent at a split point
_REPARAM = 4     # set by trace(): Newton reparameterisation rounds before a split


def _max_err(P, b, u, w=None):
    """Fit error (squared, compared with tol^2) and the index of the worst point.
    With w (per-point 1/tol^2) the error is relative: < 1 means within tolerance.
    With _ERR_MAX = k the score is max(mean, max / k^2): the curve has to be within tol on
    average and within k*tol everywhere, so one stray contour point does not force a node."""
    d = ((_bez(b, u) - P) ** 2).sum(1)
    if w is not None:
        d = d * w
    i = int(d.argmax())
    if _ERR_MAX > 0:
        return max(float(d.mean()), float(d[i]) / (_ERR_MAX * _ERR_MAX)), i
    return float(d[i]), i


def _fit_cubic(P, t1, t2, tol2, depth=0, off=0, w=None):
    """Schneider fit. Returns [(bezier, i0, i1)] with i0..i1 the indices of P it covers (+off).
    With w (per-point 1/tol^2, aligned with P) tol2 must be 1.0."""
    n = len(P)
    if n == 2 or depth > 14:
        d = float(np.linalg.norm(P[-1] - P[0])) / 3
        return [(np.array([P[0], P[0] + t1 * d, P[-1] + t2 * d, P[-1]]), off, off + n - 1)]
    u = _chord(P)
    b = _gen(P, u, t1, t2)
    err, split = _max_err(P, b, u, w)
    if err < tol2:
        return [(b, off, off + n - 1)]
    if err < tol2 * 16:
        for _ in range(_REPARAM):
            u = _reparam(P, u, b)
            b = _gen(P, u, t1, t2)
            err, split = _max_err(P, b, u, w)
            if err < tol2:
                return [(b, off, off + n - 1)]
    split = min(max(split, 1), n - 2)
    kk = max(1, min(_TAN_K, split, n - 1 - split))
    tc = _unit(P[split - kk] - P[split + kk])
    wa = None if w is None else w[:split + 1]
    wb = None if w is None else w[split:]
    return (_fit_cubic(P[:split + 1], t1, tc, tol2, depth + 1, off, wa)
            + _fit_cubic(P[split:], -tc, t2, tol2, depth + 1, off + split, wb))


def _fit_one(P, t1, t2, tol2, w=None):
    """Single cubic through P with fixed end tangents, or None if it misses by more than tol."""
    if len(P) < 3:
        return None
    u = _chord(P)
    b = _gen(P, u, t1, t2)
    err, _ = _max_err(P, b, u, w)
    for _ in range(6):
        if err < tol2:
            return b
        u = _reparam(P, u, b)
        b = _gen(P, u, t1, t2)
        err, _ = _max_err(P, b, u, w)
    return b if err < tol2 else None


def _merge_curves(seg, curves, tol2, w=None):
    """Node reduction: join neighbouring curves whenever one cubic still fits the contour points
    they cover within tol. Outer tangents are kept, so the joins to the rest stay smooth."""
    changed = True
    while changed and len(curves) > 1:
        changed = False
        out = [curves[0]]
        for c in curves[1:]:
            b0, i0, _ = out[-1]
            b1, _, i1 = c
            t1 = b0[1] - b0[0]
            t2 = b1[2] - b1[3]
            if np.hypot(*t1) < 1e-9 or np.hypot(*t2) < 1e-9:
                out.append(c)
                continue
            m = _fit_one(seg[i0:i1 + 1], _unit(t1), _unit(t2), tol2, None if w is None else w[i0:i1 + 1])
            if m is not None:
                out[-1] = (m, i0, i1)
                changed = True
            else:
                out.append(c)
        curves = out
    return curves


def _fit_greedy(seg, t1, t2, tol2, w=None, tk=2):
    """Longest-first fit: each cubic is stretched as far along the contour as it still fits
    (exponential then binary search on the end point), so a span gets close to the fewest
    pieces the tolerance allows. Breaks share one tangent, so joins stay smooth."""
    n = len(seg)
    last = n - 1

    def tan_at(j):  # tangent pointing backwards along the contour at sample j
        a, b = max(0, j - tk), min(last, j + tk)
        return _unit(seg[a] - seg[b])

    def fits(i, j, tin):
        tout = t2 if j == last else tan_at(j)
        ww = None if w is None else w[i:j + 1]
        return _fit_one(seg[i:j + 1], tin, tout, tol2, ww)

    out, i, tin = [], 0, t1
    while i < last:
        b = fits(i, last, tin) if last - i >= 2 else None
        if b is not None:
            out.append((b, i, last))
            break
        lo, hi, best = i + 1, None, None
        step = 4
        while True:  # grow until it fails
            j = min(i + step, last)
            bj = fits(i, j, tin) if j - i >= 2 else None
            if bj is None:
                hi = j
                break
            lo, best = j, bj
            if j == last:
                break
            step *= 2
        if hi is not None:
            while hi - lo > 1:  # binary search between last success and first failure
                mid = (lo + hi) // 2
                bm = fits(i, mid, tin) if mid - i >= 2 else None
                if bm is not None:
                    lo, best = mid, bm
                else:
                    hi = mid
        if best is None:  # not even 3 points fit: fall back to the recursive fit for this bit
            j = min(i + 4, last)
            sub = _fit_cubic(seg[i:j + 1], tin, t2 if j == last else tan_at(j), tol2, off=i,
                             w=None if w is None else w[i:j + 1])
            out += sub
            i, tin = j, -(t2 if j == last else tan_at(j))
            continue
        out.append((best, i, lo))
        tin = -tan_at(lo)
        i = lo
    return out


def _line_dist(P, a, b):
    d = b - a
    L = math.hypot(d[0], d[1])
    if L < 1e-9:
        return float(np.linalg.norm(P - a, axis=1).max())
    return float(np.abs((P[:, 0] - a[0]) * d[1] - (P[:, 1] - a[1]) * d[0]).max() / L)


def _resample_closed(P, step):
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    L = float(seg.sum())
    if L < step * 6:
        return None
    n = max(12, int(round(L / step)))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, L, n, endpoint=False)
    return np.stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])], axis=1)


def _corners(P, k, turn_deg):
    a = P - np.roll(P, k, axis=0)
    b = np.roll(P, -k, axis=0) - P
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    cos = (a * b).sum(1) / np.maximum(na * nb, 1e-12)
    turn = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    peak = turn >= ndimage.maximum_filter1d(turn, size=2 * k + 1, mode="wrap")
    idx = np.where((turn > turn_deg) & peak)[0]
    if len(idx) > 1:  # keep one corner per plateau
        keep = [idx[0]]
        for i in idx[1:]:
            if i - keep[-1] > k:
                keep.append(i)
        if len(keep) > 1 and (keep[0] + len(P) - keep[-1]) <= k:
            keep.pop()
        idx = np.array(keep)
    return idx


def _smooth_spans(P, cs, sig):
    """Gaussian smoothing along the contour (sig in samples) with corners pinned. Removes the
    small wobble the label map leaves on borders, so the fit needs far fewer segments."""
    n = len(P)
    if sig <= 0 or n < 8:
        return P
    if len(cs) == 0:
        return ndimage.gaussian_filter1d(P, sig, axis=0, mode="wrap")
    out = P.copy()
    m = len(cs)
    for j in range(m):
        a, b = int(cs[j]), int(cs[(j + 1) % m])
        idx = np.arange(a, b + 1) if b > a else np.concatenate([np.arange(a, n), np.arange(0, b + 1)])
        L = len(idx)
        if L < 5:
            continue
        seg = P[idx]
        # smooth the deviation from the chord; odd reflection keeps it at 0 on both corners
        t = np.linspace(0.0, 1.0, L)[:, None]
        base = seg[0] * (1 - t) + seg[-1] * t
        dev = seg - base
        pad = np.vstack([-dev[1:][::-1], dev, -dev[:-1][::-1]])
        sm = ndimage.gaussian_filter1d(pad, min(sig, L / 4.0), axis=0, mode="nearest")[L - 1:2 * L - 1]
        out[idx[1:-1]] = (base + sm)[1:-1]
    return out


def _fit_closed(P, tol, step, turn_deg, reduce=False, line_tol=0.0, csmooth=0.0, ptol=None, corner_gap=0.0,
                fit_mode=0):
    """ptol: optional per-point tolerance (px), >= tol where the border is hidden under later layers."""
    n = len(P)
    k = max(2, int(round(1.5 / step)))
    cs = _corners(P, k, turn_deg)
    if ptol is not None and len(cs):
        cs = cs[ptol[cs] <= tol]            # a corner nobody can see is not worth a node
    if corner_gap > 0 and len(cs) > 1:      # one node per cluster of corners
        g = max(1, int(round(corner_gap / step)))
        keep = [int(cs[0])]
        for c in cs[1:]:
            if c - keep[-1] > g:
                keep.append(int(c))
        if len(keep) > 1 and keep[0] + n - keep[-1] <= g:
            keep.pop()
        cs = np.array(keep)
    if csmooth > 0:
        P = _smooth_spans(P, cs, csmooth / step)
    tol2 = tol * tol
    W_ = None
    if ptol is not None:
        W_ = 1.0 / np.maximum(ptol, 1e-3) ** 2
        tol2 = 1.0
    smooth = len(cs) == 0
    idx = [0, n // 2] if smooth else list(cs)
    curves = []
    m = len(idx)
    for j in range(m):
        a, b = idx[j], idx[(j + 1) % m]
        seg = P[a:b + 1] if b > a else np.vstack([P[a:], P[:b + 1]])
        wseg = None if W_ is None else (W_[a:b + 1] if b > a else np.concatenate([W_[a:], W_[:b + 1]]))
        if len(seg) < 2:
            continue
        if smooth:
            t1 = _unit(P[(a + 1) % n] - P[(a - 1) % n])
            t2 = _unit(P[(b - 1) % n] - P[(b + 1) % n])
        else:
            t1 = _unit(seg[min(k, len(seg) - 1)] - seg[0])
            t2 = _unit(seg[max(len(seg) - 1 - k, 0)] - seg[-1])
        if fit_mode == 1:
            cs_ = _fit_greedy(seg, t1, t2, tol2, wseg, max(1, _TAN_K))
        else:
            cs_ = _fit_cubic(seg, t1, t2, tol2, w=wseg)
        if reduce:
            cs_ = _merge_curves(seg, cs_, tol2, wseg)
        span = []
        for bz, i0, i1 in cs_:
            # nearly straight piece (contour and handles within line_tol of the chord) -> line
            is_line = (line_tol > 0 and i1 - i0 >= 2
                       and _line_dist(seg[i0:i1 + 1], bz[0], bz[3]) < line_tol
                       and _line_dist(bz[1:3], bz[0], bz[3]) < line_tol * 2)
            if is_line and span and span[-1][1] and _line_dist(seg[span[-1][2]:i1 + 1], seg[span[-1][2]], bz[3]) < line_tol:
                # collinear with the previous line: extend it instead of adding a node
                pb = span[-1][0].copy()
                pb[3] = bz[3]
                span[-1] = (pb, True, span[-1][2])
                continue
            span.append((bz, is_line, i0))
        curves += [(bz, il) for bz, il, _ in span]
    return curves


def _area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _segment_watershed(up, lab_up, centers, bg_up, BG, o, s):
    """Marker-based segmentation: palette colours are seeded only on flat pixels, and every
    edge pixel is given to a side by watershed on the colour gradient. Region borders therefore
    sit on the gradient ridge (the middle of each anti-aliased transition), blend colours never
    become regions of their own, and thin outlines keep their real width."""
    from skimage.segmentation import watershed
    g = np.zeros(lab_up.shape[:2], np.float32)
    for ch in range(3):
        gx = cv2.Sobel(lab_up[..., ch], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab_up[..., ch], cv2.CV_32F, 0, 1, ksize=3)
        g += gx * gx + gy * gy
    g = np.sqrt(g)
    # seeds: flat pixels, plus the centre line of thin strokes. Across a 2-3 px outline the
    # gradient never gets flat, but it has a local minimum on the stroke's centre line.
    k = max(3, (2 * s) | 1)
    valley = (g <= cv2.erode(g, np.ones((k, k), np.uint8))) & (g < o["flat_grad"] * o["valley_x"])
    flat = (g < o["flat_grad"]) | valley
    near = _assign(lab_up.reshape(-1, 3), centers).reshape(g.shape)
    dist = np.linalg.norm(lab_up - centers[near], axis=2)
    markers = np.where(flat & (dist < o["seed_de"]), near.astype(np.int32) + 1, 0)
    if bg_up is not None:
        markers[bg_up] = BG + 1
    # drop marker specks so noise cannot seed a region of its own
    min_seed = max(1, int(o["seed_area"] * s * s))
    for v in np.unique(markers):
        if v == 0:
            continue
        m = (markers == v).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        small = st[1:, cv2.CC_STAT_AREA] < min_seed
        if small.any():
            lut = np.zeros(n, bool)
            lut[1:] = small
            markers[lut[cc]] = 0
    if not (markers > 0).any():
        return near
    lbl = watershed(g, markers, connectivity=1) - 1
    return lbl.astype(np.int16)


def _mask_to_ops(mask, x0, y0, s, o, W, H, sigma, cover=None):
    """Binary mask crop (upscaled grid, top-left at x0,y0) -> closed Bezier ops in source px.
    cover: same-size bool crop, True where the border is hidden under later layers; contour
    points there are fitted to `hide_tol` instead of `tol`."""
    fl = mask.astype(np.float32)
    if sigma > 0:
        fl = cv2.GaussianBlur(fl, (0, 0), sigma * s)
    fl = np.pad(fl, 1)
    ops = []
    cl = lambda x, y: (min(max(float(x), 0.0), float(W)), min(max(float(y), 0.0), float(H)))
    for cnt in find_contours(fl, 0.5):
        P = np.stack([cnt[:, 1] - 1 + x0, cnt[:, 0] - 1 + y0], axis=1)
        P = (P + 0.5) / s
        if np.allclose(P[0], P[-1]):
            P = P[:-1]
        if len(P) < 3 or abs(_area(P)) < o["min_area"]:
            continue
        R = _resample_closed(P, o["step"])
        if R is None:
            continue
        pt = None
        if cover is not None and o["hide_tol"] > o["tol"]:
            cx = np.clip(np.round(R[:, 0] * s - 0.5 - x0).astype(int), 0, cover.shape[1] - 1)
            cy = np.clip(np.round(R[:, 1] * s - 0.5 - y0).astype(int), 0, cover.shape[0] - 1)
            hid = cover[cy, cx]
            # keep a margin of visible-tolerance points next to every visible stretch
            kk = max(1, int(round(1.0 / o["step"])))
            hid = ndimage.minimum_filter1d(hid.astype(np.uint8), 2 * kk + 1, mode="wrap") > 0
            if hid.any():
                pt = np.where(hid, float(o["hide_tol"]), float(o["tol"]))
        curves = _fit_closed(R, o["tol"], o["step"], o["corner_deg"], bool(o["reduce"]), float(o["line_tol"]),
                             float(o["csmooth"]), pt, float(o["corner_gap"]), int(o["fit_greedy"]))
        if not curves:
            continue
        ops.append(("M",) + cl(curves[0][0][0][0], curves[0][0][0][1]))
        for b, is_line in curves:
            if is_line:
                ops.append(("L",) + cl(b[3][0], b[3][1]))
                continue
            # control points of a curve that hugs the image border can overshoot it; clamp so
            # the EPS BoundingBox always contains the artwork
            ops.append(("C",) + cl(b[1][0], b[1][1]) + cl(b[2][0], b[2][1]) + cl(b[3][0], b[3][1]))
        ops.append(("Z",))
    return ops


# ----------------------------------------------------------------------------- ink (outlines)
def _split_ink(f, o, s):
    """Separate dark line work ("ink") from the colours under it, like matting.

    Every pixel near ink is modelled as  P = a*K + (1-a)*B  with K the local ink colour and B
    the colour under the ink (estimated by inpainting the ink away). The ink edge is put where
    a = 0.5 on the upscaled grid, i.e. on the true middle of the anti-aliased transition, so the
    line keeps an even width and no grey blend band is left on either side. Returns
    (f_without_ink, ink) or (f, None) when the image has no line work."""
    H, W = f.shape[:2]
    lab = _lab(f)
    L = lab[..., 0]
    # ink = dark AND near-neutral (black, dark brown): dark green needles or dark red shading
    # are coloured fills, not outlines
    core = (L < o["ink_L"]) & (np.hypot(lab[..., 1], lab[..., 2]) < o["ink_chroma"])
    if core.mean() < o["ink_min_frac"]:
        return f, None
    # ink must be line work: drop dark components that are thick everywhere AND large
    # (a black phone screen is fine as ink, a dark night sky is not) - keep it simple: cap the
    # share of the image that ink may cover
    if core.mean() > o["ink_max_frac"]:
        return f, None
    # ink is line work only: dark parts wider than 2*ink_wide+1 px (a belt, boots, a phone
    # screen, an eye dot) are ordinary fills; lines running into them stay ink up to ink_wide_pad px
    if o["ink_wide"] > 0:
        rw = int(round(o["ink_wide"]))
        kw_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rw + 1, 2 * rw + 1))
        thick = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, kw_)
        rp = int(round(o["ink_wide_pad"]))
        thick = cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rp + 1,) * 2)) > 0
        core &= ~thick
        if core.mean() < o["ink_min_frac"]:
            return f, None
    rz = max(1, int(round(o["ink_zone"])))
    kz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rz + 1, 2 * rz + 1))
    # pixels clearly lighter than ink (a highlight dot in a pupil, a white gap between two lines)
    # are real colour, not ink: they are not inpainted and can never become ink
    zone = (cv2.dilate(core.astype(np.uint8), kz) > 0) & (L < o["ink_keep_L"])
    if o["ink_wide"] > 0:
        zone &= ~thick
    # small light holes enclosed by ink (the highlight dot in a pupil) are real colour too, even
    # when JPEG blur leaves them darker than ink_keep_L
    holes = np.zeros((H, W), bool)
    if o["ink_hole"] > 0:
        hl = ndimage.binary_fill_holes(core) & ~core
        n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(hl.astype(np.uint8), connectivity=4)
        small = np.zeros(n_h, bool)
        small[1:] = st_h[1:, cv2.CC_STAT_AREA] <= o["ink_hole"]
        holes = small[cc_h]
        zone &= ~holes
    f_bg = cv2.inpaint(np.ascontiguousarray(f), zone.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    # local ink colour = colour of the darkest core pixel near the nearest core pixel. The core's
    # own edge pixels are already lighter than the ink (anti-aliasing), and a too-light K moves
    # the a = 0.5 edge outwards, i.e. makes every line thicker than in the source.
    _, ind = ndimage.distance_transform_edt(~core, return_indices=True)
    kw = max(1, int(o["ink_kwin"]))
    code = np.where(core, np.round(L * 4).astype(np.int64), 1 << 20) * (H * W) + np.arange(H * W).reshape(H, W)
    darkest = ndimage.minimum_filter(code, size=2 * kw + 1) % (H * W)
    pick = darkest[ind[0], ind[1]]
    K1 = f.reshape(-1, 3)[pick]
    # Inpainting only guesses the colour under the ink. Where the pixel is mostly NOT ink
    # (alpha < 0.6) the real colour can be recovered exactly by unmixing P = a*K + (1-a)*B;
    # using the guess there leaves streaks just outside the line.
    F = f.astype(np.float32); Bg = f_bg.astype(np.float32); Kf = K1.astype(np.float32)
    d1 = Kf - Bg
    a1 = np.clip(((F - Bg) * d1).sum(2) / np.maximum((d1 * d1).sum(2), 1e-6), 0.0, 1.0)
    unmix = (F - a1[..., None] * Kf) / np.maximum(1.0 - a1[..., None], 1e-3)
    use = zone & (a1 < 0.6)
    Bg[use] = unmix[use]
    f_bg = np.clip(Bg, 0, 255).astype(np.uint8)
    up = lambda a, it: cv2.resize(a, (W * s, H * s), interpolation=it)
    P = up(f, cv2.INTER_CUBIC).astype(np.float32)
    B = up(f_bg, cv2.INTER_CUBIC).astype(np.float32)
    K = up(K1, cv2.INTER_NEAREST).astype(np.float32)
    d = K - B
    dd = (d * d).sum(2)
    alpha = ((P - B) * d).sum(2) / np.maximum(dd, 1e-6)
    zone_up = up(cv2.dilate(zone.astype(np.uint8), np.ones((3, 3), np.uint8)), cv2.INTER_NEAREST) > 0
    # ink is only where it is clearly darker than what lies under it
    mask = (alpha >= 0.5) & zone_up & (np.sqrt(dd) > o["ink_contrast"])
    if o["ink_hyst"] > 0:
        # hysteresis: a weaker stretch of the same stroke (a lighter part of a thin brown rim)
        # is ink too when it is connected to clearly accepted ink, so arcs are not broken up
        weak = (alpha >= o["ink_hyst"]) & zone_up & (np.sqrt(dd) > o["ink_contrast"] * 0.5)
        n_w, cc_w = cv2.connectedComponents((weak | mask).astype(np.uint8), connectivity=8)
        hit = np.zeros(n_w, bool)
        hit[np.unique(cc_w[mask])] = True
        hit[0] = False
        mask = hit[cc_w]
    # light pixels (a highlight dot in a pupil) are never ink and never refilled
    light = (up(L, cv2.INTER_CUBIC) >= o["ink_keep_L"]) | (up(holes.astype(np.uint8), cv2.INTER_LINEAR) > 0)
    # fill colour = the source inside the line, so lines keep their real tone
    # and match the thick dark fills they run into; K (darkest nearby) only places the edge
    # dark fills too wide to be ink (see ink_wide): the refill under the ink must not eat into them,
    # or every line ending at such a fill gets a bite taken out at the junction
    keep = up(thick.astype(np.uint8), cv2.INTER_NEAREST) > 0 if o["ink_wide"] > 0 else np.zeros_like(light)
    mask &= ~light
    if o["ink_whole"] > 0:
        # A stroke is ink as a whole or not at all. When only part of a dark stroke passed the
        # ink tests (a thin brown glasses rim: the darkest stretches pass, the rest is too brown
        # or too light) the accepted bits would become black fragments and the rest would be
        # inpainted away. Such strokes go back to the colour layers in full.
        m1 = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
        dark = L < (o["ink_L"] + 22.0)
        if o["ink_wide"] > 0:
            dark &= ~thick
        n_s, cc_s = cv2.connectedComponents((dark | m1).astype(np.uint8), connectivity=8)
        near = cv2.dilate(m1.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        extra = np.bincount(cc_s[dark & ~near].ravel(), minlength=n_s)
        inkpx = np.bincount(cc_s[m1].ravel(), minlength=n_s)
        bad = (extra >= 6) & (extra > o["ink_whole"] * inkpx)
        bad[0] = False
        if bad.any():
            drop1 = m1 & bad[cc_s]
            r1 = rz + 1
            area1 = cv2.dilate(drop1.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1,) * 2)) > 0
            stroke = bad[cc_s] | area1
            f_bg = f_bg.copy()
            f_bg[stroke & zone] = f[stroke & zone]
            mask &= ~(up(stroke.astype(np.uint8), cv2.INTER_NEAREST) > 0)
    if o["ink_restore"] > 0:
        # Line work that was taken out of the colour layers (zone) but failed the ink tests
        # (a brown glasses rim on skin is not contrasted enough) would vanish from both: put the
        # source back there. Pixels within ink_zone+1 px of real ink stay inpainted, that is the
        # anti-aliased rim of an ink line.
        m1 = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
        r1 = rz + 1
        near = cv2.dilate(m1.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1,) * 2)) > 0
        back = zone & ~near
        if o["ink_restore"] >= 2:
            # also the dark core of a line where the ink test failed in the middle of the stroke
            # (gaps in an arc): only its anti-aliased rim next to accepted ink stays inpainted
            m1d = cv2.dilate(m1.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            back |= core & ~m1d
        if back.any():
            f_bg = f_bg.copy()
            f_bg[back] = f[back]
    ink = {"mask": mask, "K": K, "light": light, "P": P, "keep": keep}
    return f_bg, ink


def _ink_shapes(ink, s, o, W, H):
    """Ink mask -> one filled shape per ink colour, painted on top of everything."""
    mask, K = ink["mask"], ink["K"]
    if o["ink_smooth"] > 0:  # light: stronger smoothing closes highlight dots in pupils
        mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), o["ink_smooth"] * s) >= 0.5
        mask &= ~ink["light"]
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return []
    idx = cc.ravel()
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    col = np.stack([np.bincount(idx, weights=K[..., c].ravel(), minlength=n) for c in range(3)], 1)
    col = col / np.maximum(cnt, 1)[:, None]
    # deep = 1 source px inside the line: pure ink there, free of anti-aliasing
    deep = (cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s + 1,) * 2)) > 0).ravel()
    dcnt = np.bincount(idx[deep], minlength=n).astype(np.float64)
    if dcnt.any():
        dcol = np.stack([np.bincount(idx[deep], weights=ink["P"][..., c].ravel()[deep], minlength=n) for c in range(3)], 1)
        ok = dcnt >= 9
        col[ok] = dcol[ok] / dcnt[ok, None]
    # group components by colour so a page of outlines becomes a handful of paths
    groups = []  # (rgb, [component ids])
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < o["min_area"] * s * s:
            continue
        for g in groups:
            if np.abs(g[0] - col[i]).max() < o["ink_group"]:
                g[1].append(i)
                break
        else:
            groups.append([col[i].copy(), [i]])
    shapes = []
    pad = int(math.ceil(4 * o["sigma"] * s)) + 2
    for rgb, ids in groups:
        lut = np.zeros(n, bool)
        lut[ids] = True
        m = lut[cc]
        ys, xs = np.nonzero(m)
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(W * s, xs.max() + pad + 1), min(H * s, ys.max() + pad + 1)
        ops = _mask_to_ops(m[y0:y1, x0:x1], x0, y0, s, o, W, H, o["sigma"] * o["ink_sigma"])
        if ops:
            c = cnt[ids]
            avg = (col[ids] * c[:, None]).sum(0) / c.sum()
            shapes.append((tuple(int(round(v)) for v in avg), ops, "evenodd"))
    return shapes


# ----------------------------------------------------------------------------- regions
def _merge_bands(root, up, isbg, o, s):
    """Anti-aliasing bands of any size: a region lying almost entirely within region_band source px
    of its border, whose colour is a blend of its two main neighbours (in sRGB, where
    anti-aliasing mixes linearly), is the soft edge between them, not artwork. It joins the
    neighbour of closest colour. The size rules of the region pass miss such bands when they
    run along a long soft edge (the rim of a shaded leg) and are bigger than region_mid."""
    N = int(root.max()) + 1
    flat = root.ravel()
    cnt = np.bincount(flat, minlength=N).astype(np.float64)
    upf = up.reshape(-1, 3).astype(np.float64)
    rgb = np.stack([np.bincount(flat, weights=upf[:, c], minlength=N) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    del upf
    bd = np.zeros(root.shape, bool)
    bd[:, 1:] |= root[:, 1:] != root[:, :-1]; bd[:, :-1] |= root[:, 1:] != root[:, :-1]
    bd[1:] |= root[1:] != root[:-1]; bd[:-1] |= root[1:] != root[:-1]
    dist = cv2.distanceTransform((~bd).astype(np.uint8), cv2.DIST_L2, 3)
    thin = dist <= o["region_band"] * s
    thinfrac = np.bincount(flat, weights=thin.ravel().astype(np.float64), minlength=N) / np.maximum(cnt, 1)
    a = np.concatenate([root[:, :-1].ravel(), root[:-1, :].ravel()])
    b = np.concatenate([root[:, 1:].ravel(), root[1:, :].ravel()])
    d = a != b
    a, b = a[d].astype(np.int64), b[d].astype(np.int64)
    key, kc = np.unique(np.concatenate([a * N + b, b * N + a]), return_counts=True)
    ka, kb = key // N, key % N
    parent = np.arange(N)
    cand = np.flatnonzero((thinfrac >= 0.9) & (cnt >= 1) & ~isbg[:N] if len(isbg) >= N else (thinfrac >= 0.9))
    order = np.argsort(ka, kind="stable")
    ka, kb, kc = ka[order], kb[order], kc[order]
    starts = np.searchsorted(ka, np.arange(N)); ends = np.searchsorted(ka, np.arange(N), side="right")
    pend = []
    for r in cand:
        nb, nc = kb[starts[r]:ends[r]], kc[starts[r]:ends[r]]
        if len(nb) < 2:
            continue
        top = nb[np.argsort(-nc)[:2]]
        A, B, C = rgb[top[0]], rgb[top[1]], rgb[r]
        ab = B - A
        tt = float(np.dot(C - A, ab) / max(float(np.dot(ab, ab)), 1e-9))
        if not (0.08 < tt < 0.92) or np.linalg.norm(C - (A + tt * ab)) > o["blend_rgb"]:
            continue
        if np.linalg.norm(ab) < 30:      # neighbours too alike for a blend test to mean anything
            continue
        # a blend is lighter than the darker side and darker than the lighter one: a line darker
        # (or lighter) than both is artwork, an outline or a highlight
        lA, lB, lC = A.mean(), B.mean(), C.mean()
        if not (min(lA, lB) + 4 <= lC <= max(lA, lB) - 4):
            continue
        if cnt[r] >= 4000:
            continue
        pend.append((int(r), int(top[0] if np.linalg.norm(C - A) <= np.linalg.norm(C - B) else top[1])))
    if pend:
        # thin by its own shape, not just because other regions cut it up: every pixel of the
        # region within region_band of the region's own edge. Bounding boxes in one pass.
        lab = root.astype(np.int32)
        lab += 1
        boxes = ndimage.find_objects(lab, max_label=N)
        del lab
        lim = o["region_band"] * s * 1.5
        for r, tgt in pend:
            sl = boxes[r]
            if sl is None:
                continue
            m = np.zeros((sl[0].stop - sl[0].start + 2, sl[1].stop - sl[1].start + 2), np.uint8)
            m[1:-1, 1:-1] = root[sl] == r
            if cv2.distanceTransform(m, cv2.DIST_L2, 3).max() > lim:
                continue
            parent[r] = tgt
    for _ in range(4):
        parent = parent[parent]
    return parent[root]


def _split_bg_bands(root, up, isbg, o, s):
    """Halo removal (halo / halo_glow > 0, both off by default).
    Objects on the white background get a cream ring: their anti-aliased rim (and the faint glow
    image generators leave around objects) is lighter than any palette colour of the object, so
    it lands in off-white clusters, often two or three thin rings in a row. _merge_bands misses
    them: they are nearly white, can be far bigger than 4000 px, and a whole-region merge would
    fatten or shrink the object. Two passes:
      1. glow: a near-white region (Lab L >= 97, chroma <= 15) touching the background and thin
         by its own shape (every pixel within `halo_glow` source px of its edge) joins the
         background. On white it is close to invisible on its own; together the rings read as a
         halo. Wider near-white areas (snow, a white plate) are not thin and stay.
      2. blend: a thin region (within `halo` px) touching the background whose colour lies on the
         line between a non-white neighbour and white is split per pixel: closer to the object
         colour joins the object, closer to white joins the background, so the edge sits where
         the source coverage is one half."""
    white = np.array([255.0, 255.0, 255.0])
    for mode in ("glow", "blend"):
        lim_px = (o["halo_glow"] if mode == "glow" else o["halo"]) * s
        if lim_px <= 0:
            continue
        N = int(root.max()) + 1
        if len(isbg) < N or not isbg.any():
            return root
        flat = root.ravel()
        cnt = np.bincount(flat, minlength=N).astype(np.float64)
        upf = up.reshape(-1, 3).astype(np.float64)
        rgb = np.stack([np.bincount(flat, weights=upf[:, c], minlength=N) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        del upf
        labm = cv2.cvtColor((np.clip(rgb, 0, 255) / 255.0).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
        nearw = (labm[:, 0] >= 97.0) & (np.hypot(labm[:, 1], labm[:, 2]) <= 15.0)
        a = np.concatenate([root[:, :-1].ravel(), root[:-1, :].ravel()])
        b = np.concatenate([root[:, 1:].ravel(), root[1:, :].ravel()])
        d = a != b
        a, b = a[d].astype(np.int64), b[d].astype(np.int64)
        key, kc = np.unique(np.concatenate([a * N + b, b * N + a]), return_counts=True)
        ka, kb = key // N, key % N
        starts = np.searchsorted(ka, np.arange(N)); ends = np.searchsorted(ka, np.arange(N), side="right")
        pend = []
        for r in np.flatnonzero(~isbg[:N] & (cnt > 0)):
            nb, nc = kb[starts[r]:ends[r]], kc[starts[r]:ends[r]]
            bgm = isbg[nb]
            if not bgm.any():
                continue
            bgid = int(nb[bgm][np.argmax(nc[bgm])])
            if mode == "glow":
                if nearw[r]:
                    pend.append((int(r), -1, bgid, None, None, None))
                continue
            if nearw[r]:
                continue
            obj_m = ~bgm & ~nearw[nb]                 # real object colours only, not other rings
            if not obj_m.any():
                continue
            obj = int(nb[obj_m][np.argmax(nc[obj_m])])
            A, C = rgb[obj], rgb[r]
            ab = white - A
            L2 = float(np.dot(ab, ab))
            if L2 < 30.0 ** 2:
                continue
            t = float(np.dot(C - A, ab) / L2)
            if not (0.3 < t <= 1.02) or np.linalg.norm(C - (A + min(t, 1.0) * ab)) > o["blend_rgb"]:
                continue
            pend.append((int(r), obj, bgid, A, ab, L2))
        if not pend:
            continue
        lab = root.astype(np.int32)
        lab += 1
        boxes = ndimage.find_objects(lab, max_label=N)
        del lab
        out = root.copy()
        for r, obj, bgid, A, ab, L2 in pend:
            sl = boxes[r]
            if sl is None:
                continue
            m = root[sl] == r
            pad = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
            pad[1:-1, 1:-1] = m
            if cv2.distanceTransform(pad, cv2.DIST_L2, 3).max() > lim_px:
                continue                              # not a thin rim: real light art
            sub = out[sl]
            if obj < 0:
                sub[m] = bgid
                continue
            P = up[sl][m].astype(np.float64)
            tp = (P - A) @ ab / L2
            sub[m] = np.where(tp >= o["halo_t"], bgid, obj)
        root = out
    return root

def _merge_regions(lbl, BG, up, o, s):
    """Region pass on the finished label map: every connected region gets its own colour, and
    small regions whose colour is close to a neighbour are merged into it.

    The global palette gives one colour per cluster for the whole image, so a small busy area
    (a bow, a gift stripe) is painted in the nearest of 32 colours, and soft shading inside one
    flat area splits into blotches of two clusters. Here a region smaller than region_small
    source px merges into its closest neighbour when the colour difference is under
    region_de_small (dE, Lab), one under region_mid px under region_de_mid; larger regions keep
    their own colour. Tiny light specks may join the background, nothing else can.
    Returns (lbl, BG, colour) with new label ids 0..G-1 and BG = G."""
    comp = np.empty(lbl.shape, np.int32)
    clab, off = [], 0
    for v in np.unique(lbl):
        n, cc = cv2.connectedComponents((lbl == v).astype(np.uint8), connectivity=4)
        m = cc > 0
        comp[m] = cc[m] + (off - 1)
        clab += [int(v)] * (n - 1)
        off += n - 1
    N = off
    clab = np.asarray(clab, np.int64)
    isbg = clab == BG
    flat = comp.ravel()
    lab_up = _lab(up)
    area = np.bincount(flat, minlength=N).astype(np.float64)
    suml = np.stack([np.bincount(flat, weights=lab_up[..., c].ravel(), minlength=N) for c in range(3)], 1)
    del lab_up
    a = np.concatenate([comp[:, :-1].ravel(), comp[:-1, :].ravel()])
    b = np.concatenate([comp[:, 1:].ravel(), comp[1:, :].ravel()])
    d = a != b
    lo, hi = np.minimum(a[d], b[d]).astype(np.int64), np.maximum(a[d], b[d]).astype(np.int64)
    del a, b, d
    key = np.unique(lo * N + hi)
    eu, ev = key // N, key % N
    parent = np.arange(N, dtype=np.int64)
    ss = float(s * s)
    compact = np.zeros(N, bool)
    if o["snap"] > 0 and o["snap_keep"] > 0:
        # compact islands (a lattice square, a seed, a dot) survive the region pass so the snap
        # step can draw them; long thin bands (anti-aliasing) are not compact and still merge
        small = (area >= o["snap_min"] * ss) & (area < o["region_small"] * ss)
        # an island lies inside one region: >= 85 % of its border touches the same neighbour.
        # Blend fragments between two colours (rings round dots, rims on white) touch two.
        pa = np.concatenate([comp[:, :-1].ravel(), comp[:-1, :].ravel()])
        pb = np.concatenate([comp[:, 1:].ravel(), comp[1:, :].ravel()])
        dd = pa != pb
        pa, pb = pa[dd].astype(np.int64), pb[dd].astype(np.int64)
        both = np.concatenate([pa, pb]); other = np.concatenate([pb, pa])
        keep_s = small[both]
        pk, pc = np.unique(both[keep_s] * N + other[keep_s], return_counts=True)
        tot = np.bincount(pk // N, weights=pc, minlength=N)
        best_share = np.zeros(N)
        np.maximum.at(best_share, pk // N, pc / np.maximum(tot[pk // N], 1))
        small &= best_share >= 0.85
        del pa, pb, dd, both, other
        idx = np.flatnonzero(small)
        if len(idx):
            boxes = ndimage.find_objects(comp + 1, max_label=N)
            for i in idx:
                sl = boxes[i]
                if sl is None:
                    continue
                hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
                if min(hh, ww) >= 2 * s and max(hh, ww) <= 3 * min(hh, ww) and area[i] >= 0.45 * hh * ww:
                    compact[i] = True
    for _ in range(int(o["region_passes"])):
        rarea = np.bincount(parent, weights=area, minlength=N)
        rmean = np.stack([np.bincount(parent, weights=suml[:, c], minlength=N) for c in range(3)], 1) / np.maximum(rarea, 1)[:, None]
        ru, rv = parent[eu], parent[ev]
        k = ru != rv
        ru, rv = ru[k], rv[k]
        if not len(ru):
            break
        de = np.sqrt(((rmean[ru] - rmean[rv]) ** 2).sum(1))
        u_small = (rarea[ru] < rarea[rv]) | ((rarea[ru] == rarea[rv]) & (ru < rv))
        sm, bg_ = np.where(u_small, ru, rv), np.where(u_small, rv, ru)
        asrc = rarea[sm] / ss
        thr = np.where(asrc < o["region_small"], o["region_de_small"],
                       np.where(asrc < o["region_mid"], o["region_de_mid"], 0.0))
        if compact.any():
            thr = np.where(compact[sm] & (parent[sm] == sm), np.minimum(thr, o["snap_keep"]), thr)
        ok = (de < thr) & ~isbg[sm] & (~isbg[bg_] | ((asrc < o["region_small"]) & bool(o["region_bg"])))
        if not ok.any():
            break
        cs, cb, cd = sm[ok], bg_[ok], de[ok]
        srt = np.lexsort((cd, cs))
        cs, cb = cs[srt], cb[srt]
        first = np.ones(len(cs), bool)
        first[1:] = cs[1:] != cs[:-1]
        parent[cs[first]] = cb[first]
        while True:  # pointer jumping: every comp points at its final root
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
    root = parent[comp]
    if o["region_band"] > 0:
        root = _merge_bands(root, up, isbg, o, s)
    if o["halo"] > 0 or o["halo_glow"] > 0:
        root = _split_bg_bands(root, up, isbg, o, s)
    # colour per root from its interior (2 px away from any other root), all pixels as fallback
    sh = 2
    inner = np.ones(root.shape, bool)
    inner[sh:, :] &= root[sh:, :] == root[:-sh, :]
    inner[:-sh, :] &= root[:-sh, :] == root[sh:, :]
    inner[:, sh:] &= root[:, sh:] == root[:, :-sh]
    inner[:, :-sh] &= root[:, :-sh] == root[:, sh:]
    rflat = root.ravel()
    upf = up.reshape(-1, 3).astype(np.float64)
    cnt_all = np.bincount(rflat, minlength=N).astype(np.float64)
    sum_all = np.stack([np.bincount(rflat, weights=upf[:, c], minlength=N) for c in range(3)], 1)
    iflat = inner.ravel()
    cnt_in = np.bincount(rflat[iflat], minlength=N).astype(np.float64)
    sum_in = np.stack([np.bincount(rflat[iflat], weights=upf[iflat, c], minlength=N) for c in range(3)], 1)
    del upf, inner
    use_in = cnt_in >= 9 * ss
    rgb = np.where(use_in[:, None], sum_in / np.maximum(cnt_in, 1)[:, None], sum_all / np.maximum(cnt_all, 1)[:, None])
    roots = np.unique(rflat)
    # group roots into paths: same original label and colour within region_group_de -> one shape
    lab_r = cv2.cvtColor((rgb[roots] / 255.0).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
    gid = np.full(N, -1, np.int64)
    groups = []  # [orig label, lab, rgb sum weighted, weight]
    for i in np.argsort(-cnt_all[roots]):
        r = roots[i]
        if isbg[r]:
            continue
        v = clab[r]
        for g, gr in enumerate(groups):
            if gr[0] == v and np.sqrt(((gr[1] - lab_r[i]) ** 2).sum()) < o["region_group_de"]:
                gid[r] = g
                gr[2] += rgb[r] * cnt_all[r]
                gr[3] += cnt_all[r]
                break
        else:
            gid[r] = len(groups)
            groups.append([v, lab_r[i].copy(), rgb[r] * cnt_all[r], cnt_all[r]])
    G = len(groups)
    gid[isbg] = G
    gid[roots[isbg[roots]]] = G
    out = gid[root].astype(np.int32)
    colour = {g: tuple(int(round(x)) for x in gr[2] / max(gr[3], 1.0)) for g, gr in enumerate(groups)}
    return out, G, colour


# ----------------------------------------------------------------------------- palette
def _flat_polys(ops, k, n=8):
    polys, cur, last = [], [], (0.0, 0.0)
    for op in ops:
        if op[0] == "M":
            if len(cur) > 2:
                polys.append(cur)
            cur, last = [(op[1] * k, op[2] * k)], (op[1], op[2])
        elif op[0] == "L":
            cur.append((op[1] * k, op[2] * k)); last = (op[1], op[2])
        elif op[0] == "C":
            x0, y0 = last
            for i in range(1, n + 1):
                t = i / n; u = 1 - t
                a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
                cur.append(((a * x0 + b * op[1] + c * op[3] + d * op[5]) * k,
                            (a * y0 + b * op[2] + c * op[4] + d * op[6]) * k))
            last = (op[5], op[6])
        else:
            if len(cur) > 2:
                polys.append(cur)
            cur = []
    if len(cur) > 2:
        polys.append(cur)
    return polys


def _index_map(W, H, shapes, ss=2):
    """Which shape is visible at each pixel of the final stack (0 = bare page), at ss x the source."""
    idx = np.zeros((H * ss, W * ss), np.uint16)
    for i, sh in enumerate(shapes):
        polys = [np.round((np.array(p) - 0.5) * 16).astype(np.int32) for p in _flat_polys(sh[1], ss)]
        if polys:
            cv2.fillPoly(idx, polys, i + 1, lineType=cv2.LINE_8, shift=4)
    return idx


_KEEP_LIGHT = False   # set by trace(): refuse palette merges that turn light art (L < 98) near-white (L >= 98.8)
_BIG_CAP = (0.0, 0.0)  # set by trace(): (share of the artwork, dE) - colours that big may move at most that far


def _ward_merge(uniq, wt, E, K, cap, keep, slack, min_edge):
    """Ward merge of colours `uniq` (RGB tuples, weights wt, shared border lengths E) down to
    K. Refuses merges that move a colour more than `cap` dE, that cost touching colours their
    contrast (keep/slack) or that involve pure white. Returns {old colour: new colour}."""
    n = len(uniq)
    nb = [np.flatnonzero(E[i] >= min_edge) for i in range(n)]
    Lc = _lab(np.array(uniq, np.uint8).reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float64)
    cl = np.arange(n)
    cen, cw = Lc.copy(), np.asarray(wt, np.float64).copy()
    big_frac, big_de = _BIG_CAP
    capm = np.full(n, float(cap))
    if big_frac > 0:
        # a colour covering a large flat area shows every shade it is moved: a beige bun that
        # merges with a darker tan reads as a different colour, a small accent does not
        capm[cw / max(float(cw.sum()), 1e-9) >= big_frac] = min(float(cap), big_de)
    alive = np.ones(n, bool)
    white = np.array([c == (255, 255, 255) for c in uniq])
    mem = [[i] for i in range(n)]

    def contrast_ok(a, b, c):
        for m in mem[a] + mem[b]:
            for q in nb[m]:
                g = cl[q]
                cq = c if g in (a, b) else cen[g]
                d0 = np.linalg.norm(Lc[m] - Lc[q])
                d1 = np.linalg.norm(c - cq)
                if d1 < keep * d0 and d0 - d1 > slack:
                    return False
        return True

    while alive.sum() > K:
        ids = np.flatnonzero(alive)
        C, w = cen[ids], cw[ids]
        D2 = ((C[:, None] - C[None]) ** 2).sum(2)
        cost = D2 * (w[:, None] * w[None]) / (w[:, None] + w[None])
        no = (D2 > cap * cap) | white[ids][:, None] | white[ids][None]
        np.fill_diagonal(no, True)
        cost[no] = np.inf
        found = False
        while True:
            i, j = divmod(int(np.argmin(cost)), len(ids))
            if not np.isfinite(cost[i, j]):
                break
            a, b = ids[i], ids[j]
            c = (cen[a] * cw[a] + cen[b] * cw[b]) / (cw[a] + cw[b])
            light_ok = not (_KEEP_LIGHT and c[0] >= 98.8 and (Lc[mem[a] + mem[b], 0] < 98.0).any())
            mm = mem[a] + mem[b]
            if light_ok and (np.linalg.norm(Lc[mm] - c, axis=1) <= capm[mm]).all() and contrast_ok(a, b, c):
                found = True
                break
            cost[i, j] = cost[j, i] = np.inf
        if not found:
            break
        cen[a], cw[a] = c, cw[a] + cw[b]
        cl[mem[b]] = a
        mem[a] += mem[b]
        alive[b] = False
    rgb = cv2.cvtColor(cen.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).reshape(-1, 3) * 255.0
    remap = {}
    for g in np.flatnonzero(alive):
        c = uniq[g] if len(mem[g]) == 1 else tuple(int(v) for v in np.clip(np.round(rgb[g]), 0, 255))
        for i in mem[g]:
            remap[uniq[i]] = c
    return remap


def _border_matrix(cm, n):
    """Shared border length between colour ids in map cm (ids 0..n, n = none)."""
    E = np.zeros((n + 1, n + 1), np.int64)
    for a_, b_ in ((cm[:, :-1], cm[:, 1:]), (cm[:-1], cm[1:])):
        m = a_ != b_
        np.add.at(E, (a_[m], b_[m]), 1)
    return (E + E.T)[:n, :n]


def _reduce_palette(shapes, W, H, K, cap, keep, slack, min_edge=8, ss=2):
    """Palette reduction on finished shapes (colours weighted by visible area, see _ward_merge).
    Shapes keep their geometry, only colours change."""
    cols = [tuple(int(v) for v in sh[0]) for sh in shapes]
    uniq = sorted(set(cols))
    n = len(uniq)
    if K <= 0 or n <= K:
        return shapes
    pos = {c: i for i, c in enumerate(uniq)}
    ci = np.array([n] + [pos[c] for c in cols])
    cm = ci[_index_map(W, H, shapes, ss)]
    wt = np.bincount(cm.ravel(), minlength=n + 1)[:n] / float(ss * ss) + 0.25
    remap = _ward_merge(uniq, wt, _border_matrix(cm, n), K, cap, keep, slack, min_edge)
    return [(remap[c],) + tuple(sh[1:]) for c, sh in zip(cols, shapes)]


def _reduce_labels(lbl, BG, labels, colour, s, o):
    """Palette reduction on the label map, before contours are made: labels whose colours merge
    become one label, so one layer per colour and no border is fitted twice between two
    regions that end up the same colour."""
    cols = {v: tuple(int(x) for x in colour[v]) for v in labels}
    uniq = sorted(set(cols.values()))
    n = len(uniq)
    if n <= int(o["palette"]):
        return lbl, labels, colour
    pos = {c: i for i, c in enumerate(uniq)}
    lut = np.full(BG + 1, n, np.int64)
    for v in labels:
        lut[v] = pos[cols[v]]
    cm = lut[lbl]
    wt = np.bincount(cm.ravel(), minlength=n + 1)[:n] / float(s * s) + 0.25
    remap = _ward_merge(uniq, wt, _border_matrix(cm, n), int(o["palette"]), float(o["palette_cap"]),
                        float(o["palette_keep"]), float(o["palette_slack"]), 8 * s / 2.0)
    first = {}
    lut2 = np.arange(BG + 1)
    for v in labels:
        c = remap[cols[v]]
        if c in first:
            lut2[v] = first[c]
        else:
            first[c] = v
    lbl = lut2[lbl].astype(lbl.dtype)
    new_colour = {v: remap[cols[v]] for v in first.values()}
    return lbl, list(new_colour), new_colour


def _edge_split(lbl, BG, colour, up, o):
    """Edge placement on white (edge_split > 0, off by default). A pixel of an object that touches
    the background is a blend of the object colour and white; the edge belongs where that blend is
    half and half (50 % coverage). The palette picks labels by Lab distance, which is not linear in
    coverage, so objects end up a fraction of a pixel too wide and every edge on white carries a
    faint tinted rim. Each pass moves the pixels that are more white than object to the
    background; `edge_split` passes = at most that many upscaled px."""
    if not colour:
        return lbl
    K = int(max(colour)) + 2
    col = np.zeros((max(K, BG + 1), 3), np.float64)
    for v, c in colour.items():
        col[v] = c
    white = np.array([255.0, 255.0, 255.0])
    k3 = np.ones((3, 3), np.uint8)
    out = lbl.copy()
    for _ in range(int(o["edge_split"])):
        bg = out == BG
        band = (~bg) & (cv2.dilate(bg.astype(np.uint8), k3) > 0)
        ys, xs = np.nonzero(band)
        if not len(ys):
            break
        A = col[out[ys, xs]]
        C = up[ys, xs].astype(np.float64)
        ab = white - A
        L2 = (ab * ab).sum(1)
        t = ((C - A) * ab).sum(1) / np.maximum(L2, 1e-9)
        perp = np.linalg.norm(C - (A + np.clip(t, 0, 1)[:, None] * ab), axis=1)
        go = (L2 >= 30.0 ** 2) & (t >= 0.5) & (perp <= o["blend_rgb"])
        if not go.any():
            break
        out[ys[go], xs[go]] = BG
    return out

def _snap_shapes(lbl, BG, labels, colour, s, o):
    """Shape snapping (snap > 0, off by default). A small island of one colour inside one other
    region (a lattice square, a seed, a dot) is traced from a JPEG-noisy blob and comes out as a
    lumpy curve. If a clean shape explains it, the island is drawn as that shape instead:
    a polygon of at most snap_vmax corners (squares, diamonds, triangles) or an ellipse. A fit is
    used only when it covers the island with IoU >= snap and does not spill into anything but the
    surrounding region. Islands with holes (an eye with its highlight) are never touched.
    Returns (label map with snapped islands given to their surrounding region, [(label, area, ops)])."""
    out = lbl.copy()
    res = []
    Hu, Wu = lbl.shape
    lo_a, hi_a = o["snap_min"] * s * s, o["snap_max"] * s * s
    k3 = np.ones((3, 3), np.uint8)
    # per label, components are found in its bounding box (+ the 3*s crop pad) only: same
    # components, same order, same output as on the full map, without one full-map pass per label
    boxes = ndimage.find_objects(lbl.astype(np.int32) + 1, max_label=int(BG) + 1)
    pad = 3 * s
    for v in labels:
        bx = boxes[v] if v < len(boxes) else None
        if bx is None:
            continue
        ey0, ey1 = max(0, bx[0].start - pad), min(Hu, bx[0].stop + pad)
        ex0, ex1 = max(0, bx[1].start - pad), min(Wu, bx[1].stop + pad)
        n, cc, st, _ = cv2.connectedComponentsWithStats((lbl[ey0:ey1, ex0:ex1] == v).astype(np.uint8), connectivity=4)
        st[:, 0] += ex0
        st[:, 1] += ey0
        for i in range(1, n):
            a = int(st[i, cv2.CC_STAT_AREA])
            if a < lo_a or a > hi_a:
                continue
            x, y, w, h = (int(q) for q in st[i, :4])
            if x == 0 or y == 0 or x + w >= Wu or y + h >= Hu:
                continue
            if o["snap_fast"] and (a < 0.4 * w * h or max(w, h) > 4 * min(w, h)):
                continue      # cannot be a square, diamond, triangle or ellipse at IoU >= snap
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(Wu, x + w + pad), min(Hu, y + h + pad)
            comp = cc[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0] == i
            if (ndimage.binary_fill_holes(comp) & ~comp).any():
                continue
            lc = lbl[y0:y1, x0:x1]
            ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & ~comp
            vals, cnts = np.unique(lc[ring], return_counts=True)
            j = int(np.argmax(cnts))
            cont = int(vals[j])
            if cnts[j] < 0.85 * cnts.sum():
                continue
            fl = cv2.GaussianBlur(comp.astype(np.float32), (0, 0), max(o["sigma"], 0.3) * s)
            cs = find_contours(np.pad(fl, 1), 0.5)
            if len(cs) != 1 or len(cs[0]) < 8:
                continue
            P = (cs[0][:, ::-1] - 1).astype(np.float32)
            def dev(m):
                # largest distance between the two outlines, in upscaled px (symmetric)
                bm = m & ~(cv2.erode(m.astype(np.uint8), k3) > 0)
                bc = comp & ~(cv2.erode(comp.astype(np.uint8), k3) > 0)
                if not bm.any() or not bc.any():
                    return 1e9
                dm = cv2.distanceTransform((~bm).astype(np.uint8), cv2.DIST_L2, 3)
                dc = cv2.distanceTransform((~bc).astype(np.uint8), cv2.DIST_L2, 3)
                return float(max(dm[bc].max(), dc[bm].max()))
            lim = o["snap_dev"] * s
            cands = []
            for eps in (0.5 * s, 0.8 * s, 1.2 * s, 1.6 * s):
                poly = cv2.approxPolyDP(P.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
                if not (3 <= len(poly) <= int(o["snap_vmax"])):
                    continue
                m = np.zeros(comp.shape, np.uint8)
                cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
                m = m > 0
                iou = (m & comp).sum() / max(1, (m | comp).sum())
                if iou >= o["snap"] and dev(m) <= o["snap_pdev"] * s:
                    cands.append((0, -iou, "poly", poly, m))     # a clean polygon wins
            if not cands:
                (ecx, ecy), (ea, eb), eang = cv2.fitEllipse(P)
                if ea > 1 and eb > 1:
                    m = np.zeros(comp.shape, np.uint8)
                    cv2.ellipse(m, (int(round(ecx * 16)), int(round(ecy * 16))), (int(round(ea * 8)), int(round(eb * 8))),
                                eang, 0, 360, 1, -1, lineType=cv2.LINE_8, shift=4)
                    m = m > 0
                    iou = (m & comp).sum() / max(1, (m | comp).sum())
                    if iou >= o["snap"] and dev(m) <= lim:
                        cands.append((1, -iou, "ell", (ecx, ecy, ea / 2, eb / 2, eang), m))
            if not cands:
                continue
            cands.sort(key=lambda c: (c[0], c[1]))
            best = (-cands[0][1],) + cands[0][2:]
            m = best[3]
            if ((m & ~comp) & (lc != cont)).sum() > 0.02 * a:
                continue                                   # would cover a neighbour
            X = lambda px, py: ((px + x0 + 0.5) / s, (py + y0 + 0.5) / s)
            if best[1] == "poly":
                pts = [X(px, py) for px, py in best[2]]
                ops = [("M",) + pts[0]] + [("L",) + p for p in pts[1:]] + [("Z",)]
            else:
                cx, cy, ra, rb, ang = best[2]
                th = math.radians(ang)
                ux, uy, vx, vy = math.cos(th) * ra, math.sin(th) * ra, -math.sin(th) * rb, math.cos(th) * rb
                kq = 0.5522847498
                q = [(cx + ux, cy + uy), (cx + vx, cy + vy), (cx - ux, cy - uy), (cx - vx, cy - vy)]
                tg = [(vx, vy), (-ux, -uy), (-vx, -vy), (ux, uy)]
                ops = [("M",) + X(*q[0])]
                for e in range(4):
                    p0, p1 = q[e], q[(e + 1) % 4]
                    c1 = (p0[0] + kq * tg[e][0], p0[1] + kq * tg[e][1])
                    c2 = (p1[0] - kq * tg[(e + 1) % 4][0], p1[1] - kq * tg[(e + 1) % 4][1])
                    ops.append(("C",) + X(*c1) + X(*c2) + X(*p1))
                ops.append(("Z",))
            out[y0:y1, x0:x1][comp] = cont
            res.append((v, a, ops))
    return out, res


# ----------------------------------------------------------------------------- main
def trace(rgb, debug=None, ref=None, **kw):
    """ref: optional original image (same size) when rgb is a cleaned copy (e.g. Real-ESRGAN):
    shapes are traced from rgb, but region colours are sampled from ref, so light tones and
    shading keep their real values."""
    global _ERR_MAX, _TAN_K, _REPARAM, _KEEP_LIGHT, _BIG_CAP
    o = dict(DEFAULTS)
    o.update({k: v for k, v in kw.items() if v is not None})
    _ERR_MAX = float(o["err_max"])
    _TAN_K = int(o["tan_k"])
    _REPARAM = int(o["reparam"])
    _KEEP_LIGHT = bool(o["palette_light"])
    _BIG_CAP = (float(o["palette_big"]), float(o["palette_big_de"]))
    s = int(o["scale"])
    H, W = rgb.shape[:2]
    flat = kw.get("flat")
    if flat is not None:  # method B: the model's 3x map; its 1x box average drives the 1x steps
        f = cv2.resize(np.ascontiguousarray(flat), (W, H), interpolation=cv2.INTER_AREA)
        o["ink"] = False
    else:
        f = cv2.bilateralFilter(np.ascontiguousarray(rgb), 5, 20, 3)
    f0 = f.copy() if ref is not None else None
    ink = None
    if o["ink"]:
        f, ink = _split_ink(f, o, s)
        if debug is not None and ink is not None:
            debug["ink_mask"] = ink["mask"]; debug["f_bg"] = f
    fc = f
    if ref is not None:
        fc = cv2.bilateralFilter(np.ascontiguousarray(ref), 5, 20, 3)
        changed = (f != f0).any(axis=2)          # pixels the ink step inpainted
        fc[changed] = f[changed]

    bg1 = _border_background(f, o["bg_thresh"]) if o["bg_thresh"] > 0 else np.zeros((H, W), bool)
    has_bg = bool(bg1.mean() > 0.01)
    centers = None
    if flat is not None and o["flat_core"] > 0:
        # method B: the palette is taken from the CORE of the model's 3x map, not from its 1x box
        # average. Averaging mixes a thin orange stroke with the dark gap next to it into a brown that
        # is nowhere in the map; that brown became a palette colour and the soft edge pixels of the
        # map were assigned to it, so dense patterns (the dragon meander) turned into brown blobs.
        # Core = pixels within flat_core (Lab dE) of all four neighbours.
        lab3 = _lab(np.ascontiguousarray(flat))
        core3 = np.ones(lab3.shape[:2], bool)
        d = np.linalg.norm(lab3[1:] - lab3[:-1], axis=2) >= o["flat_core"]
        core3[1:] &= ~d; core3[:-1] &= ~d
        d = np.linalg.norm(lab3[:, 1:] - lab3[:, :-1], axis=2) >= o["flat_core"]
        core3[:, 1:] &= ~d; core3[:, :-1] &= ~d
        del d
        if has_bg:
            core3 &= cv2.resize(bg1.astype(np.uint8), (lab3.shape[1], lab3.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
        if core3.sum() >= 1000:
            centers = _palette(lab3, core3, o["n_colors"], o["merge_de"])
            if o["flat_core_add"] and len(centers) >= 2:
                # a stripe thinner than ~2 source px has no core pixels, so its colour is missing from the
                # core palette and the stripes merge. Colours of the usual 1x palette are added back
                # unless they are new only as a mix of two core colours (the blends this option removes).
                old = _palette(_lab(f), ~bg1 if has_bg else np.ones((H, W), bool), o["n_colors"], o["merge_de"])
                rgb_k = cv2.cvtColor(centers.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).reshape(-1, 3) * 255.0
                rgb_o = cv2.cvtColor(old.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).reshape(-1, 3) * 255.0
                add = []
                for j in range(len(old)):
                    if np.linalg.norm(centers - old[j], axis=1).min() < o["merge_de"]:
                        continue                      # already covered by a core colour
                    blend = False
                    for a_ in range(len(centers)):
                        ab = rgb_k - rgb_k[a_]                       # to every other core colour
                        den = np.maximum((ab * ab).sum(axis=1), 1e-9)
                        t = ((rgb_o[j] - rgb_k[a_]) * ab).sum(axis=1) / den
                        dist = np.linalg.norm(rgb_o[j] - (rgb_k[a_] + t[:, None] * ab), axis=1)
                        ok = (t > 0.12) & (t < 0.88) & (dist < o["flat_core_add"])
                        # darker or more saturated than both ends: a real stripe or line, not a mix
                        ok &= ~(old[j, 0] < np.minimum(centers[a_, 0], centers[:, 0]) - 5)
                        ch_o = np.hypot(old[j, 1], old[j, 2]); ch_k = np.hypot(centers[:, 1], centers[:, 2])
                        ok &= ~(ch_o > np.maximum(ch_k[a_], ch_k) + 8)
                        ok[a_] = False
                        if ok.any():
                            blend = True
                            break
                    if not blend:
                        add.append(old[j])
                if add:
                    centers = np.vstack([centers, np.array(add, np.float32)])
        del lab3, core3
    if centers is None:
        centers = _palette(_lab(f), ~bg1 if has_bg else np.ones((H, W), bool), o["n_colors"], o["merge_de"])
    if has_bg:
        centers = np.vstack([np.array([[100.0, 0.0, 0.0]], np.float32), centers])  # index 0 = white

    up = np.ascontiguousarray(flat) if flat is not None else cv2.resize(f, (W * s, H * s), interpolation=cv2.INTER_CUBIC)
    up_c = up if ref is None else cv2.resize(fc, (W * s, H * s), interpolation=cv2.INTER_CUBIC)
    lbl = _assign(_lab(up).reshape(-1, 3), centers).reshape(H * s, W * s)
    BG = len(centers)
    bg_up = None
    if has_bg:
        # The flood-fill mask decides what is background away from edges, not the palette:
        # otherwise background pixels at 250 land in an off-white artwork cluster and become faint
        # grey blotches. The mask is eroded first so the last 2 px at every object edge are still
        # labelled by colour on the upscaled grid (smooth sub-pixel edges, no 1x staircase).
        core = cv2.erode(bg1.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        bg_up = cv2.resize(core.astype(np.uint8), (W * s, H * s), interpolation=cv2.INTER_NEAREST) > 0
        lbl[bg_up] = BG
        n, cc = cv2.connectedComponents(((lbl == 0) | (lbl == BG)).astype(np.uint8), connectivity=4)
        ids = np.unique(cc[bg_up])
        ids = ids[ids > 0]
        if len(ids):
            lut = np.zeros(n, bool)
            lut[ids] = True
            lbl[lut[cc]] = BG
    if o["seg"] == "watershed":
        lbl = _segment_watershed(up, _lab(up), centers, bg_up if has_bg else None, BG, o, s)
    lab_c = np.vstack([centers, np.array([[100.0, 0.0, 0.0]], np.float32)])  # BG colour = white
    rgb_c = cv2.cvtColor(lab_c.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).reshape(-1, 3) * 255.0
    if debug is not None:
        debug["lbl_raw"] = lbl.copy(); debug["lab_c"] = lab_c; debug["scale"] = s

    line_keep = None
    if flat is not None and o["flat_min"] > 0:
        # method B: the model's map is flat, but its edges still hold specks of in-between
        # palette colours. Components under flat_min source px are refilled from the nearest
        # surviving label (the plain speck drop of the cleanup below, without the blend tests).
        min_up = o["flat_min"] * s * s
        unknown = np.zeros(lbl.shape, bool)
        keep_dk = None
        if o["flat_dark"] > 0:
            # a short dark dash (hatching, a dot) is often split over two near-black palette
            # labels, each piece under flat_min. Specks of dark labels (L < flat_dark) that are part
            # of a dark area of at least flat_min (all dark labels together) are art and stay.
            Lmap = lab_c[np.clip(lbl, 0, len(lab_c) - 1), 0]
            dk = ((Lmap < o["flat_dark"]) & (lbl != BG)).astype(np.uint8)
            n_d, cc_d, st_d, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
            big = st_d[:, cv2.CC_STAT_AREA] >= min_up
            big[0] = False
            keep_dk = big[cc_d]
            del Lmap, dk, cc_d
        for v in np.unique(lbl):
            if v == BG:
                continue
            n, cc, st, _ = cv2.connectedComponentsWithStats((lbl == v).astype(np.uint8), connectivity=8)
            drop = st[:, cv2.CC_STAT_AREA] < min_up
            drop[0] = False
            if drop.any():
                um = drop[cc]
                if keep_dk is not None and lab_c[v, 0] < o["flat_dark"]:
                    um &= ~keep_dk
                unknown |= um
        if unknown.any() and not unknown.all():
            ii = ndimage.distance_transform_edt(unknown, return_distances=False, return_indices=True)
            new = lbl[ii[0], ii[1]]
            # a dark speck at the artwork edge is art, not background: it is refilled from the
            # nearest artwork label, so no white gap opens where the source is dark
            dark = unknown & (lab_c[np.clip(lbl, 0, len(lab_c) - 1), 0] < 85) & (new == BG)
            src_art = ~unknown & (lbl != BG)
            if dark.any() and src_art.any():
                ia = ndimage.distance_transform_edt(~src_art, return_distances=False, return_indices=True)
                new[dark] = lbl[ia[0][dark], ia[1][dark]]
            lbl = new
    if flat is not None and o["flat_blend"] > 0:
        # method B: blend regions. A thin region (no point deeper than flat_blend_w source px from its
        # edge) whose palette colour lies between the two colours around it (within flat_blend in
        # sRGB, 12-88 % of the way) is a mix of them, not artwork: every pixel of it goes to whichever
        # of the two is closer to the model's own colour at that pixel, so the boundary follows the
        # map. A region darker or more saturated than both neighbours is a real line and stays.
        lab_up = _lab(up)
        chroma_c = np.hypot(lab_c[:, 1], lab_c[:, 2])
        box3 = np.ones((3, 3), np.uint8)
        deep = o["flat_blend_w"] * s
        for v in np.unique(lbl):
            if v == BG:
                continue
            m = (lbl == v).astype(np.uint8)
            n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n <= 1:
                continue
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
            thick = np.zeros(n, bool)
            thick[np.unique(cc[dist >= deep])] = True
            for i in np.where(~thick[1:])[0] + 1:
                x, y, w_, h_ = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
                if st[i, cv2.CC_STAT_AREA] >= 0.02 * lbl.size:
                    continue
                x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(lbl.shape[1], x + w_ + 1), min(lbl.shape[0], y + h_ + 1)
                comp = cc[y0:y1, x0:x1] == i
                ring = (cv2.dilate(comp.astype(np.uint8), box3) > 0) & ~comp
                nb = np.bincount(lbl[y0:y1, x0:x1][ring], minlength=BG + 1)
                nb[v] = 0
                top = np.argsort(nb)[::-1][:2]
                if nb[top[1]] == 0:
                    continue                      # one neighbour only: nothing to split between
                a_, b_ = int(top[0]), int(top[1])
                if lab_c[v, 0] < min(lab_c[a_, 0], lab_c[b_, 0]) - 5 or chroma_c[v] > max(chroma_c[a_], chroma_c[b_]) + 8:
                    continue                      # darker or more saturated than both sides: real artwork
                A, B, C = rgb_c[a_], rgb_c[b_], rgb_c[v]
                ab = B - A
                t = float(np.dot(C - A, ab) / max(float(np.dot(ab, ab)), 1e-9))
                if not (0.12 < t < 0.88) or np.linalg.norm(C - (A + t * ab)) >= o["flat_blend"]:
                    continue
                px = lab_up[y0:y1, x0:x1][comp]
                to_a = np.linalg.norm(px - lab_c[a_], axis=1) <= np.linalg.norm(px - lab_c[b_], axis=1)
                sub = lbl[y0:y1, x0:x1]
                sub[comp] = np.where(to_a, a_, b_)
        del lab_up
    if flat is None:
        # cleanup: specks and anti-aliasing slivers -> nearest surviving label.
        # A thin component (widest point under 2*thin_px source px) is only dropped when its colour
        # is a blend of the two colours around it (pink between red and white, grey between a black
        # outline and white). A thin component darker or more saturated than both neighbours is real
        # artwork (an outline, a brow line) and stays.
        unknown = np.zeros(lbl.shape, bool)
        min_up = o["min_area"] * s * s
        thin_up = o["thin_px"] * s
        box3 = np.ones((3, 3), np.uint8)
        relabel = np.full(lbl.shape, -1, np.int16)  # thin same-family slivers -> that neighbour
        # edge zone: strong colour gradient on the upscaled image. A component that lies almost
        # entirely in it is a transition band even when it is wider than thin_px (two outlines close
        # together share one wide grey blend).
        lab_up = _lab(up)
        gmag = np.zeros(lbl.shape, np.float32)
        for ch in range(3):
            gx = cv2.Sobel(lab_up[..., ch], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(lab_up[..., ch], cv2.CV_32F, 0, 1, ksize=3)
            gmag += gx * gx + gy * gy
        edge_zone = np.sqrt(gmag) > o["edge_grad"] / s
        del lab_up, gmag
        fam_big = fam_lbl = None
        if o["speck_family"] > 0:
            # A thin dark line whose pixels fall into several near-identical palette clusters (a
            # brown rim on a cleaned image) is a chain of specks, each under min_area. Dark clusters
            # of one colour family are grouped; a speck that is part of a large connected family
            # component is kept and given the family's most common label there.
            K_ = len(lab_c) - 1
            Dc = np.linalg.norm(lab_c[:K_, None] - lab_c[None, :K_], axis=2)
            darkc = lab_c[:K_, 0] < o["family_L"]
            fam = np.arange(K_ + 1)
            for i in np.where(darkc)[0]:
                for j in np.where((Dc[i] < o["speck_family"]) & darkc)[0]:
                    a_, b_ = fam[i], fam[j]
                    if a_ != b_:
                        fam[fam == max(a_, b_)] = min(a_, b_)
            fl = np.where(lbl == BG, -1, fam[np.clip(lbl, 0, K_)])
            fam_big = np.zeros(lbl.shape, bool)
            fam_lbl = np.full(lbl.shape, -1, np.int64)
            for fv in np.unique(fam[:K_][darkc]):
                if (fam[:K_] == fv).sum() < 2:
                    continue
                mf = (fl == fv).astype(np.uint8)
                n_f, cc_f, st_f, _ = cv2.connectedComponentsWithStats(mf, connectivity=8)
                for i in np.where(st_f[1:, cv2.CC_STAT_AREA] >= min_up * 4)[0] + 1:
                    x, y, w_, h_ = st_f[i, 0], st_f[i, 1], st_f[i, 2], st_f[i, 3]
                    sub = cc_f[y:y + h_, x:x + w_] == i
                    ls = lbl[y:y + h_, x:x + w_][sub]
                    vals, cnts = np.unique(ls, return_counts=True)
                    fam_big[y:y + h_, x:x + w_][sub] = True
                    fam_lbl[y:y + h_, x:x + w_][sub] = vals[np.argmax(cnts)]
        for v in np.unique(lbl):
            if v == BG:
                continue
            m = (lbl == v).astype(np.uint8)
            n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n <= 1:
                continue
            drop = st[1:, cv2.CC_STAT_AREA] < min_up
            if fam_big is not None and drop.any():
                for i in np.where(drop)[0] + 1:
                    x, y, w_, h_ = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
                    sub = cc[y:y + h_, x:x + w_] == i
                    fb = fam_big[y:y + h_, x:x + w_][sub]
                    if fb.any():
                        drop[i - 1] = False
                        relabel[y:y + h_, x:x + w_][sub] = fam_lbl[y:y + h_, x:x + w_][sub]
            join = np.full(n, -1, np.int16)
            if thin_up > 0:
                core = cv2.distanceTransform(m, cv2.DIST_L2, 3) >= thin_up
                thick = np.zeros(n, bool)
                thick[np.unique(cc[core])] = True
                efrac = np.asarray(ndimage.mean(edge_zone, cc, index=np.arange(n)))
                cand = (~thick | (efrac >= o["edge_frac"])) & (st[:, cv2.CC_STAT_AREA] < 0.02 * lbl.size)
                cand[0] = False
                for i in np.where(cand[1:] & ~drop)[0] + 1:
                    x, y, w_, h_ = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
                    x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(lbl.shape[1], x + w_ + 1), min(lbl.shape[0], y + h_ + 1)
                    comp = (cc[y0:y1, x0:x1] == i).astype(np.uint8)
                    ring = (cv2.dilate(comp, box3) > 0) & (comp == 0)
                    nb = np.bincount(lbl[y0:y1, x0:x1][ring], minlength=BG + 1)
                    nb[v] = 0
                    top = np.argsort(nb)[::-1][:2]
                    if nb[top[0]] == 0:
                        continue
                    A = rgb_c[top[0]]
                    B = rgb_c[top[1]] if nb[top[1]] > 0 else A
                    C = rgb_c[v]
                    ab = B - A
                    t = float(np.clip(np.dot(C - A, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
                    dA, dB = np.linalg.norm(lab_c[v] - lab_c[top[0]]), np.linalg.norm(lab_c[v] - lab_c[top[1]])
                    if o["thin_dark"] > 0 and lab_c[v][0] < min(lab_c[top[0]][0], lab_c[top[1]][0]) - o["thin_dark"]:
                        continue  # clearly darker than both sides: a real line, not a blend
                    if min(dA, dB) < o["blend_de"]:
                        # same colour family as a neighbour (a thin white sliver next to the white
                        # background): join that neighbour instead of being refilled from both sides,
                        # which would close a real gap between two outlines
                        join[i] = int(top[0] if dA <= dB else top[1])
                    elif 0.12 < t < 0.88 and np.linalg.norm(C - (A + t * ab)) < o["blend_rgb"]:
                        # anti-aliasing mixes colours linearly in sRGB, so the blend test is done there
                        drop[i - 1] = True
            if drop.any():
                lut = np.zeros(n, bool)
                lut[1:] = drop
                unknown |= lut[cc]
            if (join >= 0).any():
                jm = join[cc]
                relabel[jm >= 0] = jm[jm >= 0]
        jm = relabel >= 0
        lbl[jm] = relabel[jm]
        unknown &= ~jm
        if ink is not None:
            # under the ink (plus its 1 px anti-aliased rim) the colour layers are hidden anyway:
            # refill from outside the line so no sliver of rim colour peeks out next to it
            r_ = max(1, int(round(o["ink_rim"] * s)))
            rim = cv2.dilate(ink["mask"].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2)) > 0
            if has_bg:
                rim &= lbl != BG  # never grow artwork into the background through this refill
            rim &= ~ink["light"]
            rim &= ~(ink["keep"] & ~ink["mask"])
            unknown |= rim
        if unknown.any() and not unknown.all():
            ii = ndimage.distance_transform_edt(unknown, return_distances=False, return_indices=True)
            lbl = lbl[ii[0], ii[1]]

        if o["thin_family"] > 0 and thin_up > 0:
            # A thin line split over several near-identical palette clusters (a brown rim on a
            # cleaned image) loses the label-smoothing vote below to the regions on both sides,
            # because each cluster only holds part of it. Thin components of one colour family get
            # the family's most common label first, so the line votes as one.
            K_ = len(lab_c) - 1
            Dc = np.linalg.norm(lab_c[:K_, None] - lab_c[None, :K_], axis=2)
            fam = np.arange(K_ + 1)
            for i in range(K_):
                for j in np.where(Dc[i] < o["thin_family"])[0]:
                    a_, b_ = fam[i], fam[j]
                    if a_ != b_:
                        fam[fam == max(a_, b_)] = min(a_, b_)
            fl = np.where(lbl == BG, K_ + 1, fam[np.clip(lbl, 0, K_)])
            for fv in np.unique(fl):
                if fv > K_ or (fam == fv).sum() < 2:
                    continue
                mf = (fl == fv).astype(np.uint8)
                n_f, cc_f, st_f, _ = cv2.connectedComponentsWithStats(mf, connectivity=8)
                if n_f <= 1:
                    continue
                thick_f = np.zeros(n_f, bool)
                thick_f[np.unique(cc_f[cv2.distanceTransform(mf, cv2.DIST_L2, 3) >= thin_up * 1.5])] = True
                for i in range(1, n_f):
                    if thick_f[i] or st_f[i, cv2.CC_STAT_AREA] < min_up * 4:
                        continue
                    x, y, w_, h_ = st_f[i, 0], st_f[i, 1], st_f[i, 2], st_f[i, 3]
                    sub = cc_f[y:y + h_, x:x + w_] == i
                    ls = lbl[y:y + h_, x:x + w_]
                    vals, cnts = np.unique(ls[sub], return_counts=True)
                    if len(vals) > 1:
                        ls[sub] = vals[np.argmax(cnts)]

        line_keep = None
        if o["line_tophat"] > 0:
            # Thin dark line work (a brown glasses rim) found directly on the source: pixels much
            # darker than their closed (line-free) surroundings. On a cleaned image such a line is
            # spread over several palette clusters and falls apart in the speck cleanup and the
            # label-smoothing vote; here every line component gets one label, the palette colour
            # closest to the line's own mean colour, so it survives as one solid stroke.
            Lsrc = _lab(f)[..., 0]
            rk = max(2, int(o["line_width"]))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rk + 1, 2 * rk + 1))
            th = cv2.morphologyEx(Lsrc, cv2.MORPH_CLOSE, ker) - Lsrc
            line1 = (th > o["line_tophat"]) & (Lsrc < o["line_maxL"])
            if has_bg:
                line1 &= ~bg1
            if ink is not None:
                # stay 2 px clear of ink: outlines are the ink step's job, and relabelling their
                # anti-aliased rim shifts them
                ink1 = cv2.resize(ink["mask"].astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
                line1 &= ~(cv2.dilate(ink1.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            if line1.any():
                # colour of each line pixel = line colour smoothed along the line only (no bleed from
                # the skin beside it), then the nearest palette colour; near-identical colours form
                # one family so a rim that wanders between three browns stays one stroke, while a
                # grey frame touching a brown one stays two strokes
                labf = _lab(f).astype(np.float32)
                wm = np.where(line1, th, 0.0).astype(np.float32) ** 2   # the line's dark core decides
                num = cv2.GaussianBlur(labf * wm[..., None], (0, 0), 1.5)
                den = cv2.GaussianBlur(wm, (0, 0), 1.5)[..., None]
                lc = num / np.maximum(den, 1e-6)
                K_ = len(lab_c) - 1
                near = _assign(lc[line1], lab_c[:K_].astype(np.float32))
                Dc = np.linalg.norm(lab_c[:K_, None] - lab_c[None, :K_], axis=2)
                fam = np.arange(K_)
                for i in range(K_):
                    for j in np.where(Dc[i] < o["line_family"])[0]:
                        a_, b_ = fam[i], fam[j]
                        if a_ != b_:
                            fam[fam == max(a_, b_)] = min(a_, b_)
                fmap = np.full((H, W), -1, np.int64); fmap[line1] = fam[near]
                nmap = np.full((H, W), -1, np.int64); nmap[line1] = near
                for fv in np.unique(fam[near]):
                    mf = (fmap == fv).astype(np.uint8)
                    n_l, cc_l, st_l, _ = cv2.connectedComponentsWithStats(mf, connectivity=8)
                    for i in range(1, n_l):
                        if st_l[i, cv2.CC_STAT_AREA] < o["line_min"]:
                            continue
                        x, y, w_, h_ = st_l[i, 0], st_l[i, 1], st_l[i, 2], st_l[i, 3]
                        sub1 = cc_l[y:y + h_, x:x + w_] == i
                        wsub = wm[y:y + h_, x:x + w_][sub1]
                        cmean = (labf[y:y + h_, x:x + w_][sub1] * wsub[:, None]).sum(0) / max(float(wsub.sum()), 1e-6)
                        v_ = int(_assign(cmean[None].astype(np.float32), lab_c[:K_].astype(np.float32))[0])
                        sub = cv2.resize(sub1.astype(np.uint8), (w_ * s, h_ * s), interpolation=cv2.INTER_NEAREST) > 0
                        ls = lbl[y * s:(y + h_) * s, x * s:(x + w_) * s]
                        # never overwrite background or very light art (off-white fur next to an
                        # outline): shrinking such a band lets the region pass fold it into white
                        keep_bg = (ls == BG) | (lab_c[np.clip(ls, 0, len(lab_c) - 1), 0] >= o["line_keepL"])
                        ls[sub & ~keep_bg] = v_
                        if line_keep is None:
                            line_keep = np.zeros(lbl.shape, bool)
                        lk = line_keep[y * s:(y + h_) * s, x * s:(x + w_) * s]
                        lk |= sub & ~keep_bg

    if debug is not None:
        debug["lbl_clean"] = lbl.copy()

    # boundary smoothing on the label map: blur every label's mask and give each pixel to the
    # strongest one. Lumps left by the cleanup refill and staircase steps disappear, while any
    # region wider than ~2 sigma keeps its shape.
    if o["label_smooth"] > 0 and flat is None:
        sg = o["label_smooth"] * s
        best = np.full(lbl.shape, -1.0, np.float32)
        out = lbl.copy()
        if o["smooth_family"] > 0:
            out_n = lbl.copy(); best_n = np.full(lbl.shape, -1.0, np.float32)
            for v in np.unique(lbl):
                sm = cv2.GaussianBlur((lbl == v).astype(np.float32), (0, 0), sg)
                tk = sm > best_n
                out_n[tk] = v
                best_n[tk] = sm[tk]
            # vote per colour family: near-identical clusters (one thin brown rim split over
            # three browns) add their votes instead of each losing to the region beside them.
            # The pixel keeps its own label when that is in the winning family.
            K_ = len(lab_c) - 1
            Dc = np.linalg.norm(lab_c[:K_, None] - lab_c[None, :K_], axis=2)
            fam = np.arange(K_ + 2)
            darkc = lab_c[:K_, 0] < o["family_L"]   # only line-like (dark) colours form families
            for i in range(K_):
                if not darkc[i]:
                    continue
                for j in np.where((Dc[i] < o["smooth_family"]) & darkc)[0]:
                    a_, b_ = fam[i], fam[j]
                    if a_ != b_:
                        fam[fam == max(a_, b_)] = min(a_, b_)
            fl = fam[np.clip(lbl, 0, K_ + 1)]
            bestl = np.full(lbl.shape, -1.0, np.float32)
            for fv in np.unique(fl):
                mem = np.unique(lbl[fl == fv])
                smf = cv2.GaussianBlur((fl == fv).astype(np.float32), (0, 0), sg)
                take = smf > best
                if not take.any():
                    continue
                if len(mem) == 1:
                    lab_take = np.full(lbl.shape, mem[0], lbl.dtype)
                else:
                    lab_take = lbl.copy()
                    bl = np.full(lbl.shape, -1.0, np.float32)
                    for v in mem:
                        sm = cv2.GaussianBlur((lbl == v).astype(np.float32), (0, 0), sg)
                        better = sm > bl
                        lab_take[better] = v
                        bl[better] = sm[better]
                    own = take & (fl == fv)
                    lab_take[own] = lbl[own]
                out[take] = lab_take[take]
                best[take] = smf[take]
            # family vote only on thin dark line work (+ a 2 px margin), the plain vote elsewhere
            K2 = len(lab_c) - 1
            dk = (lab_c[np.clip(lbl, 0, K2), 0] < o["family_L"]) & (lbl != BG)
            thin_dk = dk & (cv2.distanceTransform(dk.astype(np.uint8), cv2.DIST_L2, 3) < 3 * s)
            core_dk = dk & ~thin_dk
            thin_dk &= ~(cv2.dilate(core_dk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            zone_f = cv2.dilate(thin_dk.astype(np.uint8), np.ones((2 * s + 1, 2 * s + 1), np.uint8)) > 0
            out = np.where(zone_f, out, out_n)
        else:
            for v in np.unique(lbl):
                sm = cv2.GaussianBlur((lbl == v).astype(np.float32), (0, 0), sg)
                take = sm > best
                out[take] = v
                best[take] = sm[take]
        if line_keep is not None:
            # detected thin line work is not voted away by the wide regions beside it
            out[line_keep] = lbl[line_keep]
        lbl = out

    # colours from the denoised source at 1x (centre sample of each 3x3 block)
    if o["region"]:
        lbl, BG, colour = _merge_regions(lbl, BG, up_c, o, s)
        labels = [v for v in range(BG) if v in colour]
    else:
        lbl1 = lbl[s // 2::s, s // 2::s][:H, :W]
        labels = [int(v) for v in np.unique(lbl) if v != BG]
        colour = {}
        for v in labels:
            m1 = lbl1 == v
            if m1.sum() >= 30:
                er = cv2.erode(m1.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                if er.sum() >= 15:
                    m1 = er
            src = fc[m1] if m1.any() else up_c[lbl == v]
            colour[v] = tuple(int(round(x)) for x in src.reshape(-1, 3).mean(0))

    if o["palette_labels"] and o["palette"] > 0:
        lbl, labels, colour = _reduce_labels(lbl, BG, labels, colour, s, o)
    if o["white_fix"] > 0 and labels:
        # white art between dark lines (line art, the gaps of a woodcut) is thin, so its colour is
        # averaged with the anti-aliasing of the lines and comes out light grey. A light neutral
        # region whose source pixels are mostly pure white is white.
        lbl1 = lbl[s // 2::s, s // 2::s][:H, :W]
        tot = np.bincount(lbl1.ravel(), minlength=BG + 1).astype(np.float64)
        wht = np.bincount(lbl1.ravel(), weights=(fc.min(axis=2) >= 248).ravel().astype(np.float64), minlength=BG + 1)
        for v in labels:
            c = colour[v]
            lab = cv2.cvtColor((np.array(c, np.float32) / 255.0).reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0]
            if lab[0] >= 85 and np.hypot(lab[1], lab[2]) <= 6 and tot[v] > 0 and wht[v] / tot[v] >= o["white_fix"]:
                colour[v] = (255, 255, 255)
    if o["edge_split"] > 0 and has_bg:
        lbl = _edge_split(lbl, BG, colour, up_c, o)
    snapped = []
    if o["snap"] > 0:
        lbl, snapped = _snap_shapes(lbl, BG, labels, colour, s, o)
    cnt_l = np.bincount(lbl.ravel(), minlength=BG + 1)
    labels = [v for v in labels if cnt_l[v] > 0]
    area = {v: int(cnt_l[v]) for v in labels}
    order = sorted(labels, key=lambda v: -area[v])
    rank = np.zeros(BG + 1, np.int16)
    rank[BG] = 0
    for r_, v in enumerate(order, 1):
        rank[v] = r_
    rankmap = rank[lbl]

    rad = max(1, int(round(o["overlap"] * s)))
    dker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    pad = rad + int(math.ceil(4 * o["sigma"] * s)) + 2
    shapes = []
    boxes = ndimage.find_objects(lbl.astype(np.int32) + 1, max_label=int(BG) + 1)
    for v in order:
        bx = boxes[v] if v < len(boxes) else None
        if bx is None:
            continue
        # bounding box of the label from find_objects (= cv2.boundingRect of its full-map mask)
        x, y, w, h = bx[1].start, bx[0].start, bx[1].stop - bx[1].start, bx[0].stop - bx[0].start
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W * s, x + w + pad), min(H * s, y + h + pad)
        reg = (lbl[y0:y1, x0:x1] == v).astype(np.uint8)
        later = rankmap[y0:y1, x0:x1] > rank[v]
        shape = (reg > 0) | ((cv2.dilate(reg, dker) > 0) & later)
        if o["fill_holes"]:
            # a hole that only later (higher) layers fill is painted over anyway: close it, so
            # the layer is one solid shape (no inner contour to fit, cleaner to edit)
            n_h, hl = cv2.connectedComponents((~shape).astype(np.uint8), connectivity=4)
            if n_h > 2:
                edge_ids = np.unique(np.concatenate([hl[0], hl[-1], hl[:, 0], hl[:, -1]]))
                rk = rankmap[y0:y1, x0:x1]
                mn = ndimage.minimum(rk, hl, index=np.arange(n_h))
                ok = np.asarray(mn) > rank[v]
                ok[edge_ids] = False
                ok[0] = False if 0 in edge_ids else ok[0]
                shape = shape | ok[hl]
        cover = None
        if o["hide_tol"] > o["tol"]:
            cover = later & ~(cv2.dilate(reg, np.ones((3, 3), np.uint8)) > 0)
        ops = _mask_to_ops(shape, x0, y0, s, o, W, H, o["sigma"], cover)
        if ops:
            shapes.append((colour[v], ops, "evenodd"))
    for v, _a, ops in sorted(snapped, key=lambda q: -q[1]):   # on top of the region they sit in
        shapes.append((colour[v], ops, "nonzero"))
    if ink is not None:
        ink_shapes = _ink_shapes(ink, s, o, W, H)
        # a dark fill that ink runs into (see ink_wide) gets the ink's exact colour, so the
        # junction does not show as a patch of a slightly different black
        kc = [np.array(sh[0], float) for sh in ink_shapes]
        if kc:
            for i, sh in enumerate(shapes):
                c = np.array(sh[0], float)
                dk = [np.abs(c - k).max() for k in kc]
                j = int(np.argmin(dk))
                if dk[j] < o["ink_snap"]:
                    shapes[i] = (tuple(int(v) for v in kc[j]),) + tuple(sh[1:])
        shapes += ink_shapes
    if o["white_snap"] > 0:
        # a fill within a few levels of white (a plate at 252,252,250) reads as a faint cream cast
        # next to the pure white background, and palette reduction can pull it further towards a
        # cream colour. Made pure white before the reduction, it stays white (white never merges).
        ws = float(o["white_snap"])

        def _nearw(c):   # white_snap = Lab lightness from which a near-neutral fill counts as white
            lab = cv2.cvtColor((np.array(c, np.float32) / 255.0).reshape(1, 1, 3), cv2.COLOR_RGB2Lab)[0, 0]
            return float(lab[0]) >= ws and float(np.hypot(lab[1], lab[2])) <= 5.0
        if o["white_snap_pre"]:
            shapes = [((255, 255, 255),) + tuple(sh[1:]) if _nearw(sh[0]) else sh for sh in shapes]
    if o["palette"] > 0:
        shapes = _reduce_palette(shapes, W, H, int(o["palette"]), float(o["palette_cap"]),
                                 float(o["palette_keep"]), float(o["palette_slack"]))
    if o["white_snap"] > 0:   # on the final colours (palette reduction can move a fill towards white)
        shapes = [((255, 255, 255),) + tuple(sh[1:]) if _nearw(sh[0]) else sh for sh in shapes]
    return float(W), float(H), has_bg, shapes
