"""Curve refinement for Clean + AI: refit the curves of a trace with a differentiable rasteriser.

Every anchor and control point is moved (at most 3 px) so the rendered shapes match the AI model's
flat map at 1x, with a halo guard: source pixels that are pure white (>= 250) must render white.
Colours, segment count and layer order do not change. Runs on the CPU with PyTorch.
On 48 benchmark PNGs (Chrome renders): visible halo on white areas 74.6 -> 19.6 px per file,
curve segments 3,158 -> 2,227."""
import math

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

DEV = "cpu"
K = 24        # polyline samples per Bezier segment (8 misses curve bulges that Chrome draws)
KC = 4        # candidate edges per band pixel
BEND = True   # straight segments of traced regions may bend
SETTINGS = dict(iters=50, iters2=40, band=1, w_white=16.0, hard=200.0)


class Geo:
    """All shapes as one point tensor + segment table."""

    def __init__(self, shapes):
        pts, segs, self.shapes = [], [], []
        for si, (col, ops, rule) in enumerate(shapes):
            subs, cur = [], None
            for o in ops:
                if o[0] == "M":
                    cur = [(o[1], o[2])]
                    segs_c = []
                    subs.append((cur, segs_c))
                elif o[0] == "L":
                    segs_c.append(("L",))
                    cur.append((o[1], o[2]))
                elif o[0] == "C":
                    segs_c.append(("C", (o[1], o[2]), (o[3], o[4])))
                    cur.append((o[5], o[6]))
            contours = []
            for anchors, sc in subs:
                if len(sc) == 0:
                    continue
                if math.hypot(anchors[-1][0] - anchors[0][0], anchors[-1][1] - anchors[0][1]) < 1e-6:
                    anchors = anchors[:-1]
                else:
                    sc = sc + [("L",)]          # implicit closing line of Z
                n = len(anchors)
                if n < 2:
                    continue
                base = len(pts)
                pts += anchors
                seg_ids = []
                for j, s in enumerate(sc):
                    a, b = base + j, base + (j + 1) % n
                    if s[0] == "C":
                        c1 = len(pts); pts.append(s[1]); c2 = len(pts); pts.append(s[2])
                        segs.append((a, c1, c2, b, 0, si, len(contours)))
                    elif BEND and rule == "evenodd":
                        # a line may bend (kind 2); written back as L if it stays straight.
                        # Snapped shapes (nonzero: lattice squares, the background) keep straight sides
                        (ax, ay), (bx, by) = anchors[j], anchors[(j + 1) % n]
                        c1 = len(pts); pts.append((ax + (bx - ax) / 3, ay + (by - ay) / 3))
                        c2 = len(pts); pts.append((ax + 2 * (bx - ax) / 3, ay + 2 * (by - ay) / 3))
                        segs.append((a, c1, c2, b, 2, si, len(contours)))
                    else:
                        segs.append((a, a, b, b, 1, si, len(contours)))
                    seg_ids.append(len(segs) - 1)
                contours.append(seg_ids)
            self.shapes.append(dict(col=col, rule=rule, contours=contours))
        self.p0 = torch.tensor(pts, dtype=torch.float32, device=DEV)
        S = np.array(segs, np.int64).reshape(-1, 7)
        self.seg = torch.from_numpy(S[:, :4]).to(DEV)
        self.is_line = torch.from_numpy(S[:, 4].astype(bool)).to(DEV)
        self.seg_shape = S[:, 5]
        self.seg_cont = S[:, 6]
        self.S = S
        # smooth joints: anchor shared by two curve segments whose tangents agree within 20 deg
        jn = []
        for sh in self.shapes:
            for c in sh["contours"]:
                for j in range(len(c)):
                    s0, s1 = S[c[j - 1]], S[c[j]]
                    if s0[4] != 1 and s1[4] != 1 and s0[3] == s1[0]:
                        jn.append((s0[2], s0[3], s1[1], 30 if (s0[4] == 2 or s1[4] == 2) else 20))
        jt = torch.tensor(jn, dtype=torch.int64, device=DEV).reshape(-1, 4)
        self.joints, jdeg = jt[:, :3], jt[:, 3].float()
        pp = self.p0
        if len(jn):
            u = pp[self.joints[:, 1]] - pp[self.joints[:, 0]]
            v = pp[self.joints[:, 2]] - pp[self.joints[:, 1]]
            cs = (u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1) + 1e-9)
            self.joints = self.joints[cs > torch.cos(torch.deg2rad(jdeg))]

    def ctrl(self, P):
        """(S,4,2) Bezier control points; lines get 1/3, 2/3 controls."""
        a, c1, c2, b = (P[self.seg[:, i]] for i in range(4))
        L = self.is_line[:, None]
        c1 = torch.where(L, a + (b - a) / 3, c1)
        c2 = torch.where(L, a + 2 * (b - a) / 3, c2)
        return torch.stack([a, c1, c2, b], 1)

    def edges(self, P):
        """(S*K, 2, 2) polyline edges, K per segment, in segment order."""
        Cp = self.ctrl(P)
        t = torch.linspace(0, 1, K + 1, device=DEV)[None, :, None]
        a, c1, c2, b = (Cp[:, i:i + 1] for i in range(4))
        B = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * b   # (S,K+1,2)
        return torch.stack([B[:, :-1], B[:, 1:]], 2).reshape(-1, 2, 2)

    def to_shapes(self, P):
        P = P.detach().cpu().numpy().astype(float)
        out = []
        for sh in self.shapes:
            ops = []
            for c in sh["contours"]:
                s0 = self.S[c[0]]
                ops.append(("M", P[s0[0], 0], P[s0[0], 1]))
                for k, sid in enumerate(c):
                    a, c1, c2, b, ln = self.S[sid][:5]
                    if ln == 2:
                        d = P[b] - P[a]
                        ln = int(np.hypot(*(P[c1] - P[a] - d / 3)) < 0.1 and np.hypot(*(P[c2] - P[a] - 2 * d / 3)) < 0.1)
                    if ln:
                        if k == len(c) - 1:
                            continue       # closing line = Z
                        ops.append(("L", P[b, 0], P[b, 1]))
                    else:
                        ops.append(("C", P[c1, 0], P[c1, 1], P[c2, 0], P[c2, 1], P[b, 0], P[b, 1]))
                ops.append(("Z",))
            out.append((sh["col"], ops, sh["rule"]))
        return out


def refresh(geo, P, W, H, band, has_bg):
    """Sparse plan. Only pixels near an outline (the band of any shape) can change, so the render
    works on that pixel set U alone: per shape, its band pixels (differentiable coverage) and the
    U pixels it covers fully (coverage 1, constant). Pixels outside U are 0/1 everywhere and give
    no gradient. Returns U (flat indices), per-shape index lists and the batched band data."""
    with torch.no_grad():
        E = geo.edges(P).cpu().numpy()
    seg_of_edge = np.repeat(np.arange(len(geo.S)), K)
    shp = []
    for si, sh in enumerate(geo.shapes):
        eids = np.flatnonzero(geo.seg_shape[seg_of_edge] == si)
        if not len(eids) or (has_bg and si == 0):
            continue                 # the white background rectangle: fixed
        e = E[eids]
        x0 = max(0, int(math.floor(e[..., 0].min())) - band - 1); x1 = min(W, int(math.ceil(e[..., 0].max())) + band + 2)
        y0 = max(0, int(math.floor(e[..., 1].min())) - band - 1); y1 = min(H, int(math.ceil(e[..., 1].max())) + band + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        hh, ww = y1 - y0, x1 - x0
        mask = np.zeros((hh, ww), np.uint8)
        bmask = np.zeros((hh, ww), np.uint8)
        for c in sh["contours"]:
            ce = np.flatnonzero(np.isin(seg_of_edge[eids], c))
            poly = e[ce, 0]                                   # start points of the edges, in order
            q = np.round((poly - [x0 + 0.5, y0 + 0.5]) * 16).astype(np.int32)
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [q], 1, lineType=cv2.LINE_8, shift=4)
            mask ^= m
            cv2.polylines(bmask, [q], True, 1, thickness=2 * band + 1, lineType=cv2.LINE_8, shift=4)
        by, bx = np.nonzero(bmask)
        if not len(by):
            continue
        pc = np.stack([bx + x0 + 0.5, by + y0 + 0.5], 1)
        kq = min(KC, len(eids))
        _, nn = cKDTree(e.mean(1)).query(pc, k=kq)
        nn = nn.reshape(len(pc), kq)
        if kq < KC:
            nn = np.concatenate([nn, np.repeat(nn[:, :1], KC - kq, 1)], 1)
        # orientation per contour: local cross sign of the nearest edge vs the fill mask
        a_, b_ = e[nn[:, 0], 0], e[nn[:, 0], 1]
        cr = np.sign((b_[:, 0] - a_[:, 0]) * (pc[:, 1] - a_[:, 1]) - (b_[:, 1] - a_[:, 1]) * (pc[:, 0] - a_[:, 0]))
        ms = np.where(mask[by, bx] > 0, 1.0, -1.0)
        cont = geo.seg_cont[seg_of_edge[eids]]
        o = np.bincount(cont[nn[:, 0]], weights=cr * ms, minlength=len(sh["contours"]))
        o = np.where(o >= 0, 1.0, -1.0)
        shp.append(dict(box=(y0, y1, x0, x1), mask=mask, bmask=bmask, by=by + y0, bx=bx + x0, pc=pc,
                        cand=eids[nn], ori=o[cont[nn]], col=sh["col"]))
    gb = np.concatenate([s["by"] * W + s["bx"] for s in shp]) if shp else np.zeros(0, np.int64)
    U = np.unique(gb)
    posmap = np.full(H * W, -1, np.int64)
    posmap[U] = np.arange(len(U))
    posmap = posmap.reshape(H, W)
    layers, off = [], 0
    for s in shp:
        y0, y1, x0, x1 = s["box"]
        sub = posmap[y0:y1, x0:x1]
        fpos = sub[(sub >= 0) & (s["mask"] > 0) & (s["bmask"] == 0)]
        bpos = posmap[s["by"], s["bx"]]
        n = len(bpos)
        layers.append(dict(idx=torch.from_numpy(np.concatenate([bpos, fpos])).to(DEV), nb=n, off=off, nf=len(fpos),
                           col=torch.tensor(s["col"], dtype=torch.float32, device=DEV) / 255))
        off += n
    cat = lambda k, dt: torch.from_numpy(np.concatenate([s[k] for s in shp]).astype(dt)).to(DEV)
    plan = dict(U=U, layers=layers)
    if not shp:
        return plan
    plan.update(pc=cat("pc", np.float32), cand=cat("cand", np.int64), ori=cat("ori", np.float32))
    # compositing without a loop over layers: entries (pixel, layer, alpha source) sorted by pixel,
    # layer order kept; everything under the topmost fully covering entry of a pixel is hidden
    pos = np.concatenate([L["idx"].cpu().numpy() for L in layers])
    src = np.concatenate([np.concatenate([L["off"] + np.arange(L["nb"]), np.full(L["nf"], -1)]) for L in layers])
    lay = np.concatenate([np.full(L["nb"] + L["nf"], i) for i, L in enumerate(layers)])
    o = np.argsort(pos, kind="stable")
    pos, src, lay = pos[o], src[o], lay[o]
    n = len(pos)
    start = np.flatnonzero(np.r_[True, pos[1:] != pos[:-1]])
    seg = np.repeat(np.arange(len(start)), np.diff(np.r_[start, n]))
    fullidx = np.where(src < 0, np.arange(n), -1)
    lastfull = np.maximum.reduceat(fullidx, start)
    keep = np.arange(n) >= lastfull[seg]
    pos, src, lay = pos[keep], src[keep], lay[keep]
    n = len(pos)
    start = np.flatnonzero(np.r_[True, pos[1:] != pos[:-1]])
    seg = np.repeat(np.arange(len(start)), np.diff(np.r_[start, n]))
    nxt = np.r_[start[1:], n]                        # first entry of the next pixel
    cols = np.array([s["col"] for s in shp], np.float32) / 255
    plan.update(e_pos=torch.from_numpy(pos).to(DEV), e_src=torch.from_numpy(np.maximum(src, 0)).to(DEV),
                e_band=torch.from_numpy(src >= 0).to(DEV), e_col=torch.from_numpy(cols[lay]).to(DEV),
                e_next=torch.from_numpy(nxt[seg]).to(DEV), s_start=torch.from_numpy(start).to(DEV),
                s_pos=torch.from_numpy(pos[start]).to(DEV))
    return plan


def render(geo, P, plan, bg):
    """Colour of the U pixels, (|U|, 3), painter's order like the EPS."""
    E = geo.edges(P)
    nU = len(plan["U"])
    C = torch.ones(nU, 3, device=DEV) if bg else torch.zeros(nU, 3, device=DEV)
    if not plan["layers"]:
        return C
    e = E[plan["cand"]]                                    # (Nb,6,2,2), all shapes at once
    a, b = e[:, :, 0], e[:, :, 1]
    ab = b - a
    p = plan["pc"][:, None]
    t = (((p - a) * ab).sum(-1) / ((ab * ab).sum(-1) + 1e-9)).clamp(0, 1)
    d = (p - (a + t[..., None] * ab)).norm(dim=-1) + 1e-6
    j = d.argmin(1, keepdim=True)
    dn = d.gather(1, j)[:, 0]
    an, bn = a.gather(1, j[..., None].expand(-1, -1, 2))[:, 0], b.gather(1, j[..., None].expand(-1, -1, 2))[:, 0]
    cr = (bn[:, 0] - an[:, 0]) * (p[:, 0, 1] - an[:, 1]) - (bn[:, 1] - an[:, 1]) * (p[:, 0, 0] - an[:, 0])
    s = torch.sign(cr).detach() * plan["ori"].gather(1, j)[:, 0]
    al = (0.5 + s * dn).clamp(0, 1)
    a_e = torch.where(plan["e_band"], al[plan["e_src"]], torch.ones_like(plan["e_band"], dtype=al.dtype))
    lg = torch.log((1 - a_e).clamp(min=1e-6)).double()
    cs = torch.flip(torch.cumsum(torch.flip(lg, [0]), 0), [0])         # sum from entry to the end
    cs_pad = torch.cat([cs, cs.new_zeros(1)])
    above = cs - lg - cs_pad[plan["e_next"]]                            # log transmission of later layers, same pixel
    out = (a_e * torch.exp(above).float())[:, None] * plan["e_col"]
    C = torch.zeros(nU, 3, device=DEV).index_add(0, plan["e_pos"], out)
    if bg:
        rest = torch.exp(cs[plan["s_start"]] - cs_pad[torch.cat([plan["s_start"][1:], plan["s_start"].new_tensor([len(cs)])])]).float()
        bgv = torch.ones(nU, device=DEV)
        bgv = bgv.index_put((plan["s_pos"],), rest)
        C = C + bgv[:, None]
    return C


def refine(shapes, target, has_bg, iters=120, lr=0.04, band=2, every=5, w_smooth=0.02, w_pull=0.002, log=None,
           white=None, w_white=4.0, hard=0.0, iters2=60):
    H, W = target.shape[:2]
    geo = Geo(shapes)
    P = geo.p0.clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    Tf = target.reshape(-1, 3).astype(np.float32) / 255
    Wf = np.ones(H * W, np.float32)
    wf = np.zeros(H * W, bool)
    if white is not None:   # source pure white = no halo: the target is white there, weighted up
        wf = white.reshape(-1)
        Tf[wf] = 1.0
        Wf[wf] = w_white
    norm = float(H * W * 3)
    plan, l0 = None, None

    def sync(plan):
        U = plan["U"]
        return (torch.from_numpy(Tf[U]).to(DEV), torch.from_numpy(Wf[U])[:, None].to(DEV),
                torch.from_numpy(wf[U]).to(DEV))
    for it in range(iters + 1):
        if it % every == 0:
            plan = refresh(geo, P, W, H, band, has_bg)
            T, Wt, wm = sync(plan)
        C = render(geo, P, plan, has_bg)
        img = (Wt * (C - T) ** 2).sum() / norm
        loss = img
        if len(geo.joints):
            u = P[geo.joints[:, 1]] - P[geo.joints[:, 0]]
            v = P[geo.joints[:, 2]] - P[geo.joints[:, 1]]
            cs = (u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1) + 1e-6)
            loss = loss + w_smooth * img.detach() * (1 - cs).mean() * 100
        loss = loss + w_pull * img.detach() * ((P - geo.p0) ** 2).sum(1).mean()
        if l0 is None:
            l0 = float(img.detach())
        if it == iters:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            dp = P - geo.p0
            n = dp.norm(dim=1, keepdim=True)
            P.copy_(geo.p0 + dp * torch.clamp(3.0 / (n + 1e-9), max=1.0))   # never further than 3 px
        if log and it % 40 == 0:
            log(f"  it {it} mse {float(img) * 1e4:.2f}e-4")
    n_halo = [None, None]
    if white is not None and hard > 0:
        # phase 2, hard halo guard: every source-white pixel the trace still tints by more than
        # `thr` levels pushes the outline next to it inward (hinge with a large weight), while the
        # normal image loss keeps the rest of the outline where it was
        thr = 4.0 / 255
        opt = torch.optim.Adam([P], lr=lr * 0.5)
        for it in range(iters2 + 1):
            if it % every == 0:
                plan = refresh(geo, P, W, H, band, has_bg)
                T, Wt, wm = sync(plan)
            C = render(geo, P, plan, has_bg)
            dev = (1 - C).amax(-1)[wm]
            hinge = torch.relu(dev - thr)
            if it == 0:
                n_halo[0] = int((dev > 12 / 255).sum())
            if it == iters2:
                n_halo[1] = int((dev > 12 / 255).sum())
                break
            img = (Wt * (C - T) ** 2).sum() / norm
            loss = img + hard * (hinge ** 2).sum() / (H * W)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                dp = P - geo.p0
                n = dp.norm(dim=1, keepdim=True)
                P.copy_(geo.p0 + dp * torch.clamp(3.0 / (n + 1e-9), max=1.0))
    return geo.to_shapes(P), l0, float(img), n_halo


def refine_trace(shapes, flat, src, has_bg, threads=0):
    """shapes: kvtrace shapes with the white background rect first when has_bg.
    flat: the model's 3x map (uint8), src: the source RGB. Returns refined shapes."""
    if threads > 0:
        torch.set_num_threads(int(threads))
    shapes = [tuple(s) if len(s) == 3 else tuple(s) + ("evenodd",) for s in shapes]
    target = cv2.resize(flat, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA)
    with torch.enable_grad():
        out = refine(shapes, target, has_bg, white=src.min(axis=2) >= 250, **SETTINGS)
    return out[0]
