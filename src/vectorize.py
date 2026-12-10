#!/usr/bin/env python3
"""Local PNG -> SVG + EPS vectorizer. No website, no browser, no API.

Tracing is done by VTracer (pip `vtracer`, color mode, stacked layers, spline curves) or by the
built-in kvtrace tracer. The EPS writer produces EPSF-3.0, artboard scaled to ~16 MP (common stock-library range
15-65 MP), 1 SVG unit = 1 EPS point, filled paths in paint order.

Output layout:
  <output>\\svg\\<stem>.svg   <output>\\eps\\<stem>.eps

Usage:
  python vectorize.py --input <png dir> --output <base dir>
  python vectorize.py --input <png dir> --output <base dir> --only "<substring>" --force

Options worth knowing:
  --max-colors 24     palette size; lower = flatter and lighter, higher = more detail
  --speckle 6         drop specks smaller than this many px (JPEG noise inside "PNG" files)
  --target-mp 16      EPS artboard size in megapixels (most stock libraries need >= 15)
Existing outputs are skipped unless --force. Exit 0 = all done, 1 = some failed, 2 = bad input.
"""
import argparse
import math
import os
import re
import sys
import tempfile
import time

try:
    import numpy as np
    import vtracer
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import kvtrace
except ImportError as e:  # pragma: no cover
    print(f"DEPENDENSI_HILANG: {e} (pip install vtracer pillow)")
    sys.exit(2)

TOKEN = re.compile(r"[a-zA-Z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
ARGC = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "Z": 0}
EPS_MIN_MP, EPS_MAX_MP, EPS_MAX_BYTES = 15.0, 65.0, 45_000_000  # common stock-library limits


def parse_path(d):
    """SVG path data -> list of absolute ops: ('M',x,y) ('L',x,y) ('C',x1,y1,x2,y2,x,y) ('Z',)."""
    toks = TOKEN.findall(d)
    ops, i, cmd = [], 0, None
    cx = cy = sx = sy = 0.0
    last_c2 = last_q = None
    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                ops.append(("Z",))
                cx, cy = sx, sy
                last_c2 = last_q = None
                continue
        elif cmd is None:
            raise ValueError("path data starts with a number")
        up = cmd.upper()
        if up == "A":
            raise ValueError("arc commands are not supported")
        n = ARGC.get(up)
        if n is None:
            raise ValueError(f"unknown path command {cmd}")
        a = [float(x) for x in toks[i:i + n]]
        if len(a) < n:
            break
        i += n
        rel = cmd.islower()
        ox, oy = (cx, cy) if rel else (0.0, 0.0)
        if up == "M":
            cx, cy = a[0] + ox, a[1] + oy
            sx, sy = cx, cy
            ops.append(("M", cx, cy))
            cmd = "l" if rel else "L"  # implicit lineto after the first pair
            last_c2 = last_q = None
        elif up in "LHV":
            if up == "L":
                cx, cy = a[0] + ox, a[1] + oy
            elif up == "H":
                cx = a[0] + (cx if rel else 0.0)
            else:
                cy = a[0] + (cy if rel else 0.0)
            ops.append(("L", cx, cy))
            last_c2 = last_q = None
        elif up in "CS":
            if up == "C":
                x1, y1, x2, y2, x, y = a[0] + ox, a[1] + oy, a[2] + ox, a[3] + oy, a[4] + ox, a[5] + oy
            else:
                x1, y1 = (2 * cx - last_c2[0], 2 * cy - last_c2[1]) if last_c2 else (cx, cy)
                x2, y2, x, y = a[0] + ox, a[1] + oy, a[2] + ox, a[3] + oy
            ops.append(("C", x1, y1, x2, y2, x, y))
            last_c2, last_q = (x2, y2), None
            cx, cy = x, y
        else:  # Q / T -> cubic
            if up == "Q":
                qx, qy, x, y = a[0] + ox, a[1] + oy, a[2] + ox, a[3] + oy
            else:
                qx, qy = (2 * cx - last_q[0], 2 * cy - last_q[1]) if last_q else (cx, cy)
                x, y = a[0] + ox, a[1] + oy
            ops.append(("C", cx + 2 / 3 * (qx - cx), cy + 2 / 3 * (qy - cy),
                        x + 2 / 3 * (qx - x), y + 2 / 3 * (qy - y), x, y))
            last_q, last_c2 = (qx, qy), None
            cx, cy = x, y
    return ops


def parse_svg(svg):
    """VTracer SVG -> (width, height, [(rgb, ops)])."""
    m = re.search(r"<svg\b[^>]*\bwidth=\"([\d.]+)\"[^>]*\bheight=\"([\d.]+)\"", svg)
    if not m:
        raise ValueError("svg width/height missing")
    w, h = float(m.group(1)), float(m.group(2))
    shapes = []
    for pm in re.finditer(r"<path\b([^>]*)/?>", svg):
        attrs = pm.group(1)
        dm = re.search(r"\bd=\"([^\"]*)\"", attrs)
        fm = re.search(r"\bfill=\"#([0-9a-fA-F]{6})\"", attrs)
        if "transform=" in attrs:
            tm = re.search(r"transform=\"translate\(([-\d.]+)[ ,]+([-\d.]+)\)\"", attrs)
            if not tm:
                raise ValueError("unsupported transform in path")
            dx, dy = float(tm.group(1)), float(tm.group(2))
        else:
            dx = dy = 0.0
        if not dm or not fm:
            continue
        hx = fm.group(1)
        rgb = tuple(int(hx[k:k + 2], 16) for k in (0, 2, 4))
        if min(rgb) >= 250:
            rgb = (255, 255, 255)  # snap only true-white noise; 241-249 off-white is artwork
        ops = parse_path(dm.group(1))
        if dx or dy:
            ops = [(o[0],) + tuple(v + (dx if j % 2 == 0 else dy) for j, v in enumerate(o[1:])) for o in ops]
        if ops:
            shapes.append((rgb, ops))
    return w, h, shapes


def cut_background(img, thresh, band=3):
    """Make the near-white background transparent and remove the anti-aliasing fringe.

    1. Flood-fill the near-white background from the image border and make it transparent.
       Without this, VTracer clusters the white background together with white/off-white
       artwork (Santa hat fur, stocking cuff, snow) and that artwork disappears.
       Only pixels connected to the border are removed; white areas inside the artwork stay.
    2. The `band` px of artwork touching the background are anti-aliasing blends (pink between
       red and white, grey between fur and white). Traced as-is they become a thin halo
       around every object, so each band pixel takes the colour of the artwork just inside it.
       Features thinner than the band have no inside pixel and keep their own colour."""
    import numpy as np
    from PIL import ImageDraw
    rgb = img.convert("RGB")
    key = (255, 0, 255)
    probe = rgb.copy()
    w, h = probe.size
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]
    for xy in seeds:
        if min(probe.getpixel(xy)) >= 245:
            ImageDraw.floodfill(probe, xy, key, thresh=thresh)
    a = np.asarray(probe, dtype=np.int16)
    bg = (a[..., 0] == 255) & (a[..., 1] == 0) & (a[..., 2] == 255)
    col = np.asarray(rgb, dtype=np.int16).copy()

    def near(mask):  # pixels 4-adjacent to mask
        m = np.zeros_like(mask)
        m[1:, :] |= mask[:-1, :]; m[:-1, :] |= mask[1:, :]
        m[:, 1:] |= mask[:, :-1]; m[:, :-1] |= mask[:, 1:]
        return m

    fringe = np.zeros_like(bg)
    grow = bg.copy()
    for _ in range(max(0, band)):
        ring = near(grow) & ~grow
        fringe |= ring
        grow |= ring
    known = ~bg & ~fringe
    todo = fringe.copy()
    for _ in range(band + 2):  # pull colours outward from the solid interior
        if not todo.any():
            break
        acc = np.zeros(col.shape, dtype=np.int32); cnt = np.zeros(bg.shape, dtype=np.int32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            src_k = np.roll(known, (dy, dx), axis=(0, 1)); src_c = np.roll(col, (dy, dx), axis=(0, 1))
            take = todo & src_k
            acc[take] += src_c[take]; cnt[take] += 1
        got = todo & (cnt > 0)
        col[got] = (acc[got] / cnt[got][:, None]).astype(np.int16)
        known |= got
        todo &= ~got
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    out[..., 3] = np.where(bg, 0, 255).astype(np.uint8)
    out[bg] = 0
    return Image.fromarray(out, "RGBA")


def white_rect(w, h):
    return ((255, 255, 255), [("M", 0.0, 0.0), ("L", w, 0.0), ("L", w, h), ("L", 0.0, h), ("Z",)])


def fmt(v, nd=3):
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _shape(s):
    """(rgb, ops) or (rgb, ops, fill_rule) -> (rgb, ops, fill_rule)."""
    return (s[0], s[1], s[2] if len(s) > 2 else "nonzero")


def write_outputs(w, h, shapes, target_mp, svg_path, eps_path, creator="kvtrace"):
    shapes = [_shape(s) for s in shapes]
    scale = math.sqrt(target_mp * 1_000_000 / (w * h))
    W = round(w * scale)
    k = W / w  # one uniform factor for both axes
    Hf = h * k
    H = math.ceil(Hf - 1e-6)  # integer BoundingBox must contain every coordinate
    # EPS
    out = ["%!PS-Adobe-3.0 EPSF-3.0", f"%%BoundingBox: 0 0 {W} {H}", f"%%HiResBoundingBox: 0 0 {W} {fmt(Hf)}",
           f"%%Creator: {creator}", "%%LanguageLevel: 2", "%%Pages: 1", "%%EndComments",
           "%%EndProlog", "%%Page: 1 1"]
    for rgb, ops, rule in shapes:
        out.append("newpath")
        for o in ops:
            if o[0] == "M":
                out.append(f"{fmt(o[1] * k, 1)} {fmt((h - o[2]) * k, 1)} moveto")
            elif o[0] == "L":
                out.append(f"{fmt(o[1] * k, 1)} {fmt((h - o[2]) * k, 1)} lineto")
            elif o[0] == "C":
                out.append(" ".join(f"{fmt(o[j] * k, 1)} {fmt((h - o[j + 1]) * k, 1)}" for j in (1, 3, 5)) + " curveto")
            else:
                out.append("closepath")
        out.append(f"{rgb[0] / 255:.4f} {rgb[1] / 255:.4f} {rgb[2] / 255:.4f} setrgbcolor")
        out.append("eofill" if rule == "evenodd" else "fill")
    out += ["showpage", "%%PageTrailer", "%%Trailer", "%%EOF"]
    with open(eps_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    # SVG: same geometry, artboard advertised at the EPS size
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {fmt(w)} {fmt(h)}">']
    for rgb, ops, rule in shapes:
        d = []
        for o in ops:
            if o[0] in "ML":
                d.append(f"{o[0]}{fmt(o[1], 2)} {fmt(o[2], 2)}")
            elif o[0] == "C":
                d.append("C" + " ".join(fmt(v, 2) for v in o[1:]))
            else:
                d.append("Z")
        fr = ' fill-rule="evenodd"' if rule == "evenodd" else ""
        parts.append(f'<path d="{"".join(d)}" fill="#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"{fr}/>')
    parts.append("</svg>")
    with open(svg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts) + "\n")
    return W, H


def _flatten(ops, k, n=8):
    """Path ops -> list of closed polygons (float, scaled by k)."""
    polys, cur, last = [], [], (0.0, 0.0)
    for o in ops:
        if o[0] == "M":
            if len(cur) > 2:
                polys.append(cur)
            cur, last = [(o[1] * k, o[2] * k)], (o[1], o[2])
        elif o[0] == "L":
            cur.append((o[1] * k, o[2] * k)); last = (o[1], o[2])
        elif o[0] == "C":
            x0, y0 = last
            for i in range(1, n + 1):
                t = i / n; u = 1 - t
                a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
                cur.append(((a * x0 + b * o[1] + c * o[3] + d * o[5]) * k, (a * y0 + b * o[2] + c * o[4] + d * o[6]) * k))
            last = (o[5], o[6])
        else:
            if len(cur) > 2:
                polys.append(cur)
            cur = []
    if len(cur) > 2:
        polys.append(cur)
    return polys


def render_shapes(w, h, shapes, ss=6):
    """Rasterise traced shapes at the source size (supersampled ss x), for scoring without a browser.
    Even-odd fill, like the EPS `eofill` / SVG `fill-rule=evenodd` the tracer writes. At ss=6 the
    error against the source is within 0.03 of what Chrome renders from the SVG."""
    import cv2
    W, H, sh = int(round(w)) * ss, int(round(h)) * ss, 4
    img = np.full((H, W, 3), 255, np.uint8)
    for s in shapes:
        rgb, ops = s[0], s[1]
        # SVG puts pixel centres at +0.5, OpenCV at integer coordinates
        polys = [np.round((np.array(p) - 0.5) * (1 << sh)).astype(np.int32) for p in _flatten(ops, ss)]
        if polys:
            cv2.fillPoly(img, polys, tuple(int(v) for v in rgb), lineType=cv2.LINE_8, shift=sh)
    return cv2.resize(img, (int(round(w)), int(round(h))), interpolation=cv2.INTER_AREA)


def trace_score(src, w, h, shapes):
    """Error of the rendered trace against the source: mean absolute RGB error (0-255) plus the
    share of visibly wrong pixels (any channel off by > 40) in percent. The second term catches
    what the mean hides: a smudged eye or a lost highlight is few pixels but very wrong."""
    d = np.abs(render_shapes(w, h, shapes).astype(np.int16) - src.astype(np.int16))
    return float(d.mean() + (d.max(axis=2) > 40).mean() * 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-colors", type=int, default=24)
    ap.add_argument("--speckle", type=int, default=6)
    ap.add_argument("--target-mp", type=float, default=16.0)
    ap.add_argument("--bg-thresh", type=int, default=10,
                    help="flood-fill tolerance for cutting the white background (0 = do not cut)")
    ap.add_argument("--fringe", type=int, default=3,
                    help="px of anti-aliased edge recoloured from the object inside (0 = keep halo)")
    ap.add_argument("--engine", choices=["kvtrace", "vtracer"], default="kvtrace",
                    help="kvtrace = own tracer (default); vtracer = fast fallback")
    ap.add_argument("--kv", default="", help="kvtrace options, e.g. \"ink=0,tol=0.6\" (see kvtrace.DEFAULTS)")
    ap.add_argument("--ink", choices=["auto", "on", "off"], default="auto",
                    help="kvtrace outline separation: auto = use it only when the result is closer to the source")
    ap.add_argument("--warn-score", type=float, default=7.0,
                    help="flag files whose trace differs from the source by more than this (selisih, see trace_score)")
    ap.add_argument("--only", help="only files whose name contains this text")
    ap.add_argument("--ink-slack", type=float, default=1.01,
                    help="--ink auto keeps the ink trace unless its score is worse than this factor x the "
                         "no-ink score (1.01 = 1 %%). Dropping ink can smudge eyes the score barely notices")
    ap.add_argument("--colour-ref", default="",
                    help="folder with the original PNGs when --input holds cleaned copies: colours and the "
                         "self-check score come from the original (same file names)")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    a = ap.parse_args()

    if not os.path.isdir(a.input):
        print(f"INPUT_TIDAK_ADA: {a.input}")
        return 2
    if not (EPS_MIN_MP <= a.target_mp <= EPS_MAX_MP):
        print(f"TARGET_MP_OUT_OF_RANGE: {a.target_mp} (must be {EPS_MIN_MP}-{EPS_MAX_MP})")
        return 2
    files = sorted(f for f in os.listdir(a.input) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if a.only:
        files = [f for f in files if a.only.lower() in f.lower()]
    if not files:
        print("TIDAK_ADA_GAMBAR")
        return 2
    svg_dir, eps_dir = os.path.join(a.output, "svg"), os.path.join(a.output, "eps")
    os.makedirs(svg_dir, exist_ok=True)
    os.makedirs(eps_dir, exist_ok=True)
    cfg = vtracer.Config(max_colors=a.max_colors, filter_speckle=a.speckle)
    kv_opts = {}
    for part in filter(None, a.kv.split(",")):
        k, _, v = part.partition("=")
        k = k.strip()
        if k not in kvtrace.DEFAULTS:
            print(f"OPSI_KV_TIDAK_DIKENAL: {k}")
            return 2
        d = kvtrace.DEFAULTS[k]
        kv_opts[k] = (v.strip().lower() in ("1", "true", "yes")) if isinstance(d, bool) else type(d)(v)

    ok = fail = skip = 0
    warn = []
    t_all = time.time()
    for n, f in enumerate(files, 1):
        stem = os.path.splitext(f)[0]
        svg_path, eps_path = os.path.join(svg_dir, stem + ".svg"), os.path.join(eps_dir, stem + ".eps")
        if not a.force and os.path.isfile(svg_path) and os.path.isfile(eps_path):
            skip += 1
            print(f"[{n}/{len(files)}] SKIP (sudah ada) {f}")
            continue
        t = time.time()
        tmp = None
        try:
            img = Image.open(os.path.join(a.input, f)).convert("RGB")
            if a.engine == "kvtrace":
                src = np.asarray(img)
                ref = None
                if a.colour_ref:
                    ref = np.asarray(Image.open(os.path.join(a.colour_ref, f)).convert("RGB"))
                    if ref.shape != src.shape:
                        raise ValueError(f"--colour-ref {ref.shape[1]}x{ref.shape[0]} != input {src.shape[1]}x{src.shape[0]}")
                ink_mode = a.ink
                if "ink" in kv_opts:  # an explicit --kv ink=... wins over --ink
                    ink_mode = "on" if kv_opts["ink"] else "off"
                opts = {k: v for k, v in kv_opts.items() if k != "ink"}
                dbg = {}
                w, h, has_bg, shapes = kvtrace.trace(src, debug=dbg, ref=ref, bg_thresh=a.bg_thresh,
                                                     ink=ink_mode != "off", **opts)
                if has_bg:
                    shapes.insert(0, white_rect(w, h) + ("nonzero",))
                judge = src if ref is None else ref
                score = trace_score(judge, w, h, shapes)
                ink_note = "ink: no lines" if ink_mode != "off" else "ink: off"
                if "ink_mask" in dbg:
                    ink_note = "ink: yes"
                    if ink_mode == "auto":
                        # ink fired: trace once more without it and keep whichever is closer to the
                        # source, so a style the ink step misreads can never come out worse
                        w2, h2, bg2, shapes2 = kvtrace.trace(src, ref=ref, bg_thresh=a.bg_thresh, ink=False, **opts)
                        if bg2:
                            shapes2.insert(0, white_rect(w2, h2) + ("nonzero",))
                        score2 = trace_score(judge, w2, h2, shapes2)
                        # slack for ink: at about equal error its outlines are the cleaner ones
                        if score > score2 * a.ink_slack:
                            ink_note = f"ink: dropped ({score:.2f} > {score2:.2f} without ink)"
                            w, h, has_bg, shapes, score = w2, h2, bg2, shapes2, score2
                        else:
                            ink_note = f"ink: used ({score:.2f} vs {score2:.2f} without ink)"
                dbg.clear()
                if len(shapes) <= (1 if has_bg else 0):
                    raise ValueError("trace kosong (0 path)")
                W, H = write_outputs(w, h, shapes, a.target_mp, svg_path, eps_path, "kvtrace")
                size = os.path.getsize(eps_path)
                if size > EPS_MAX_BYTES:
                    raise ValueError(f"EPS {size / 1e6:.1f} MB > 45 MB limit")
                ok += 1
                flag = ""
                if score > a.warn_score:
                    flag = f"  CEK_VISUAL (selisih {score:.2f} > {a.warn_score})"
                    warn.append(f)
                print(f"[{n}/{len(files)}] OK {f}  {len(shapes)} lapis  {W}x{H} ({W * H / 1e6:.1f} MP)  "
                      f"{size / 1024:.0f} KB  selisih {score:.2f}  {ink_note}  {time.time() - t:.1f}s{flag}")
                continue
            # exported ".png" files are often JPEG inside; VTracer checks the signature, so
            # always hand it a real PNG.
            if a.bg_thresh > 0:
                img = cut_background(img, a.bg_thresh, a.fringe)
            fd, tmp = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            img.save(tmp)
            vtracer.convert_file(tmp, tmp + ".svg", cfg)
            with open(tmp + ".svg", encoding="utf-8") as fh:
                w, h, shapes = parse_svg(fh.read())
            if len(shapes) < 1:
                raise ValueError("trace kosong (0 path)")
            if a.bg_thresh > 0:
                shapes.insert(0, white_rect(w, h))  # full white background, painted first
            W, H = write_outputs(w, h, shapes, a.target_mp, svg_path, eps_path, "kvtrace (vtracer)")
            size = os.path.getsize(eps_path)
            if size > EPS_MAX_BYTES:
                raise ValueError(f"EPS {size / 1e6:.1f} MB > 45 MB limit")
            ok += 1
            print(f"[{n}/{len(files)}] OK {f}  {len(shapes)} path  {W}x{H} ({W * H / 1e6:.1f} MP)  "
                  f"{size / 1024:.0f} KB  {time.time() - t:.1f}s")
        except Exception as e:
            fail += 1
            for p in (svg_path, eps_path):
                if os.path.isfile(p) and os.path.getmtime(p) >= t:
                    os.remove(p)
            print(f"[{n}/{len(files)}] FAILED {f}: {e}")
        finally:
            for p in (tmp, (tmp + ".svg") if tmp else None):
                if p and os.path.isfile(p):
                    os.remove(p)
    print(f"SELESAI dalam {time.time() - t_all:.1f}s. Success: {ok}, Failed: {fail}, Skipped: {skip}")
    if warn:
        print(f"CEK_VISUAL {len(warn)} file: " + ", ".join(warn))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
