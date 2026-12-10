"""Zoomable side-by-side check of a source PNG and its trace.

The trace is drawn again from its vector paths at every zoom level, so zooming in shows the real
curves (wobble, corners, gaps between colours), not enlarged pixels of a raster preview. The
source is shown with nearest-neighbour scaling above 100 %, so its real pixels stay visible.
Both panes share one view (centre + scale): zoom or pan in either and the other follows.
"""
import os
import re
import threading
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

import vectorize as vz

MAX_ZOOM = 16.0      # screen px per source px
STEP = 1.25          # one wheel notch
CURVE_PTS = 16       # points per Bezier segment; at 16x a 5 px curve still renders smooth
SS = 3               # supersampling for the trace render (anti-aliased edges)

_T = np.linspace(0, 1, CURVE_PTS + 1)[1:]
_B = np.stack([(1 - _T) ** 3, 3 * (1 - _T) ** 2 * _T, 3 * (1 - _T) * _T ** 2, _T ** 3], axis=1)  # (n, 4)


class TraceDoc:
    """An SVG written by kvtrace, flattened once into polygons in source pixel units."""

    def __init__(self, svg_path):
        with open(svg_path, encoding="utf-8") as f:
            text = f.read()
        m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', text)
        if not m:
            raise ValueError("SVG tanpa viewBox")
        self.w, self.h = float(m.group(1)), float(m.group(2))
        self.shapes = []  # (rgb, points (N, 2) float64, split indices, bbox)
        for pm in re.finditer(r'<path d="([^"]*)" fill="#([0-9a-fA-F]{6})"', text):
            hx = pm.group(2)
            rgb = tuple(int(hx[k:k + 2], 16) for k in (0, 2, 4))
            polys = self._flatten(vz.parse_path(pm.group(1)))
            if not polys:
                continue
            pts = np.concatenate(polys)
            split = np.cumsum([len(p) for p in polys])[:-1]
            bbox = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
            self.shapes.append((rgb, pts, split, bbox))

    @staticmethod
    def _flatten(ops):
        polys, start, ctrl, cur = [], None, [], (0.0, 0.0)

        def close():
            if start is None:
                return
            if ctrl:
                c = np.asarray(ctrl, dtype=np.float64).reshape(-1, 4, 2)
                body = np.einsum("nk,ckd->cnd", _B, c).reshape(-1, 2)
                polys.append(np.vstack(([start], body)))
        for o in ops:
            if o[0] == "M":
                close()
                start, ctrl, cur = (o[1], o[2]), [], (o[1], o[2])
            elif o[0] == "L":  # a line is a cubic with its handles on the end points
                ctrl.append((*cur, *cur, o[1], o[2], o[1], o[2])); cur = (o[1], o[2])
            elif o[0] == "C":
                ctrl.append((*cur, *o[1:7])); cur = (o[5], o[6])
            else:
                close()
                start, ctrl = None, []
        close()
        return polys

    def render(self, cw, ch, x0, y0, scale, bg):
        """RGB array (ch, cw) of the view whose top-left source coordinate is (x0, y0)."""
        W, H = cw * SS, ch * SS
        img = np.empty((H, W, 3), np.uint8)
        img[:] = bg
        k = scale * SS
        x1, y1 = x0 + cw / scale, y0 + ch / scale
        # artboard: white, like the EPS background
        ax0, ay0 = int(round((0 - x0) * k)), int(round((0 - y0) * k))
        ax1, ay1 = int(round((self.w - x0) * k)), int(round((self.h - y0) * k))
        cv2.rectangle(img, (max(ax0, 0), max(ay0, 0)), (min(ax1, W) - 1, min(ay1, H) - 1), (255, 255, 255), -1)
        off = np.array([x0, y0])
        for rgb, pts, split, (bx0, by0, bx1, by1) in self.shapes:
            if bx1 < x0 or by1 < y0 or bx0 > x1 or by0 > y1:
                continue
            p = np.round(((pts - off) * k - 0.5) * 16).astype(np.int32)
            np.clip(p, -(1 << 26), 1 << 26, out=p)
            cv2.fillPoly(img, np.split(p, split), rgb, lineType=cv2.LINE_8, shift=4)
        return cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)


class ZoomPair:
    """Two canvases (source, trace) with one shared view."""

    def __init__(self, root, src_canvas, out_canvas, bg, fg, font, on_zoom):
        self.root, self.bg, self.fg, self.font, self.on_zoom = root, bg, fg, font, on_zoom
        self.bg_rgb = tuple(int(bg[i:i + 2], 16) for i in (1, 3, 5))
        self.cv = {"src": src_canvas, "out": out_canvas}
        self.src = None            # PIL image
        self.doc = None            # TraceDoc
        self.msg = {"src": "", "out": ""}
        self.size = None           # (w, h) of the source in px
        self.cx = self.cy = 0.0
        self.scale = 1.0
        self.fit = True
        self._job = None
        self._photo = {}
        self._drag = None
        self._docs = {}            # (path, mtime) -> TraceDoc, last few
        self._loading = None
        for name, c in self.cv.items():
            c.configure(bg=bg, highlightthickness=1, highlightbackground=bg, highlightcolor=fg, takefocus=1, bd=0)
            c.bind("<Configure>", lambda e: self.redraw())
            c.bind("<MouseWheel>", lambda e, n=name: self._wheel(e, n))
            c.bind("<ButtonPress-1>", lambda e, n=name: self._press(e, n))
            c.bind("<B1-Motion>", self._motion)
            c.bind("<ButtonRelease-1>", lambda e: self._release())
            c.bind("<Double-Button-1>", lambda e: self.reset())
            for keys, fn in ((("<plus>", "<equal>", "<KP_Add>"), lambda e, n=name: self.zoom_by(STEP, n)),
                             (("<minus>", "<KP_Subtract>"), lambda e, n=name: self.zoom_by(1 / STEP, n)),
                             (("<Key-0>", "<KP_0>", "<Home>"), lambda e: self.reset())):
                for k in keys:
                    c.bind(k, fn)
            for k, d in (("<Left>", (-1, 0)), ("<Right>", (1, 0)), ("<Up>", (0, -1)), ("<Down>", (0, 1))):
                c.bind(k, lambda e, d=d: self.pan_screen(d[0] * 60, d[1] * 60))

    # ------------------------------------------------------------------ content
    def set_source(self, path):
        """Load the source PNG; a different image size resets the view."""
        try:
            im = Image.open(path)
            im.load()
            self.src = im.convert("RGB")
            self.msg["src"] = ""
        except Exception:
            self.src = None
            self.msg["src"] = "This file cannot be opened as an image."
        self.size = self.src.size if self.src else None
        self.reset(redraw=False)

    def clear(self, src_msg="", out_msg=""):
        self.src, self.doc, self.size = None, None, None
        self.msg = {"src": src_msg, "out": out_msg}
        self._loading = None
        self.redraw()

    def set_trace_message(self, text):
        self.doc, self._loading = None, None
        self.msg["out"] = text
        self.redraw()

    def load_trace(self, svg_path, events):
        """Parse the SVG in a thread; the result comes back through `events` as ('doc', key, doc|error)."""
        key = (os.path.normcase(svg_path), os.path.getmtime(svg_path))
        if key == self._loading and (self.doc is not None or self.msg["out"] == "Loading the trace…"):
            return  # already shown or already being parsed
        self._loading = key
        if key in self._docs:
            return self.accept_trace(key, self._docs[key])
        self.doc = None
        self.msg["out"] = "Loading the trace…"
        self.redraw()

        def work():
            try:
                events.put(("doc", key, TraceDoc(svg_path)))
            except Exception as e:
                events.put(("doc", key, e))
        threading.Thread(target=work, daemon=True).start()

    def accept_trace(self, key, doc):
        if key != self._loading:
            return  # the user has moved on to another file
        if isinstance(doc, Exception):
            self.doc = None
            self.msg["out"] = "This SVG cannot be drawn here. Open the SVG to view it."
        else:
            self._docs[key] = doc
            while len(self._docs) > 4:
                self._docs.pop(next(iter(self._docs)))
            self.doc = doc
            self.msg["out"] = ""
            if self.size is None:
                self.size = (int(round(doc.w)), int(round(doc.h)))
                self.reset(redraw=False)
        self.redraw()

    # ------------------------------------------------------------------ view
    def _dims(self):
        return {n: (max(c.winfo_width(), 2), max(c.winfo_height(), 2)) for n, c in self.cv.items()}

    def fit_scale(self):
        if not self.size:
            return 1.0
        w, h = self.size
        return min(min(cw / w, ch / h) for cw, ch in self._dims().values())

    def min_scale(self):
        return min(self.fit_scale(), MAX_ZOOM)

    def reset(self, redraw=True):
        self.fit = True
        if self.size:
            self.cx, self.cy = self.size[0] / 2, self.size[1] / 2
            self.scale = self.fit_scale()
        if redraw:
            self.redraw()

    def _clamp(self):
        if not self.size:
            return
        w, h = self.size
        cw = min(d[0] for d in self._dims().values()) / self.scale
        ch = min(d[1] for d in self._dims().values()) / self.scale
        self.cx = w / 2 if cw >= w else min(max(self.cx, cw / 2), w - cw / 2)
        self.cy = h / 2 if ch >= h else min(max(self.cy, ch / 2), h - ch / 2)

    def zoom_by(self, f, pane="src", mx=None, my=None):
        if not self.size:
            return
        c = self.cv[pane]
        cw, ch = max(c.winfo_width(), 2), max(c.winfo_height(), 2)
        mx = cw / 2 if mx is None else mx
        my = ch / 2 if my is None else my
        new = min(max(self.scale * f, self.min_scale()), MAX_ZOOM)
        if abs(new - self.scale) < 1e-9:
            return
        # keep the source point under the cursor where it is
        px = self.cx + (mx - cw / 2) / self.scale
        py = self.cy + (my - ch / 2) / self.scale
        self.scale = new
        self.cx, self.cy = px - (mx - cw / 2) / new, py - (my - ch / 2) / new
        self.fit = new <= self.fit_scale() + 1e-9
        if self.fit:
            self.reset(redraw=False)
        self.redraw()

    def pan_screen(self, dx, dy):
        if not self.size or self.fit:
            return
        self.cx += dx / self.scale
        self.cy += dy / self.scale
        self.redraw()

    def _wheel(self, e, pane):
        self.cv[pane].focus_set()
        self.zoom_by(STEP if e.delta > 0 else 1 / STEP, pane, e.x, e.y)

    def _press(self, e, pane):
        self.cv[pane].focus_set()
        self._drag = (e.x, e.y, self.cx, self.cy)

    def _motion(self, e):
        if not self._drag or self.fit:
            return
        x, y, cx, cy = self._drag
        self.cx, self.cy = cx - (e.x - x) / self.scale, cy - (e.y - y) / self.scale
        self.redraw()

    def _release(self):
        self._drag = None

    def zoom_percent(self):
        return int(round(self.scale * 100))

    # ------------------------------------------------------------------ drawing
    def redraw(self):
        if self._job is None:
            self._job = self.root.after(8, self._draw)

    def _draw(self):
        self._job = None
        if self.fit and self.size:
            self.scale = self.fit_scale()
            self.cx, self.cy = self.size[0] / 2, self.size[1] / 2
        self._clamp()
        for name, c in self.cv.items():
            cw, ch = max(c.winfo_width(), 2), max(c.winfo_height(), 2)
            c.delete("all")
            arr = None
            if self.size and not self.msg[name]:
                x0, y0 = self.cx - cw / 2 / self.scale, self.cy - ch / 2 / self.scale
                if name == "src" and self.src is not None:
                    arr = self._render_src(cw, ch, x0, y0)
                elif name == "out" and self.doc is not None:
                    arr = self.doc.render(cw, ch, x0, y0, self.scale, self.bg_rgb)
            if arr is not None:
                self._photo[name] = ImageTk.PhotoImage(Image.fromarray(arr))
                c.create_image(0, 0, image=self._photo[name], anchor="nw")
            else:
                self._photo.pop(name, None)
                c.create_text(cw / 2, ch / 2, text=self.msg[name], fill=self.fg, font=self.font,
                              width=max(cw - 40, 80), justify="center")
            c.configure(cursor="fleur" if (arr is not None and not self.fit) else "")
        self.on_zoom()

    def _render_src(self, cw, ch, x0, y0):
        w, h = self.src.size
        s = self.scale
        out = Image.new("RGB", (cw, ch), self.bg_rgb)
        # visible part of the image, in source and in canvas coordinates
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + cw / s, w), min(y0 + ch / s, h)
        if sx1 <= sx0 or sy1 <= sy0:
            return np.asarray(out)
        dx0, dy0 = int(round((sx0 - x0) * s)), int(round((sy0 - y0) * s))
        dx1, dy1 = int(round((sx1 - x0) * s)), int(round((sy1 - y0) * s))
        if dx1 - dx0 < 1 or dy1 - dy0 < 1:
            return np.asarray(out)
        rs = Image.NEAREST if s >= 1.5 else Image.LANCZOS
        part = self.src.resize((dx1 - dx0, dy1 - dy0), rs, box=(sx0, sy0, sx1, sy1))
        out.paste(part, (dx0, dy0))
        return np.asarray(out)
