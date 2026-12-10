"""Per-file trace job for the kvtrace app.

This is the kvtrace branch of `vectorize.main()` as a function, so the app and the command-line
script write byte-identical SVG and EPS for the same settings. `vectorize.py` next to this file
is the command-line script. `kvtrace.py` adds the clean-up options used by the presets: halo
removal (`halo`, `halo_glow`, `_split_bg_bands`, `edge_split`, `white_snap`, `white_fix`) and
shape snapping (`snap*`, `_snap_shapes`). All default to 0, so the plain output is unchanged.

One addition the script does not have, it does not change the output: files are written to
temporary names and renamed at the end, so stopping a run never leaves a half-written EPS behind.
"""
import os
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

import kvtrace
import vectorize as vz

ENGINE_VERSION = "1.10.0"
IMAGE_EXT = (".png", ".jpg", ".jpeg")
AI_MODEL = "flat3x.onnx"
_AI_SESS = None


def ai_model_path():
    """The ONNX model next to the exe (PyInstaller: <_MEIPASS>\\models), or ml\\ in the source tree."""
    import sys
    here = getattr(sys, "_MEIPASS", None)
    cands = [os.path.join(here, "models", AI_MODEL)] if here else []
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", AI_MODEL))
    for p in cands:
        if os.path.isfile(p):
            return os.path.normpath(p)
    return None


def ai_flat(src, threads=0):
    """Method B model (onnxruntime CPU): RGB uint8 HxW -> flat 3x colour map uint8 3Hx3W.
    One session per worker process, loaded on first use."""
    global _AI_SESS
    if _AI_SESS is None:
        import onnxruntime as ort
        p = ai_model_path()
        if p is None:
            raise FileNotFoundError(f"AI model {AI_MODEL} not found")
        so = ort.SessionOptions()
        if threads > 0:
            so.intra_op_num_threads = int(threads)
        _AI_SESS = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    h, w = src.shape[:2]
    x = np.pad(src.astype(np.float32) / 255.0, ((0, (-h) % 8), (0, (-w) % 8), (0, 0)), mode="edge")
    y = _AI_SESS.run(None, {"x": x.transpose(2, 0, 1)[None].copy()})[0][0, :, :h * 3, :w * 3]
    # same rounding as ml\trace_b.py: *255, round, clamp
    return np.ascontiguousarray(np.clip(np.round(y.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8))


def parse_kv(text):
    """'a=1,b=0.5' -> dict typed like kvtrace.DEFAULTS. Raises ValueError with a readable message."""
    opts = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        k, sep, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if k not in kvtrace.DEFAULTS:
            raise ValueError(f"Unknown kvtrace option: {k}")
        if not sep or not v:
            raise ValueError(f"Option {k} has no value, for example: {k}={kvtrace.DEFAULTS[k]}")
        d = kvtrace.DEFAULTS[k]
        try:
            opts[k] = (v.lower() in ("1", "true", "yes")) if isinstance(d, bool) else type(d)(v)
        except ValueError:
            raise ValueError(f"Value {k}={v} is not valid (must be {type(d).__name__})") from None
    return opts


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT)
                  and os.path.isfile(os.path.join(folder, f)))


def output_paths(out_dir, name):
    stem = os.path.splitext(name)[0]
    return (os.path.join(out_dir, "svg", stem + ".svg"), os.path.join(out_dir, "eps", stem + ".eps"))


def _score(src, img):
    """vectorize.trace_score() on an already rendered trace (same formula, one render)."""
    d = np.abs(img.astype(np.int16) - src.astype(np.int16))
    return float(d.mean() + (d.max(axis=2) > 40).mean() * 100)


def process(job):
    """Trace one image. `job` is a plain dict so it can cross a process boundary.

    Returns a dict with status 'ok' | 'skip' | 'fail' and the numbers the UI shows."""
    t0 = time.time()
    name, out_dir = job["name"], job["output"]
    svg_path, eps_path = output_paths(out_dir, name)
    res = {"name": name, "svg": svg_path, "eps": eps_path}
    if not job["force"] and os.path.isfile(svg_path) and os.path.isfile(eps_path):
        res.update(status="skip", seconds=0.0)
        return res
    os.makedirs(os.path.dirname(svg_path), exist_ok=True)
    os.makedirs(os.path.dirname(eps_path), exist_ok=True)
    tmp_svg, tmp_eps = svg_path + ".part", eps_path + ".part"
    try:
        src = np.asarray(Image.open(os.path.join(job["input"], name)).convert("RGB"))
        kv_opts = dict(job["kv"])
        ink_mode = job["ink"]
        if "ink" in kv_opts:  # an explicit kv ink=... wins over the ink setting, as in the CLI
            ink_mode = "on" if kv_opts["ink"] else "off"
        opts = {k: v for k, v in kv_opts.items() if k != "ink"}
        bg = job["bg_thresh"]

        if job.get("ai"):
            # Rapi + AI: the model draws a flat 3x colour map, kvtrace traces that map (no ink layer)
            flat = ai_flat(src, job.get("ai_threads", 0))
            w, h, has_bg, shapes = kvtrace.trace(src, ref=None, bg_thresh=bg, ink=False, flat=flat, **opts)
            if has_bg:
                shapes.insert(0, vz.white_rect(w, h) + ("nonzero",))
            if job.get("refine"):
                # method D: curves fitted again against the model map, no tint on white
                import refine
                shapes = refine.refine_trace(shapes, flat, src, has_bg, job.get("ai_threads", 0))
            del flat
            img = vz.render_shapes(w, h, shapes)
            score = _score(src, img)
            ink, ink_note = "off", "ink: off (AI)"
        else:
            dbg = {}
            w, h, has_bg, shapes = kvtrace.trace(src, debug=dbg, ref=None, bg_thresh=bg, ink=ink_mode != "off", **opts)
            if has_bg:
                shapes.insert(0, vz.white_rect(w, h) + ("nonzero",))
            img = vz.render_shapes(w, h, shapes)
            score = _score(src, img)
            ink = "off" if ink_mode == "off" else "none"
            ink_note = "ink: no lines" if ink_mode != "off" else "ink: off"
            if "ink_mask" in dbg and ink_mode == "auto" and job.get("ink_from_normal") and opts:
                # Rapi: whether the outline layer is used is decided with the Normal settings, so the
                # tidy options never flip that decision (a near tie that flips can wreck an outline)
                dbg.clear()
                wn, hn, bn, sn = kvtrace.trace(src, ref=None, bg_thresh=bg, ink=True)
                wq, hq, bq, sq = kvtrace.trace(src, ref=None, bg_thresh=bg, ink=False)
                sc_n = _score(src, vz.render_shapes(wn, hn, ([vz.white_rect(wn, hn) + ("nonzero",)] if bn else []) + sn))
                sc_q = _score(src, vz.render_shapes(wq, hq, ([vz.white_rect(wq, hq) + ("nonzero",)] if bq else []) + sq))
                if sc_n > sc_q * job["ink_slack"]:
                    w, h, has_bg, shapes = kvtrace.trace(src, ref=None, bg_thresh=bg, ink=False, **opts)
                    if has_bg:
                        shapes.insert(0, vz.white_rect(w, h) + ("nonzero",))
                    img = vz.render_shapes(w, h, shapes)
                    score = _score(src, img)
                    ink, ink_note = "dropped", f"ink: dropped (Normal: {sc_n:.2f} > {sc_q:.2f} without ink)"
                else:
                    ink, ink_note = "used", f"ink: used (Normal: {sc_n:.2f} vs {sc_q:.2f} without ink)"
            if "ink_mask" in dbg:
                ink, ink_note = "used", "ink: yes"
                if ink_mode == "auto":
                    w2, h2, bg2, shapes2 = kvtrace.trace(src, ref=None, bg_thresh=bg, ink=False, **opts)
                    if bg2:
                        shapes2.insert(0, vz.white_rect(w2, h2) + ("nonzero",))
                    img2 = vz.render_shapes(w2, h2, shapes2)
                    score2 = _score(src, img2)
                    if score > score2 * job["ink_slack"]:
                        ink, ink_note = "dropped", f"ink: dropped ({score:.2f} > {score2:.2f} without ink)"
                        w, h, has_bg, shapes, score, img = w2, h2, bg2, shapes2, score2, img2
                    else:
                        ink_note = f"ink: used ({score:.2f} vs {score2:.2f} without ink)"
            dbg.clear()
        if len(shapes) <= (1 if has_bg else 0):
            raise ValueError("trace kosong (0 path)")
        W, H = vz.write_outputs(w, h, shapes, job["target_mp"], tmp_svg, tmp_eps, "kvtrace")
        size = os.path.getsize(tmp_eps)
        if size > vz.EPS_MAX_BYTES:
            raise ValueError(f"EPS {size / 1e6:.1f} MB exceeds 45 MB limit")
        os.replace(tmp_svg, svg_path)
        os.replace(tmp_eps, eps_path)
        res.update(status="ok", score=score, layers=len(shapes), W=W, H=H, eps_bytes=size,
                   ink=ink, ink_note=ink_note, flag=score > job["warn_score"], seconds=time.time() - t0)
    except UnidentifiedImageError:
        res.update(status="fail", error="this file is not a readable image (damaged or wrong format)",
                   seconds=time.time() - t0)
    except MemoryError:
        res.update(status="fail", error="out of memory: lower Parallel jobs and retry", seconds=time.time() - t0)
    except Exception as e:  # reported per file, the batch goes on
        res.update(status="fail", error=str(e) or type(e).__name__, seconds=time.time() - t0)
    finally:
        for p in (tmp_svg, tmp_eps):
            if os.path.isfile(p):
                os.remove(p)
    return res
