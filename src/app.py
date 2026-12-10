"""kvtrace desktop app: pick a folder of PNGs, trace them to SVG + EPS, check the results.

Design read: desktop batch tool for a creator who checks traces before uploading;
quiet Windows-native working-tool style.
Decisions (one line each):
  * Light theme: the artwork is judged against a white background, so the surround is a light
    neutral that does not shift how white and off-white read.
  * Segoe UI: the Windows system font, so the app sits with Explorer and the file dialogs.
  * One accent (deep teal): only the start button and the progress bar of that run.
  * Identity motif: square status markers, the shape of an anchor point in a vector editor.
  * The file list is the focal point; "Check visually" rows are the one thing the user acts on.
  * The check pane zooms source and trace together, and the trace is redrawn from its vectors,
    because the faults worth catching (wobble, gaps, lost highlights) only show up close.

Command line (used for unattended benchmarks, all optional):
  kvtrace.exe --input <dir> --output <dir> [--start] [--report <file.json>] [--quit]
"""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import engine
import viewer

APP_NAME = "kvtrace"
APP_VERSION = "1.0.0"
DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "kvtrace-app")
SETTINGS = os.path.join(DATA_DIR, "settings.json")

PAPER, SURFACE, LINE = "#F3F2EE", "#FFFFFF", "#D6D3CB"
INK, MUTED = "#1C1F23", "#575D66"
ACCENT, ACCENT_HOVER, ACCENT_PRESS = "#0E6B62", "#0B5A52", "#094A44"
SELECT = "#E2E0D9"
WARN, WARN_BG = "#7F4C00", "#FBF0DB"
ERROR, ERROR_BG = "#A8231B", "#FBE7E5"
FONT = "Segoe UI"

# Clean + AI: a U-Net (flat3x.onnx, CPU) redraws the PNG as a flat 3x colour map without
# anti-aliasing, kvtrace traces that map with a coarse tolerance, then every curve is fitted
# again against the map with a differentiable rasteriser (src\refine.py, PyTorch CPU) that keeps
# pure white pixels white. Vs a plain clean trace on 48 benchmark PNGs (Chrome renders): visible
# halo on white areas 74.6 -> 19.6 px per file, curve segments 4,964 -> 2,227, EPS 10.7 -> 5.6 MB.
DETAIL_AI = ("halo=1.5,halo_glow=6,reduce=1,line_tol=0.25,fill_holes=1,snap=0.80,snap_pdev=1.5,snap_keep=4,"
             "white_snap=96,flat_min=2,tol=0.8")
DETAIL_CHOICES = ["Clean + AI", "Custom"]
DETAIL_HINT = {"Clean + AI": "AI redraws the image, then the curves are fitted again: no halo, few nodes",
               "Custom": "Clean + AI with your own settings below"}
# Custom: the knobs of Clean + AI that are worth changing, with the preset value as the default.
# (key, label, kind, default, low, high, step, hint). kind "num" = spinbox, "bool" = checkbox.
# Key "refine" is a job switch, not a kvtrace option.
CUSTOM_FIELDS = [
    ("tol", "Curve tolerance", "num", 0.8, 0.3, 1.5, 0.1,
     "Lower follows the shape more closely but adds nodes and file size. 0.8 = preset."),
    ("flat_min", "Remove specks under (px)", "num", 2.0, 0.0, 8.0, 1.0,
     "Tiny dots smaller than this are merged into their surroundings. Too high loses fine detail."),
    ("halo", "Halo cleanup", "num", 1.5, 0.0, 3.0, 0.5,
     "Strength of the pale-rim cleanup where artwork meets white. 0 = off."),
    ("white_snap", "Near white becomes white", "num", 96.0, 0.0, 160.0, 8.0,
     "Off-white within this distance of pure white is made pure white. 0 = off; higher may whiten pale tints."),
    ("line_tol", "Straighten edges", "num", 0.25, 0.0, 1.0, 0.05,
     "Nearly straight edges become straight lines (fewer nodes). 0 = off."),
    ("snap", "Snap small shapes", "num", 0.8, 0.0, 1.0, 0.1,
     "Small dots, squares and seeds are drawn as clean ellipses or polygons. 0 = off."),
    ("fill_holes", "Fill pinholes", "bool", True, None, None, None,
     "Closes pin-sized holes inside shapes."),
    ("refine", "Refit curves to the AI map", "bool", True, None, None, None,
     "The slow last step. Off is about twice as fast, with rougher edges and more halo."),
]
CUSTOM_DEFAULTS = {k: d for k, _, _, d, *_ in CUSTOM_FIELDS}
STATUS_TEXT = {"wait": "Waiting", "run": "Tracing", "ok": "Done", "flag": "Check visually",
               "skip": "Already done", "fail": "Failed", "cancel": "Cancelled"}


def custom_kv(values, extra=""):
    """kvtrace option string for Custom: the Clean + AI preset, the form values on top, then the free text."""
    kv = engine.parse_kv(DETAIL_AI)
    for k, _, kind, d, *_ in CUSTOM_FIELDS:
        if k == "refine":
            continue
        v = values.get(k, d)
        kv[k] = bool(v) if kind == "bool" else float(v)
    kv.update(engine.parse_kv(extra))
    return kv


def _num(v, nd=2):
    return f"{v:.{nd}f}"


def _duration(s):
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s} s"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


def default_workers():
    cpu = os.cpu_count() or 2
    try:
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
        ms = MS(); ms.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        ram_gb = ms.total / 2 ** 30
    except Exception:
        ram_gb = 8
    # Clean + AI: up to about 3.5 GB per busy worker on a 1376x768 image (model + PyTorch refine);
    # keep about 4 GB for Windows and the browser
    return max(1, min(cpu // 3, int((ram_gb - 4) // 4), 6))


def _worker_init():
    try:  # keep the PC responsive while tracing: workers run below normal priority
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass


def _square(color, hollow=False, size=10):
    """Status marker: a small square, like an anchor point in a vector editor."""
    img = tk.PhotoImage(width=size + 4, height=size)
    if hollow:
        for i in range(size):
            for j in (0, 1, size - 2, size - 1):
                img.put(color, (i, j)); img.put(color, (j, i))
    else:
        img.put(color, to=(0, 0, size, size))
    return img


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.pool = None
        self.events = queue.Queue()
        self.rows = {}          # name -> dict(status, result)
        self.order = []
        self.running = False
        self.stopping = False
        self.t_start = 0.0
        self._pv_name = None
        self._primary_is_retry = False
        self.settings = self._load_settings()
        self._style()
        self._build()
        self.zoom = viewer.ZoomPair(root, self.cv_src, self.cv_out, PAPER, MUTED, (FONT, 9), self._zoom_changed)
        self._bind_keys()
        inp = args.input or self.settings.get("input", "")
        out = args.output or self.settings.get("output", "")
        if inp and os.path.isdir(inp):
            self.var_in.set(inp)
            self.var_out.set(out or self._suggest_output(inp))
            self.load_folder()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self._poll)
        if args.start:
            self.root.after(300, self.start)

    # ------------------------------------------------------------------ look
    def _style(self):
        r = self.root
        r.configure(bg=PAPER)
        r.option_add("*TCombobox*Listbox.font", (FONT, 10))
        r.option_add("*TCombobox*Listbox.selectBackground", SELECT)
        r.option_add("*TCombobox*Listbox.selectForeground", INK)
        s = ttk.Style(r)
        s.theme_use("clam")
        s.configure(".", background=PAPER, foreground=INK, font=(FONT, 10), bordercolor=LINE,
                    lightcolor=PAPER, darkcolor=PAPER, troughcolor=SELECT, focuscolor=INK)
        s.configure("Surface.TFrame", background=SURFACE)
        s.configure("Card.TFrame", background=SURFACE, relief="solid", borderwidth=1, bordercolor=LINE)
        for name, bg in (("TLabel", PAPER), ("Surface.TLabel", SURFACE)):
            s.configure(name, background=bg, foreground=INK)
        s.configure("Title.TLabel", font=(FONT, 15, "bold"))
        s.configure("Sub.TLabel", foreground=MUTED)
        s.configure("Muted.Surface.TLabel", background=SURFACE, foreground=MUTED)
        s.configure("Small.Surface.TLabel", background=SURFACE, foreground=MUTED, font=(FONT, 9))
        s.configure("Head.Surface.TLabel", background=SURFACE, font=(FONT, 10, "bold"))
        s.configure("Error.Surface.TLabel", background=SURFACE, foreground=ERROR)
        s.configure("Status.TLabel", foreground=INK)
        s.configure("TButton", background=SURFACE, foreground=INK, padding=(12, 5), borderwidth=1,
                    bordercolor="#BDB9AF", lightcolor=SURFACE, darkcolor=SURFACE, focusthickness=1)
        s.map("TButton", background=[("disabled", PAPER), ("pressed", SELECT), ("active", "#ECEAE4")],
              lightcolor=[("disabled", PAPER), ("pressed", SELECT), ("active", "#ECEAE4")],
              darkcolor=[("disabled", PAPER), ("pressed", SELECT), ("active", "#ECEAE4")],
              foreground=[("disabled", "#80858C")], bordercolor=[("focus", INK), ("disabled", LINE)])
        s.configure("Small.TButton", padding=(8, 1))
        s.configure("Primary.TButton", background=ACCENT, foreground="#FFFFFF", bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT,
                    padding=(18, 7), font=(FONT, 10, "bold"), focuscolor="#FFFFFF")
        s.map("Primary.TButton", background=[("disabled", "#A9C4C0"), ("pressed", ACCENT_PRESS), ("active", ACCENT_HOVER)],
              lightcolor=[("disabled", "#A9C4C0"), ("pressed", ACCENT_PRESS), ("active", ACCENT_HOVER)],
              darkcolor=[("disabled", "#A9C4C0"), ("pressed", ACCENT_PRESS), ("active", ACCENT_HOVER)],
              foreground=[("disabled", "#F4F7F6")], bordercolor=[("focus", INK), ("disabled", "#A9C4C0")])
        s.configure("TEntry", fieldbackground=SURFACE, bordercolor=LINE, lightcolor=SURFACE, darkcolor=SURFACE, padding=(6, 4))
        s.map("TEntry", bordercolor=[("focus", INK)], lightcolor=[("focus", SURFACE)])
        s.configure("TCombobox", fieldbackground=SURFACE, background=SURFACE, bordercolor=LINE, arrowcolor=INK,
                    lightcolor=SURFACE, darkcolor=SURFACE, padding=(6, 3))
        s.map("TCombobox", fieldbackground=[("readonly", SURFACE)], bordercolor=[("focus", INK)],
              selectbackground=[("readonly", SURFACE)], selectforeground=[("readonly", INK)])
        s.configure("TSpinbox", fieldbackground=SURFACE, bordercolor=LINE, arrowcolor=INK, lightcolor=SURFACE,
                    darkcolor=SURFACE, padding=(6, 3), background=SURFACE)
        s.map("TSpinbox", bordercolor=[("focus", INK)])
        s.configure("TCheckbutton", background=SURFACE, foreground=INK, indicatorbackground=SURFACE,
                    indicatorforeground=INK, focuscolor=INK)
        s.map("TCheckbutton", background=[("active", SURFACE)], indicatorbackground=[("pressed", SELECT)])
        s.configure("Paper.TCheckbutton", background=PAPER)
        s.map("Paper.TCheckbutton", background=[("active", PAPER)])
        s.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=INK, rowheight=26,
                    bordercolor=LINE, lightcolor=SURFACE, darkcolor=SURFACE, font=(FONT, 10))
        s.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", INK)])
        s.configure("Treeview.Heading", background=PAPER, foreground=MUTED, font=(FONT, 9, "bold"),
                    bordercolor=LINE, lightcolor=PAPER, darkcolor=PAPER, relief="flat", padding=(6, 4))
        s.map("Treeview.Heading", background=[("active", PAPER)])
        s.configure("Accent.Horizontal.TProgressbar", background=ACCENT, troughcolor=SELECT, bordercolor=SELECT,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=6)
        s.configure("Vertical.TScrollbar", background=PAPER, troughcolor=SURFACE, bordercolor=SURFACE,
                    arrowcolor=MUTED, lightcolor=PAPER, darkcolor=PAPER)
        self.icons = {"wait": _square(MUTED, hollow=True), "run": _square(ACCENT, hollow=True),
                      "ok": _square(INK), "flag": _square("#C77A00"), "skip": _square("#9AA0A6"),
                      "fail": _square(ERROR), "cancel": _square("#9AA0A6", hollow=True)}

    def _build(self):
        r = self.root
        r.columnconfigure(0, weight=1)
        r.rowconfigure(2, weight=1)

        head = ttk.Frame(r, padding=(20, 14, 20, 10))
        head.grid(row=0, column=0, sticky="ew")
        ttk.Label(head, text=APP_NAME, style="Title.TLabel").pack(side="left")
        ttk.Label(head, text=f"version {APP_VERSION}",
                  style="Sub.TLabel").pack(side="left", padx=(12, 0), pady=(5, 0))

        # ---- setup card
        card = ttk.Frame(r, style="Card.TFrame", padding=(16, 12))
        card.grid(row=1, column=0, sticky="ew", padx=20)
        card.columnconfigure(1, weight=1)
        card.columnconfigure(4, weight=1)
        self.var_in, self.var_out = tk.StringVar(), tk.StringVar()
        ttk.Label(card, text="PNG folder", style="Surface.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.ent_in = ttk.Entry(card, textvariable=self.var_in)
        self.ent_in.grid(row=0, column=1, sticky="ew")
        self.ent_in.bind("<Return>", lambda e: self.load_folder())
        self.ent_in.bind("<FocusOut>", lambda e: self._maybe_reload())
        self.btn_in = self._button(card, "Browse…", self.pick_input)
        self.btn_in.grid(row=0, column=2, padx=(8, 24))
        ttk.Label(card, text="Save to", style="Surface.TLabel").grid(row=0, column=3, sticky="w", padx=(0, 10))
        self.ent_out = ttk.Entry(card, textvariable=self.var_out)
        self.ent_out.grid(row=0, column=4, sticky="ew")
        self.btn_out = self._button(card, "Browse…", self.pick_output)
        self.btn_out.grid(row=0, column=5, padx=(8, 0))
        ttk.Label(card, text="Results go to the svg and eps subfolders.",
                  style="Small.Surface.TLabel").grid(row=1, column=4, columnspan=2, sticky="w", pady=(3, 0))

        opt = ttk.Frame(card, style="Surface.TFrame")
        opt.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(12, 0))
        ttk.Label(opt, text="Parallel jobs", style="Surface.TLabel").pack(side="left")
        self.max_workers = max(1, (os.cpu_count() or 2) // 2)
        # settings saved by the pre-1.0.0 test builds start from the new, lighter default
        saved_w = self.settings.get("workers") if self.settings.get("app") else None
        self.var_workers = tk.IntVar(value=min(saved_w or default_workers(), self.max_workers))
        self.spn = ttk.Spinbox(opt, from_=1, to=self.max_workers, textvariable=self.var_workers, width=4, state="readonly")
        self.spn.pack(side="left", padx=(8, 24))
        self.var_force = tk.BooleanVar(value=self.settings.get("force", False))
        self.chk_force = ttk.Checkbutton(opt, text="Overwrite existing results", variable=self.var_force)
        self.chk_force.pack(side="left", padx=(0, 24))
        self.var_force.trace_add("write", self._force_changed)
        ttk.Label(opt, text="Detail", style="Surface.TLabel").pack(side="left")
        self.var_kv = tk.StringVar(value=self.settings.get("kv", "") if self.settings.get("app") else "")
        detail = self.settings.get("detail")
        self.var_detail = tk.StringVar(value=detail if detail in DETAIL_CHOICES else DETAIL_CHOICES[0])
        self.cmb_detail = ttk.Combobox(opt, textvariable=self.var_detail, values=DETAIL_CHOICES,
                                       state="readonly", width=11)
        self.cmb_detail.pack(side="left", padx=(8, 8))
        self.cmb_detail.bind("<<ComboboxSelected>>", lambda e: self._detail_changed())
        self.lbl_detail = ttk.Label(opt, text="", style="Small.Surface.TLabel")
        self.lbl_detail.pack(side="left")
        self._build_custom(card)
        self._detail_changed()
        self.lbl_err = ttk.Label(card, text="", style="Error.Surface.TLabel")
        self.lbl_err.grid(row=4, column=0, columnspan=6, sticky="w")
        self.lbl_err.grid_remove()

        # ---- body: file list (focal point) + preview
        body = ttk.Frame(r, padding=(20, 12, 20, 0))
        body.grid(row=2, column=0, sticky="nsew")
        body.columnconfigure(0, weight=3, uniform="b")
        body.columnconfigure(1, weight=2, uniform="b")
        body.rowconfigure(1, weight=1)

        lh = ttk.Frame(body)
        lh.grid(row=0, column=0, sticky="ew", pady=(0, 6), padx=(0, 12))
        self.lbl_count = ttk.Label(lh, text="", style="Status.TLabel", font=(FONT, 10, "bold"))
        self.lbl_count.pack(side="left")
        self.var_only = tk.BooleanVar(value=False)
        self.chk_only = ttk.Checkbutton(lh, text="Only files to check or failed", variable=self.var_only,
                                        style="Paper.TCheckbutton", command=self.refill_tree)
        self.chk_only.pack(side="right")

        lf = ttk.Frame(body, style="Card.TFrame", padding=1)
        lf.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        lf.columnconfigure(0, weight=1); lf.rowconfigure(0, weight=1)
        cols = ("status", "score", "layers", "eps", "time")
        self.tree = ttk.Treeview(lf, columns=cols, show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="File", anchor="w")
        self.tree.column("#0", width=260, minwidth=160, stretch=True)
        for c, t, w in (("status", "Status", 110), ("score", "Diff", 72), ("layers", "Layers", 64),
                        ("eps", "EPS", 84), ("time", "Time", 80)):
            self.tree.heading(c, text=t, anchor="w" if c == "status" else "e")
            self.tree.column(c, width=w, minwidth=w, stretch=False, anchor="w" if c == "status" else "e")
        self.tree.tag_configure("flag", background=WARN_BG, foreground=WARN)
        self.tree.tag_configure("fail", background=ERROR_BG, foreground=ERROR)
        self.tree.tag_configure("dim", foreground=MUTED)
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_preview())
        self.tree.bind("<Return>", lambda e: self.open_svg())
        self.tree.bind("<Double-1>", lambda e: self.open_svg())
        self.empty = tk.Label(lf, bg=SURFACE, fg=MUTED, font=(FONT, 10), justify="center", wraplength=420)
        ttk.Label(body, text="Diff = colour difference between the trace and the original PNG; lower is closer. "
                             "Above 7 is marked Check visually.", style="Sub.TLabel", font=(FONT, 9)
                  ).grid(row=2, column=0, sticky="w", pady=(6, 0))

        pv = ttk.Frame(body, style="Card.TFrame", padding=(14, 10))
        pv.grid(row=0, column=1, rowspan=3, sticky="nsew")
        pv.columnconfigure(0, weight=1)
        pv.rowconfigure(2, weight=1); pv.rowconfigure(4, weight=1)
        self.lbl_pv_name = ttk.Label(pv, text="Preview", style="Head.Surface.TLabel")
        self.lbl_pv_name.grid(row=0, column=0, sticky="w")
        zb = ttk.Frame(pv, style="Surface.TFrame")
        zb.grid(row=0, column=1, sticky="e")
        self.btn_zout = self._button(zb, "\u2212", lambda: self.zoom.zoom_by(1 / viewer.STEP), style="Small.TButton")
        self.btn_zout.configure(width=2)
        self.btn_zout.pack(side="left")
        self.lbl_zoom = ttk.Label(zb, text="", style="Muted.Surface.TLabel", width=6, anchor="center")
        self.lbl_zoom.pack(side="left", padx=4)
        self.btn_zin = self._button(zb, "+", lambda: self.zoom.zoom_by(viewer.STEP), style="Small.TButton")
        self.btn_zin.configure(width=2)
        self.btn_zin.pack(side="left")
        self.btn_zfit = self._button(zb, "Fit", lambda: self.zoom.reset(), style="Small.TButton")
        self.btn_zfit.pack(side="left", padx=(6, 0))
        ttk.Label(pv, text="Source (PNG)", style="Small.Surface.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 2))
        self.cv_src = tk.Canvas(pv, width=200, height=120)
        self.cv_src.grid(row=2, column=0, columnspan=2, sticky="nsew")
        ttk.Label(pv, text="Trace, redrawn from its vectors", style="Small.Surface.TLabel"
                  ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 2))
        self.cv_out = tk.Canvas(pv, width=200, height=120)
        self.cv_out.grid(row=4, column=0, columnspan=2, sticky="nsew")
        self.lbl_hint = ttk.Label(pv, text="Scroll to zoom, drag to pan, double-click to fit. "
                                           "Both images move together.", style="Small.Surface.TLabel",
                                  wraplength=300, justify="left")
        self.lbl_hint.grid(row=5, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.lbl_pv_info = ttk.Label(pv, text="", style="Muted.Surface.TLabel", wraplength=300, justify="left")
        self.lbl_pv_info.grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 6))
        pb = ttk.Frame(pv, style="Surface.TFrame")
        pb.grid(row=7, column=0, columnspan=2, sticky="w")
        self.btn_svg = self._button(pb, "Open SVG", self.open_svg)
        self.btn_svg.pack(side="left")
        self.btn_reveal = self._button(pb, "Show in Explorer", self.reveal)
        self.btn_reveal.pack(side="left", padx=(8, 0))
        # wrap text to the pane, so long lines never push the pane wider than its column
        pv.bind("<Configure>", lambda e: [w.configure(wraplength=max(e.width - 32, 120))
                                          for w in (self.lbl_hint, self.lbl_pv_info)])

        # ---- action bar
        bar = ttk.Frame(r, padding=(20, 12, 20, 16))
        bar.grid(row=3, column=0, sticky="ew")
        bar.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(bar, style="Accent.Horizontal.TProgressbar", mode="determinate")
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 20))
        self.lbl_status = ttk.Label(bar, text="", style="Sub.TLabel")
        self.lbl_status.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.btn_open = self._button(bar, "Open output folder", self.open_output)
        self.btn_open.grid(row=0, column=1, rowspan=2, padx=(0, 8))
        self.btn_stop = self._button(bar, "Stop", self.stop)
        self.btn_stop.grid(row=0, column=2, rowspan=2, padx=(0, 8))
        self.btn_retry = self._button(bar, "Retry failed", self.retry_failed)
        self.btn_retry.grid(row=0, column=3, rowspan=2, padx=(0, 8))
        self.btn_start = self._button(bar, "Trace", self.primary, style="Primary.TButton")
        self.btn_start.grid(row=0, column=4, rowspan=2)
        self.refresh()

    def _button(self, parent, text, cmd, style="TButton"):
        return ttk.Button(parent, text=text, command=cmd, style=style, cursor="hand2", takefocus=True)

    def _bind_keys(self):
        r = self.root
        r.bind_class("TButton", "<Return>", lambda e: e.widget.invoke() if "disabled" not in e.widget.state() else None)
        r.bind_class("TCheckbutton", "<Return>", lambda e: e.widget.invoke())
        r.bind("<Control-o>", lambda e: self.pick_input())
        r.bind("<Control-Return>", lambda e: self.primary())
        r.bind("<F5>", lambda e: self.primary())
        r.bind("<Control-r>", lambda e: self.retry_failed())
        r.bind("<Escape>", lambda e: self.stop() if self.running else None)

    # ------------------------------------------------------------------ settings
    def _load_settings(self):
        try:
            with open(SETTINGS, encoding="utf-8-sig") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_settings(self):
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(SETTINGS, "w", encoding="utf-8") as f:
                json.dump(dict(input=self.var_in.get(), output=self.var_out.get(),
                               workers=int(self.var_workers.get()), force=bool(self.var_force.get()),
                               detail=self.var_detail.get(), kv=self.var_kv.get(),
                               custom=self._custom_values_safe(), app=APP_VERSION), f, indent=1)
        except Exception:
            pass

    def _detail_changed(self):
        d = self.var_detail.get()
        self.lbl_detail.configure(text=DETAIL_HINT[d])
        if d == "Custom":
            self.custom.grid()
        else:
            self.custom.grid_remove()
        if hasattr(self, "lbl_err"):  # not built yet on the first call from _build
            self._hide_error()

    # ------------------------------------------------------------------ custom detail
    def _build_custom(self, card):
        """Custom: one row per setting (label, value, what it does), plus a free-text field for any kvtrace option."""
        saved = dict(CUSTOM_DEFAULTS); saved.update(self.settings.get("custom") or {})
        self.custom = ttk.Frame(card, style="Surface.TFrame", padding=(0, 10, 0, 0))
        self.custom.grid(row=3, column=0, columnspan=6, sticky="ew")
        self.custom.columnconfigure(2, weight=1)
        self.custom.columnconfigure(5, weight=1)
        self.c_vars, self.c_widgets = {}, {}
        for idx, (k, label, kind, d, lo, hi, step, hint) in enumerate(CUSTOM_FIELDS):
            r_, c0 = idx // 2, (idx % 2) * 3
            ttk.Label(self.custom, text=label, style="Surface.TLabel").grid(row=r_, column=c0, sticky="w", padx=(0, 8), pady=2)
            if kind == "bool":
                v = tk.BooleanVar(value=bool(saved.get(k, d)))
                w = ttk.Checkbutton(self.custom, variable=v)
            else:
                v = tk.StringVar(value=f"{float(saved.get(k, d)):g}")
                w = ttk.Spinbox(self.custom, from_=lo, to=hi, increment=step, textvariable=v, width=6)
            w.grid(row=r_, column=c0 + 1, sticky="w", padx=(0, 8), pady=2)
            ttk.Label(self.custom, text=hint, style="Small.Surface.TLabel", wraplength=330, justify="left"
                      ).grid(row=r_, column=c0 + 2, sticky="w", padx=(0, 20), pady=2)
            self.c_vars[k], self.c_widgets[k] = v, w
        r_ = (len(CUSTOM_FIELDS) + 1) // 2
        ttk.Label(self.custom, text="Extra options", style="Surface.TLabel").grid(row=r_, column=0, sticky="w", padx=(0, 8), pady=(6, 2))
        self.ent_kv = ttk.Entry(self.custom, textvariable=self.var_kv)
        self.ent_kv.grid(row=r_, column=1, columnspan=2, sticky="ew", padx=(0, 20), pady=(6, 2))
        ttk.Label(self.custom, text="Advanced: any kvtrace option as name=value, separated by commas "
                  "(for example n_colors=48). Leave empty if unsure.", style="Small.Surface.TLabel", wraplength=330,
                  justify="left").grid(row=r_, column=3, columnspan=2, sticky="w", pady=(6, 2))
        self.btn_cdef = self._button(self.custom, "Reset to preset", self._custom_reset, style="Small.TButton")
        self.btn_cdef.grid(row=r_, column=5, sticky="e", pady=(6, 2))

    def _custom_values(self):
        out = {}
        for k, _, kind, d, lo, hi, *_ in CUSTOM_FIELDS:
            if kind == "bool":
                out[k] = bool(self.c_vars[k].get())
                continue
            try:
                v = float(str(self.c_vars[k].get()).replace(",", "."))
            except ValueError:
                raise ValueError(f"Custom: '{self.c_vars[k].get()}' is not a number (setting: {k})") from None
            out[k] = min(max(v, lo), hi)
        return out

    def _custom_values_safe(self):
        try:
            return self._custom_values()
        except ValueError:
            return self.settings.get("custom") or dict(CUSTOM_DEFAULTS)

    def _custom_reset(self):
        for k, _, kind, d, *_ in CUSTOM_FIELDS:
            self.c_vars[k].set(bool(d) if kind == "bool" else f"{float(d):g}")
        self.var_kv.set("")

    # ------------------------------------------------------------------ folders
    @staticmethod
    def _suggest_output(inp):
        inp = os.path.normpath(inp)
        return inp + "_vektor"

    def pick_input(self):
        if self.running:
            return
        d = filedialog.askdirectory(title="Choose a folder with PNG files", initialdir=self.var_in.get() or os.path.expanduser("~"))
        if d:
            d = os.path.normpath(d)
            old = self.var_in.get()
            self.var_in.set(d)
            if not self.var_out.get() or self.var_out.get() == self._suggest_output(old):
                self.var_out.set(self._suggest_output(d))
            self.load_folder()

    def pick_output(self):
        if self.running:
            return
        d = filedialog.askdirectory(title="Choose a folder for SVG and EPS",
                                    initialdir=self.var_out.get() or self.var_in.get() or os.path.expanduser("~"))
        if d:
            self.var_out.set(os.path.normpath(d))
            self.load_folder()

    def _maybe_reload(self):
        if not self.running and os.path.normpath(self.var_in.get() or ".") != getattr(self, "_loaded", None):
            self.load_folder()

    def load_folder(self):
        if self.running:
            return
        self._hide_error()
        inp = self.var_in.get().strip().strip('"')
        self.rows.clear(); self.order = []; self._final = None; self._pv_name = None
        self.progress.configure(value=0)
        self._loaded = os.path.normpath(inp) if inp else None
        if inp and os.path.isdir(inp):
            if not self.var_out.get().strip():
                self.var_out.set(self._suggest_output(inp))
            out = self.var_out.get().strip().strip('"')
            for n in engine.list_images(inp):
                svg, eps = engine.output_paths(out, n) if out else ("", "")
                done = bool(out) and os.path.isfile(svg) and os.path.isfile(eps)
                self.rows[n] = {"status": "skip" if done else "wait", "res": None}
                self.order.append(n)
        elif inp:
            self._show_error(f"Folder not found: {inp}")
        self.refill_tree()
        if self.order:
            self.tree.selection_set(self.order[0]); self.tree.focus(self.order[0])
        else:
            self.show_preview()
        self.refresh()

    # ------------------------------------------------------------------ table
    def _row_values(self, n):
        row = self.rows[n]
        st, res = row["status"], row["res"] or {}
        score = _num(res["score"]) if "score" in res else ""
        layers = str(res["layers"]) if "layers" in res else ""
        eps = f"{res['eps_bytes'] / 1024:,.0f} KB".replace(",", ".") if "eps_bytes" in res else ""
        t = _num(res["seconds"], 1) + " s" if st in ("ok", "flag", "fail") and "seconds" in res else ""
        return (STATUS_TEXT[st], score, layers, eps, t)

    def _row_tags(self, n):
        st = self.rows[n]["status"]
        return ("flag",) if st == "flag" else ("fail",) if st == "fail" else ("dim",) if st in ("skip", "cancel") else ()

    def refill_tree(self):
        sel = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        only = self.var_only.get()
        for n in self.order:
            if only and self.rows[n]["status"] not in ("flag", "fail"):
                continue
            self.tree.insert("", "end", iid=n, text=" " + n, image=self.icons[self.rows[n]["status"]],
                             values=self._row_values(n), tags=self._row_tags(n))
        if sel and self.tree.exists(sel[0]):
            self.tree.selection_set(sel[0]); self.tree.see(sel[0])
        self._update_empty()

    def update_row(self, n):
        if self.tree.exists(n):
            self.tree.item(n, image=self.icons[self.rows[n]["status"]], values=self._row_values(n), tags=self._row_tags(n))
        elif self.var_only.get() and self.rows[n]["status"] in ("flag", "fail"):
            self.refill_tree()

    def _update_empty(self):
        inp = self.var_in.get().strip()
        msg = None
        if not inp:
            msg = ("No folder yet.\n\nChoose a folder with PNG files above (Ctrl+O). Every image becomes one SVG "
                   "and one 16 MP EPS.")
        elif not os.path.isdir(inp):
            msg = "This folder was not found. Check the path or choose another folder."
        elif not self.order:
            msg = "This folder has no PNG or JPG files."
        elif not self.tree.get_children():
            msg = "No files to check and none failed."
        if msg:
            self.empty.configure(text=msg)
            self.empty.place(relx=0.5, rely=0.42, anchor="center")
        else:
            self.empty.place_forget()

    def counts(self):
        c = {k: 0 for k in STATUS_TEXT}
        for row in self.rows.values():
            c[row["status"]] += 1
        return c

    def refresh(self):
        c, total = self.counts(), len(self.order)
        # what Trace would do now: everything with Overwrite on, otherwise what has no output yet
        todo = total if self.var_force.get() else c["wait"] + c["cancel"] + c["fail"]
        self._primary_is_retry = (not self.running and not self.var_force.get() and c["fail"] > 0
                                  and todo == c["fail"])
        parts = [f"{total} images"] if total else []
        if c["flag"]:
            parts.append(f"{c['flag']} to check")
        if c["fail"]:
            parts.append(f"{c['fail']} failed")
        self.lbl_count.configure(text="   ·   ".join(parts))
        self.chk_only.configure(state="normal" if (c["flag"] or c["fail"]) else "disabled")
        if self.running:
            self.btn_start.configure(text="Tracing…")
            self.btn_start.state(["disabled"])
            self.btn_stop.state(["!disabled"] if not self.stopping else ["disabled"])
        else:
            if self._primary_is_retry:
                self.btn_start.configure(text=f"Retry {c['fail']} failed")
                self.btn_start.state(["!disabled"])
            elif todo > 0:
                self.btn_start.configure(text=f"Trace {todo} images")
                self.btn_start.state(["!disabled"])
            else:
                self.btn_start.configure(text="Trace" if not total else "All done")
                self.btn_start.state(["disabled"])
            self.btn_stop.state(["disabled"])
        if c["fail"] and not self.running and not self._primary_is_retry:
            self.btn_retry.configure(text=f"Retry {c['fail']} failed")
            self.btn_retry.grid()
        else:
            self.btn_retry.grid_remove()
        lock = ["disabled"] if self.running else ["!disabled"]
        for w in [self.ent_in, self.ent_out, self.btn_in, self.btn_out, self.chk_force, self.ent_kv,
                  self.btn_cdef] + list(self.c_widgets.values()):
            w.state(lock)
        self.cmb_detail.state(["disabled"] if self.running else ["readonly", "!disabled"])
        self.spn.state(["disabled"] if self.running else ["readonly", "!disabled"])
        out = self.var_out.get().strip()
        self.btn_open.state(["!disabled"] if out and os.path.isdir(out) else ["disabled"])
        if not self.running and not getattr(self, "_final", None):
            if total and c["skip"] and not self.var_force.get():
                self.lbl_status.configure(text=f"{c['skip']} images already have an SVG and EPS in the output folder and will be skipped. "
                                               "Tick Overwrite to trace them again.")
            elif total:
                self.lbl_status.configure(text="Ready. Press Trace or Ctrl+Enter.")
            else:
                self.lbl_status.configure(text="")

    def _force_changed(self, *_):
        self._final = None
        self.refresh()

    def _show_error(self, text):
        self.lbl_err.configure(text=text)
        self.lbl_err.grid()

    def _hide_error(self):
        self.lbl_err.grid_remove()

    # ------------------------------------------------------------------ preview
    def selected(self):
        s = self.tree.selection()
        return s[0] if s else None

    def _zoom_changed(self):
        has = self.zoom.size is not None
        self.lbl_zoom.configure(text=f"{self.zoom.zoom_percent()}%" if has else "")
        self.btn_zout.state(["!disabled"] if has and not self.zoom.fit else ["disabled"])
        self.btn_zin.state(["!disabled"] if has and self.zoom.scale < viewer.MAX_ZOOM - 1e-9 else ["disabled"])
        self.btn_zfit.state(["!disabled"] if has and not self.zoom.fit else ["disabled"])

    def show_preview(self):
        n = self.selected()
        has = bool(n and n in self.rows)
        for b in (self.btn_svg, self.btn_reveal):
            b.state(["!disabled"] if has and self._out_file(n, "svg") else ["disabled"])
        if not has:
            self._pv_name = None
            self.lbl_pv_name.configure(text="Preview")
            self.zoom.clear(src_msg="Select a file in the list to see the source and the trace.")
            self.lbl_pv_info.configure(text="")
            return
        row, res = self.rows[n], self.rows[n]["res"] or {}
        st = row["status"]
        self.lbl_pv_name.configure(text=n)
        if n != self._pv_name:  # another file: load its source and start from the fitted view
            self._pv_name = n
            self.zoom.set_source(os.path.join(self.var_in.get(), n))
        svg = self._out_file(n, "svg") if st in ("ok", "flag", "skip") else None
        if svg:
            self.zoom.load_trace(svg, self.events)
        elif st == "fail" and self._out_file(n, "svg"):
            self.zoom.set_trace_message("Re-trace failed. The SVG from the previous run is still there, unchanged.")
        else:
            self.zoom.set_trace_message({"wait": "Not traced yet.", "run": "Tracing…",
                                         "cancel": "Cancelled before it finished, no result.",
                                         "fail": "No result, see the reason below."}.get(st, ""))
        if st in ("ok", "flag"):
            mp_ = res["W"] * res["H"] / 1e6
            kb = f"{res['eps_bytes'] / 1024:,.0f}".replace(",", ".")
            info = (f"{res['W']} × {res['H']} px ({_num(mp_, 1)} MP)   ·   EPS {kb} KB   ·   {res['layers']} layers\n"
                    f"Diff {_num(res['score'])}   ·   detail {res.get('detail', DETAIL_CHOICES[0])}")
            if st == "flag":
                info += "\nDiff above 7: zoom into small details (eyes, thin lines, gradients) before uploading."
            self.lbl_pv_info.configure(text=info, foreground=MUTED if st == "ok" else WARN)
        elif st == "skip":
            self.lbl_pv_info.configure(text="Result from a previous run.", foreground=MUTED)
        elif st == "fail":
            self.lbl_pv_info.configure(text="Failed: " + res.get("error", "unknown"), foreground=ERROR)
        else:
            self.lbl_pv_info.configure(text="", foreground=MUTED)

    def _out_file(self, n, kind):
        out = self.var_out.get().strip()
        if not out or not n:
            return None
        svg, eps = engine.output_paths(out, n)
        p = svg if kind == "svg" else eps
        return p if os.path.isfile(p) else None

    def open_svg(self):
        p = self._out_file(self.selected(), "svg")
        if p:
            os.startfile(p)

    def reveal(self):
        p = self._out_file(self.selected(), "svg")
        if p:
            subprocess.Popen(["explorer", "/select,", p])

    def open_output(self):
        out = self.var_out.get().strip()
        if out and os.path.isdir(out):
            os.startfile(out)

    # ------------------------------------------------------------------ run
    def primary(self):
        if self._primary_is_retry:
            self.retry_failed()
        else:
            self.start()

    def retry_failed(self):
        """Trace the failed files again with the current settings; other rows keep their results."""
        if self.running:
            return
        failed = [n for n in self.order if self.rows[n]["status"] == "fail"]
        if failed:
            self.start(only=failed)

    def start(self, only=None):
        if self.running or (only is None and "disabled" in self.btn_start.state()):
            return
        self._hide_error()
        inp, out = self.var_in.get().strip().strip('"'), self.var_out.get().strip().strip('"')
        if not inp or not os.path.isdir(inp):
            return self._show_error("Choose an existing PNG folder first.")
        if not out:
            return self._show_error("Fill in the output folder first.")
        if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(inp)):
            return self._show_error("Use an output folder other than the PNG folder, so results do not mix with the sources.")
        if engine.ai_model_path() is None:
            return self._show_error("The AI model (flat3x.onnx) is missing. Reinstall kvtrace.")
        try:
            custom = self.var_detail.get() == "Custom"
            kv = custom_kv(self._custom_values(), self.var_kv.get()) if custom else engine.parse_kv(DETAIL_AI)
            refine = bool(self._custom_values().get("refine", True)) if custom else True
        except ValueError as e:
            return self._show_error(str(e))
        try:
            for sub in ("svg", "eps"):
                os.makedirs(os.path.join(out, sub), exist_ok=True)
            probe = os.path.join(out, "eps", ".kvtrace_write_test")
            open(probe, "w").close(); os.remove(probe)
        except OSError as e:
            return self._show_error(f"Cannot write to the output folder: {e.strerror or e}")
        if only is None:
            self.load_folder()
            force = bool(self.var_force.get())
            todo = [n for n in self.order if force or self.rows[n]["status"] != "skip"]
        else:
            todo = [n for n in only if os.path.isfile(os.path.join(inp, n))]
        if not todo:
            return
        self._save_settings()
        self.run_detail = self.var_detail.get()
        for n in todo:
            self.rows[n] = {"status": "wait", "res": None}
        self.refill_tree()
        self.running, self.stopping, self._final = True, False, None
        self.todo, self.done_n, self.durations = todo, 0, []
        self.t_start = time.time()
        self.progress.configure(maximum=len(todo), value=0)
        workers = max(1, min(int(self.var_workers.get()), len(todo)))
        self.workers = workers
        self.refresh()
        self.lbl_status.configure(text=f"Starting {workers} jobs…")
        # 2 logical CPUs stay free for the rest of the PC (the model and the refine use every thread they get)
        base = dict(input=inp, output=out, force=True, kv=kv, ink="auto",
                    ink_slack=1.01, bg_thresh=10, target_mp=16.0, warn_score=7.0,
                    ink_from_normal=False, ai=True, refine=refine,
                    ai_threads=max(1, max(1, (os.cpu_count() or 2) - 2) // workers))
        ctx = mp.get_context("spawn")
        self.pool = ctx.Pool(workers, initializer=_worker_init, maxtasksperchild=12)
        self.run_id = object()
        rid = self.run_id
        for n in todo:
            job = dict(base, name=n)
            self.pool.apply_async(engine.process, (job,),
                                  callback=lambda r, rid=rid: self.events.put(("done", rid, r)),
                                  error_callback=lambda e, n=n, rid=rid: self.events.put(
                                      ("done", rid, {"name": n, "status": "fail", "error": f"job stopped: {e}", "seconds": 0.0})))
        self.pool.close()
        self._mark_running()

    def _mark_running(self):
        """Rows that are probably being traced now: the first `workers` still waiting."""
        if not self.running:
            return
        busy = 0
        for n in self.todo:
            st = self.rows[n]["status"]
            if st == "run":
                busy += 1
        for n in self.todo:
            if busy >= self.workers:
                break
            if self.rows[n]["status"] == "wait":
                self.rows[n]["status"] = "run"; self.update_row(n); busy += 1

    def _poll(self):
        try:
            while True:
                kind, rid, r = self.events.get_nowait()
                if kind == "done" and rid is getattr(self, "run_id", None) and not self.stopping:
                    self._on_result(r)
                elif kind == "stopped":
                    self._finish(stopped=True)
                elif kind == "doc":
                    self.zoom.accept_trace(rid, r)
        except queue.Empty:
            pass
        if self.running and not self.stopping:
            self._status_line()
        self.root.after(150, self._poll)

    def _on_result(self, r):
        n = r["name"]
        st = r["status"]
        if st == "ok" and r.get("flag"):
            st = "flag"
        r["detail"] = self.run_detail
        self.rows[n] = {"status": st, "res": r}
        self.done_n += 1
        if r.get("seconds"):
            self.durations.append(r["seconds"])
        self.progress.configure(value=self.done_n)
        self.update_row(n)
        self.refresh()
        if self.selected() == n:
            self.show_preview()
        if self.done_n >= len(self.todo):
            self._finish()
        else:
            self._mark_running()

    def _status_line(self):
        el = time.time() - self.t_start
        left = len(self.todo) - self.done_n
        txt = f"{self.done_n} of {len(self.todo)} done   ·   running {_duration(el)}"
        if self.done_n:
            per = el / self.done_n  # wall time per finished file, already includes the parallelism
            txt += f"   ·   about {_duration(per * left)} left"
        self.lbl_status.configure(text=txt)

    def stop(self):
        if not self.running or self.stopping:
            return
        if not messagebox.askyesno("Stop tracing?", "Files being traced now will be cancelled. "
                                   "Finished files are kept.", parent=self.root):
            return
        self.stopping = True
        self.refresh()
        self.lbl_status.configure(text="Stopping…")
        pool, out = self.pool, self.var_out.get().strip()

        def kill():
            try:
                pool.terminate(); pool.join()
            finally:
                for sub in ("svg", "eps"):
                    d = os.path.join(out, sub)
                    if os.path.isdir(d):
                        for f in os.listdir(d):
                            if f.endswith(".part"):
                                try:
                                    os.remove(os.path.join(d, f))
                                except OSError:
                                    pass
                self.events.put(("stopped", None, None))
        threading.Thread(target=kill, daemon=True).start()

    def _finish(self, stopped=False):
        if not self.running:
            return
        el = time.time() - self.t_start
        if stopped:
            for n in self.todo:
                if self.rows[n]["status"] in ("wait", "run"):
                    # with Overwrite on, the previous SVG and EPS are still there (writes are atomic)
                    self.rows[n] = {"status": "skip" if self._out_file(n, "eps") and self._out_file(n, "svg") else "cancel",
                                    "res": None}
                    self.update_row(n)
        elif self.pool:
            self.pool.join()
        self.pool = None
        self.running = self.stopping = False
        c = {k: 0 for k in STATUS_TEXT}
        for n in self.todo:
            c[self.rows[n]["status"]] += 1
        ok = c["ok"] + c["flag"]
        if stopped:
            left = sum(1 for n in self.todo if self.rows[n]["status"] in ("skip", "cancel"))
            txt = f"Stopped after {_duration(el)}. {ok} done, {left} cancelled"
            txt += ". Earlier results are unchanged." if c["skip"] else "."
        else:
            txt = f"Finished in {_duration(el)}. {ok} traced"
            txt += f" ({c['flag']} to check visually)" if c["flag"] else ""
            txt += f", {c['fail']} failed." if c["fail"] else "."
        self._final = txt
        self.lbl_status.configure(text=txt)
        self.refresh()
        first = next((n for n in self.order if self.rows[n]["status"] in ("flag", "fail")), None)
        if first and self.tree.exists(first):
            self.tree.selection_set(first); self.tree.focus(first); self.tree.see(first)
        if self.args.report and not stopped:
            rep = dict(app=APP_VERSION, engine=engine.ENGINE_VERSION, workers=self.workers, wall_s=el, detail=self.run_detail,
                       files=[self.rows[n]["res"] for n in self.todo])
            with open(self.args.report, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
        if self.args.quit:
            self.root.after(500, self.root.destroy)

    def on_close(self):
        if self.running:
            if not messagebox.askyesno("Close kvtrace?", "Tracing is still running. Stop and close?", parent=self.root):
                return
            if self.pool:
                self.pool.terminate()
        self._save_settings()
        self.root.destroy()


def main():
    mp.freeze_support()
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--input"); ap.add_argument("--output"); ap.add_argument("--report")
    ap.add_argument("--start", action="store_true"); ap.add_argument("--quit", action="store_true")
    args, _ = ap.parse_known_args()
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    root = tk.Tk()
    root.title(f"{APP_NAME} {APP_VERSION}")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(1320, int(sw * 0.9)), min(860, int(sh * 0.88))
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
    root.minsize(1100, 660)
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
