# kvtrace

A Windows desktop app that traces flat raster artwork (PNG or JPG) into clean SVG and EPS.
You point it at a folder, it writes one SVG and one EPS per image, and it shows the source and
the trace side by side at high zoom so you can check the result before you use it.

It is built for flat vector-style illustrations on a white background, not photos. Each EPS is
scaled to about 16 megapixels (EPSF-3.0), which is the size most stock libraries accept.

![kvtrace window](docs/screenshot.png)

## Install

1. Download `kvtrace-1.0.0-setup.exe` from the [Releases](../../releases) page.
2. Run it. It installs per user, so it does not ask for administrator rights.
3. Download `flat3x.onnx` from the same release and copy it into the install folder under
   `_internal\models\`. The tracer needs this model; without it the app will not start a run.

The installer is not signed, so Windows SmartScreen shows a warning the first time. Choose
**More info -> Run anyway** if you trust the download.

Requirements: 64-bit Windows 10 or 11. A run uses up to about 3.5 GB of RAM per parallel job and
all available CPU, so it is noticeably heavy; see [Performance](#performance).

## Using it

1. Pick the folder with your PNG or JPG files.
2. Pick an output folder (a different one, so results do not mix with the sources). Results go to
   `svg\` and `eps\` subfolders inside it.
3. Choose a detail mode (below) and press **Trace**.
4. Rows marked **Check visually** have a higher colour difference from the source. Select one and
   zoom into the small details (eyes, thin lines, gradients) in the preview before you use it.

The preview redraws the trace from its own vector paths at every zoom level, so what you see is
the geometry that is actually in the file, not a cached bitmap. The source and the trace pan and
zoom together.

Keyboard: `Ctrl+O` pick folder, `Ctrl+Enter` or `F5` start, `Ctrl+R` retry failed, `Esc` stop,
`Enter` or double-click a row to open its SVG. In the preview: scroll to zoom, drag to pan,
double-click to fit.

## Detail modes

**Clean + AI** (default). A small neural network (a U-Net, run on the CPU) redraws the image as a
flat colour map with no anti-aliasing. kvtrace traces that map, then a differentiable rasteriser
refits every curve so the rendered shapes match the map, keeping pure-white pixels white. The
result has little halo on white backgrounds and few curve nodes. It is the slow mode.

**Custom**. The same pipeline with the settings exposed. Each field shows what it does:

| Setting | What it does |
| --- | --- |
| Curve tolerance | Lower follows the shape more closely but adds nodes and file size. |
| Remove specks under (px) | Tiny regions smaller than this are merged into their surroundings. |
| Halo cleanup | Strength of the pale-rim cleanup where artwork meets white. 0 turns it off. |
| Near white becomes white | Off-white within this distance of pure white is snapped to white. |
| Straighten edges | Nearly straight edges become straight lines, for fewer nodes. |
| Snap small shapes | Small dots, squares and seeds are drawn as clean ellipses or polygons. |
| Fill pinholes | Closes pin-sized holes inside shapes. |
| Refit curves to the AI map | The slow last step. Turning it off is about twice as fast, with rougher edges and more halo. |

The **Extra options** box takes any tracer option as `name=value`, comma-separated (for example
`n_colors=48`). Leave it empty unless you know the option names.

## Performance

Clean + AI runs on the CPU and takes roughly a minute per 1376x768 image, using up to about 3.5 GB
of RAM per parallel job. The app defaults the number of parallel jobs to fit your RAM and leaves
two logical CPUs free for the rest of the machine. Lower **Parallel jobs** if you want the machine
more responsive while it runs; raise it if you have RAM to spare and want the batch done sooner.

## Command line

For unattended runs (all flags optional):

```
kvtrace.exe --input <png dir> --output <out dir> --start --report result.json --quit
```

`--report` writes per-file results (status, size, timing) as JSON.

## Build from source

You need the model file and Python 3.14 (64-bit).

1. Put `flat3x.onnx` (from the release) at `ml\flat3x.onnx`.
2. Create a virtual environment and install the dependencies:

   ```
   py -3.14 -m venv .venv
   .venv\Scripts\pip install numpy scipy opencv-python scikit-image pillow onnxruntime torch vtracer pyinstaller
   ```

3. Run it from source: `.venv\Scripts\python src\app.py`
4. Build the one-folder exe: `powershell -ExecutionPolicy Bypass -File build.ps1`
   (output in `dist\kvtrace`).
5. Build the installer (needs [Inno Setup 6](https://jrsoftware.org/isdl.php) on PATH or in the
   default per-user location): `powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1`
   (output in `dist\installer`).

Tested with numpy 2.5, scipy 1.18, opencv 5.1, scikit-image 0.26, Pillow 13, onnxruntime 1.32,
torch 2.14 (CPU). `kvtrace.spec` is generated by `build.ps1` and is not committed.

## Layout

```
src\app.py        tkinter UI
src\engine.py     per-file trace job
src\kvtrace.py    the tracer
src\vectorize.py  SVG + EPS writer, and a command-line entry point
src\refine.py     the differentiable curve refiner used by Clean + AI
src\viewer.py     the zoom-and-compare preview
installer\        Inno Setup script and build script
build.ps1         PyInstaller build
```

## License

Code is under the [MIT License](LICENSE). The `flat3x.onnx` model is distributed only in the
release downloads, not in this repository.
