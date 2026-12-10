# kvtrace

A Windows desktop app that traces flat raster artwork (PNG or JPG) into clean SVG and EPS.
You point it at a folder, it writes one SVG and one EPS per image, and it shows the source and
the trace side by side at high zoom so you can check the result before you use it.

It is built for flat vector-style illustrations on a white background, not photos. Each EPS is
scaled to about 16 megapixels (EPSF-3.0), which is the size most stock libraries accept.

![kvtrace window](docs/screenshot.png)

## Install

1. Download `kvtrace-2.0.0-setup.exe` from the [Releases](../../releases) page.
2. Run it. It installs per user, so it does not ask for administrator rights.

`flat3x.onnx` and ONNX Runtime are included in the installer—no Python, PyTorch, or manual file
copying is needed. The installer is not signed, so Windows SmartScreen shows a warning the first
time; choose **More info -> Run anyway** if you trust the download.

Requirements: 64-bit Windows 10 or 11. Peak RAM is ~286 MB for 1 job (~352 MB for 2 parallel
jobs), and the idle GUI uses ~70 MB.

## Using it

1. Pick the folder with your PNG or JPG files.
2. Pick an output folder (a different one, so results do not mix with the sources). Results go to
   `svg\` and `eps\` subfolders inside it.
3. Choose a detail mode (below) and press **Trace**.
4. Rows marked **Check visually** have a higher colour difference from the source. Select one and
   zoom into the small details (eyes, thin lines, gradients) in the preview before you use it.

The preview redraws the trace from its own vector paths on demand (via `resvg`) at every zoom
level up to `3200%` (nearest-neighbour source pixels on the left, live vector render of the active
viewport on the right), so what you see is the geometry that is actually in the file. The source
and the trace pan and zoom together.

Keyboard: `Ctrl+O` pick folder, `Ctrl+Enter` or `F5` start, `Ctrl+R` retry failed, `Esc` stop,
`Enter` or double-click a row to open its SVG. In the preview: scroll to zoom, drag to pan,
double-click to fit.

## Detail modes

**Clean + AI** (default). A small neural network (a U-Net, run via ONNX Runtime CPU with zero-seam
tiling) redraws the image as a flat colour map with no anti-aliasing. kvtrace traces that map,
then a pure-Rust analytic curve refiner (exact gradients with 2-phase Adam) refits every curve so
the rendered shapes match the map while keeping pure-white pixels white. The result has little
halo on white backgrounds and few curve nodes.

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
| Refit curves to the AI map | The slow last step. Turning it off is faster, with rougher edges and more halo. |

The **Extra options** box takes any tracer option as `name=value`, comma-separated (for example
`n_colors=48`). Leave it empty unless you know the option names.

## Performance

Clean + AI runs on the CPU at Below Normal process priority, taking ~27 seconds per 1376x768
image with 2 parallel jobs (~286 MB Peak RAM for 1 job and ~352 MB across 2 shared-memory `rayon`
workers, down from ~5.5 GB in v1.0.0; idle GUI ~70 MB). The app picks a default worker count
from your CPU cores and available RAM while leaving two logical CPUs free for the rest of the
machine. Lower **Parallel jobs** if you want the machine more responsive while it runs, or raise
it to finish batches sooner.

## Command line

The same `kvtrace.exe` handles both the desktop GUI and unattended command-line runs:

```
kvtrace.exe --input <png dir> --output <out dir> --start --report result.json --quit
```

Useful flags: `--workers <N>`, `--force`, `--no-refit`, `--kv <a=1,b=0.5>`, and `--report`
(writes per-file status, size, score, and timing as JSON).

## Build from source

You need the Rust toolchain (`cargo`, 64-bit Windows MSVC), `onnxruntime.dll`, and `flat3x.onnx`.

1. Download `flat3x.onnx` (and `onnxruntime.dll` if not already on your system) from the
   [Releases](../../releases) page and place `flat3x.onnx` at `models\flat3x.onnx` (and
   `onnxruntime.dll` in the project root, or set `ORT_DYLIB_PATH`).
2. Run from source: `cargo run --release -p kvtrace-gui`
3. Stage the portable folder: `powershell -ExecutionPolicy Bypass -File build.ps1`
   (output in `dist\kvtrace`).
4. Build the installer (needs [Inno Setup 6](https://jrsoftware.org/isdl.php) on PATH or in the
   default per-user location): `powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1`
   (output in `dist\installer`).

## Layout

```
kvtrace-core\  tracing pipeline, ONNX tiling, analytic curve refiner, SVG/EPS export, rayon batch
kvtrace-gui\   unified desktop app (eframe/egui + resvg viewer) and CLI entry point (kvtrace.exe)
kvtrace-cli\   standalone headless CLI and parity test runner
installer\     Inno Setup script and build script
build.ps1      release build and staging script
```

## License

Code is under the [MIT License](LICENSE). The `flat3x.onnx` model is distributed only in the
release downloads, not in this repository.

The earlier Python/PyTorch implementation is archived on the `v1-python` branch and in release
`v1.0.0`.
