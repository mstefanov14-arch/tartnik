# Tutorial: Your First `.lsp` Print File

This tutorial walks through generating a `4` mm wavy-wall circular electrode `.lsp` file with zero external input meshes, inspecting its generated summary and contact sheet, and converting it to a `.prg` machine file in AutoCAD + VMTools.

## 1. Prerequisites

Install Tartnik in a **Python 3.10+** virtual environment:

```bash
pip install .
# Or include the PySide6 desktop GUI:
pip install ".[gui]"
```

Confirm the CLI is available:

```bash
ajslice --help
```

## 2. Generate a Parametric Wavy-Wall Electrode

Always supply your three core process parameters explicitly:
- **Arc diameter** (`--arc-diameter`, µm)
- **Layer height** (`--layer` or `--dz`, µm — always flagged as a user estimate until measured)
- **Critical angle** (`--crit`, degrees measured **from the horizontal substrate**, where `90°` is vertical)

Run `ajslice gen wavy`:

```bash
ajslice gen wavy --dia 4 --passes 20 --arc-diameter 30 --layer 2 --crit 40 --summary-json --sheet --out out/wavy
```

You can also generate the exact same plan from Python using `examples/01_generate_wavy_electrode.py` (which uses `wavy_wall()` and `emit_lisp()`):

```bash
python examples/01_generate_wavy_electrode.py
```

Tartnik validates all inputs before writing and emits:
- `out/wavy/WavyWall_4mm_x20.lsp` — AutoLISP script defining `(defun c:WavyWall_4mm_x20 ...)`, containing `29` continuous `LWPOLYLINE` paths per layer across `20` passes (`580` predicted `.prg` features).
- `out/wavy/WavyWall_4mm_x20_summary.json` — Layer counts, predicted feature counts, printability flag counts (`0 FAIL`), and estimated deposition time.
- `out/wavy/WavyWall_4mm_x20_preview.png` — A 12-panel contact sheet of the planned toolpaths.
- `out/wavy/WavyWall_4mm_x20.provenance.json` — Exact CLI command, package version, and output checksums.
- `out/wavy/WavyWall_4mm_x20.print_record.json` — Pending print record ready for `ajslice records log` or the desktop app's *Log this print…* workflow.

![Worked example of a 4 mm wavy-wall electrode showing 2D toolpaths, 55 um bead traces, and 20-pass 3D build-up](../assets/worked_example_wavy_wall.png)

## 3. Convert `.lsp` to `.prg` in AutoCAD + VMTools

Tartnik produces `.lsp` files; Autodesk AutoCAD and the VMTools extension perform the proprietary conversion to `.prg`:

1. Open Autodesk **AutoCAD** in a clean, empty drawing.
2. Run `APPLOAD`, select `out/wavy/WavyWall_4mm_x20.lsp`, and load it.
3. Type `WavyWall_4mm_x20` at the AutoCAD command prompt and press **Enter** to draw all entities.
4. Run the **VMTools extension** inside AutoCAD to export `WavyWall_4mm_x20.prg`.
5. Verify that VMTools exported the exact predicted number of features (`580`):

```bash
ajslice prg-check out/wavy/WavyWall_4mm_x20.prg --expect 580
```

> **Calibration square note:** If you generated a print with `--cal-box`, the 10 mm calibration square itself prints as one extra feature (its text label does not print). Pass `--cal-box-kept` to `ajslice prg-check` so it expects `580 + 1 = 581` features.

If `prg-check` exits with code `1` (`MISMATCH`), do **not** run the `.prg` on the Optomec AJ300—inspect the AutoCAD drawing for extra, duplicated, or missing entities and re-export from a clean drawing.
