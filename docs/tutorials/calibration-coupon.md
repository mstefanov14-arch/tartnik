# Tutorial: Calibration Coupon to Custom Preset

Aerosol-jet bead width, layer height, edge-to-edge clearance, and critical build angle vary strongly with ink rheology, sheath/atomizer gas flows, stage speed, and nozzle diameter. Tartnik provides a single-print calibration workflow (`gen coupon`, `calibrate-images`, and `calibrate-fit`) to measure your ink and build a reusable JSON preset.

## 1. Generate the Calibration Coupon

Generate the coupon `.lsp`, blank CSV measurement sheet, and labeled feature map:

```bash
ajslice gen coupon --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --out out/coupon
```

You can also run the standalone example script `python examples/03_calibration_coupon.py`.

Tartnik writes into `out/coupon/`:
- `Calibration_Coupon.lsp` — AutoLISP script (`2,292` predicted `.prg` features across `64` coupon features).
- `Calibration_Coupon_measurements.csv` — Measurement sheet (`112` rows) with `feature_id`, `group`, `n_layers`, `design`, `measure`, `unit`, blank `measured`, and `notes`.
- `Calibration_Coupon_map.png` — Labeled spatial map showing where each feature sits on the substrate.
- `Calibration_Coupon.provenance.json` and `Calibration_Coupon.print_record.json`.

### Coupon Feature Groups

| Prefix | Group | Purpose |
|---|---|---|
| `L` | Line-width lines | `3` single-layer `1.5` mm straight lines → `line_width_um` |
| `W` | Wall height ladder | Single-trace walls (`10` / `25` / `50` / `100` layers) → `path_layer_um` |
| `P` | Pillar drop ladder | Single pillars (`25` / `50` / `100` / `200` drops) → `pillar_drop_um` |
| `D` | Pad ladder | `0.4` mm spiral pads (`4` / `8` / `16` layers) → `fill_layer_um` |
| `Q` | Pad pitch row | `0.4` mm pads at `40`–`100` µm pitch (`1` and `4` layers) → `pad_pitch_um` / `pad_pitch_by_layers` |
| `G` | Gap comb | `10`-layer line pairs (`30`–`120` µm designed gaps) → `clearance_um` |
| `A` | Angle sweep | Leaning `100`-layer pillars (`80°`–`30°`) → `critical_angle_deg` and `max_lean_step_um` |
| `S` | Stepped wall ladder | Stepped `10` / `25` / `50`-layer wall → `line_width_by_layers` |
| `T` | Tall gap comb | `50`-layer line pairs (`1×`–`2.5×` base clearance) → tall `clearance_um` / `clearance_layers` |
| `R` | Arc stroke row | `25`-drop pillars sweeping `ArcR` (`0.5×`–`1.5×` arc diameter) → `arc_stroke_um` |
| `E` | Ledges | Wall (`E…w`) and pillar (`E…p`) one-layer juts → `flat_ledge_um` |
| `M` | Orientation mark | Lower-left L-mark for locating feature `1` under a microscope |

## 2. Print, Verify `.prg`, and Measure

1. Load `Calibration_Coupon.lsp` in a clean AutoCAD drawing (`APPLOAD` -> `Calibration_Coupon`), export `Calibration_Coupon.prg` via **VMTools**, and check the feature count:

   ```bash
   ajslice prg-check out/coupon/Calibration_Coupon.prg --expect 2292
   ```

2. Print the coupon on the Optomec AJ300 and measure heights, widths, open gaps, and standing angles via optical microscopy, Keyence profilometry, or SEM.
3. Fill the `measured` column in `Calibration_Coupon_measurements.csv` (leave unmeasured rows blank—never enter estimated filler values).
   - Alternatively, extract measurements automatically from Keyence/optical images:

     ```bash
     ajslice calibrate-images --one coupon_height_map.png --z-range 0,400 --out out/coupon_img
     ```

## 3. Fit and Activate Your Custom Preset

Run `calibrate-fit` to compute least-squares layer rates, open clearances, width tables, and critical angle from your filled CSV:

```bash
ajslice calibrate-fit out/coupon/Calibration_Coupon_measurements.csv \
  --base 300 --id 300-MYINK --ink MYINK --out my_nozzles.json
```

Use `--layer-from {pillars,walls,pads}` (default `pillars`) to choose which structure sets `layer_height_um`; the other two are stored as `path_layer_um` and `fill_layer_um`.

Point Tartnik to your custom table via the `AJSLICE_NOZZLES` environment variable:

```bash
# Linux / macOS
export AJSLICE_NOZZLES="$(pwd)/my_nozzles.json"
ajslice slice part.stl --nozzle 300-MYINK --height 500 --out out/part
```

```powershell
# Windows PowerShell
$env:AJSLICE_NOZZLES = "$PWD\my_nozzles.json"
ajslice slice part.stl --nozzle 300-MYINK --height 500 --out out\part
```

Every `.lsp` header and summary JSON written with `300-MYINK` records the coupon provenance on every measured field.

> **Print-in-place joints:** If you also need calibrated clearances, arch spans, and pin-hinge fits for articulated assemblies, run `ajslice gen joint-coupon` and fit the resulting sheet with `ajslice gen joint-coupon --fit <sheet.csv> --out my_nozzles.json`.

> **Coupon revision 2 (opt-in):** Pass `--revision 2` to `ajslice gen coupon` (or choose *Coupon revision 2* on the desktop Calibration page) to include the short-stroke cone ladder (`C`), deeper faint rows, and per-row vertical references for lean-step sweeps (`X`). Revision 1 remains the default.
