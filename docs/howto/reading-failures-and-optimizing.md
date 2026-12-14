# How-To: Reading Failures and Optimizing Parts

## 1. Inspect Why a Layer Fails

When `ajslice slice` exits with code `1`, the `.lsp` files are still written, and `<name>_summary.json` (with `--summary-json`) records `layer_status_counts`, `failure_ranges`, and `worst_flags` (with global layer index `k`, XY coordinates in µm, feature IDs, and severity).

Inspect flagged layers in plain English with `ajslice explain`:

```bash
# Default: explain the first layer of up to 10 failure/warning ranges
ajslice explain part.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --height 500 --max 5

# Target a specific layer or slice range (e.g. layers 30 through 36)
ajslice explain part.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --height 500 --k 30-36
```

Add `--json` (and optionally `--geometry` for polygon coordinates) for machine-readable `OverhangSpot` and `LayerExplain` records. For quick single-line or per-layer bead diagnostics without writing `.lsp` files, use `ajslice review` or `ajslice coverage`.

![Overhang failure comparison between a failing 30-degree strut and a passing 60-degree strut relative to a 40-degree critical angle](../assets/failure_explained_overhang.png)

In the desktop application, **Watch it print** (`P`) animates deposition layer by layer in print order so you can visually trace where overhangs, narrow gaps, or shutter rotations occur:

![Layer-by-layer deposition playback animation](../assets/watch_it_print_demo.gif)

## 2. Printability Flag Codes

| Code | Severity | Meaning |
|---|---|---|
| `OVERHANG` | `WARN` | Downward-facing mesh surface area steeper than `critical_angle_deg` (`surface_fail_fraction` default `0.01`). |
| `SUPPORT` | `FAIL` / `WARN` | Layer `k` protrudes beyond layer `k - 1` plus the allowed step. Flat overhangs, floating regions, and unsupported flat **bridges** (open-space ceilings or sealed hollow roofs) fail immediately; angled walls fail over a `2`–`5`-layer window; one-layer juts within `flat_ledge_um` (or `< 3×` allowed step) warn. |
| `ANGLE` | `FAIL` / `WARN` | Pillar/strut column leans shallower than `critical_angle_deg` (`WARN` within `3×` allowed step when the `2`–`5`-layer window stays within angle; `FAIL` beyond). |
| `STEP` | `FAIL` | Column per-drop lateral step exceeds `max_lean_step_um` (only when defined by a calibrated preset from `calibrate-fit`). |
| `CLEARANCE` | `WARN` | Two separate features (pillar-pillar, pillar-path, or path-path) sit closer edge-to-edge than `clearance_um` (or height-grown `clearance_at_um`). |
| `CONVERGE` | `WARN` / `INFO` | Leaning columns approaching each other below `clearance_um` (`WARN`), or starting closer than `leaning_clearance_um` (`INFO`). |
| `GAP` | `WARN` / `INFO` | Consecutive layers closing or narrowing the same gap fold into one warning naming the layer run. |
| `SHORT` | `WARN` | Single-trace stroke shorter than 3 bead widths (or fitted coupon threshold) printed for 10+ consecutive layers, warning that it builds as a cone (`--no-short-stroke-check` disables). |
| `SUBTRACE` | `WARN` | Contours narrower than `min_trace_um` were dropped (`--thin drop`). |
| `WIDENED` | `INFO` | Contours narrower than `min_trace_um` were widened to one trace along their centerline (`--thin widen`, default). |
| `DROPPED` | `WARN` | Individual sub-trace polygons removed from a layer under `--thin drop`. |
| `OVERLAP` | `WARN` | Layer-to-layer overlap of a column drop falls below `50 %`. |
| `DRIFT` | `INFO` | Total base-to-tip XY drift reported for a leaning column. |
| `SHUTTER` | `WARN` | Non-standard arc sweep (`!= 350°`) or per-layer arc rotation (`!= 90°`). |
| `DEPOSIT_SUPPORT` | `WARN` | Opt-in (`--deposit-support`): printed bead or drop starts over empty space below. |
| `CHECK_ERROR` | `FAIL` | Internal exception inside a printability check—indicates a software defect rather than a passing layer. |

## 3. Redesign Unprintable Parts (`optimize`)

Because aerosol-jet printing has **no removable sacrificial supports**, any support material deposited stays permanently in the printed part. `ajslice optimize` searches for permanent, printable redesigns under two mutually distinct intents:

- `--intent preserve`: preserves design elements—holes, hollow cavities (using pointed critical-angle roofs), articulated links (pins, slotted loops, flat slotted rings), and overall silhouette—while adding sloped supports or thickening thin traces.
- `--intent solid`: maximizes infill and solid volume (for example, dense architected battery electrodes).

```bash
ajslice optimize part.stl --intent preserve --height 500 --max-width 8000 --out out/opt_preserve
```

Key `ajslice optimize` options:
- `--preset {300,300-LFP,150}` (default `300-LFP`), plus optional `--crit`, `--layer`, `--droplet` overrides.
- `--candidates N`: write `1`–`3` top-ranked candidates (default `3`).
- `--infill CELL:DENSITY`: also generate a candidate filled with an internal lattice inside a 2-line skin (e.g., `node:15`; cells `node`, `diamond`, `x`, density in `%`).
- `--allow-removal`: allow candidates that trim unbuildable features (disabled by default to preserve design details).
- `--budget {time,work}`: `time` (CPU seconds, default) or `work` (machine-independent deterministic operation counts). Pass `--no-time-limit` to lift per-chain time budgets.
- `--write-as-scored`: write each candidate to `<out>/scored_so_far/` immediately after scoring (removed on clean completion; useful on unstable hosts). Pressing `Ctrl+C` once stops early and writes all candidates scored so far with `"stopped_early": true` in `optimize_summary.json`.
- `--deposit-support`: include deposited-bead overhang warnings in `optimize_summary.json`.

Every ranked candidate achieves `0 FAIL` layers where feasible and is written into its own subfolder with `.lsp`, redesigned `.stl`, and `optimize_summary.json`. The source STL is never modified.

![Tartnik articulated manta ray optimization and physical print validation comparing original, split-body jointed, and full-dense solid toolpaths against Keyence VR optical microscopy and heightmap of the physical silver AJ300 print](../assets/manta_optimization_and_print.png)

### Interactive AutoLISP (`.lsp`) Layer Sweep

Drag the slider or press **Play** to scrub through the actual `.lsp` slices (`OUTLINE`, `FILL`, `PATH`, and `Arc` entities) from substrate (`0 %`) to peak (`100 %`) across all three variants (<a href="../_static/manta_layer_sweep.html" target="_blank" rel="noopener">open full-screen</a>):

<iframe src="../_static/manta_layer_sweep.html" title="Interactive Tartnik AutoLISP layer sweep viewer" style="width:100%; height:540px; border:1px solid #252B37; border-radius:8px; background:#0F1115;" loading="lazy"></iframe>

For 1.9.0's thin-bar pattern recognition (*Thickened bars*, *Solid shape*, *Coarser pattern*), *What Tartnik found*, and element-loss controls, see [How-To: Design Adaptation](design-adaptation.md).
