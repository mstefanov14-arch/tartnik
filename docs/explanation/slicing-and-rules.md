# Slicing and Fabrication Rules

Tartnik converts 3D geometry into aerosol-jet toolpaths while treating physical printability as a primary engineering check across every layer.

## 1. Pipeline Stages and 1-to-1 Entity Mapping

The shared pipeline (`ajslice.pipeline`) executes in fixed order:
`load -> repair -> scale/center -> slice -> classify -> run_all_checks -> SUPPORT -> mesh overhang + lean -> BuildPlan -> emit_lisp`.

In the Optomec AJ300 + AutoCAD/VMTools workflow, **one AutoCAD entity equals one `.prg` feature** (one full shutter open/close cycle):
- **Continuous walls, outlines, and spiral/raster fills** are emitted as single `LWPOLYLINE` entities (using AutoCAD bulge values `tan(theta / 4)` for circular outlines and semicircular wavy-wall arcs).
- **Thin struts and pillars** (`<= pillar_max_diam_um`, defaulting to `4 * arc_diameter_um`) are classified as `Column` objects and emitted as one `350°` `Arc` per layer centered on the slice centroid, rotating its `10°` shutter gap by `90°` per layer so shutter endpoints do not stack vertically.
- **Large `.lsp` splitting:** AutoCAD rejects single command functions exceeding its call limit (`65536` word error). When a command exceeds `6,000` calls, `emit_lisp` splits it into sequential helper functions (`<name>-part-001`, `<name>-part-002`, ...) invoked in order by `(defun c:<name> ...)`.

## 2. Core Printability Rules

| Check | Flag Code | Physical Rule |
|---|---|---|
| **Global mesh overhang** | `OVERHANG` | Computes downward-facing triangle surface area steeper than `critical_angle_deg` from the substrate (`surface_fail_fraction` default `0.01`). |
| **Per-layer cross-section support** | `SUPPORT` | Compares layer `k`'s printed section against layer `k - 1` (`allowed_step = layer_height / tan(critical_angle)`). Flat unsupported stretches (`>= 3×` allowed step or past calibrated `flat_ledge_um`), floating regions, and flat bridges (open-space ceilings or flat roofs of sealed hollows) fail immediately. Angled walls are evaluated over a `2`–`5`-layer window (`ANGLE_WINDOW_LAYERS = 5`); one-layer juts within the warning band emit a `WARN`. |
| **Hollow cavity closings** | `SUPPORT` | Enclosed hollows whose ceilings close inward layer by layer within `critical_angle_deg` (pointed vaults, gables, teardrops) pass; flat stretches fail as bridges and name whether the ceiling is over open space or inside a sealed hollow. |
| **Column lean & step** | `ANGLE`, `STEP` | Tracks pillar/strut centroids layer-to-layer. Columns leaning shallower than `critical_angle_deg` emit `WARN` up to `3×` the allowed step when the `2`–`5`-layer window stays within critical angle, and `FAIL` beyond. If a calibrated preset defines `max_lean_step_um`, exceeding it triggers `STEP` `FAIL`. |
| **Feature & gap clearance** | `CLEARANCE`, `CONVERGE`, `GAP` | Measures edge-to-edge bead spacing between separate pillars and paths (growing with stack height when `line_width_by_layers` and `clearance_layers` are present), and flags converging leaning columns. Separate bodies across intentional gaps are never bridged. |
| **Sub-trace contours** | `SUBTRACE`, `WIDENED`, `DROPPED` | Contours narrower than `min_trace_um` are printed as one centerline trace (`--thin widen`, default) or dropped and counted (`--thin drop`). |
| **Growth rate matching** | `GROWTH` | When a calibrated preset defines per-type rates (`pillar_drop_um`, `path_layer_um`, `fill_layer_um`), `--growth auto` inserts or omits per-layer passes so features reach the target Z height together. |
| **Short-stroke cones** | `SHORT` | One-trace strokes shorter than `3×` bead width (or fitted coupon threshold) over `10+` consecutive layers emit a `WARN` (`--no-short-stroke-check` to disable). |
| **Check integrity** | `CHECK_ERROR` | Any unexpected exception inside a rule check or growth matching records an explicit `FAIL` rather than letting a layer look printable. |

## 3. Centralized Assumptions Register

Threshold choices not supplied directly by the user or a calibration sheet (such as `ANGLE_WINDOW_LAYERS`, `FLAT_STEP_ALLOWED`, and `OVERLAP_MIN`) are registered in `ajslice/assumptions.py` alongside their units, affected decisions, and calibration path. See [Assumptions Register](../reference/assumptions.md) for the complete table.
