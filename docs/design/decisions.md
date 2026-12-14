# Engineering Design Decisions

This page summarizes the core engineering and aerosol-jet process rules governing Tartnik's deterministic pipeline (`ajslice`).

| ID | Date | Rule & Rationale |
|---|---|---|
| **R-01** | 2026-10-23 | **AutoLISP (`.lsp`) is the sole print product.** Toolpaths move from `.lsp` → AutoCAD `APPLOAD` → VMTools → `.prg`. Optional `.dxf` exports exist only for archiving and never enter the fabrication route. |
| **R-02** | 2026-10-23 | **Never invent process parameters.** Critical angle (measured from the substrate, `90°` vertical), arc diameter, and layer height must be user-supplied or explicitly flagged with their preset/estimate provenance. |
| **R-03** | 2026-10-23 | **1 AutoCAD entity = 1 `.prg` feature.** Continuous paths emit single `LWPOLYLINE` entities with bulge arcs; pillars/struts emit single `350°` `Arc` entities rotating `90°` per layer so shutter gaps do not stack vertically. |
| **R-04** | 2026-10-23 | **Command name equals file stem.** AutoCAD executes `(defun c:<name>)`; illegal characters are rejected when `--name` is typed explicitly, and derived filenames are sanitized deterministically (e.g., `2D part.stl` → `M_2D_part`). |
| **R-05** | 2026-10-23 | **Estimate before heavy slices.** Above `3,000` layers or `120` s estimated slicing time, `slice` prints the estimate and stops with exit code `2` unless `--yes` is passed, preventing accidental multi-hour runs on unscaled millimeter CAD exports. |
| **R-06** | 2026-10-24 | **Cross-sections govern support, not routing order.** Changing infill start points or path ordering never triggers false `SUPPORT` failures when layer cross-sections match. |
| **R-07** | 2026-10-25 | **No removable supports exist in AJ300 printing.** Flat ceilings and bridges over open space fail immediately; angled builds are evaluated over a `2`–`5`-layer window against `layer_height / tan(critical_angle)`. |
| **R-08** | 2026-10-25 | **3D edge fillets `<= 2` arc diameters tall are squared off by default.** Prevents minor bottom/top CAD chamfers from triggering false base overhang failures (opt out with `--keep-fillets`). |
| **R-09** | 2026-10-26 | **Uniform XY/Z scaling by default; separate Z only on request.** Preserves 3D aspect ratios unless `--separate-height` is explicitly enabled for flat electrode patterns. |
| **R-10** | 2026-10-31 | **Design elements are preserved, not silently deleted.** The optimizer reshapes, supports, or thickens features rather than cutting them away unless `--allow-removal` is specified. |
| **R-11** | 2026-11-17 | **Deterministic core.** No wall-clock randomness in slicing or ranking; multi-worker parallel slicing produces outputs identical to serial execution. |
| **R-12** | 2026-12-03 | **Separate bodies are never closed across a gap.** Multi-material parts and print-in-place joints maintain intentional clearances and are never bridged by path-closing rules. |
| **R-13** | 2026-12-04 | **Pointed cavity roofs pass; flat roofs fail as bridges.** Enclosed hollows whose ceilings close inward within the critical angle print without solid infill. |
| **R-14** | 2026-12-04 | **Internal check errors fail loudly.** Any exception inside a printability check surfaces as an explicit `CHECK_ERROR` `FAIL` flag rather than passing silently. |
| **R-15** | 2026-12-13 | **Separate arc diameter from printed bead width.** `arc_diameter_um` (`--arc-diameter`) names the commanded toolpath drop circle, while `line_width_um` / `line_width_by_layers` represent the measured printed bead width at each layer count. |
| **R-16** | 2026-12-13 | **Bounded Echem cell domain & verified-only chemistry sets.** The 2D diffusion cut terminates at the last printed layer with zero-flux outer edges and hatched out-of-cell space; unchecked cathode chemistry sets (`NMC811`, `LCO`) are refused at runtime until verified. |
