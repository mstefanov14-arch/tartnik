# Validation and Verification

Every quantity in Tartnik carries an explicit source category: **set by user** (explicit CLI/UI parameters), **measured** (laboratory coupon metrology), or **estimated by Tartnik** (geometric slice counts, path-length timings, or rule predictions).

## 1. Automated Software Verification

Tartnik's deterministic core is verified across `209` test files (`4,372` collected tests total, including `1,143` fast-tier tests marked `tier0`):

- **Fast CI tier (`pytest -m tier0`):** runs on Linux (`Python 3.10` and `3.13`) on every push and pull request with headless Qt, covering mesh slicing, AutoLISP syntax and command-name sanitization, banded Z-raise continuity, calibration fitting, multi-material segment/body scheduling, linked-part joint generation, and parallel-vs-serial equivalence.
- **Worked synthetic benchmarks (estimated by Tartnik):**
  - `examples/01_generate_wavy_electrode.py`: generates `WavyWall_4mm_x20` (`29` paths/layer, `20` passes, `580` predicted `.prg` features, `0 FAIL`).
  - `examples/02_slice_synthetic_lattice.py`: slices a program-made synthetic cylinder (`60` µm diameter, `160` µm tall, `2` µm layers, `80` layers) into `.lsp` with per-layer statuses and provenance JSON.
  - `examples/03_calibration_coupon.py`: generates `Calibration_Coupon` (`64` coupon features, `112` measurement CSV rows, `2,292` predicted `.prg` features).
  - `docs/assets/make_worked_example_fig.py`: slices tilted synthetic struts (`50` µm diameter, `160` µm tall, `2` µm layers, `40°` critical angle): `30°` strut reports `79 FAIL`, `1 WARN`, `0 OK/INFO`; `60°` strut reports `80 OK/INFO`, `0 WARN`, `0 FAIL`.
- **`.prg` entity-count verification:** `ajslice prg-check` parses VMTools `.prg` exports and verifies 1-to-1 correspondence against predicted AutoCAD `LWPOLYLINE` and `Arc` features.

## 2. Measured Preset Provenance (`300-NMC`)

The `300-NMC` entry in `ajslice/config/nozzles.json` records measurements from Panat Lab `2026-10-28` NMC calibration coupon optical and Keyence images (`0.25` mm/s scan speed, `2.5` focus ratio):

- **Layer and drop growth (measured):** `pillar_drop_um = 3.59` µm (`P100` `350`–`368` µm over `100` drops); `path_layer_um = 2.74` µm (`W50` `130`–`141` µm over `50` layers); `fill_layer_um = 1.35` µm (`D4`/`D8`).
- **Bead width & clearance (measured):** 1-layer `line_width_um = 56.3` µm; `line_width_by_layers` up to `162.0` µm at `50` layers (optical width including overspray); `10`-layer open gap `clearance_um = 75.0` µm (`30`/`45` µm merged, `60` µm bridged, `75`–`120` µm open).
- **Critical angle & lean step (measured):** `critical_angle_deg = 69.1°` (`A60` stood; `A50` split at `63°`–`67°`) and `max_lean_step_um = 1.155` µm per drop.
- **Measurement caveats:** `300-NMC` notes document `+3`–`20 %` possible viewing-angle uncertainty on optical side-view heights, `droplet_um = 30.0` µm carried from the `300` preset (not refitted), and `300-LFP` borrowing width and clearance tables from `300-NMC` while keeping `critical_angle_deg = 55.0°` and `layer_height_um = 2.0` µm as user estimates.

## 3. Physical Print Validation Scope

To validate end-to-end toolpath fidelity from `.lsp` generation through AutoCAD/VMTools `.prg` export and Optomec AJ300 deposition, the optimized full-dense manta ray (`3.04 × 2.82` mm design target, `185` layers, `1,170` features, `0 FAIL`) was physically printed and characterized via Keyence VR optical microscopy and 3D optical profilometry (`VR-20261118`):

- **Measured footprint:** `~3.12 × 2.91` mm (consistent with the `3.04 × 2.82` mm design target plus `~55` µm deposited bead width).
- **Measured topography:** continuous sculpted dorsal dome, wings, cephalic fins, and tail with `~0.19` mm measured peak height.

![Tartnik articulated manta ray optimization and physical print validation comparing original, split-body jointed, and full-dense solid toolpaths against Keyence VR optical microscopy and heightmap of the physical silver AJ300 print](assets/manta_optimization_and_print.png)

Reproducible software benchmarks and public community print-report instructions are tracked in [`RESEARCH_USE.md`](RESEARCH_USE.md). Only measurements and micrographs explicitly cleared for public release are published here.
