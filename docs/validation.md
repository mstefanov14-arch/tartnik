# Validation and Verification

Every quantity in Tartnik carries an explicit source category: **set by user** (explicit CLI/UI parameters), **measured** (laboratory coupon metrology), or **estimated by Tartnik** (geometric slice counts, path-length timings, or rule predictions).

## 1. Automated Software Verification

Tartnik's deterministic core (`v1.9.0`) is verified across `261` test files (`4,853` collected tests total, including `1,433` fast-tier tests marked `tier0`):

- **Fast CI tier (`pytest -m tier0`):** runs on Linux (`Python 3.10` and `3.13`) on every push and pull request with headless Qt, covering mesh slicing, AutoLISP syntax and command-name sanitization, banded Z-raise continuity, calibration fitting, multi-material segment/body scheduling, linked-part joint generation, and parallel-vs-serial equivalence.
- **Worked synthetic benchmarks (estimated by Tartnik):**
  - `examples/01_generate_wavy_electrode.py`: generates `WavyWall_4mm_x20` (`29` paths/layer, `20` passes, `580` predicted `.prg` features, `0 FAIL`).
  - `examples/02_slice_synthetic_lattice.py`: slices a program-made synthetic cylinder (`60` µm diameter, `160` µm tall, `2` µm layers, `80` layers) into `.lsp` with per-layer statuses and provenance JSON.
  - `examples/03_calibration_coupon.py`: generates `Calibration_Coupon` (`64` coupon features, `112` measurement CSV rows, `2,292` predicted `.prg` features).
  - `docs/assets/make_worked_example_fig.py`: slices tilted synthetic struts (`50` µm diameter, `160` µm tall, `2` µm layers, `40°` critical angle): `30°` strut reports `79 FAIL`, `1 WARN`, `0 OK/INFO`; `60°` strut reports `80 OK/INFO`, `0 WARN`, `0 FAIL`.
- **`.prg` entity-count verification:** `ajslice prg-check` parses VMTools `.prg` exports and verifies 1-to-1 correspondence against predicted AutoCAD `LWPOLYLINE` and `Arc` features.

## 2. Starter Preset Provenance

Starter presets in `ajslice/config/nozzles.json` (`300`, `300-LFP`, `150`) carry explicit `[ASSUMED]` and `[VERIFY]` notes so users know which parameters are starting baselines rather than measured ink calibrations. Ink-specific measured presets are generated locally via `ajslice gen coupon` and `ajslice calibrate-fit` and loaded through `AJSLICE_NOZZLES`; dedicated measured ink composition presets are planned for a subsequent release.

## 3. Physical Print Validation Scope

To validate end-to-end toolpath fidelity from `.lsp` generation through AutoCAD/VMTools `.prg` export and Optomec AJ300 deposition, the optimized full-dense manta ray (derived from the *Articulated Manta Ray* model by Jopek Design, <https://www.printables.com/model/1620315-articulated-manta-ray>, personal non-commercial license; original STL not redistributed; `3.04 × 2.82` mm design target, `185` layers, `1,170` features, `0 FAIL`) was physically printed in silver ink and characterized via Keyence VR optical microscopy and 3D optical profilometry (`VR-20261118`):

- **Measured footprint:** `~3.12 × 2.91` mm (consistent with the `3.04 × 2.82` mm design target plus `~55` µm deposited bead width).
- **Measured topography:** continuous sculpted dorsal dome, wings, cephalic fins, and tail with `~0.19` mm measured peak height.

![Tartnik articulated manta ray optimization and physical print validation comparing original, split-body jointed, and full-dense solid toolpaths against Keyence VR optical microscopy and heightmap of the physical silver AJ300 print](assets/manta_optimization_and_print.png)

Reproducible software benchmarks and public community print-report instructions are tracked in [`RESEARCH_USE.md`](RESEARCH_USE.md). Only measurements and micrographs explicitly cleared for public release are published here.
