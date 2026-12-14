# Research Use Evidence

This file tracks confirmed research applications, physical prints, publications, and external user reports built with **Tartnik** (`ajslice`, `v1.9.0`). Only entries directly verified and cleared for public disclosure by the maintainer are listed.

## 1. Physical Print Validation

| Build | Process & Geometry | Verified Outcome (Measured) |
|---|---|---|
| Articulated Manta Ray (full-dense optimization, `--intent solid`) | Optomec AJ300, silver nanoparticle ink; `3.04 × 2.82` mm target, `185` layers, `1,170` features, `0 FAIL` (estimated by Tartnik). Derived from *Articulated Manta Ray* by Jopek Design ([Printables #1620315](https://www.printables.com/model/1620315-articulated-manta-ray), personal non-commercial license; original STL not redistributed). | Keyence VR optical profilometry (`VR-20261118`): `~3.12 × 2.91` mm footprint (consistent with `~55` µm bead width) and continuous sculpted dorsal topography peaking at `~0.19` mm. |

## 2. Manuscripts and Active Research

- **3D-printed LFP micro-architected battery electrodes:** Manuscript applying Tartnik to aerosol-jet printed lithium iron phosphate (LFP) electrodes is currently **in preparation**.

## 3. Reproducible Software Benchmarks (Publicly Runnable)

| Benchmark | Command / Script | Verified Output (Estimated by Tartnik) |
|---|---|---|
| 4 mm wavy-wall micro-electrode | `python examples/01_generate_wavy_electrode.py` | Emits `WavyWall_4mm_x20.lsp` (`29` paths/layer, `20` passes, `580` predicted `.prg` features, `0 FAIL`) |
| Synthetic cylinder STL slice | `python examples/02_slice_synthetic_lattice.py` | Slices a program-made `60` µm cylinder (`80` layers at `2` µm/layer) to `.lsp` with provenance JSON |
| Calibration coupon generation | `python examples/03_calibration_coupon.py` | Emits `Calibration_Coupon.lsp` (`64` features, `2,292` predicted `.prg` features), `112`-row CSV sheet, and map PNG |
| Overhang angle comparison | `python docs/assets/make_worked_example_fig.py` | Contrasts a `30°` strut (`79 FAIL`, `1 WARN`) against a `60°` strut (`80 OK/INFO`, `0 FAIL`) at `40°` critical angle |

## 4. Submitting Physical Print Reports

Researchers using Tartnik on Optomec AJ300 or compatible aerosol-jet systems are invited to share reproducible print confirmations, calibration coupon presets, and micrographs by opening a [**Print report** issue](https://github.com/mstefanov14-arch/tartnik/issues/new?template=print_report.yml) (`.github/ISSUE_TEMPLATE/print_report.yml`).
