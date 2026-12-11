---
title: 'Tartnik: Mesh-to-AutoLISP Slicer, Printability Checker, and Geometry Optimizer for Aerosol-Jet 3D Printing'
tags:
  - Python
  - additive manufacturing
  - aerosol jet printing
  - AutoLISP
  - microfabrication
  - battery electrodes
authors:
  - name: Michael Stefanov
    orcid: 0009-0007-1136-6154
    corresponding: true
    affiliation: 1
affiliations:
  - name: Department of Mechanical Engineering, Carnegie Mellon University, Pittsburgh, PA, USA
    index: 1
date: 11 December 2026
bibliography: paper.bib
---

# Summary

**Tartnik** (distributed as the Python package `tartnik` and command-line/import module `ajslice`) is an open-source slicing, printability-checking, and geometry-adaptation tool for aerosol-jet three-dimensional (3D) printing on Optomec AJ300 systems. It accepts 3D triangle meshes (`STL`, `OBJ`, `PLY`, and `OFF`) or parametric micro-architectures—such as wavy-wall battery electrodes, dense spiral pads, micro-lattices, and calibration coupons—and emits AutoLISP (`.lsp`) toolpath programs ready for conversion to machine-readable `.prg` files via Autodesk AutoCAD and the VMTools extension. Both the `ajslice` command-line interface and the native PySide6 desktop application (`ajslice-gui`) execute the same deterministic core pipeline.

Unlike conventional polymer slicers that emit G-code for filament extrusion or vat photopolymerization, Tartnik encodes the physical constraints of pointwise aerosol-jet micro-deposition [@Saleh:2017; @Wilkinson:2019]. Every continuous trace maps one-to-one to an AutoCAD `LWPOLYLINE` with arc bulges, while discrete micro-pillars and leaning struts map to rotating `350°` `Arc` entities so shutter-cycle gaps do not stack vertically. Tartnik evaluates each layer against user-supplied ink and nozzle parameters, explains overhang, lean, and clearance failures in plain language, and offers permanent, design-preserving geometry adaptations when a part cannot print as designed.

# Statement of need

Aerosol-jet printing (AJP) focuses an aerodynamic sheath of aerosolized nanoparticle or functional-ink droplets onto a substrate at feature scales down to tens of micrometres [@Secor:2018; @Wilkinson:2019]. Beyond planar electronics, pointwise spatial aerosol-jet printing fabricates out-of-plane 3D micro-lattices, interconnects, and hierarchically porous battery electrodes with sub-millimetre features and high areal capacity [@Saleh:2017; @Saleh:2018]. However, toolpath preparation for Optomec AJ300 printers remains heavily manual: operators routinely author bespoke CAD scripts or hand-tuned AutoLISP routines because standard 3D-printing slicers do not target AutoCAD/VMTools `.prg` workflows or capture AJP build physics.

Process-aware toolpath planning for 3D AJP differs fundamentally from fused deposition modeling (FDM) or stereolithography (SLA). First, AJP lacks sacrificial or breakaway support material: any unsupported flat ceiling, bridge, or severe overhang fails immediately, and every geometry modification becomes permanent functional material. Second, continuous walls and droplet-by-droplet leaning struts obey distinct kinematic limits—governed by layer height, deposited bead width, critical build angle from the substrate, lateral step per droplet, and overspray edge-to-edge clearance—that vary sharply across inks and nozzles. Third, tall multi-pass builds require periodic nozzle cleaning and banded Z-raise scheduling using a shared origin and global layer index, alongside strict one-to-one accounting between AutoCAD entities and exported `.prg` shutter cycles. Researchers fabricating 3D micro-electrodes and architected devices need reproducible, open software that translates arbitrary CAD meshes and parametric designs into verified `.lsp` programs without silently inventing process constants.

# State of the field

General-purpose open-source slicers such as PrusaSlicer [@PrusaResearch:PrusaSlicer] and Ultimaker Cura [@Ultimaker:Cura] provide mature mesh slicing, infill generation, and support scaffolding for filament and resin printers. However, their output target is machine G-code rather than AutoCAD entity construction (`LWPOLYLINE` and `Arc` primitives processed by VMTools), and their support strategies rely on removable scaffolding or multi-extruder soluble supports incompatible with AJP microfabrication. Lower-level Python geometry packages such as `trimesh` [@DawsonHaggerty:2019] and Shapely [@Gillies:2022] provide triangle-mesh slicing and planar polygon booleans, which Tartnik builds upon alongside NumPy [@Harris:2020], SciPy [@Virtanen:2020], scikit-image [@vanderWalt:2014], and Matplotlib [@Hunter:2007].

On the hardware side, vendor utilities such as VMTools convert finished AutoCAD drawings into `.prg` machine instructions, but do not perform 3D mesh slicing, overhang verification, droplet-pillar classification, or geometry repair. Contributing AJP-specific AutoLISP emission, banded Z-raise run sheets, and non-removable support optimization into an FDM G-code slicer would conflict with core assumptions of filament extrusion. Tartnik therefore fills a dedicated niche as an open Python toolchain bridging 3D CAD geometry, ink-specific calibration, and AJ300 `.lsp` generation, with an optional porous-electrode diffusion diagnostic built on PyBaMM [@Sulzer:2021].

# Software design

Tartnik is organized around a single deterministic pipeline (`ajslice.pipeline`) shared by the CLI (`ajslice.cli`), the desktop interface (`ajslice.gui`), and batch workflows. Its design separates explicit process specification, layer-by-layer slicing and emission, printability verification, and design-preserving optimization:

1. **Explicit process model and assumptions register (`ajslice.model`, `ajslice.assumptions`):** A `ProcessProfile` never invents critical build angle, deposited droplet/arc diameter, or layer height silently. Starter presets in `ajslice/config/nozzles.json` (including a `300-NMC` baseline measured from laboratory calibration coupons) tag every provenance source and attach markers whenever a value is user-estimated rather than measured. Internal numerical tolerances and classifier thresholds are registered in `ajslice.assumptions` and exposed in the desktop *Assumptions* view.
2. **Slicing, 1-to-1 entity emission, and banded Z-raises (`ajslice.slicer`, `ajslice.lisp`):** Input meshes are repaired, scaled, and sliced with parallel execution yielding outputs identical to serial runs. Compact contours are classified into `350°` `Arc` drop columns (rotating `90°` per layer) or continuous `LWPOLYLINE` traces with arc bulges. Large commands exceeding `6,000` calls are automatically partitioned into sequential AutoLISP sub-functions to stay within AutoCAD loader limits, and multi-pass builds can be split into Z-raise bands accompanied by operator run sheets and a `.prg` feature-count verifier (`ajslice prg-check`).
3. **Printability rule engine and diagnostics (`ajslice.rules`, `ajslice.explain`):** Each layer is evaluated against `OVERHANG`, `SUPPORT`, `ANGLE`, `STEP`, `OVERLAP`, `CLEARANCE`, `CONVERGE`, `SUBTRACE`, and `SHUTTER` rules. Overhangs are assessed on cross-sections over a multi-layer angle window rather than path routing order, internal cavities that close within the critical angle pass while flat ceilings fail as bridges, separate bodies never fuse across intentional clearances, and internal check exceptions surface explicitly as `CHECK_ERROR` flags. Plain-language diagnostics (`ajslice explain`) report exact protrusion distances, implied slopes, and layer ranges.
4. **Permanent geometry optimizer (`ajslice.optimize`):** When a design fails printability checks, `optimize` generates ranked printable candidates under `solid` (infill-maximizing) and `preserve` (silhouette- and detail-preserving) intents using morphological operators, pointed cavity roofs, stroke thickening, and print-in-place joint generation, scoring candidates by zero-failure printability, volume intersection-over-union (IoU), silhouette IoU, and estimated print time.
5. **Calibration coupons and electrode diagnostics (`ajslice.calibration`, `ajslice.echem`):** Parametric generators emit self-contained `.lsp` calibration coupons (`gen coupon`) with measurement CSV templates that `calibrate-fit` converts into JSON presets, while optional `echem` and `battery` modules compute 2D cut tortuosity factors and diffusion maps for architected electrodes.

![Reproducible worked example generated by `docs/assets/make_worked_example_fig.py` for a program-generated 4 mm wavy-wall circular electrode (`20` passes, `175` µm spacing, `300` µm nozzle preset, `30` µm droplet, `2.0` µm layer height, `40°` critical angle): (1) full Layer 0 toolpaths, (2) zoomed trace centerlines with `55` µm bead-width bands, and (3) multi-layer build-up stack totaling `29` paths per layer, `580` predicted `.prg` features, and `0` printability failures.\label{fig:wavy_example}](figures/worked_example_wavy_wall.png)

Figure \ref{fig:wavy_example} illustrates the programmatic wavy-wall electrode benchmark included in the repository, demonstrating end-to-end toolpath generation without external proprietary meshes.

# Research impact statement

Tartnik (`v1.8.3`) is prepared as open-source research software (`Apache-2.0`) supporting reproducible aerosol-jet microfabrication workflows. In its current release, the repository ships with a calibrated `300-NMC` Panat Lab starter preset in `ajslice/config/nozzles.json`, shared AutoCAD/VMTools `.prg` and `.lsp` reference fixtures for 1-to-1 feature-count validation, and three runnable synthetic benchmarks (`examples/01_generate_wavy_electrode.py`, `examples/02_slice_synthetic_lattice.py`, and `examples/03_calibration_coupon.py`). Deterministic software correctness is checked across `209` test files (`1,142` fast-tier tests passing under headless CI configuration), alongside cross-platform installation checks and public Sphinx documentation.

Because Tartnik is entering its initial public development release, external community print reports and published peer-reviewed manuscript citations are not yet attached. In accordance with JOSS submission requirements, verified laboratory print records, external user print reports submitted through the repository's structured template, and peer-reviewed publications citing Tartnik will be documented in `docs/RESEARCH_USE.md` and added here prior to formal journal submission following the six-month open development period.

# AI usage disclosure

In accordance with the JOSS generative AI disclosure policy, large language models were used extensively to author Tartnik's implementation, automated test suite (`209` test files), packaging scripts, and documentation under the direct supervision of the author (**Michael Stefanov**). As recorded in `docs/AI_USAGE.md`, development between `2026-10-23` and `2026-12-04` utilized `Claude Fable 5.2` (375 commit trailers) and `Claude Opus 5.5` (1,183 commit trailers across 1,410 commits) for the core slicing pipeline, rule engine, geometry optimizer, PySide6 desktop application, Windows packaging, tests, and internal documentation; early commit metadata prior to `2026-11-12` is being reconciled to confirm exact sub-version labels before formal submission. On `2026-12-11`, `Gemini 4 Neon (High)` via Google Antigravity assisted with public repository preparation, licensing notices, Sphinx documentation, CI workflows, and this JOSS manuscript draft.

All engineering problem framing, Optomec AJ300 physical fabrication rules, architectural design decisions (`docs/design/decisions.md`), `.prg` feature-count verifications, and laboratory print validations were authored and verified by the human maintainer. Generative AI tools are never used to correspond with journal editors or peer reviewers.

# Acknowledgements

This software was developed independently by the author with no external grant funding. Shared Optomec AJ300 reference `.prg` and `.lsp` test fixtures are credited to the Panat Research Group at Carnegie Mellon University.

# References
