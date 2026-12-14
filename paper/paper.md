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
date: 14 December 2026
bibliography: paper.bib
---

# Summary

**Tartnik** (`v1.9.0`; distributed as the Python package `tartnik` and import/CLI module `ajslice`) is an open-source slicing, printability-checking, and geometry-adaptation tool for aerosol-jet three-dimensional (3D) printing on Optomec AJ300 systems. It accepts 3D triangle meshes (`STL`, `OBJ`, `PLY`, and `OFF`) or parametric micro-architectures—including wavy-wall battery electrodes, dense spiral pads, micro-lattices, and calibration coupons—and emits AutoLISP (`.lsp`) toolpath programs for conversion to machine-readable `.prg` files via Autodesk AutoCAD and the VMTools extension. Both the `ajslice` command-line interface and the PySide6 desktop application (`ajslice-gui` / `Tartnik.exe`) execute one deterministic Python pipeline.

Unlike conventional polymer slicers that emit G-code for filament extrusion or vat photopolymerization, Tartnik encodes the physical constraints of pointwise aerosol-jet micro-deposition [@Saleh:2017; @Wilkinson:2019]. Continuous walls map one-to-one to AutoCAD `LWPOLYLINE` entities with arc bulges, while discrete micro-pillars and leaning struts map to rotating `350°` `Arc` entities so shutter gaps do not stack vertically. Tartnik separates commanded arc diameter from measured printed bead width, evaluates every layer against explicit user or calibrated process limits, diagnoses overhang, lean, clearance, and short-stroke cone hazards in plain language, and offers permanent, design-preserving geometry adaptations when a part cannot print as designed.

# Statement of need

Aerosol-jet printing (AJP) focuses an aerodynamic sheath of nanoparticle or functional-ink droplets onto a substrate at feature scales down to tens of micrometres [@Secor:2018; @Wilkinson:2019]. Beyond planar electronics, pointwise spatial AJP fabricates out-of-plane 3D micro-lattices, interconnects, and hierarchically porous battery electrodes with high areal capacity [@Saleh:2017; @Saleh:2018]. Yet toolpath preparation for Optomec AJ300 systems remains largely manual: researchers write bespoke CAD macros or hand-tuned AutoLISP routines because standard 3D-printing slicers do not target AutoCAD/VMTools `.prg` workflows or capture AJP build physics.

Toolpath planning for 3D AJP differs fundamentally from fused deposition modeling (FDM) or stereolithography (SLA). First, AJP provides no sacrificial or breakaway support material: flat bridges and steep overhangs fail immediately, and any added support becomes permanent functional material. Second, continuous traces and drop-by-drop leaning columns obey distinct kinematic limits—governed by layer height, commanded arc diameter, stack-dependent bead width, critical build angle from the substrate, lateral step per drop, and overspray clearance—that shift markedly across inks and nozzles. Third, tall builds require banded Z-raise scheduling with a shared origin and global layer index, alongside strict one-to-one accounting between AutoCAD entities and exported `.prg` shutter cycles. Researchers need reproducible, open software that translates arbitrary CAD meshes and parametric micro-electrodes into verified `.lsp` files without silently inventing process parameters.

# State of the field

General-purpose open-source slicers such as PrusaSlicer [@PrusaResearch:PrusaSlicer] and UltiMaker Cura [@Ultimaker:Cura] offer mature mesh slicing, infill generation, and scaffolding for filament and resin printers, but target G-code and removable supports incompatible with AJP microfabrication. Lower-level Python geometry libraries such as `trimesh` [@DawsonHaggerty:2019] and Shapely [@Gillies:2022] provide mesh slicing and planar polygon operations, which Tartnik builds upon alongside NumPy [@Harris:2020], SciPy [@Virtanen:2020], scikit-image [@vanderWalt:2014], and Matplotlib [@Hunter:2007]. Vendor utilities such as VMTools convert finished AutoCAD drawings into `.prg` files, but perform neither 3D mesh slicing nor printability verification. `[CITE?: literature check on prior aerosol-jet toolpath and path-planning software]`

Tartnik fills this gap as a dedicated Python toolchain bridging 3D CAD meshes, image-assisted coupon calibration, multi-material ink planning, and AJ300 `.lsp` generation, paired with an optional porous-electrode diffusion and penetration diagnostic built on PyBaMM [@Sulzer:2021].

# Software design

Tartnik's architecture reflects five deliberate engineering choices and their associated costs:

1. **AutoLISP through AutoCAD and VMTools rather than emitting `.prg` directly.** Emitting pure ASCII `.lsp` (`ajslice.lisp.emit`) preserves compatibility with the established Optomec/VMTools conversion pipeline and allows researchers to inspect drawings before machine export, while `ajslice prg-check` verifies 1-to-1 entity-to-feature counts against the exported `.prg`. *Cost:* users must run a proprietary external CAD step, and AutoCAD's `65,536`-word loader limit requires automatic partitioning of large scripts (`> 6,000` calls) into sequential sub-functions.
2. **Deterministic rules backed by an executable assumptions register.** Process profiles (`ajslice.model.ProcessProfile`) never invent critical angle, arc diameter, or layer height silently, while internal heuristic thresholds and tolerances live in `ajslice.assumptions` and surface in the desktop *Assumptions* view. Unexpected check exceptions fail loudly as `CHECK_ERROR`, and unchecked electrochemical parameter sets (`NMC811`, `LCO`) are refused at runtime until verified. *Cost:* maintaining explicit provenance notes and calibration hooks adds engineering overhead compared to silent defaults or black-box heuristics.
3. **Cross-section checks over a multi-layer angle window rather than full 3D process simulation.** Per-layer support (`ajslice.rules`) evaluates planar cross-sections across a `2`–`5`-layer window against the allowed lateral step $\Delta z / \tan(\theta_c)$ (and calibrated growth ranges), folding consecutive `GAP` runs and flagging short-stroke cones (`SHORT`). *Cost:* checks remain fast, deterministic, and invariant to path routing order, but do not model fluid slumping, capillary meniscus dynamics, or thermal drying.
4. **No removable sacrificial supports.** Because every deposited feature remains permanent, `ajslice.optimize` searches only for buildable permanent geometries—adding sloped critical-angle supports, pointed cavity roofs, thickened or coarser thin-bar networks, and print-in-place joints across separate bodies—and reports any unprintable lost element explicitly. *Cost:* severely overhanging cavities or sub-resolution details at tiny scales cannot always be preserved without scaling up or falling back to a solid redesign.
5. **One deterministic pipeline shared by the desktop app and CLI.** Both `ajslice.cli` and the PySide6 desktop interface (`ajslice.gui`, including the searchable Settings navigator, interactive Material Map, and bounded-cell Echem tab) invoke the same `ajslice.pipeline` core, with optional deterministic work-unit budgets (`--budget work`) and serial-identical parallel slicing. *Cost:* maintaining GUI/CLI parity requires explicit process-isolated workers and serialization contracts across project files, run records, and multi-material maps.

![Reproducible worked example generated by `docs/assets/make_worked_example_fig.py` for a program-generated 4 mm wavy-wall circular electrode (`20` passes, `175` µm spacing, `300` µm nozzle preset, `30` µm arc diameter, `2.0` µm layer height, `40°` critical angle): (1) full Layer 0 toolpaths, (2) zoomed trace centerlines with `55` µm bead-width bands, and (3) multi-layer build-up stack totaling `29` paths per layer, `580` predicted `.prg` features, and `0` printability failures (estimated by Tartnik).\label{fig:wavy_example}](figures/worked_example_wavy_wall.png)

Figure \ref{fig:wavy_example} illustrates the programmatic wavy-wall electrode benchmark shipped with the repository, demonstrating end-to-end toolpath generation without external proprietary meshes.

# Research impact statement

Tartnik (`v1.9.0`, `Apache-2.0`) is used in active aerosol-jet microfabrication research at Carnegie Mellon University. End-to-end physical validation has been demonstrated by slicing, optimizing (`--intent solid`, `0 FAIL`, `185` layers, `1,170` features estimated by Tartnik), exporting via AutoCAD/VMTools, and physically printing an articulated manta ray geometry (derived from *Articulated Manta Ray* by Jopek Design, Printables `#1620315`, personal non-commercial license; original STL not redistributed) in silver nanoparticle ink on an Optomec AJ300. Keyence VR optical profilometry (`VR-20261118`) measured a footprint of `~3.12 × 2.91` mm against the `3.04 × 2.82` mm design target (consistent with `~55` µm printed bead width) and a continuous sculpted dorsal topography peaking at `~0.19` mm.

Alongside this physical print validation, the public repository provides starter nozzle presets, calibration coupon generation and image-assisted fitting (`gen coupon`, `calibrate-images`, `calibrate-fit`, `runs`), three runnable synthetic benchmarks (`examples/`), and an automated verification suite spanning `261` test files (`4,853` collected tests, `1,433` fast-tier tests in CI). A peer-reviewed manuscript applying Tartnik to 3D-printed lithium iron phosphate (LFP) micro-architected battery electrodes is currently in preparation. External community print reports and calibrated ink presets will be tracked in `docs/RESEARCH_USE.md`.

# AI usage disclosure

Under the direct supervision of the maintainer (**Michael Stefanov**), large language models assisted extensively with writing Tartnik's source code, automated test suite (`261` test files, `4,853` collected tests, `1,433` fast-tier CI tests), packaging scripts, and documentation:

- **2026-10-23 to 2026-12-04 (through v1.8.3):** `Claude Opus 5.5` (used prior to 2026-11-12 and across `1,183` commit trailers) and `Claude Fable 5.2` (`375` commit trailers) across `1,410` development commits.
- **2026-12-11 to 2026-12-14 (v1.9.0):** `264` commits in the `1.9.0` development line (counted from `git log`), all `264` co-written with `Claude Opus 5.5` and verified by the automated release suite.
- **2026-12-11 to 2026-12-14 (public repository & JOSS preparation):** Google Antigravity (`Gemini`) assisted with clean public export, licensing notices, the Sphinx documentation site, CI workflows, figures, and JOSS manuscript editing.

All engineering problem framing, Optomec AJ300 physical fabrication rules, architectural design decisions (`docs/design/decisions.md`), `.prg` feature-count verifications, and physical laboratory prints and metrology were directed and verified by the human maintainer. Generative AI tools are never used to correspond with journal editors or peer reviewers.

# Acknowledgements

This software was developed independently by the author with no external grant funding. Shared Optomec AJ300 reference AutoLISP (`.lsp`) test fixtures are credited to the Panat Research Group at Carnegie Mellon University.

# References
