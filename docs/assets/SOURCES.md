# Visual Asset Registry (`SOURCES.md`)

Every image, vector mark, and generated figure displayed in the public repository and documentation site is registered here with its generator or source, geometry license, and data-tier status.

| File | Purpose | Generator / Source | Model & License | Measured Lab Data? | Approval Status |
|---|---|---|---|---|---|
| `.github/assets/svg/*.svg` (9 files) | Adaptive README wordmark, icon, mark, favicon, divider, social banner source | Tartnik Brand Kit (`tartnik-brand-kit/svg/`) | Original project artwork (excluded from code license) | No | Approved (2026-12-11) |
| `.github/assets/png/*.png`, `*.ico` (9 files) | Social preview (`1280x640`), app icons, raster wordmarks, favicon | Tartnik Brand Kit (`tartnik-brand-kit/png/`) | Original project artwork (excluded from code license) | No | Approved (2026-12-11) |
| `.github/assets/images/tartnik-readme-hero.png` | README launch artwork | Tartnik Brand Kit (`tartnik-brand-kit/images/`) | Original project artwork (excluded from code license) | No | Approved (2026-12-11) |
| `.github/assets/images/tartnik-community-badge.png` | Community/docs badge artwork | Tartnik Brand Kit (`tartnik-brand-kit/images/`) | Original project artwork (excluded from code license) | No | Approved (2026-12-11) |
| `docs/_static/brand/*` (7 files) | Sphinx site header logo, favicons, social preview | Copied from `.github/assets/` | Original project artwork (excluded from code license) | No | Approved (2026-12-11) |
| `docs/assets/worked_example_wavy_wall.png` | README & tutorial worked example (4 mm wavy-wall electrode) | `python docs/assets/make_worked_example_fig.py` | Program-made parametric geometry (`ajslice.generators.wavy_wall`) | No | Green tier (program-made) |
| `docs/assets/failure_explained_overhang.png` | Overhang failure vs. printable strut comparison (30 deg vs 60 deg) | `python docs/assets/make_worked_example_fig.py` | Program-made synthetic cylinders (`trimesh.creation.cylinder`) | No | Green tier (program-made) |
| `docs/assets/tartnik_workflow_overview.png` | 3-panel Tartnik workflow overview (hex lattice input, printability check, `.lsp` toolpath build-up) | `python docs/assets/make_workflow_and_gif.py` | Program-made parametric lattice (`ajslice.lattice.lattice`, `Apache-2.0`) | No | Approved (Green tier — program-made geometry) |
| `docs/assets/watch_it_print_demo.gif` | Animated layer-by-layer build-up demo (`watch-it-print`) of the checked hex lattice | `python docs/assets/make_workflow_and_gif.py` | Program-made parametric lattice (`ajslice.lattice.lattice`, `Apache-2.0`) | No | Approved (Green tier — program-made geometry) |
| `docs/assets/manta_optimization_comparison.png` | 3-way design optimization comparison of an articulated manta ray (As Designed vs Separate Bodies Jointed vs Full Dense Rigid) | `python docs/assets/make_manta_optimization_fig.py` | Toolpath coordinates parsed from maintainer-supplied `ajslice 1.8.3` `.lsp` outputs (no third-party STL bundled) | No | Approved (2026-12-13) |
