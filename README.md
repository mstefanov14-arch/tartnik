<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/svg/tartnik-wordmark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/svg/tartnik-wordmark-light.svg" />
    <img alt="Tartnik — Aerosol Jet Printing Software" src=".github/assets/svg/tartnik-wordmark-light.svg" width="760" />
  </picture>
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-0F1115?style=flat-square&labelColor=C41230" />
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-C0C5CE?style=flat-square&labelColor=0F1115" />
  <img alt="Domain" src="https://img.shields.io/badge/additive-aerosol_jet_printing-C41230?style=flat-square&labelColor=0F1115" />
  <img alt="Status" src="https://img.shields.io/badge/version-1.9.0-0F1115?style=flat-square&labelColor=C0C5CE" />
</p>

<p align="center">
  <img alt="Tartnik Launch Banner" src=".github/assets/images/tartnik-readme-hero.png" width="840" />
</p>

**Tartnik** (Python package and command-line tool `ajslice`) converts 3D meshes and parametric micro-architectures into AutoLISP (`.lsp`) print files for Optomec AJ300 aerosol-jet 3D printing. Built for aerosol-jet additive manufacturing research, it slices geometry into physical toolpaths, checks every layer against your measured process limits, and redesigns unprintable features while preserving design intent.

<p align="center">
  <img alt="" src=".github/assets/svg/tartnik-divider.svg" width="100%" />
</p>

## What it does

- **Slices 3D meshes to AutoLISP (`.lsp`):** Converts `STL`, `OBJ`, `PLY`, and `OFF` models into per-layer `LWPOLYLINE` and `Arc` entities mapped 1-to-1 to AJ300 printer features, with banded splitting and run sheets for multi-pass builds.
- **Checks every layer against process limits:** Evaluates overhang faces, column lean angles against your critical angle, edge-to-edge clearances, and sub-trace drops, explaining why any flagged layer fails.
- **Redesigns unprintable parts while preserving intent:** Offers printable redesign candidates (supporting overhangs, thickening thin strokes, keeping hollow cavities with pointed roofs) scored against the original volume and outline.
- **Handles linked parts and multi-material slicing:** Generates print-in-place joints across separate bodies and slices multi-ink parts either by Z-height segments or by body assignment.
- **Calibrates presets from printed coupons:** Emits parametric calibration coupons with measurement sheets and fits line widths, layer heights, clearances, and critical angles into reusable JSON presets.
- **Runs as a desktop app or CLI on one core:** Provides a native Qt desktop interface (`Tartnik.exe` / `ajslice-gui`) and a scriptable command line (`ajslice`) backed by one deterministic pipeline.

## Where it fits

```mermaid
flowchart LR
    M["3D Mesh (STL / OBJ / PLY / OFF)<br/>or Parametric Generator"] --> T["Tartnik (ajslice)<br/>Slice · Check · Optimize"]
    T --> L[".lsp Toolpath Program<br/>+ Run Sheet"]
    L --> A["Autodesk AutoCAD + VMTools<br/>(external proprietary step)"]
    A --> P[".prg Machine File"]
    P --> AJ["Optomec AJ300<br/>Aerosol-Jet Printer"]
```

## The lab route

Tartnik emits AutoLISP (`.lsp`) scripts whose command name matches the file stem (`<name>.lsp` defines `c:<name>`, e.g., `2D part.stl` is sanitized to `M_2D_part`).

1. Open Autodesk **AutoCAD** and run `APPLOAD` to load `<name>.lsp`, then type `<name>` at the command prompt.
2. Run the **VMTools extension** inside AutoCAD to export `<name>.prg`.
3. Verify the exported feature count before printing: `ajslice prg-check <name>.prg --expect <N>`.
4. Set the scan speed on the printer and run. An optional `.dxf` export exists only for archiving and never appears in this route.

For multi-band prints (nozzle cleaning breaks between bands), load each band file into a new, empty drawing following the generated run sheet:

> B1 → Bn in order; origin 0,0 shared, k global, never re-centre. For each band: APPLOAD `<name>_Bi.lsp` → type
> `<name>_Bi` → VMTools extension → .prg → confirm feature count = predicted → set scan speed → raise Z by the
> run-sheet value (from the band-1 datum) → run.

## What it does not do

- Does **not** control printer hardware or stream live machine commands.
- Does **not** write `.prg` files directly (AutoCAD + VMTools perform that proprietary conversion).
- Is **not** a general-purpose slicer for FDM, SLA, or SLS printers, and does **not** open `.3mf` files.
- **Never assumes your process parameters:** you supply the critical build angle (degrees from substrate), arc diameter (µm), and layer height (µm).

## Status

This is **1.9.0** — active research software in ongoing development.

- **Linux:** Automated fast test tier (`pytest -m tier0`) configured for Python `3.10` and `3.13` with headless Qt.
- **Windows:** Daily lab execution via the desktop app (`Tartnik.exe`) and portable package (`Tartnik_windows_v1.9.0.zip`).
- **macOS:** Core package installation smoke-tested in CI.

## Install

Requires **Python 3.10 or newer**. Install inside a virtual environment:

```bash
git clone https://github.com/mstefanov14-arch/tartnik.git
cd tartnik
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

python -m pip install ".[gui]"
```

| Install command | Includes |
|---|---|
| `pip install .` | Core slicer, parametric generators, rule engine, optimizer, and `ajslice` CLI |
| `pip install ".[gui]"` | Desktop application (`ajslice-gui` / `python -m ajslice.gui`) via PySide6 & PyQtGraph |
| `pip install ".[battery]"` | Optional porous-electrode electrochemical transport module (PyBaMM / CasADi) |
| `pip install ".[dev]"` | Test runner (`pytest`) and packaging/font utilities |

On Windows without a local Python environment, download `Tartnik_windows_v1.9.0.zip` (or the per-user Windows installer) from **Releases** and run `Tartnik.exe` or `ajslice-cli.exe`.

## Quick start

Generate a parametric electrode `.lsp`, slice a program-made lattice, or inspect an example with no external STL files required:

```bash
# 1. Generate a 4 mm wavy-wall electrode (.lsp + provenance JSON)
ajslice gen wavy --dia 4 --passes 5 --arc-diameter 30 --layer 2 --crit 40 --out out/wavy

# 2. Generate a printable 3D micro-lattice (.lsp + contact sheet)
ajslice gen lattice --kind pillar_strut --cell 250 --nx 4 --ny 4 --height 300 --arc-diameter 30 --layer 2 --crit 40 --sheet --out out/lattice

# 3. Run the end-to-end synthetic STL slice example
python examples/02_slice_synthetic_lattice.py
```

## Worked example

Program-generated 4 mm circular wavy-wall electrode (`20` passes, `175` µm row spacing, trimmed to the perimeter): **29 paths per layer**, **580 predicted PRG features**, and **0 printability failures**.

<p align="center">
  <img alt="Tartnik worked example showing 2D toolpaths, zoomed 55 um bead traces, and 20-pass 3D build-up of a 4 mm wavy-wall electrode" src="docs/assets/worked_example_wavy_wall.png" width="900" />
</p>

When a geometry violates the critical build angle, Tartnik flags every failing layer and contrasts it against the critical-angle envelope:

<p align="center">
  <img alt="Comparison of a failing 30-degree strut against a passing 60-degree strut relative to a 40-degree critical angle" src="docs/assets/failure_explained_overhang.png" width="840" />
</p>

When a complex multi-body mesh fails as designed, `ajslice optimize` searches for permanent, printable redesigns — preserving articulated joints as separated mating pin-and-loop bodies (`--intent preserve`) or bridging links into a dense rigid solid (`--intent solid`), verified to `0 FAIL` layers and validated against physical Optomec AJ300 silver prints via Keyence VR optical microscopy and height profilometry (example geometry derived from *Articulated Manta Ray* by Jopek Design, [Printables #1620315](https://www.printables.com/model/1620315-articulated-manta-ray), personal non-commercial license; original STL not redistributed):

<p align="center">
  <img alt="Tartnik articulated manta ray optimization and physical print validation: top row shows 3D toolpaths for original failing design, split-body jointed, and full-dense solid variants; bottom row shows the physical silver AJ300 print optical micrograph and Keyence VR optical heightmap" src="docs/assets/manta_optimization_and_print.png" width="900" />
</p>

Schematic layer-by-layer sweep directly through all three AutoLISP (`.lsp`) files ([open the interactive layer-sweep slider in the docs](https://mstefanov14-arch.github.io/tartnik/_static/manta_layer_sweep.html)):

<p align="center">
  <img alt="Animated schematic layer-by-layer sweep through the three AutoLISP files comparing original failing contours against split-body jointed and full-dense solid variants" src="docs/assets/manta_layer_sweep.gif" width="900" />
</p>

See the [First `.lsp` Tutorial](docs/tutorials/first-lsp.md) and [Reading Failures & Optimizing](docs/howto/reading-failures-and-optimizing.md) for step-by-step walkthroughs.

## Documentation

| Guide | Contents |
|---|---|
| [Tutorials](docs/tutorials/first-lsp.md) | First `.lsp` generation and calibration coupon preset fitting |
| [How-to guides](docs/howto/sizing-and-bands.md) | Sizing, multi-material maps, design adaptation, calibration, run records, Settings, and Echem |
| [CLI & API reference](docs/reference/cli.md) | Subcommands, preset schema, Python API, and aerosol-jet glossary |
| [Design & architecture](docs/design/decisions.md) | Slicing rules, optimizer trade-offs, and engineering decision log |
| [Validation & known limits](docs/validation.md) | Reproducible test benchmarks, print validation scope, and known limits |
| [Release notes & changelog](docs/releases/v1.9.0.md) | 1.9.0 release notes and [`CHANGELOG.md`](CHANGELOG.md) |

## Citing

Use GitHub's **Cite this repository** button (backed by [`CITATION.cff`](CITATION.cff)). A persistent Zenodo DOI will be added upon the first public release.

## Contributing and support

- **Usage questions:** [GitHub Discussions](https://github.com/mstefanov14-arch/tartnik/discussions) · [`SUPPORT.md`](SUPPORT.md)
- **Bug & print reports:** Use the issue forms for [Bug reports](.github/ISSUE_TEMPLATE/bug.yml), [Print reports](.github/ISSUE_TEMPLATE/print_report.yml), or [Feature requests](.github/ISSUE_TEMPLATE/feature.yml)
- **Contributing & conduct:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- **Security disclosures:** [`SECURITY.md`](SECURITY.md) · `mastefan@andrew.cmu.edu`

## License

<!-- LICENSE_LINE_START -->
Tartnik software source code is licensed under **`Apache-2.0`** (see [LICENSE](LICENSE)).
<!-- LICENSE_LINE_END -->

Third-party dependency, font, icon, and runtime notices are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The **Tartnik** name and visual brand artwork (`.github/assets/`) are excluded from the software license.

## AI usage

Under the direct supervision of the maintainer (**Michael Stefanov**), large language models assisted extensively with writing Tartnik's source code, automated test suite (`261` test files, `4,853` collected tests, `1,433` fast-tier CI tests), packaging scripts, and documentation:

- **2026-10-23 to 2026-12-04 (through v1.8.3):** `Claude Opus 5.5` (used prior to 2026-11-12 and across `1,183` commit trailers) and `Claude Fable 5.2` (`375` commit trailers) across `1,410` development commits.
- **2026-12-11 to 2026-12-14 (v1.9.0):** `264` commits in the `1.9.0` development line (counted from `git log`), all `264` co-written with `Claude Opus 5.5` and verified by the automated release suite.
- **2026-12-11 to 2026-12-14 (public repository & JOSS preparation):** Google Antigravity (`Gemini`) assisted with clean public export, licensing notices, the Sphinx documentation site, CI workflows, figures, and JOSS manuscript editing.

All engineering problem framing, Optomec AJ300 physical fabrication rules, architectural design decisions (`docs/design/decisions.md`), `.prg` feature-count verifications, and physical laboratory prints and metrology were directed and verified by the human maintainer. Generative AI tools are never used to correspond with journal editors or peer reviewers. See [`docs/AI_USAGE.md`](docs/AI_USAGE.md) for the full table.

## Acknowledgements

Tartnik is an independent personal software project by Michael Stefanov with no external funding. Shared reference AutoLISP (`.lsp`) test fixtures in `fixtures/reference_lsp/` are credited to **Panat Lab** (Panat Research Group, Carnegie Mellon University).

*Optomec, Aerosol Jet, and AJ300 are trademarks of Optomec, Inc. Autodesk and AutoCAD are trademarks of Autodesk, Inc. VMTools is a third-party AutoCAD extension. Tartnik is independent research software and is not affiliated with or endorsed by these vendors.*
