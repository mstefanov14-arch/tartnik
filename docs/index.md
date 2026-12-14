# Tartnik Documentation

**Tartnik** (Python package `tartnik`, import and CLI `ajslice`) slices 3D meshes (`STL`, `OBJ`, `PLY`, `OFF`) and generates parametric micro-architectures into **AutoLISP (`.lsp`)** toolpaths for Optomec AJ300 aerosol-jet 3D printing via Autodesk AutoCAD and VMTools.

Tartnik evaluates every layer against your active nozzle and ink parameters—critical build angle, arc diameter, printed bead width, layer height, feature clearance, and minimum trace width—and offers printable redesigns when a geometry cannot stack as drawn.

![Tartnik workflow overview from 3D mesh or parametric generator through AutoCAD and VMTools to the Optomec AJ300](assets/tartnik_workflow_overview.png)

## Quick Links

| If you want to… | Start here |
|---|---|
| Generate and verify your first `.lsp` print file | [Tutorial: Your First `.lsp` Print File](tutorials/first-lsp.md) |
| Calibrate a custom ink preset from a printed coupon | [Tutorial: Calibration Coupon to Custom Preset](tutorials/calibration-coupon.md) |
| Measure calibration coupons from images, tilts, or height exports | [How-To: Calibration from Images](howto/calibration-from-images.md) |
| Track multi-print calibration runs and ink classes | [How-To: Run Records and Ink Classes](howto/run-records.md) |
| Find and change every app setting in one place | [How-To: The Settings Navigator](howto/settings-navigator.md) |
| Adapt unprintable designs and thin-bar patterns | [How-To: Design Adaptation](howto/design-adaptation.md) |
| Build a project Material Map and per-ink toolpaths | [How-To: Material Map and Per-Ink Plans](howto/material-map-and-inks.md) |
| Analyze porous-electrode diffusion and penetration | [How-To: The Echem Tab](howto/echem-tab.md) |
| Look up CLI commands, presets, Echem parameters, or Python APIs | [CLI Reference](reference/cli.md) · [Presets](reference/presets.md) · [Echem Parameters](reference/echem-parameters.md) · [Python API](reference/api.md) |
| See what changed in 1.9.0 | [Release Notes: v1.9.0](releases/v1.9.0.md) |

```{toctree}
:maxdepth: 2
:caption: Tutorials

tutorials/first-lsp
tutorials/calibration-coupon
```

```{toctree}
:maxdepth: 2
:caption: How-To Guides

howto/sizing-and-bands
howto/multi-material
howto/material-map-and-inks
howto/reading-failures-and-optimizing
howto/design-adaptation
howto/calibration-from-images
howto/run-records
howto/settings-navigator
howto/echem-tab
```

```{toctree}
:maxdepth: 2
:caption: Reference

reference/cli
reference/presets
reference/api
reference/assumptions
reference/echem-parameters
reference/glossary
```

```{toctree}
:maxdepth: 2
:caption: Explanation & Design

explanation/slicing-and-rules
explanation/optimizer
design/decisions
```

```{toctree}
:maxdepth: 2
:caption: Releases, Validation & Transparency

releases/v1.9.0
validation
known-limits
AI_USAGE
RESEARCH_USE
```
