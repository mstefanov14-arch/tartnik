# Tartnik Documentation

**Tartnik** (Python package and CLI `ajslice`) slices 3D meshes (`STL`, `OBJ`, `PLY`, `OFF`) and generates parametric micro-architectures into **AutoLISP (`.lsp`)** toolpaths for Optomec AJ300 aerosol-jet 3D printing via Autodesk AutoCAD and VMTools.

Tartnik evaluates every layer against your active nozzle and ink parameters—critical build angle, deposited droplet/arc diameter, layer height, feature clearance, and minimum trace width—and offers printable redesigns when a geometry cannot stack as drawn.

![Tartnik workflow overview from 3D mesh or parametric generator through AutoCAD and VMTools to the Optomec AJ300](assets/tartnik_workflow_overview.png)

## Quick Links

| If you want to… | Start here |
|---|---|
| Generate and verify your first `.lsp` print file | [Tutorial: Your First `.lsp` Print File](tutorials/first-lsp.md) |
| Calibrate a custom ink preset from a printed coupon | [Tutorial: Calibration Coupon to Custom Preset](tutorials/calibration-coupon.md) |
| Scale a CAD mesh and split long builds into bands | [How-To: Sizing Models and Splitting Bands](howto/sizing-and-bands.md) |
| Slice multi-ink parts by height or by separate body | [How-To: Multi-Material Slicing](howto/multi-material.md) |
| Diagnose failing layers and run `ajslice optimize` | [How-To: Reading Failures and Optimizing Parts](howto/reading-failures-and-optimizing.md) |
| Look up CLI commands, presets, or Python APIs | [CLI Reference](reference/cli.md) · [Presets](reference/presets.md) · [Python API](reference/api.md) |
| Understand the printability rules and limits | [Slicing and Rules](explanation/slicing-and-rules.md) · [Known Limits](known-limits.md) |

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
howto/reading-failures-and-optimizing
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
:caption: Validation, Limits & Transparency

validation
known-limits
AI_USAGE
RESEARCH_USE
```
