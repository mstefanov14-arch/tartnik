# Python API Reference

The command-line interface and desktop application share one deterministic Python core under `ajslice`. Geometry coordinates inside `ajslice` are stored in **millimeters** (`mm`), while user-facing process parameters are stored in **micrometers** (`µm`) and converted via `mm()` and `um()`.

## Minimal Programmatic Example

```python
from pathlib import Path
from ajslice.model import ProcessProfile
from ajslice.pipeline import slice_stl
from ajslice.lisp.emit import emit_lisp

profile = ProcessProfile.from_nozzle(
    300,
    droplet_um=30.0,
    layer_height_um=2.0,
    critical_angle_deg=40.0,
)
result = slice_stl("part.stl", profile, target_height_mm=0.500)
emitted = emit_lisp(result.plan, Path("out/part"))
print(emitted.path, emitted.predicted_features)
```

## Top-Level Package (`ajslice`)

```{eval-rst}
.. automodule:: ajslice
   :members:
   :undoc-members:
```

Re-exported symbols at `ajslice`:
- `__version__` (`"1.8.3"`)
- `BandSpec`, `BuildPlan`, `Column`, `Flag`, `PathFeature`, `ProcessProfile`, `SliceLayer`

## Process Model & Presets (`ajslice.model`)

```{eval-rst}
.. automodule:: ajslice.model
   :members: ProcessProfile, BuildPlan, SliceLayer, Column, PathFeature, BandSpec, Flag, Severity, load_presets, NOZZLE_PRESETS, printed_arc_radius_mm, printed_arc_radius_for, arc_radius_for_printed
```

Key entrypoints:
- `ProcessProfile.from_nozzle(nozzle_um, *, user_supplied=(), **overrides) -> ProcessProfile`: resolves a preset row from `NOZZLE_PRESETS` (`config/nozzles.json` or `$AJSLICE_NOZZLES`) and applies explicit overrides on top.
- `BuildPlan.predicted_features(k_start=0, k_end=None, include_cal_box=False) -> int`: computes the expected `.prg` feature count (`1` AutoCAD entity = `1` feature).
- `load_presets(path=None) -> dict[int, dict]`: loads a preset table from `path`, `$AJSLICE_NOZZLES`, or the packaged `config/nozzles.json`.

## Assumptions Register (`ajslice.assumptions`)

```{eval-rst}
.. automodule:: ajslice.assumptions
   :members: Assumption, register, all_assumptions, find, value_text
```

## Core Slicing, Checks & Naming (`ajslice.pipeline`)

```{eval-rst}
.. automodule:: ajslice.pipeline
   :members: slice_stl, slice_mesh_obj, estimate_slice, suggest_scale, run_all_checks, safe_command_name, SliceResult, SliceEstimate
```

Key entrypoints:
- `slice_stl(path, profile, *, name=None, progress=None, cancel=None, workers=None, pose=None, **kw) -> SliceResult`
- `slice_mesh_obj(mesh, profile, *, name='Sliced_part', target_height_mm=None, scale=None, z0_mm=None, center_xy=True, fill='auto', passes=1, cal_box_mm=None, source_stl=None, progress=None, cancel=None, workers=None, square_fillets=True, z_scale=None, thin='widen', growth='auto', order='nearest', edge='auto', deposit_support=False) -> SliceResult`
- `estimate_slice(mesh, profile, *, target_height_mm=None, scale=None, sample_layers=20, workers=None, z_scale=None, thin='widen', progress=None) -> SliceEstimate`
- `suggest_scale(mesh, profile, *, survive_fraction=0.95) -> ScaleSuggestion`
- `run_all_checks(plan, *, cancel=None) -> list[Flag]`
- `safe_command_name(stem) -> str`

## Parametric Generators & Explanations (`ajslice.generators`, `ajslice.explain`)

```{eval-rst}
.. automodule:: ajslice.generators
   :members: pad_2d, wavy_wall, pillar_grid, add_base_pad
```

```{eval-rst}
.. automodule:: ajslice.explain
   :members: OverhangSpot, LayerExplain
```

## Calibration, Multi-Material & Output (`ajslice.calibration`, `ajslice.multimat`, `ajslice.lisp.emit`, `ajslice.io.prg`)

```{eval-rst}
.. automodule:: ajslice.calibration
   :members: coupon, sheet_csv, sheet_rows, map_png, fit, preset_table, CalibrationResult
```

```{eval-rst}
.. automodule:: ajslice.multimat
   :members: parse_segments, check_interfaces, Segment, Interface
```

```{eval-rst}
.. automodule:: ajslice.multimat_bodies
   :members: split_bodies, plan_by_body, Body
```

```{eval-rst}
.. automodule:: ajslice.lisp.emit
   :members: emit_lisp, EmitResult, split_command, check_parens, count_entities
```

```{eval-rst}
.. automodule:: ajslice.io.prg
   :members: parse_prg, compare_prediction, PrgStats
```
