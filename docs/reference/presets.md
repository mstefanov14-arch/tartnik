# Nozzle and Ink Presets

Tartnik loads built-in presets from `ajslice/config/nozzles.json`, or from a custom JSON file pointed to by the `AJSLICE_NOZZLES` environment variable.

## 1. Built-In Preset IDs

| ID | Label | Nozzle (µm) | `droplet_um` | `layer_height_um` | `critical_angle_deg` | `clearance_um` | `line_width_um` | Notes |
|---|---|---|---|---|---|---|---|---|
| `300` | Optomec AJ300, 300 µm nozzle | `300` | `30.0` | `2.0` (est.) | — (`40.0` CLI default) | `60.0` | `55.0` (est.) | General starting baseline |
| `300-NMC` | Optomec AJ300, 300 µm nozzle — NMC, measured `2026-10-28` (`0.25 mm/s`, FR `2.5`) | `300` | `30.0` | `3.59` (pillar drop, measured) | `69.1` (measured) | `75.0` at `10` layers (measured) | `56.3` at `1` layer (measured) | Includes `path_layer_um`, `fill_layer_um`, `line_width_by_layers`, `max_lean_step_um` |
| `300-LFP` | Optomec AJ300, 300 µm nozzle — LFP | `300` | `30.0` | `2.0` (est.) | `55.0` (est.) | `75.0` at `10` layers (borrowed from `300-NMC`) | `56.3` (borrowed from `300-NMC`) | Default optimizer preset; widths/clearances borrowed from `300-NMC` |
| `150` | Optomec AJ300, 150 µm nozzle | `150` | `15.0` (scaled) | `2.0` (est.) | — (`40.0` CLI default) | `30.0` (scaled) | `27.5` (scaled) | Geometrically scaled from `300`; not measured |

> **Precedence rule:** Presets are starting baselines only. Any parameter supplied directly by the user on the CLI (`--droplet`, `--layer`/`--dz`, `--crit`, `--min-trace`, `--clearance`, etc.), in the desktop UI, or via `ProcessProfile.from_nozzle(..., **overrides)` **always overrides** the preset table and is recorded in `ProcessProfile.user_supplied`.

## 2. Preset Schema (`config/nozzles.json`)

Each entry under `"presets"` is keyed by an integer string (`"300"`) or string identifier (`"300-NMC"`). Tartnik loads the following fields (`_PRESET_FIELDS` in `ajslice/model.py`):

### Core Process & Toolpath Fields

| Key | Unit | Description |
|---|---|---|
| `label` | string | Human-readable preset description printed in headers and UI |
| `droplet_um` | µm | Deposited droplet / arc diameter (`ArcR = droplet / 2` for point drops) |
| `min_trace_um` | µm | Minimum printable trace width |
| `layer_height_um` | µm | Nominal Z slice height per layer |
| `line_width_um` | µm | Printed width of one single-layer continuous trace |
| `clearance_um` | µm | Minimum edge-to-edge gap that stays open between separate features |
| `leaning_clearance_um` | µm | Minimum center-to-center start spacing for leaning columns |
| `critical_angle_deg` | degrees | Minimum printable build angle measured from the horizontal substrate (`90°` = vertical) |
| `scan_speed_mm_s` | mm/s | Stage print speed |
| `focus_ratio` | ratio | Sheath-to-carrier gas flow ratio |
| `rapid_speed_mm_s` | mm/s | Non-printing rapid travel speed (`12.0` mm/s on AJ300) |
| `shutter_cycle_s` | s | Per-feature shutter open/close time overhead (`0.2` s starting baseline) |

### Optional Calibrated & Joint Fields

| Key | Unit | Description |
|---|---|---|
| `pillar_drop_um` | µm | Measured build height per pillar drop (`3.59` in `300-NMC`) |
| `path_layer_um` | µm | Measured build height per single-trace wall layer (`2.74` in `300-NMC`) |
| `fill_layer_um` | µm | Measured build height per spiral-fill layer (`1.35` in `300-NMC`) |
| `line_width_by_layers` | `{str(N): µm}` | Printed width table vs layer count (`{"1": 56.3, "10": 104.0, "25": 133.0, "50": 162.0}` in `300-NMC`) |
| `clearance_layers` | int | Layer count at which `clearance_um` was measured (`10` in `300-NMC`) |
| `max_lean_step_um` | µm | Maximum lateral step per drop before `STEP` failure (`1.155` in `300-NMC`) |
| `pad_pitch_um` | µm | Dense spiral-pad turn pitch (`pad_pitch_by_layers` provides `{N: µm}` per layer count) |
| `joint_min_gap_um` | µm | Minimum open gap measured on a joint coupon |
| `joint_max_span_um` | µm | Widest standing chevron arch span measured on a joint coupon |
| `joint_fit_um` | µm | Minimum pin-hinge clearance that turns freely |
| `arc_stroke_um` | µm | Printed stroke width of one `Arc` (defaults to `line_width_um`) |
| `flat_ledge_um` | µm | Largest one-layer horizontal ledge that stood on a calibration coupon |
| `notes` | `{field: str}` | Provenance markers printed in `.lsp` headers, summaries, and run sheets |
| `calibration` | dict | Optional metadata block recording calibration date, ink name, and raw source notes |

## 3. Custom Presets via `$AJSLICE_NOZZLES`

Create a JSON file with a `"presets"` dictionary (or generate one with `ajslice calibrate-fit`) and set `AJSLICE_NOZZLES` to its file path:

```json
{
  "presets": {
    "300-CUSTOM": {
      "label": "Optomec AJ300, 300 um nozzle - Custom Ink",
      "droplet_um": 30.0,
      "min_trace_um": 30.0,
      "layer_height_um": 2.5,
      "line_width_um": 55.0,
      "clearance_um": 60.0,
      "leaning_clearance_um": 300.0,
      "critical_angle_deg": 45.0,
      "scan_speed_mm_s": 0.25,
      "focus_ratio": 2.5,
      "rapid_speed_mm_s": 12.0,
      "shutter_cycle_s": 0.2
    }
  }
}
```

Inspect any resolved preset from the CLI with:

```bash
ajslice params --nozzle 300-CUSTOM
```
