# How-To: Multi-Material Slicing

Tartnik supports multi-ink builds via `ajslice multi` on the command line and **Tools → Multi-material…** (`Ctrl+Shift+M`) in the desktop application. Every ink references a preset ID in `ajslice/config/nozzles.json`, an override file set via `$AJSLICE_NOZZLES`, or `<table.json>#<id>` from a fitted calibration table.

> **Important:** `ajslice multi` takes process values from the referenced preset entries and in Tartnik 1.9.0 also accepts optional `--arc-diameter`, `--layer`, `--crit`, `--alternate-starts`, `--lead-in`, and `--reference-set` overrides. For custom inks, calibrate or save a preset JSON entry first (see [Tutorial: Calibration Coupon to Custom Preset](../tutorials/calibration-coupon.md)).

## 1. Slice by Z-Height Segments (`--segments`)

Stack inks upward from the build plate using `<profile>:<layers | <x>um | top>`:

```bash
ajslice multi part.stl --segments "300:20,300-LFP:top" --height 500 --out out/multi_z
```

You can also specify a segment height in micrometers (rounded to whole layers of that ink, with rounding reported) or reference a custom preset JSON file directly:

```bash
ajslice multi part.stl --segments "my_nozzles.json#300-MYINK:150um,300-LFP:top" --height 500 --out out/multi_custom
```

Tartnik outputs:
- One `.lsp` per segment (`<name>_S1.lsp`, `<name>_S2.lsp`, ...) with global layer numbering `k` and Z-raise offsets measured from the substrate datum (`B1`/`S1`).
- `<name>_runsheet.md` and `multimat_summary.json` recording per-segment layer ranges, `INTERFACE` checks between adjacent inks, and reminders to measure the built stack height before starting the next ink.
- The calibration square (`--cal-box`), if requested, is drawn by file 1 only.

## 2. Slice by Separate Bodies (`--list-bodies` and `--bodies`)

When an STL contains multiple closed solid components, inspect the auto-detected bodies first:

```bash
ajslice multi assembly.stl --list-bodies --height 500 --out out/bodies_preview
```

`--list-bodies` writes `<name>_bodies.md`, `<name>_bodies.png` (top and side views with numbered bodies), and `<name>_bodies.json`, then exits without slicing. Bodies are numbered `1, 2, ...` deterministically by center (`z`, then `y`, then `x`); empty zero-volume shells are excluded from ink assignment.

Next, assign inks to numbered bodies (using `--default` for any unlisted bodies, and optionally `--move N:DX,DY[,DZ]` in µm before slicing):

```bash
ajslice multi assembly.stl --bodies "1:300,2:300-LFP" --default 300-LFP \
  --move "2:500,0" --height 500 --out out/multi_body
```

### Rules and Refusals for By-Body Builds

Because the Optomec AJ300 prints one ink per run (no simultaneous or alternating multi-nozzle deposition):
- Tartnik schedules **one `.lsp` run file per ink** in bottom-up dependency order (`<name>_<ink>.lsp`), together with `<name>_runsheet.md` and `multimat_summary.json`.
- **Refused (`BodyError`, nothing written):**
  - Open (non-closed) bodies (`closed: no`).
  - Different-ink bodies that overlap in volume (`BODY_OVERLAP`).
  - Alternating `A / B / A` vertical re-entry where ink `A` both supports and rests on ink `B` (impossible to print in one run per ink without collision).
- **Flagged:** gaps between different-ink bodies narrower than the larger ink's clearance (`BODY_GAP`), plus `INTERFACE` / `SUPPORT` checks where an upper body rests on a lower body. Separate bodies across intentional gaps are never bridged or joined.
- **Not decided by software:** chemical wetting between inks, shared sintering survival, and physical re-registration accuracy after an ink change remain the operator's responsibility.

For the desktop interactive body-picking **Material Map**, per-ink colored 2D/3D views, and layer-slider **Split here** workflow, see [How-To: Material Map and Per-Ink Plans](material-map-and-inks.md).
