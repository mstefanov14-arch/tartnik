# How-To: Sizing Models and Splitting Bands

## 1. Estimate Before Slicing

CAD exports from SolidWorks or general 3D repositories are typically authored in millimeters (`60` mm tall = `30,000` layers at `2` µm/layer). Always run `estimate` first to inspect the layer count, minimum printable scale, orientation check, and estimated deposition time:

```bash
ajslice estimate part.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --height 750
```

Useful `estimate` and scaling helpers:
- `--orient best`: checks whether rotating the mesh (`90°` orientations) reduces failing or warning layers at the same scale factor without modifying the input STL.
- `--survive 0.95`: sets the target surviving contour-area fraction for the suggested minimum printable scale (`ajslice min-scale` runs this scale search directly).
- Above `3,000` layers (`progress.LAYER_CONFIRM`) or an estimated `120` seconds of slicing (`progress.SECONDS_CONFIRM`), `ajslice slice` prints the estimate and exits with code `2` without writing files unless `--yes` is passed.

To slice directly at the suggested minimum printable scale when neither `--height` nor `--scale` is specified, pass `--auto-scale`:

```bash
ajslice slice part.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --auto-scale --out out/auto
```

## 2. Fit Inside a Target Envelope

Constrain a part to a microfabrication envelope in micrometers using `--max-width`, `--max-depth`, and `--max-height` (which replace `--height` and `--scale`):

```bash
# Uniform scaling to fit within 5 mm x 5 mm x 300 um
ajslice slice part.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 \
  --max-width 5000 --max-depth 5000 --max-height 300 --out out/fit

# Flat patterns: keep X=Y aspect ratio while scaling Z independently
ajslice slice flat_pattern.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 \
  --max-width 5000 --max-depth 5000 --max-height 200 --separate-height --out out/flat
```

- Without `--separate-height`, Tartnik applies one uniform scale factor across X, Y, and Z so proportions stay intact.
- With `--separate-height`, X and Y share one uniform scale factor while Z scales independently (hitting `--max-height` when given). Because changing Z-to-XY ratios changes surface slopes, Tartnik evaluates all overhang and lean checks on the scaled geometry as it will print.
- Use `--z0` (µm) if the first slice plane should start above the mesh base.

## 3. Split Long Builds into Nozzle-Cleaning Bands

Long aerosol-jet prints accumulate nozzle overspray and require periodic cleaning breaks. Split a build into sequential `.lsp` band files plus a run sheet using one of three mutually complementary controls:

- `--bands N`: split into `N` equal-layer bands.
- `--layers-per-band M`: fixed number of layers per band.
- `--budget FEATURES`: cap each band at `N` predicted `.prg` features.

```bash
ajslice slice part.stl --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 \
  --height 750 --bands 4 --summary-json --sheet --out out/banded
```

You can also sweep per-band scan speed (`--speeds 0.15,0.2,0.25,0.3`), per-band arc diameter (`--arc-diameters 30,27,24,21`, keeping `dx` constant), or disable Z raises (`--no-z-raise`).

Tartnik outputs `part_B1.lsp` through `part_B4.lsp` and `part_runsheet.md`:
- Every band shares the `(0, 0)` XY origin and preserves the global `0`-based layer index `k`.
- The optional 10 mm calibration box (`--cal-box`) is drawn by **band 1 only**; later band headers note that XY registration uses the mark printed by band 1, and their predicted feature counts omit the square.
- Each band lists its Z-raise offset from the band-1 datum (`z_raise_um`).
- **Load each band `.lsp` into a new, empty AutoCAD drawing** before exporting via VMTools.
