# Changelog

All notable user-facing changes to **Tartnik** (`ajslice`) are documented here.
For the detailed 1.9.0 release notes (including every changed verdict and opt-in switch), see [`docs/releases/v1.9.0.md`](docs/releases/v1.9.0.md).

## [1.9.0] - 2026-12-14

### Changed
- **Arc diameter and printed bead width separated:** `arc_diameter_um` (`--arc-diameter`) now names the commanded toolpath drop circle, while printed bead width (`line_width_um` / `line_width_by_layers`) is used at each bead's own layer count across previews, build-up views, and electrode/Echem metrics. Earlier CLI and preset aliases remain accepted, and 1.9.0 writes 1.8.3-compatible files (see `docs/reference/presets.md`).
- **Loaded models keep their size:** Loading a mesh no longer auto-scales it; *Model & size* shows a read-only estimate and *Slice* runs directly at the loaded size.
- **Folded gap warnings & louder failure checks:** Consecutive layers closing or narrowing the same gap fold into one `GAP` warning naming the layer run; failed growth matching raises `CHECK_ERROR` (`FAIL`), unpathed sections warn (`SUBTRACE`), and uncomputed counts never display `0`.
- **Echem cell domain:** The 2D diffusion cut terminates at the last printed layer with zero-flux outer edges, internal unprinted pixels treated as electrolyte, and out-of-cell regions hatched and excluded from porosity and the diffusion solve.
- **Desktop *Prints outside* display:** Shown as the bounded share of what prints (`<= 100 %`) rather than an unbounded area ratio.
- **Desktop settings store:** Migrates once from the previous store into the `Tartnik` store while preserving the earlier store untouched.

### Added
- **Settings navigator (`Ctrl+,`):** Single searchable sheet grouping all seven settings sections with live undo/project sync.
- **Design adaptation for thin-bar patterns & element loss:** *What Tartnik found* structural summary, thin-bar pattern candidates (*Thickened bars*, *Solid shape (bar pattern filled)*, *Coarser pattern*), *Allow elements that cannot print to be lost* (on by default; `--keep-every-element` off), and *Find a size* time previews.
- **Material map & per-ink views:** Click bodies in the 3D model view to label, group, and assign inks/colors; *Split here* on the layer slider; per-ink colored Layer 2D, *Solid / Lines* build-up, and *Watch it print* playback.
- **Calibration from images, run records & ink classes:** Growth-per-layer ranges (`low`/`typical`/`high`), source hierarchy and scale-bar cross-check, tilt views with picks, standalone height exports, *Compare print* overlay (`--overlay`), *Print records › Runs* (`ajslice runs`), class-typed ink records (`ajslice inks`), opt-in `--revision 2` coupon, and opt-in `--reference-set`.
- **Short-stroke cone warning (`SHORT`):** Warns when a one-trace stroke shorter than 3 bead widths prints on 10+ consecutive layers (`--no-short-stroke-check` disables).
- **Echem 3D cut, penetration mode & chemistry checks:** Translucent 3D cut plane beside the 2D map, C-rate penetration mode, typed C-rates, and explicit runtime refusal of unchecked `NMC811`/`LCO` parameter sets (`docs/reference/echem-parameters.md`).
- **Opt-in switches (off by default):** `--alternate-starts`, `--lead-in`, `--reference-set`, `--deposit-from-bead-width`, `--width-by-layers-in-checks`, and `--deposit-support-fast`.

## [1.8.3] - 2026-12-04

### Changed
- **Hollow cavities & bridges:** Holes and internal cavities whose ceilings close cleanly within the critical angle now pass printability checks; flat ceiling stretches are flagged as bridges (`FAIL`) and distinguished from ceilings over open space.
- **Design optimizer cavity preservation:** Instead of filling every overhanging hollow solid, the optimizer now offers pointed-top cavity variants where printable.
- **Separate bodies & joints:** Adjacent separate bodies (including multi-material parts and print-in-place joints) are never fused across a gap.
- **Leaning columns & clearances:** Column step checks include a defined warning band, and path/pillar clearance rules apply consistently across pairs.
- **Multi-material inspection:** `ajslice multi --list-bodies` and the desktop multi-material sheet operate directly on the active or optimized design bodies.
- **Error reporting:** Internal check exceptions surface explicitly as `CHECK_ERROR` flags rather than silently passing.

### Added
- Opt-in CLI flags (all off by default): `--budget work`, `--deposit-support`, and `--write-as-scored`.

## [1.0.0 - 1.8.2] - 2026-10-23 to 2026-12-01 (In Brief)

- **1.8.0 - 1.8.2:** Added the desktop multi-material assignment sheet (by Z-height and by body), retired the legacy browser interface in favor of the native Qt desktop app, and added early-stop design preservation in the optimizer.
- **1.7.0 - 1.7.2:** Added print-in-place linked-part joint generation (chevron pins, slotted loops, flat slotted rings), automatic large-`.lsp` splitting (`> 6,000` calls), file-stem command naming, and multi-material CLI slicing (`ajslice multi`).
- **1.2.0 - 1.6.0:** Introduced the **Tartnik** desktop branding, parametric micro-lattice generator (`gen lattice`), electrochemistry / porous-electrode diffusion tab (`battery` extra with PyBaMM), and calibration image processing helpers.
- **1.0.0 - 1.1.1:** Added the design-preserving geometry optimizer (`optimize`), dense spiral battery pads (`gen pad`), trimmed wavy walls (`gen wavy`), calibration coupon generation and preset fitting (`gen coupon`, `calibrate-fit`), coverage maps, and the Windows portable/installer build pipeline.
- **0.1.0 - 0.8.x:** Initial STL-to-AutoLISP slicer, critical-angle/lean/clearance fabrication rule engine, banded `.lsp` export with run sheets, `.prg` feature-count verification (`prg-check`), and native PySide6 desktop GUI.
