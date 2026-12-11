# Changelog

All notable user-facing changes to **Tartnik** (`ajslice`) are documented here.
For the detailed internal application release log used by *Help -> What's new*, see [`docs/CHANGELOG.md`](docs/CHANGELOG.md).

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
