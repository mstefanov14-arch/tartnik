# How-To: Design Adaptation

Tartnik 1.9.0 expands **Optimize for AJ…** (`ajslice optimize`) with a structural summary (*What Tartnik found*), thin-bar network recognition (cages, Voronoi skins, and lattice shells), explicit element-loss reporting, and deterministic work-budget controls.

## 1. Inspect *What Tartnik Found* First

Whenever you load a mesh, complete a slice, or open **Optimize for AJ…**, **What Tartnik found** summarizes the part's detected geometry against your active process limits:

- Counts and sizes of **bodies**, **links**, **openings**, **holes**, **bores**, **edge patterns**, and **bar networks**.
- One plain-language line per redesign strategy stating whether it applies (for example, `"No pins: one body, no links"`).

## 2. Adapting Thin-Bar Patterns and Unprintable Elements

When a complex mesh fails as designed under **Preserve**, Tartnik 1.9.0 adds three specialized candidates for thin-bar cages, Voronoi skins, and lattice shells:

1. **Thickened bars:** widens slender struts to at least one printable trace where the open pattern still survives.
2. **Solid shape (bar pattern filled):** offered when more than half of the network's open loops would merge as printed at the requested height.
3. **Coarser pattern:** generates fewer, thicker printable bars at the requested height.

### Controlling Element Loss and Trimming

- **Allow elements that cannot print to be lost** (*on* by default; disable on CLI with `--keep-every-element`):
  - Any candidate that keeps every hole, bore, and opening is always ranked first.
  - Only when **no** printable candidate can keep every element does Tartnik offer candidates that lose the fewest elements, naming every lost feature explicitly (for example: `"Lost: bore, layers 0–5, 59 µm across — no design that prints keeps it"`).
  - Microscopic holes narrower than one trace across, or spanning at most two layers, are reported for transparency without vetoing an otherwise printable candidate.
  - Inside a single solid body (never across two separate bodies), a permanent support may close an internal gap when required to achieve `0 FAIL` layers.
- **Also offer a trimmed design** (*off* by default; CLI `--allow-removal`): permits candidates that trim unbuildable overhangs instead of adding permanent support material, shown with an inline illustration of what trimming removes.
- **Keep thin features as one trace** (Slice panel; *on* by default; CLI `--thin widen` vs `--thin drop`): widens sub-trace contours along their centerline so thin walls print rather than vanishing.

## 3. Finding a Printable Size and Comparing Candidates

- **Find a size:** Before starting multi-height trials, Tartnik displays a **typical** and **worst-case** runtime estimate so you can confirm or adjust the height range first.
- **Prints outside:** In the desktop optimizer cards, *Prints outside* is reported as the **share of what prints** (bounded at `<= 100 %`) rather than an unbounded area ratio. *(Note: the CLI summary table currently still prints the raw ratio.)*
- **Same designs on any computer:** Enable in **Settings → Optimizer** (or pass `--budget work` on CLI) to meter optimizer search limits in machine-independent deterministic work units instead of CPU seconds.
- **Clearer warnings:** Consecutive layers closing or narrowing the same gap fold into a single `GAP` warning naming the layer run, and single-trace strokes shorter than 3 bead widths printed for 10+ consecutive layers emit a `SHORT` warning that they build as cones (`--no-short-stroke-check` disables).

## 4. Equivalent CLI Commands

```bash
# Preserve design elements (default allows losing only elements that cannot print at this height)
ajslice optimize part.stl --intent preserve --height 500 --out out/opt_preserve

# Strict mode: refuse any candidate that loses an element
ajslice optimize part.stl --intent preserve --keep-every-element --height 500 --out out/opt_strict

# Deterministic cross-machine search budget
ajslice optimize part.stl --intent preserve --budget work --height 500 --out out/opt_det
```
