# Geometry Optimizer Architecture

Aerosol-jet 3D printing cannot deposit soluble or breakaway sacrificial support structures: every trace or drop emitted in `.lsp` remains permanently in the finished part. When an input mesh fails printability checks under the active profile, `ajslice optimize` searches for **permanent, printable redesigns** tailored to one of two intents:

- **`preserve` (Preserve design):** maintains recognizable design elements—holes, hollow cavities, articulated links, and overall silhouette—while making every layer buildable.
- **`solid` (Solid / maximal infill):** prioritizes continuous support and solid volume (for example, dense architected battery electrodes).

![Tartnik articulated manta ray optimization and physical print validation comparing original, split-body jointed, and full-dense solid toolpaths against Keyence VR optical microscopy and heightmap of the physical silver AJ300 print](../assets/manta_optimization_and_print.png)

Scrub interactively through the `.lsp` layer slices of all three variants (<a href="../_static/manta_layer_sweep.html" target="_blank" rel="noopener">open full-screen</a>):

<iframe src="../_static/manta_layer_sweep.html" title="Interactive Tartnik AutoLISP layer sweep viewer" style="width:100%; height:540px; border:1px solid #252B37; border-radius:8px; background:#0F1115;" loading="lazy"></iframe>

## 1. Optimization Operators

1. **Sloped critical-angle supports:** adds self-supporting ramps (`>= critical_angle_deg`) under overhangs down to the substrate or lower solid geometry, either as solid ramps, walls under slender overhangs, or upright/angled struts.
2. **Pointed-top cavity preservation:** converts flat or circular ceilings of sealed hollows into self-supporting teardrop or chevron roofs (`/\`) within the critical angle instead of filling cavities solid.
3. **Trace thickening & thin-bar pattern preservation:** widens sub-trace walls and strokes along their centerlines, recognizes thin-bar cages/Voronoi/lattice skins (*Thickened bars*, *Solid shape (bar pattern filled)*, *Coarser pattern*), and only drops an unprintable element when no design that keeps every element can print (`--keep-every-element` forbids any loss).
4. **Articulated & linked-body joints:** keeps separate moving parts distinct across intentional clearances—never fusing independent bodies under `preserve`. For held links, the optimizer generates printable **pin-and-hole** flanges, **slotted loops**, or **flat slotted rings** sized to printable tolerances, or lays unheld parts apart in minimal-support poses. Under `solid`, linked bodies are bridged into one continuous solid when requested.
5. **Critical-angle decimation & optional lattice infill:** simplifies complex organic meshes while clamping downward-facing facets to at least `critical_angle_deg`, and optionally fills interiors with `node`, `diamond`, or `x` lattices inside a 2-line skin (`--infill CELL:DENSITY`).

## 2. Verification, Scoring, and Determinism

- **Exact rule-engine gate:** every candidate mesh is re-sliced and checked through the exact same `ajslice.pipeline` rule engine; only candidates achieving `0 FAIL` layers are ranked as printable.
- **Scoring metrics:** printable candidates are ranked by preserved design elements, volumetric IoU, top/front/side silhouette match, surface deviation, and estimated deposition time. The original input STL is never modified.
- **Time vs deterministic work budgets:** by default (`--budget time`), per-chain search limits use CPU seconds (`--no-time-limit` removes the chain cap). Passing `--budget work` measures limits in deterministic operation counts (`ajslice.workmeter`) so identical inputs yield identical candidates regardless of host speed or load.
- **Interrupt safety:** cancelling in the desktop app or sending `Ctrl+C` on the CLI stops cleanly between steps and writes all candidates scored so far (`"stopped_early": true` in `optimize_summary.json`).
