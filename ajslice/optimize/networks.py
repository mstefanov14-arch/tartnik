"""
ajslice.optimize.networks — thin-bar networks (a cage, a Voronoi shell, a lattice skin): recognised, and three designs
for them (1.9, rows D1d, D1b, D1g).

A model made of many thin bars joined into one body — a Voronoi cat, a lattice cage — prints at a small size as one
blob: every bar narrower than one trace is printed as one line along its centre (the slicer widens it), and where two
lines come closer than the gap that stays open, they merge.  The optimizer's other routes thicken strokes per layer or
turn a truss into solid legs; they never say what happened to the pattern as a whole.  This module does.

**Recognised** (`find_bar_network`, Qt-free; the app's "What Tartnik found" panel and the optimizer both read it): the
layer sections are cut into their parts; two parts of neighbouring layers that overlap are joined.  The through-loops
of the body are the cycles of that graph (edges − parts + bodies) plus the holes of the sections that run through
open at an end (a ring lying flat); with a watertight one-body mesh at hand, the mesh's own count (its genus,
(2 − Euler number) / 2) is reported beside it.  A bar's thickness is the diameter of the widest circle that fits in
its section (an inclined round bar cuts to an ellipse whose narrow axis is the bar), with the mean width the slicer
reports (2 × area / perimeter) beside it.  A section part is a BAR when it is narrower than one trace and compact —
its area at most NETWORK_BAR_ELONGATION × its width² (a round bar leaning up to about 82° from upright cuts to an
ellipse of area π / (4 cos lean) × width²) — and a WALL when it is thin and long (a hull's or a vase's ring, a strip
many widths long).  A model is a thin-bar network when it is one body with at least NETWORK_MIN_LOOPS through-loops and
at least NETWORK_MIN_BAR_SHARE of its section AREA is bars: the material, not the count of parts, decides (a boat with
thin walls, portholes and many small thin bits has most of its material in its deck, keel and walls).  Bars scale
with the model, so the height at which the median bar reaches one trace (and one printed line) is the height × the
trace / the bar: "the height the pattern needs".

**Three designs**, each an operator (`registry`), each ending in the optimizer's own support, repair and checks (0
FAIL layers or it is not offered):

* ``network_thicken`` (D1d) — every bar drawn at least one trace wide (the min trace, the narrowest line the printer
  draws), and every gap that would close as printed (narrower than the gap that stays open plus the bead's spread
  past the trace) joined, so the design shows what prints.  The share of the pattern's loops that merge is reported;
  the design is offered only while it is at most NETWORK_MERGE_MAX.
* ``network_solid`` (D1b) — the solid shape the bars outline: each layer's parts closed with the smallest radius of
  NETWORK_ENVELOPE_RADII_T that leaves at most NETWORK_ENVELOPE_LOOPS_LEFT of the loops open, then filled.  Built
  when thickening merges more than NETWORK_MERGE_MAX of the pattern (or the thickened design is not offered).
* ``network_coarsen`` (D1g) — a coarser pattern on the solid shape's skin: a skin one trace thick with diamond windows
  cut by a lattice of octahedra (in every vertical cut a diamond whose edges lean NETWORK_COARSE_EDGE_MARGIN_DEG
  inside the critical angle, so every window closes with a pointed top that prints without support), at the pitch
  whose windows stay open as printed.  Offered when it keeps more of the look than the thickened design.

**The look** (`look_share`): the share of the solid shape's outline you can see through, one trace deep, with every
bar at its printed line width — the lace of the original as printed, 0 for the solid shape.

Units: mm in geometry, µm in text (contracts).  Every threshold is ours and registered `[ASSUMED]`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import Polygon

from ..assumptions import Assumption, register as _register_assumption
from .contracts import OpReport, SectionStack
from .registry import register
from .stack import EMPTY, as_section, derive, layer_geometry, section_parts, volume_mm3

#: a thin-bar network has at least this many through-loops (ours [ASSUMED]: a ring, a keyring, a pin hinge or a
#: window frame has a handful; the Voronoi cat 282, a lattice skin dozens)
NETWORK_MIN_LOOPS = 20
#: … at least this share of its layer sections' area is bars (thin and compact, NETWORK_BAR_ELONGATION) (ours
#: [ASSUMED]: most of the model's material is bars — a plate with many holes is one wide part per layer, a boat with
#: thin walls and portholes keeps most of its material in walls and decks; the cat, the lattice skin and the Voronoi
#: ball of the tests have 79 %, 87 % and 96 % of their area in bars, the Benchy at 500 µm 5 %, ours)
NETWORK_MIN_BAR_SHARE = 0.5
#: a thin section part is a bar (not a wall) when its area is at most this × its width² (ours [ASSUMED]: a round bar's
#: section is an ellipse of π / (4 cos lean) × width², so this takes bars leaning up to about 82° from upright; a wall's
#: section is a strip many widths long)
NETWORK_BAR_ELONGATION = 6.0
#: the thickened design is offered while at most this share of the pattern's loops merge as printed; above it, the
#: solid design is offered instead ("too much overlap") (ours [ASSUMED])
NETWORK_MERGE_MAX = 0.5
#: the solid shape: closing radii tried, × the min trace, smallest first (ours [ASSUMED]) …
NETWORK_ENVELOPE_RADII_T = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
#: … the first that leaves at most this share of the pattern's loops open is used (ours [ASSUMED])
NETWORK_ENVELOPE_LOOPS_LEFT = 0.02
#: the coarser pattern's window edges lean this much less than the critical angle allows (ours [ASSUMED])
NETWORK_COARSE_EDGE_MARGIN_DEG = 5.0
#: … its pitch: the gap that stays open + (1 + this) printed lines, so a window stays open as printed (ours [ASSUMED],
#: as the lattice's fine holes: clearance + half a line)
NETWORK_COARSE_MARGIN_L = 0.5
#: … and a window is left out (whole) where it would take more than this share of a part's skin on a layer (ours
#: [ASSUMED]: a neck cut through would leave the head on nothing)
NETWORK_COARSE_KEEP = 0.5
#: the bar widths are measured on at most this many section parts, taken evenly over the layers (ours [ASSUMED]: a
#: sample; the cat has about 2,400)
NETWORK_WIDTH_SAMPLE = 4000

NETWORK_OPS = ("network_thicken", "network_solid", "network_coarsen")
#: the chains (the optimizer's candidate list) and the plain name of each design
THICK_CHAIN = "Thickened bars"
SOLID_CHAIN = "Solid shape (bar pattern filled)"
COARSE_CHAIN = "Coarser pattern"
CHAINS = (THICK_CHAIN, SOLID_CHAIN, COARSE_CHAIN)
NAME_BITS = {"network_thicken": "thickened bars", "network_solid": "solid shape (bar pattern filled)",
             "network_coarsen": "coarser pattern"}
#: the element kinds the element check leaves to each design's own report: the pattern's holes are what it re-tiles
SKIP_KINDS = {"network_thicken": ("hole", "bore"), "network_solid": ("hole", "bore"), "network_coarsen": ("hole", "bore")}

_QUAD = 4                                              # buffer segments per quarter circle (bars, closings)


# --------------------------------------------------------------------------- #
# the layers as parts, and their loops
# --------------------------------------------------------------------------- #
def _area_floor(stack: SectionStack, profile=None) -> float:
    """Parts smaller than the slicer's noise are not material (`stack.noise_limits`)."""
    from .stack import noise_limits
    try:
        return float(noise_limits(stack, profile)["noise_area_mm2"])
    except Exception:                                  # (a stack with no profile and no meta)
        return 1e-6


def layer_parts(stack: SectionStack, profile=None) -> list[list]:
    """The polygons of every layer (its section ∪ its pillar drops), parts under the noise area left out."""
    floor = _area_floor(stack, profile)
    out = []
    for k in range(stack.n_layers):
        g = layer_geometry(stack, k)
        out.append([p for p in section_parts(g) if float(p.area) > floor] if g is not None and not g.is_empty else [])
    return out


def _find(parent: list, a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def loop_count(parts: Sequence[Sequence], *, cancel=None) -> tuple[int, int, dict]:
    """(through-loops, bodies, counts) of a stack given as its parts per layer (`layer_parts`).  Loops = the cycle rank
    of the graph of parts (an edge where two parts of neighbouring layers overlap) + the section holes that run
    through, joined across layers, open at an end (a hole covered both below and above is a closed hollow, no loop)."""
    base, n = [], 0
    for ps in parts:
        base.append(n)
        n += len(ps)
    parent = list(range(n))
    edges = 0
    for k in range(len(parts) - 1):
        if cancel is not None and k % 32 == 0:
            _check(cancel)
        lo, hi = parts[k], parts[k + 1]
        if not lo or not hi:
            continue
        for i, j in _overlapping(lo, hi):
            edges += 1
            ra, rb = _find(parent, base[k] + i), _find(parent, base[k + 1] + j)
            if ra != rb:
                parent[ra] = rb
    bodies = len({_find(parent, i) for i in range(n)}) if n else 0
    cycles = max(0, edges - n + bodies)
    # the holes of the sections, joined across layers where they overlap
    holes = [[Polygon(r) for p in ps for r in p.interiors] for ps in parts]
    hb, m = [], 0
    for hs in holes:
        hb.append(m)
        m += len(hs)
    hpar = list(range(m))
    for k in range(len(holes) - 1):
        if not holes[k] or not holes[k + 1]:
            continue
        for i, j in _overlapping(holes[k], holes[k + 1]):
            ra, rb = _find(hpar, hb[k] + i), _find(hpar, hb[k + 1] + j)
            if ra != rb:
                hpar[ra] = rb
    tubes: dict = {}
    for k, hs in enumerate(holes):
        for i, h in enumerate(hs):
            tubes.setdefault(_find(hpar, hb[k] + i), []).append((k, h))
    open_tubes = 0
    for lst in tubes.values():
        k0, k1 = min(k for k, _ in lst), max(k for k, _ in lst)
        bot = shapely.union_all([h for k, h in lst if k == k0])
        top = shapely.union_all([h for k, h in lst if k == k1])
        if not (_covered(parts, k0 - 1, bot) and _covered(parts, k1 + 1, top)):
            open_tubes += 1
    return cycles + open_tubes, bodies, {"parts": n, "joins": edges, "cycles": cycles, "hole_runs": len(tubes),
                                         "open_hole_runs": open_tubes}


def _overlapping(lo: Sequence, hi: Sequence) -> list:
    """[(i, j)] of the polygons of two neighbouring layers whose insides overlap (touching edges are no overlap)."""
    if not lo or not hi:
        return []
    tree = shapely.STRtree(hi)
    a, b = tree.query(np.asarray(lo, dtype=object), predicate="intersects")
    if len(a) == 0:
        return []
    keep = shapely.relate_pattern(np.asarray(lo, dtype=object)[a], np.asarray(hi, dtype=object)[b], "T********")
    return [(int(i), int(j)) for i, j, ok in zip(a, b, keep) if ok]


#: a hole is closed at an end when the layer beyond covers this share of it (as `elements.ROOFED_SHARE`) [ASSUMED]
_COVERED = 0.98


def _covered(parts, k: int, g) -> bool:
    if k < 0 or k >= len(parts) or not parts[k] or g.is_empty or g.area <= 0:
        return False
    return float(shapely.union_all(parts[k]).intersection(g).area) >= _COVERED * float(g.area)


def stack_loops(stack: SectionStack, profile=None, *, cancel=None) -> int:
    return loop_count(layer_parts(stack, profile), cancel=cancel)[0]


def _check(cancel) -> None:
    if cancel is None:
        return
    if hasattr(cancel, "check"):
        cancel.check()
    elif callable(cancel) and cancel():
        from ..progress import Cancelled
        raise Cancelled("cancelled")


# --------------------------------------------------------------------------- #
# bar widths
# --------------------------------------------------------------------------- #
def part_width_mm(p) -> float:
    """The diameter of the widest circle in the part (mm): a round bar's thickness, whatever its lean — to 0.1 µm
    (a part a millimetre wide takes long to measure to a nanometre, and nothing here needs it)."""
    try:
        return 2.0 * float(shapely.maximum_inscribed_circle(p, 1e-4).length)
    except Exception:                                  # (a degenerate part)
        return 0.0


def _sample(parts: Sequence[Sequence], n_max: int) -> list:
    flat = [p for ps in parts for p in ps]
    if len(flat) <= n_max:
        return flat
    step = len(flat) / float(n_max)
    return [flat[int(i * step)] for i in range(n_max)]


# --------------------------------------------------------------------------- #
# the finding
# --------------------------------------------------------------------------- #
@dataclass
class BarNetwork:
    """What `find_bar_network` found (µm in every number; plain dicts through `as_dict`)."""
    found: bool
    loops: int                          # through-loops seen in the layers (graph cycles + open hole runs)
    loops_mesh: Optional[int]           # the mesh's own count (its genus) for a watertight one-body mesh, else None
    bodies: int
    parts: int                          # section parts in the model
    bar_um: tuple                       # (10th, 50th, 90th percentile) of the bar thickness (widest circle), µm;
    #                                     (0, 0, 0) when not measured (not one body, or too few loops to be a network)
    bar_mean_um: float                  # median mean width (2 × area / perimeter, the slicer's measure), µm
    bar_share: float                    # share of the measured section area in bars (thin and compact)
    trace_um: float                     # the min trace
    line_um: float                      # the printed line width
    height_um: float                    # the model's height as cut (layers × layer height)
    height_trace_um: Optional[float]    # the height at which the median bar is one trace thick
    height_trace_most_um: Optional[float]   # … at which 9 bars in 10 are (the 10th percentile bar)
    height_line_um: Optional[float]     # … at which the median bar is one printed line thick
    why: str                            # one plain sentence: why it is or is not a network
    counts: dict = field(default_factory=dict)      # the loop count's parts (cycles, hole runs)
    thin_share: float = 0.0             # share of the measured section area narrower than one trace (bars and walls)

    @property
    def loops_shown(self) -> int:
        """The count said to the user: the mesh's own when there is one, else the layers'."""
        return int(self.loops_mesh) if self.loops_mesh is not None else int(self.loops)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["bar_um"] = list(self.bar_um)
        d["loops_shown"] = self.loops_shown
        d["line"] = network_line(self)
        return d


def mesh_genus(mesh) -> Optional[int]:
    """(2 − Euler number) / 2 of a watertight mesh in one piece, else None."""
    try:
        if mesh is None or not bool(mesh.is_watertight):
            return None
        if int(getattr(mesh, "body_count", 1)) != 1:
            return None
        g = (2 - int(mesh.euler_number)) // 2
        return g if g >= 0 else None
    except Exception:
        return None


def _height_for(height_um: float, bar_um: float, target_um: float) -> Optional[float]:
    if not (bar_um > 0 and height_um > 0):
        return None
    return height_um * target_um / bar_um


def find_bar_network(source, profile, *, target_height_mm: Optional[float] = None,
                     max_width_mm: Optional[float] = None, mesh=None, genus: Optional[int] = None,
                     cancel=None) -> BarNetwork:
    """Is `source` a thin-bar network at this size, and what are its loops and bars (module doc)?  ``source`` = a
    `SectionStack` (used as it is), a trimesh mesh (scaled as the optimizer scales it: ``target_height_mm`` /
    ``max_width_mm``, else its own size) or a slice result with a mesh.  ``mesh``: the model's mesh, for its own loop
    count when ``source`` is a stack (or that count, ``genus``).  Qt-free; about a second on the cat (ours)."""
    genus_ = genus
    if isinstance(source, SectionStack):
        stack = source
    else:
        from .candidates import _source_stack
        m0 = getattr(source, "mesh", None) if getattr(source, "plan", None) is not None else source
        if mesh is None and hasattr(m0, "faces"):
            mesh = m0
        stack, _, _ = _source_stack(source, profile, target_height_mm, max_width_mm, None)
    trace = float(profile.min_trace_mm) * 1000.0
    line = float(profile.line_width_mm) * 1000.0
    parts = layer_parts(stack, profile)
    loops, bodies, counts = loop_count(parts, cancel=cancel)
    # the bars are measured only where they can decide (one body with enough loops): a part a millimetre wide with
    # hundreds of holes takes milliseconds to measure, and a model that is no network needs none of it
    sample = _sample(parts, NETWORK_WIDTH_SAMPLE) if bodies == 1 and loops >= NETWORK_MIN_LOOPS else []
    widths = np.array([part_width_mm(p) * 1000.0 for p in sample]) if sample else np.zeros(0)
    areas = np.array([float(p.area) * 1e6 for p in sample]) if sample else np.zeros(0)       # µm²
    thin = widths < trace
    bar = thin & (areas <= NETWORK_BAR_ELONGATION * np.maximum(widths, 1e-9) ** 2)
    means = np.array([2.0 * float(p.area) / float(p.length) * 1000.0
                      for p, b in zip(sample, bar) if b and p.length > 0]) if sample else np.zeros(0)
    if widths.size and areas.sum() > 0:
        tot = float(areas.sum())
        share = float(areas[bar].sum()) / tot           # the material in bars, not the count of parts
        thin_share = float(areas[thin].sum()) / tot
        ws = widths[bar] if bar.any() else widths       # (the bars' own thickness; every part when there is no bar)
        p10, p50, p90 = (float(v) for v in np.percentile(ws, [10, 50, 90]))
    else:
        p10 = p50 = p90 = 0.0
        share = thin_share = 0.0
    mean_w = float(np.median(means)) if means.size else 0.0
    height = float(stack.n_layers) * float(stack.layer_height_mm) * 1000.0
    genus = mesh_genus(mesh) if genus_ is None else int(genus_)
    shown = genus if genus is not None else loops
    found = bool(bodies == 1 and loops >= NETWORK_MIN_LOOPS and share >= NETWORK_MIN_BAR_SHARE and 0 < p50 < trace)
    if found:
        why = (f"one body of thin bars with {shown:,} through-loops; {share:.0%} of its section area is bars narrower "
               f"than one {trace:g} µm trace (the median bar {p50:.0f} µm)")
    elif bodies != 1:
        why = f"not one body ({bodies} bodies)" if bodies else "no material"
    elif loops < NETWORK_MIN_LOOPS:
        why = f"{shown:,} through-loop{'s' if shown != 1 else ''} (a network has at least {NETWORK_MIN_LOOPS})"
    elif thin_share >= NETWORK_MIN_BAR_SHARE and share < NETWORK_MIN_BAR_SHARE:
        why = (f"its thin parts are walls, not bars: {thin_share:.0%} of its section area is narrower than one "
               f"{trace:g} µm trace, {share:.0%} in bars (a bar's section is at most {NETWORK_BAR_ELONGATION:g} × its "
               "width² in area; a wall's is a long strip)")
    elif share < NETWORK_MIN_BAR_SHARE or not p50 < trace:
        why = (f"its material is mostly at least one {trace:g} µm trace wide ({share:.0%} of its section area in "
               f"bars, {thin_share:.0%} thinner than a trace)")
    else:                                              # (p50 == 0: nothing measured)
        why = "its bars could not be measured"
    return BarNetwork(found=found, loops=int(loops), loops_mesh=genus, bodies=int(bodies), parts=int(counts["parts"]),
                      bar_um=(round(p10, 1), round(p50, 1), round(p90, 1)), bar_mean_um=round(mean_w, 1),
                      bar_share=round(share, 3), trace_um=trace, line_um=round(line, 1), height_um=round(height, 1),
                      height_trace_um=_r(_height_for(height, p50, trace)),
                      height_trace_most_um=_r(_height_for(height, p10, trace)),
                      height_line_um=_r(_height_for(height, p50, line)), why=why, counts=counts,
                      thin_share=round(thin_share, 3))


def _r(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(float(v), 0)


def _mm_text(um: Optional[float]) -> str:
    if um is None:
        return "?"
    return f"{um / 1000.0:.1f} mm" if um >= 1000.0 else f"{um:.0f} µm"


def network_line(net) -> str:
    """One line (≤ 100 characters) for the optimizer's summary and the found panel."""
    d = net if isinstance(net, dict) else asdict(net)
    loops = d.get("loops_shown", d.get("loops_mesh") if d.get("loops_mesh") is not None else d.get("loops"))
    if not d.get("found"):
        return f"No bar network: {d.get('why', '')}"[:100]
    p50 = (d.get("bar_um") or (0, 0, 0))[1]
    out = (f"Bar network: {int(loops):,} through-loops, bars ≈ {p50:.0f} µm; one trace at "
           f"≈ {_mm_text(d.get('height_trace_um'))} tall")
    return out[:100]


def network_tip(net) -> str:
    """The finding in full (the line's tooltip)."""
    d = net if isinstance(net, dict) else asdict(net)
    lo, md, hi = d.get("bar_um") or (0, 0, 0)
    lm = d.get("loops_mesh")
    lines = [d.get("why", "")[:1].upper() + d.get("why", "")[1:] + ".",
             f"Section area in bars (thinner than one trace and compact): {float(d.get('bar_share') or 0):.0%}; "
             f"thinner than one trace in all: {float(d.get('thin_share') or 0):.0%}.",
             f"Through-loops: {d.get('loops', 0):,} seen in the layers"
             + (f", {lm:,} in the mesh (its genus)" if lm is not None else "") + ".",
             f"Bar thickness (the widest circle in a bar's section): {lo:.0f} / {md:.0f} / {hi:.0f} µm (10th / median / "
             f"90th percentile); mean width {d.get('bar_mean_um', 0):.0f} µm (2 × area / perimeter).",
             f"At {_mm_text(d.get('height_um'))} tall the median bar is {md:.0f} µm; it reaches one "
             f"{d.get('trace_um', 0):g} µm trace at about {_mm_text(d.get('height_trace_um'))} tall (9 bars in 10 at "
             f"{_mm_text(d.get('height_trace_most_um'))}) and one {d.get('line_um', 0):g} µm printed line at about "
             f"{_mm_text(d.get('height_line_um'))} (ours: the bars scale with the model)."]
    if not md:                                         # (not measured: no network to measure)
        lines = [lines[0], lines[2], "Bars not measured: the model is not one body with enough loops to be a network."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _widened(p, width_mm: float):
    """`p` grown to at least `width_mm` across (its widest circle): itself when already that wide."""
    w = part_width_mm(p)
    if w >= width_mm:
        return p
    # (the grown outline is a polygon inside the true round one — cos(π / 4 per quarter) of it — and the width is
    #  measured to 0.1 µm: both are added, so the bar is at least `width_mm` wide)
    c = math.cos(math.pi / (4.0 * _QUAD))
    return p.buffer(0.5 * width_mm / c - 0.5 * w + 1e-4, quad_segs=_QUAD)


def footprint(parts: Sequence, width_mm: float):
    """A layer as printed, roughly: every part narrower than `width_mm` drawn that wide (the slicer's one line)."""
    if not parts:
        return EMPTY
    return as_section(shapely.union_all([_widened(p, width_mm) for p in parts]))


def _closed(g, r: float):
    """`g` closed with radius r (gaps narrower than 2r filled), worked on `g` simplified by _SIMPLIFY × r (the outline
    a closing gives does not need the bars' own vertices) and joined with `g` itself, so it always holds `g`."""
    if g is None or g.is_empty or r <= 0:
        return g if g is not None else EMPTY
    gs = g.simplify(_SIMPLIFY * r, preserve_topology=True)
    return as_section(gs.buffer(r, quad_segs=_QUAD).buffer(-r, quad_segs=_QUAD).union(g))


#: the closings work on outlines simplified by this × their radius (ours [ASSUMED]: a 45 µm closing on a 0.9 µm
#: tolerance)
_SIMPLIFY = 0.02


def _hull_fill(g, r: float):
    """The solid shape of one layer's parts at radius r: grown by r, its holes filled, shrunk by r (a ring of thin bars
    becomes a disc — a plain closing leaves bridges between thin bars one bar wide, which break), joined with `g`."""
    if g is None or g.is_empty:
        return EMPTY
    gs = g.simplify(_SIMPLIFY * r, preserve_topology=True) if r > 0 else g
    grown = _filled(gs.buffer(r, quad_segs=_QUAD)) if r > 0 else _filled(gs)
    # (filled again after the join: a bar that runs just outside the shrunk outline would enclose a sliver with it)
    return _filled(as_section(shapely.union_all([grown.buffer(-r, quad_segs=_QUAD) if r > 0 else grown, g])))


def _filled(g):
    if g is None or g.is_empty:
        return EMPTY
    return as_section(shapely.union_all([Polygon(p.exterior) for p in section_parts(g)]))


def _merge_gap_mm(stack: SectionStack, profile) -> float:
    """The design gap between two one-trace bars that closes as printed: the gap that stays open (it carries the bead's
    growth with height) + the spread of the printed line past the trace."""
    n = max(1, stack.n_layers)
    return float(profile.clearance_at_mm(n)) + max(0.0, float(profile.line_width_mm) - float(profile.min_trace_mm))


def _sig(g) -> bytes:
    return shapely.to_wkb(g, output_dimension=2) if g is not None and not g.is_empty else b""


def _new_stack(stack: SectionStack, sections: list, op: str, params: dict) -> SectionStack:
    return derive(stack, sections=sections, op=op, params=params)


def _volumes(a: SectionStack, b_sections: list) -> tuple[float, float]:
    """(added, removed) mm³ of `b_sections` against `a`."""
    h = float(a.layer_height_mm)
    add = rem = 0.0
    for x, y in zip(a.sections, b_sections):
        x = x if x is not None else EMPTY
        y = y if y is not None else EMPTY
        if x.is_empty and y.is_empty:
            continue
        i = float(x.intersection(y).area) if not (x.is_empty or y.is_empty) else 0.0
        add += (float(y.area) - i) * h
        rem += (float(x.area) - i) * h
    return add, rem


# --------------------------------------------------------------------------- #
# the solid shape the bars outline, and its skin
# --------------------------------------------------------------------------- #
def envelope(stack: SectionStack, profile, *, loops0: Optional[int] = None, cancel=None) -> tuple[list, float, int]:
    """(sections, radius mm, loops left) of the solid shape the bars outline (`network_solid`): every layer grown by the
    smallest radius of NETWORK_ENVELOPE_RADII_T × the min trace that leaves at most NETWORK_ENVELOPE_LOOPS_LEFT of the
    loops open (the last tried when none does), filled and shrunk back (`_hull_fill`).  Cached on the stack's
    meta for the run (the coarser pattern is cut from the same shape)."""
    key = (_fingerprint(stack), round(float(profile.min_trace_mm), 9))
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    parts = layer_parts(stack, profile)
    if loops0 is None:
        loops0 = loop_count(parts, cancel=cancel)[0]
    allowed = int(math.floor(NETWORK_ENVELOPE_LOOPS_LEFT * max(0, loops0)))
    mt = float(profile.min_trace_mm)
    best = None
    layers = [as_section(shapely.union_all(ps)) if ps else EMPTY for ps in parts]
    for f in NETWORK_ENVELOPE_RADII_T:
        _check(cancel)
        r = float(f) * mt
        cache: dict = {}
        secs = []
        for k in range(stack.n_layers):
            g = layers[k]
            s = _sig(g)
            if s not in cache:
                cache[s] = _hull_fill(g, r)
            secs.append(cache[s])
        left = loop_count([section_parts(g) for g in secs], cancel=cancel)[0]
        best = (secs, r, left)
        if left <= allowed:
            break
    _ENV_CACHE.clear()                                 # (one shape at a time: the run's)
    _ENV_CACHE[key] = best
    return best


#: the last solid shape made (`envelope`): the thickened design measures its look on it, the coarser pattern is cut
#: from it — one run, one shape
_ENV_CACHE: dict = {}


def _fingerprint(st: SectionStack) -> tuple:
    """A cheap identity of a design: layer count, pillars, areas to 0.01 µm², bounds to 0.1 nm."""
    return (st.n_layers, len(st.pillars or []),
            tuple(round(float(s.area) * 1e8) if s is not None else 0 for s in st.sections),
            tuple(tuple(round(v * 1e7) for v in s.bounds) if s is not None and not s.is_empty else () for s in
                  st.sections[:: max(1, st.n_layers // 16)]))


def skin(env_sections: Sequence, depth_mm: float, layer_height_mm: float) -> list:
    """The skin of the solid shape, `depth_mm` deep: each layer minus its inside, where the inside also has the shape
    within the depth above and below (so a flat top or bottom is skin too)."""
    m = max(1, int(math.ceil(depth_mm / max(layer_height_mm, 1e-9))))
    n = len(env_sections)
    inner = [g.buffer(-depth_mm, quad_segs=_QUAD) if g is not None and not g.is_empty else EMPTY
             for g in env_sections]
    out = []
    for k in range(n):
        g = env_sections[k]
        if g is None or g.is_empty:
            out.append(EMPTY)
            continue
        ins = inner[k]
        for j in (k - m, k + m):
            if j < 0 or j >= n:
                ins = EMPTY
                break
            ins = ins.intersection(env_sections[j]) if not ins.is_empty else ins
        out.append(as_section(g.difference(ins)) if not ins.is_empty else g)
    return out


def look_share(stack: SectionStack, profile, env_sections: Sequence, *, cancel=None) -> Optional[float]:
    """The look (module doc): the share of the solid shape's outline you can see through — points along each layer's
    outline, every LOOK_STEP_T × the min trace, whose inward line one trace deep meets no material with every bar at
    its printed line width.  None when there is no outline."""
    L = float(profile.line_width_mm)
    d = float(profile.min_trace_mm)
    step = LOOK_STEP_T * d
    parts = layer_parts(stack, profile)
    tot = opened = 0
    for k, env in enumerate(env_sections):
        if k % 32 == 0:
            _check(cancel)
        if env is None or env.is_empty or k >= len(parts):
            continue
        segs = []
        for q in section_parts(env):
            ring = q.exterior
            n = max(4, int(ring.length / step))
            pts = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) * (ring.length / n)))
            nxt, prv = np.roll(pts, -1, axis=0), np.roll(pts, 1, axis=0)
            t = nxt - prv
            ln = np.hypot(t[:, 0], t[:, 1])
            ok = ln > 0
            inward = np.zeros_like(t)
            inward[ok] = np.column_stack([-t[ok, 1], t[ok, 0]]) / ln[ok, None]    # (CCW exterior: inside on the left)
            ends = pts + inward * d
            segs.append(shapely.linestrings(np.stack([pts[ok], ends[ok]], axis=1)))
        if not segs:
            continue
        segs = np.concatenate(segs)
        tot += len(segs)
        f = footprint(parts[k], L) if parts[k] else EMPTY
        if f.is_empty:
            opened += len(segs)
            continue
        shapely.prepare(f)
        opened += int(np.count_nonzero(~shapely.intersects(f, segs)))
    if tot <= 0:
        return None
    return opened / float(tot)


#: the look is sampled along the outline every this × the min trace (ours [ASSUMED]: a quarter trace)
LOOK_STEP_T = 0.25


# --------------------------------------------------------------------------- #
# the operators
# --------------------------------------------------------------------------- #
def network_thicken(stack: SectionStack, profile: Any, *, intent: str = "preserve", cancel=None,
                    **opts: Any) -> tuple[SectionStack, OpReport]:
    """D1d (module doc): bars at least one trace wide; gaps that close as printed joined.  Pure."""
    mt = float(profile.min_trace_mm)
    gap = _merge_gap_mm(stack, profile)
    parts = layer_parts(stack, profile)
    floor = _area_floor(stack, profile)
    loops0, _, _ = loop_count(parts, cancel=cancel)
    cache: dict = {}
    out = []
    changed = 0
    for k, sec in enumerate(stack.sections):
        if k % 16 == 0:
            _check(cancel)
        if sec is None or sec.is_empty or not parts[k]:
            out.append(sec)
            continue
        s = _sig(sec)
        if s not in cache:
            thick = as_section(shapely.union_all([sec] + [_widened(p, mt) for p in parts[k]]))
            new = _closed(thick, 0.5 * gap)
            new = as_section(shapely.set_precision(new, 1e-7))
            # (a sliver the closing or the grid left apart from every bar is no material: dropped)
            new = as_section(shapely.union_all([q for q in section_parts(new) if q.area > floor or q.intersects(sec)]))
            cache[s] = new
        new = cache[s]
        if new.symmetric_difference(sec).area > 1e-12:
            changed += 1
        out.append(new)
    st = _new_stack(stack, out, "network_thicken", {"trace_um": round(mt * 1000, 1)})
    loops1 = stack_loops(st, profile, cancel=cancel)
    merged = max(0, loops0 - loops1)
    share = (merged / float(loops0)) if loops0 else 0.0
    env_secs, _, _ = envelope(stack, profile, loops0=loops0, cancel=cancel)
    look = look_share(st, profile, env_secs, cancel=cancel)
    look0 = look_share(stack, profile, env_secs, cancel=cancel)
    add, rem = _volumes(stack, out)
    rep = OpReport(op="network_thicken",
                   params={"trace_um": round(mt * 1000, 1), "merge_gap_um": round(gap * 1000, 1),
                           "loops_before": int(loops0), "loops_after": int(loops1), "merge_share": round(share, 3),
                           "look": None if look is None else round(look, 3),
                           "look_before": None if look0 is None else round(look0, 3), "intent": intent})
    rep.summary = (f"Bars drawn at least one trace ({mt * 1000:.0f} µm) wide on {changed} layer(s); {loops1:,} of the "
                   f"pattern's {loops0:,} loops stay open ({share:.0%} merge as printed)")
    rep.details = [f"every bar narrower than the {mt * 1000:.0f} µm min trace is drawn that wide — nothing is removed",
                   f"gaps narrower than {gap * 1000:.0f} µm (the gap that stays open at this height plus the printed "
                   "line's spread past the trace) close as printed, so they are joined in the design",
                   f"the look kept: {_pct(look)} of the shape's outline can be seen through as printed (the model as "
                   f"it is: {_pct(look0)})"]
    rep.added_mm3, rep.removed_mm3 = float(add), float(rem)
    rep.elements_before = {"loops": int(loops0)}
    rep.elements_after = {"loops": int(loops1)}
    return st, rep


def network_solid(stack: SectionStack, profile: Any, *, intent: str = "preserve", cancel=None,
                  **opts: Any) -> tuple[SectionStack, OpReport]:
    """D1b (module doc): the solid shape the bars outline.  Pure."""
    parts = layer_parts(stack, profile)
    loops0, _, _ = loop_count(parts, cancel=cancel)
    secs, r, left = envelope(stack, profile, loops0=loops0, cancel=cancel)
    out = [as_section(shapely.union_all([g, s])) if s is not None and not s.is_empty else g
           for g, s in zip(secs, stack.sections)]
    st = _new_stack(stack, out, "network_solid", {"closing_um": round(r * 1000, 1)})
    add, rem = _volumes(stack, out)
    rep = OpReport(op="network_solid", params={"closing_um": round(r * 1000, 1), "loops_before": int(loops0),
                                               "loops_after": int(left), "look": 0.0, "intent": intent})
    rep.summary = (f"The bar pattern filled: the solid shape its bars outline ({loops0:,} loops closed"
                   + (f", {left:,} left open" if left else "") + ")")
    rep.details = [f"each layer's bars closed over gaps up to {2 * r * 1000:.0f} µm and filled — the outline is the "
                   "bars' own; nothing outside it is added",
                   "offered when thickening the bars merges more of the pattern than a pattern keeps"]
    rep.added_mm3, rep.removed_mm3 = float(add), float(rem)
    rep.elements_before = {"loops": int(loops0)}
    rep.elements_after = {"loops": int(left)}
    return st, rep


def coarse_numbers(stack: SectionStack, profile) -> dict:
    """The coarser pattern's lattice (mm, °): bar b = the min trace, pitch P, window half-width a, vertical pitch Q,
    edge lean φ from vertical."""
    mt = float(profile.min_trace_mm)
    L = float(profile.line_width_mm)
    clr = float(profile.clearance_at_mm(max(1, stack.n_layers)))
    pitch = clr + (1.0 + NETWORK_COARSE_MARGIN_L) * L + mt
    # the critical angle is from the horizontal (envelope.py): an edge may lean (90° − θc) from the vertical
    phi = max(5.0, (90.0 - float(profile.critical_angle_deg)) - NETWORK_COARSE_EDGE_MARGIN_DEG)
    a = 0.5 * (pitch - mt)
    q = pitch / math.tan(math.radians(phi))
    return {"bar": mt, "pitch": pitch, "a": a, "q": q, "phi_deg": phi, "bz": a / math.tan(math.radians(phi))}


def _voids_at(z: float, bounds: tuple, num: dict, origin: tuple = (0.0, 0.0, 0.0)) -> list:
    """The windows' plan sections at height z: [(id, square turned 45°)] of the octahedra |x−cx|/a + |y−cy|/a +
    |z−cz|/bz ≤ 1 of two lattices (corners and centres of the P × P × Q cells from `origin`) cut at z."""
    P, Q, a, bz = num["pitch"], num["q"], num["a"], num["bz"]
    ox, oy, oz = origin
    x0, y0, x1, y1 = bounds[0] - ox, bounds[1] - oy, bounds[2] - ox, bounds[3] - oy
    z = z - oz
    out = []
    for off in (0.0, 0.5):
        kz0 = math.floor((z - bz) / Q - off) - 1
        kz1 = math.ceil((z + bz) / Q - off) + 1
        for kz in range(kz0, kz1 + 1):
            cz = (kz + off) * Q
            rho = a * (1.0 - abs(z - cz) / bz)
            if rho <= 0:
                continue
            i0, i1 = math.floor((x0 - rho) / P - off) - 1, math.ceil((x1 + rho) / P - off) + 1
            j0, j1 = math.floor((y0 - rho) / P - off) - 1, math.ceil((y1 + rho) / P - off) + 1
            for i in range(i0, i1 + 1):
                cx = (i + off) * P + ox
                for j in range(j0, j1 + 1):
                    cy = (j + off) * P + oy
                    out.append(((off, i, j, kz), Polygon([(cx + rho, cy), (cx, cy + rho), (cx - rho, cy),
                                                         (cx, cy - rho)])))
    return out


def network_coarsen(stack: SectionStack, profile: Any, *, intent: str = "preserve", cancel=None,
                    **opts: Any) -> tuple[SectionStack, OpReport]:
    """D1g (module doc): the solid shape's skin, one trace deep, with diamond windows.  Pure."""
    num = coarse_numbers(stack, profile)
    parts = layer_parts(stack, profile)
    loops0, _, _ = loop_count(parts, cancel=cancel)
    env_secs, r, _ = envelope(stack, profile, loops0=loops0, cancel=cancel)
    sk = skin(env_secs, num["bar"], float(stack.layer_height_mm))
    # the lattice is anchored at the model's own corner (the same windows for the same model, at any place)
    bxs = [g.bounds for g in env_secs if g is not None and not g.is_empty]
    if not bxs:
        return stack, OpReport(op="network_coarsen", summary="Nothing to change: the model has no material")
    origin = (min(b[0] for b in bxs), min(b[1] for b in bxs), 0.0)
    # pass 1: every window that would take more than NETWORK_COARSE_KEEP of a part's skin on any of its layers (a neck
    # cut through: the head would stand on nothing) is left out whole — a window is cut whole or not at all, so no
    # window ever gets a flat top
    voids: list = []
    bad: set = set()
    for k, g in enumerate(sk):
        if k % 16 == 0:
            _check(cancel)
        if g is None or g.is_empty:
            voids.append([])
            continue
        vs = [(i, q) for i, q in _voids_at(float(stack.z_mm[k]), g.bounds, num, origin) if q.intersects(g)]
        voids.append(vs)
        if not vs:
            continue
        for part in section_parts(g):
            hit = [(i, q) for i, q in vs if q.intersects(part)]
            if not hit:
                continue
            gone = float(part.intersection(shapely.union_all([q for _, q in hit])).area)
            if gone > NETWORK_COARSE_KEEP * float(part.area):
                bad.update(i for i, _ in hit)
    out = []
    for k, g in enumerate(sk):
        if g is None or g.is_empty:
            out.append(EMPTY)
            continue
        cut = [q for i, q in voids[k] if i not in bad]
        new = as_section(g.difference(shapely.union_all(cut))) if cut else g
        out.append(as_section(shapely.set_precision(new, 1e-7)) if not new.is_empty else EMPTY)
    n_windows = len({i for vs in voids for i, _ in vs} - bad)
    st = _new_stack(stack, out, "network_coarsen", {"pitch_um": round(num["pitch"] * 1000, 1)})
    loops1 = stack_loops(st, profile, cancel=cancel)
    look = look_share(st, profile, env_secs, cancel=cancel)
    add, rem = _volumes(stack, out)
    rep = OpReport(op="network_coarsen",
                   params={"pitch_um": round(num["pitch"] * 1000, 1), "bar_um": round(num["bar"] * 1000, 1),
                           "edge_deg": round(num["phi_deg"], 1), "window_um": round(2 * num["a"] * 1000, 1),
                           "windows": int(n_windows), "windows_left_out": len(bad),
                           "loops_before": int(loops0), "loops_after": int(loops1),
                           "look": None if look is None else round(look, 3), "intent": intent})
    rep.summary = (f"A coarser pattern: {n_windows:,} diamond window(s) up to {2 * num['a'] * 1000:.0f} µm wide every "
                   f"{num['pitch'] * 1000:.0f} µm in a skin one trace ({num['bar'] * 1000:.0f} µm) deep — "
                   f"{loops1:,} loops for the original's {loops0:,}")
    rep.details = [f"the windows' edges lean at most {num['phi_deg']:.0f}° from upright, so each closes with a pointed "
                   "top that prints without support",
                   f"the windows are as small as stays open as printed (the gap that stays open plus one and a half "
                   f"printed lines); the skin follows the solid shape the bars outline",
                   f"a window that would take more than {NETWORK_COARSE_KEEP:.0%} of a part's skin on a layer (a neck "
                   f"cut through) is left out whole: {len(bad):,} left out"]
    rep.details += [
                   f"the look kept: {_pct(look)} of the shape's outline can be seen through as printed"]
    rep.added_mm3, rep.removed_mm3 = float(add), float(rem)
    rep.elements_before = {"loops": int(loops0)}
    rep.elements_after = {"loops": int(loops1)}
    return st, rep


def _pct(v: Optional[float]) -> str:
    return "?" if v is None else f"{v:.0%}"


# --------------------------------------------------------------------------- #
# for the optimizer and the app
# --------------------------------------------------------------------------- #
def chains(intent: str) -> list:
    """The network designs' chains (name, [(operator, opts)]): each ends in the optimizer's support, then its repair
    and checks.  Thickened first ("first answer"); the solid shape; the coarser pattern."""
    mode = "solid" if intent == "solid" else "shell"
    return [(THICK_CHAIN, [("network_thicken", {}), ("widen_below", {"mode": mode})]),
            (SOLID_CHAIN, [("network_solid", {}), ("widen_below", {"mode": "solid"})]),
            (COARSE_CHAIN, [("network_coarsen", {}), ("widen_below", {"mode": mode})])]


def network_op(reps: Sequence) -> Optional[str]:
    """The network operator a design's reports hold, else None."""
    return next((getattr(r, "op", "") for r in (reps or []) if getattr(r, "op", "") in NETWORK_OPS), None)


def network_report(reps: Sequence):
    return next((r for r in (reps or []) if getattr(r, "op", "") in NETWORK_OPS), None)


def skip_kinds(reps: Sequence) -> tuple:
    """The element kinds a network design re-tiles on purpose (`elements.judge` leaves them to its report)."""
    op = network_op(reps)
    return SKIP_KINDS.get(op, ()) if op else ()


#: the designs that replace a network's pattern as a whole: an element they close is said with the design (it is
#: named in its warnings and ranks it down), never a reason to withhold it — the thickened bars keep the pattern, so
#: the element check holds for them as for any design
LOSSES_SAID = ("network_solid", "network_coarsen")


def losses_said(reps: Sequence) -> bool:
    return network_op(reps) in LOSSES_SAID


def symmetry_said(reps: Sequence, pair) -> list:
    """The reports of a design that replaces the pattern (LOSSES_SAID), with a change of its symmetry said in its
    network report as the lattice operator says its own: the rotational order of the outline seen from above, before
    and after, in the report's element counts, and the line "symmetry order a → b".  ``pair`` is the design's measured
    (model, design) order (`metrics.elements`' "symmetry"), taken on the design as offered — the support and the
    repair that make it print included — since those, not the pattern's fill alone, can change it.  The loss is still
    a loss (named in the warnings, ranked down).  The reports as they are when the order is kept, unknown or the
    design is another (a copy otherwise: reports are cached and shared)."""
    out = list(reps or [])
    rep = network_report(out)
    if rep is None or rep.op not in LOSSES_SAID or pair is None or len(pair) != 2:
        return out
    try:
        s0, s1 = int(pair[0]), int(pair[1])
    except (TypeError, ValueError):
        return out
    if s0 == s1:
        return out
    new = replace(rep, elements_before={**(rep.elements_before or {}), "symmetry": s0},
                  elements_after={**(rep.elements_after or {}), "symmetry": s1},
                  details=list(rep.details or []) + [f"symmetry order {s0} → {s1} (the outline seen from above, "
                                                     "of the design as offered: its support and repair included)"])
    return [new if r is rep else r for r in out]


def merge_too_much(rep) -> bool:
    """D1b's test on a thickened design's report."""
    p = getattr(rep, "params", None) or {}
    try:
        return float(p.get("merge_share") or 0.0) > NETWORK_MERGE_MAX
    except (TypeError, ValueError):
        return False


def design_line(c) -> str:
    """One line (≤ 100 characters) under a network design in the optimizer's list; '' for any other design."""
    rep = network_report(getattr(c, "ops", None) or [])
    if rep is None:
        return ""
    p = rep.params or {}
    if rep.op == "network_thicken":
        t = (f"Bars at least {p.get('trace_um', 0):.0f} µm; {p.get('loops_after', 0):,} of "
             f"{p.get('loops_before', 0):,} loops open ({_pct(p.get('merge_share'))} merge); look {_pct(p.get('look'))}")
    elif rep.op == "network_solid":
        t = f"The bar pattern filled: the solid shape of its {p.get('loops_before', 0):,}-loop bars"
    else:
        t = (f"{int(p.get('windows') or 0):,} diamond windows up to {p.get('window_um', 0):.0f} µm, bars "
             f"{p.get('bar_um', 0):.0f} µm; look {_pct(p.get('look'))} (seen through as printed)")
    return t[:100]


def merge_words(rep) -> str:
    """D1b's sentence for a thickened design that merges too much."""
    p = getattr(rep, "params", None) or {}
    return (f"{float(p.get('merge_share') or 0):.0%} of the pattern's {int(p.get('loops_before') or 0):,} loops merge "
            f"as printed with the bars one trace wide (more than the {NETWORK_MERGE_MAX:.0%} a thickened pattern may "
            "merge); the solid shape is offered instead")


def chain_verdict(chain_name: str, reps: Sequence, notes: Sequence, net_reps: dict, st) -> Optional[str]:
    """The optimizer's test of a network chain right after its operators ran, before any slice: why its design is not
    offered (D1b: the thickened bars merge too much; D1g: the coarser pattern keeps no more of the look), else None —
    then ``st.meta["network_why"]`` says why it is offered.  ``net_reps`` keeps this run's network reports by kind."""
    rep = network_report(reps)
    if rep is None:
        return "the network design could not be made" + (f" ({'; '.join(map(str, notes))})" if notes else "")
    net_reps[rep.op] = rep
    p = rep.params or {}
    if rep.op == "network_thicken":
        if merge_too_much(rep):
            return merge_words(rep)
        why = (f"the bars drawn one trace wide: {int(p.get('loops_after') or 0):,} of the pattern's "
               f"{int(p.get('loops_before') or 0):,} loops stay open as printed "
               f"({float(p.get('merge_share') or 0):.0%} merge)")
    elif rep.op == "network_solid":
        t = net_reps.get("network_thicken")
        why = ("the solid shape the bars outline, offered because " + (merge_words(t).split("; ")[0] if t is not None
                                                                       and merge_too_much(t) else
                                                                       "the thickened bars are not offered"))
    else:
        ok, why = coarse_offered(rep, net_reps.get("network_thicken"))
        if not ok:
            return why
        why = "a coarser pattern, offered because " + why
    if st is not None:
        st.meta["network_why"] = why
        st.meta["network_op"] = rep.op             # (merge of D1a and D1b / D1g: which network design this is)
    return None


def merge_record(net_reps: dict) -> dict:
    """The run's network numbers for the result's record: the loops kept and merged, the look of each design made."""
    out = {}
    for op, rep in (net_reps or {}).items():
        p = rep.params or {}
        out[op] = {k: p.get(k) for k in ("loops_before", "loops_after", "merge_share", "look", "windows", "pitch_um",
                                         "closing_um") if p.get(k) is not None}
    return out


def run_note(net: BarNetwork, net_reps: dict) -> str:
    """The run's first note: what was found, and how much of it merges as printed at this size."""
    t = net_reps.get("network_thicken")
    tail = ""
    if t is not None:
        p = t.params or {}
        tail = (f"; with the bars one trace wide {float(p.get('merge_share') or 0):.0%} of its loops merge as printed at "
                "this size")
    return (f"The model is a thin-bar network: {net.loops_shown:,} through-loops, bars about {net.bar_um[1]:.0f} µm "
            f"thick (one trace at about {_mm_text(net.height_trace_um)} tall, one printed line at about "
            f"{_mm_text(net.height_line_um)})" + tail + ".")


def coarse_offered(coarse_rep, thick_rep) -> tuple[bool, str]:
    """D1g: (offered?, the sentence) — the coarser pattern beside the others when it keeps more of the look (the share
    of the outline seen through as printed) than the thickened bars; the solid shape keeps none."""
    cl = (getattr(coarse_rep, "params", None) or {}).get("look")
    tl = (getattr(thick_rep, "params", None) or {}).get("look") if thick_rep is not None else None
    if cl is None:
        return False, "its look could not be measured (no skin)"
    ref = float(tl) if tl is not None else 0.0
    what = "the thickened bars" if tl is not None else "the solid shape"
    if float(cl) > ref:
        return True, (f"it keeps more of the look: {float(cl):.0%} of the outline seen through as printed, {what} "
                      f"{ref:.0%}")
    return False, (f"it keeps no more of the look: {float(cl):.0%} of the outline seen through as printed, {what} "
                   f"{ref:.0%}")


register("network_thicken", network_thicken)
register("network_solid", network_solid)
register("network_coarsen", network_coarsen)

for _n, _u, _d in (
        ("NETWORK_MIN_LOOPS", "loops", "how many through-loops a model of thin bars needs to be a thin-bar network"),
        ("NETWORK_MIN_BAR_SHARE", "share", "the share of a model's section area that must be bars (thinner than one "
                                           "trace and compact) for it to be a thin-bar network"),
        ("NETWORK_BAR_ELONGATION", "× width²", "the most area a thin section part may have, in its width squared, to "
                                              "be a bar's section rather than a wall's"),
        ("NETWORK_MERGE_MAX", "share", "the share of a network's loops that may merge as printed for the thickened "
                                       "design to be offered; above it the solid shape is offered instead"),
        ("NETWORK_ENVELOPE_RADII_T", "× min trace", "the closing radii tried for the solid shape a network's bars "
                                                    "outline, smallest first"),
        ("NETWORK_ENVELOPE_LOOPS_LEFT", "share", "the share of a network's loops the solid shape may leave open (the "
                                                 "first closing radius that leaves no more is used)"),
        ("NETWORK_COARSE_EDGE_MARGIN_DEG", "°", "how much less than the critical angle allows the coarser pattern's "
                                                "window edges lean from upright"),
        ("NETWORK_COARSE_MARGIN_L", "line widths", "the coarser pattern's pitch: the gap that stays open + (1 + this) "
                                                   "printed lines + one trace"),
        ("NETWORK_COARSE_KEEP", "share", "the most of a part's skin on one layer a window of the coarser pattern "
                                         "may take; a window that would take more is left out whole"),
        ("LOOK_STEP_T", "× min trace", "the step along each layer's outline at which the look (the share seen "
                                       "through) is sampled"),
        ("_COVERED", "share", "a hole of a layer is closed at an end (a hollow, no loop) when the layer beyond covers "
                              "this share of it"),
        ("_SIMPLIFY", "× radius", "the tolerance, as a share of a closing's radius, to which the outlines it works on "
                                  "are simplified"),
        ("NETWORK_WIDTH_SAMPLE", "parts", "the most section parts whose bar width is measured (a sample, evenly over "
                                          "the layers)")):
    _register_assumption(Assumption(_n, __name__, (lambda n=_n: globals()[n]), _u, _d,
                                    "ours, 1.9 (rows D1d, D1b, D1g) [ASSUMED]", "",
                                    "inner" if _n in ("NETWORK_WIDTH_SAMPLE", "LOOK_STEP_T", "_COVERED", "_SIMPLIFY")
                                    else "decides"))
