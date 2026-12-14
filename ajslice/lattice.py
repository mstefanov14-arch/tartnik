"""
ajslice.lattice — parametric lattice structures (v1.1 Phase 2; docs/PLAN_v1.1.md §2 B, docs/LATTICE.md).

The parametric build section builds lattice structures; a strut's angle follows the critical angle of the print (at
40°, a strut leans at 40° or MORE).

FROZEN API (the GUI lattice page is built from it — change it only on purpose):

    LATTICE_KINDS = ("pillar_strut", "truss", "logpile", "cellular")
    lattice(kind, profile, *, cell_um, nx, ny, nz=1, height_um=None, strut_angle_deg=None, strut_drops=1,
            node="plain", base_pad=False, cap=False, trim_dia_um=None, wall_um=None, cell_shape="hex", name=None,
            **opts) -> BuildPlan
    lattice_params(kind) -> list[dict]        # name, label, unit, default, min, max, help (+ type, choices, kinds)
    lattice_limits(kind, profile, **params) -> dict   # the valid ranges at this profile (live hints for the card)
    check_lattice(plan) -> list[Flag]         # the self-check: run_all_checks + SUPPORT from the deposits

What the AJ300 prints, and so what every family is built from: drop columns (one Arc per layer — pillars, struts,
nodes) and traces (one LWPOLYLINE per layer — rods, walls, the base pad's spiral, a cap's fill).

Families
* "pillar_strut" — the group's micro-lattice: vertical pillars on a square / hex grid plus struts that lean at ≥ the
  critical angle from pillar to pillar and meet at nodes (opts cell="x": two crossing struts per pillar pair and tier;
  cell="pyramid": struts from the cell's pillars up to an apex node over the cell centre). The AJD figure's "lattice"
  (leg angle 60° [ASSUMED]) is `strut_angle_deg=60`.
* "truss" — struts only, nodes are shared drops (opts cell="bcc": corners → body centre → corners; cell="octet":
  the non-horizontal members of an octet truss, face diagonals in the vertical planes).
* "logpile" — rows of single traces at a pitch (`cell_um`), turned 90° every `rods_layers` layers (opts), every other
  same-direction set optionally shifted by half a pitch (opts offset="half"). Each new set bridges the gaps of the set
  below, so the gap is bounded by the SUPPORT rule (a flat overhang FAILs at ≥ 3 × the allowed step in one layer:
  the edge gap between rods < 6 × dz / tan θc).
* "cellular" — 2.5D cell walls (`cell_shape` "hex" / "square" / "triangle", `wall_um`) extruded N layers (opts layers,
  or `height_um`); a wall up to 1.5 line widths thick is ONE trace on its centre line, a thicker wall is drawn as
  contour-parallel loops (the slicer's thick-wall style).

Struts (the rule): every strut leans at ≥ `strut_angle_deg` from the substrate, default = the ACTIVE profile's
critical angle θc; a value below θc raises ValueError naming θc. A strut that spans s µm horizontally takes
m = ceil(s / step) layers, step = dz / tan(angle) (and ≤ the measured lean step per drop when the preset has one), so
its real angle atan(m·dz / s) is never below the asked angle — the header gives both.

Common options: `base_pad` (a dense spiral pad under the lattice, `generators.pad_2d`, each layer rotated by the golden
angle — the current-collector contact), `cap` (a top plate grown from the lattice's top at the strut angle until it
closes, then `cap_layers` dense layers, deposits as the slicer draws sections), `trim_dia_um` (cut to an electrode
circle like the wavy walls' AutoCAD-style trim: partial cells kept, the cut inset by half a bead so the bead's outer
edge lands on the circle). Footprint default ≤ 8 mm (a larger one gets a FOOTPRINT WARN).

Self-check (optimized geometry never FAILs — parametric shapes must not either): every returned plan has 0 FAIL
flags from `check_lattice` with the profile it was made for. A parameter combination that would FAIL raises
ValueError naming the limit and the nearest valid value; nothing is silently clamped.

Units: mm in geometry and files, µm in every parameter and text the user reads. "(ours)" = ajslice's own numbers.
"""
from __future__ import annotations

import hashlib
import math
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from .model import BuildPlan, Column, Flag, PathFeature, ProcessProfile, Severity, record_dict

#: the four families (GUI order)
LATTICE_KINDS = ("pillar_strut", "truss", "logpile", "cellular")
#: v1.1: the kinds the app and the CLI offer.  Log-piles are dropped (an open woodpile needs bridges; with bridges
#: near impossible the rod gap must stay ≤ ~14 µm at 40°, a near-dense crosshatch). The generator stays in the library (and its tests) but is not offered.
OFFERED_KINDS = ("pillar_strut", "truss", "cellular")
#: plain-word names for the GUI card / CLI help
LATTICE_LABELS = {"pillar_strut": "Pillar-strut micro-lattice", "truss": "Truss (struts only)",
                  "logpile": "Log-pile (woodpile)", "cellular": "Cellular walls (2.5D)"}
#: cell types per family (opts["cell"]) — the first is the default.
#: v1.2 (struts converge to a node, then fan outward in the second half of each
#: unit cell): "node" is first for both strut families (the default and the first preset in the app); "diamond" (the
#: [001] diamond lattice, z-stretched so every strut is ≥ θc) is added to the truss family (docs/RESEARCH_v1.2.md §2)
CELL_TYPES = {"pillar_strut": ("node", "x", "pyramid"), "truss": ("node", "diamond", "octet")}
#: v1.2: older names still accepted per family (old projects / tests): the truss "bcc" is the node cell's geometry
CELL_ALIASES = {"truss": {"bcc": "node"}}
#: v1.2: cells that need a square grid (the diamond lattice's [001] orientation)
SQUARE_ONLY_CELLS = ("diamond",)
#: grid / wall shapes (`cell_shape`) per family — the first is the family's default in `lattice_params`
CELL_SHAPES = {"pillar_strut": ("hex", "square"), "truss": ("square", "hex"), "logpile": ("square",),
               "cellular": ("hex", "square", "triangle")}
#: node styles: "plain" = one drop at a node (a strut ends one step short of the node drop, which joins it);
#: "overlap" = the strut's own end drop lands ON the node too (a double drop: a bigger node) [ASSUMED]
NODE_STYLES = ("plain", "overlap")
#: logpile: every other same-direction set shifted by half a pitch ("half") or not ("none")
LOGPILE_OFFSETS = ("none", "half")
#: footprint above which a plan gets a FOOTPRINT WARN (no more than 8 mm wide)
FOOTPRINT_MAX_MM = 8.0
#: strut thickness in droplets: ArcR = drops × droplet / 2, capped like the slicer's struts at 3·d/2
STRUT_DROPS_MAX = 3


def _p(name, label, unit, default, lo, hi, help_, type_="float", choices=None, kinds=LATTICE_KINDS) -> dict:
    d = {"name": name, "label": label, "unit": unit, "default": default, "min": lo, "max": hi, "help": help_,
         "type": type_, "kinds": tuple(kinds)}
    if choices is not None:
        d["choices"] = tuple(choices)
    return d


def lattice_params(kind: str) -> list[dict]:
    """The parameters of one family, in card order: one dict per parameter with ``name`` (the `lattice()` keyword —
    keywords not in its signature go through ``**opts``), ``label``, ``unit`` (µm, °, "" for counts / choices),
    ``default`` (None = derived: see ``help``), ``min`` / ``max`` (static bounds; the profile-dependent ones, e.g. the
    strut angle ≥ θc, come from `lattice_limits`), ``help`` (one plain sentence), ``type`` ("int" / "float" / "bool" /
    "choice") and ``choices`` for a choice. ValueError for an unknown kind."""
    if kind not in LATTICE_KINDS:
        raise ValueError(f"unknown lattice kind {kind!r}; one of {', '.join(LATTICE_KINDS)}")
    strut_kinds = ("pillar_strut", "truss")
    P = []
    if kind == "pillar_strut":
        P.append(_p("cell_um", "Cell (pillar pitch)", "µm", 400.0, 60.0, 4000.0,
                    "Centre-to-centre distance of neighbouring pillars."))
    elif kind == "truss":
        P.append(_p("cell_um", "Cell", "µm", 400.0, 60.0, 4000.0,
                    "Width of one truss cell (corner node to corner node)."))
    elif kind == "logpile":
        P.append(_p("cell_um", "Rod pitch", "µm", 65.0, 30.0, 4000.0,
                    "Centre-to-centre distance of neighbouring rods; the gap between rods must stay below "
                    "6 × the allowed step per layer (each new set bridges it)."))
    else:
        P.append(_p("cell_um", "Cell", "µm", 400.0, 60.0, 4000.0,
                    "Cell size: pitch of the cell centres (hex: across flats)."))
    # 1.4: the app's card starts on a small example, 3 × 3 (was 10 × 10: a ~22 h, 139k-drop print); the
    # command line keeps its own --nx / --ny default
    P += [_p("nx", "Cells in x", "", 3, 1, 400, "Cells along x (footprint = cells × cell).", "int"),
          _p("ny", "Cells in y", "", 3, 1, 400, "Cells along y.", "int")]
    if kind in strut_kinds:
        P += [_p("nz", "Tiers", "", 1, 1, 200, "Cells stacked in z; each tier is as tall as its struts need at the "
                 "strut angle.", "int"),
              _p("height_um", "Height", "µm", None, 0.0, 20000.0,
                 "Optional lattice height (without pad / cap): the tiers share it and the struts steepen to fit; "
                 "never below the strut angle."),
              _p("strut_angle_deg", "Strut angle (min)", "°", None, 0.0, 90.0,
                 "Smallest strut angle from the substrate; default = the profile's critical angle, steeper allowed, "
                 "never shallower."),
              _p("strut_drops", "Strut thickness", "drops", 1, 1, STRUT_DROPS_MAX,
                 "Strut diameter in droplets (arc radius = drops × droplet / 2).", "int"),
              _p("node", "Node", "", "plain", None, None,
                 "plain = one drop at each node; overlap = the strut's end drop lands on the node too (bigger node).",
                 "choice", NODE_STYLES),
              _p("cell", "Cell type", "", CELL_TYPES[kind][0], None, None,
                 ("node = struts rise from the corners to a node at half height, then fan out to the top corners "
                  "(x: crossing struts; pyramid: up to an apex)." if kind == "pillar_strut" else
                  "node = struts rise from the corners to a node at half height, then fan out (diamond: 4 struts "
                  "per node; octet: the non-horizontal octet members)."), "choice", CELL_TYPES[kind]),
              _p("cell_shape", "Grid", "", CELL_SHAPES[kind][0], None, None,
                 "hex = nodes on a triangular (hexagonal) grid; square = a square grid.", "choice", CELL_SHAPES[kind])]
        if kind == "pillar_strut":
            P.append(_p("pillar_drops", "Pillar thickness", "drops", None, 1, STRUT_DROPS_MAX,
                        "Pillar diameter in droplets (default = the strut thickness).", "int"))
    elif kind == "logpile":
        P += [_p("nz", "Rod pairs", "", 4, 1, 2000, "Pairs of rod sets (0° + 90°) stacked.", "int"),
              _p("height_um", "Height", "µm", None, 0.0, 20000.0,
                 "Optional height instead of rod pairs: rounded to whole rod sets."),
              _p("rods_layers", "Layers per rod set", "", 1, 1, 200,
                 "Layers each rod set is printed (the rods stack on themselves) before the next set turns 90°.",
                 "int"),
              _p("offset", "Offset", "", "none", None, None,
                 "half = every other same-direction set shifted by half a pitch.", "choice", LOGPILE_OFFSETS),
              _p("wall_um", "Rod width", "µm", None, 0.0, 2000.0,
                 "Designed rod width; default one printed line (the preset's line width); wider rods are drawn as "
                 "several parallel traces.")]
    else:
        P += [_p("cell_shape", "Cell shape", "", "hex", None, None,
                 "hex = honeycomb; square; triangle.", "choice", CELL_SHAPES["cellular"]),
              _p("wall_um", "Wall thickness", "µm", None, 0.0, 2000.0,
                 "Designed wall thickness; default one printed line; up to 1.5 lines it is one trace, thicker walls "
                 "are drawn as contour loops."),
              _p("layers", "Layers", "", 20, 1, 5000, "Layer count of the walls (or give the height).", "int"),
              _p("height_um", "Height", "µm", None, 0.0, 20000.0,
                 "Optional wall height instead of the layer count (rounded to whole layers).")]
    P += [_p("base_pad", "Base pad", "", False, None, None,
             "A dense spiral pad under the lattice (current-collector contact), each layer rotated.", "bool"),
          _p("pad_layers", "Pad layers", "", 4, 1, 200, "Layers of the base pad.", "int"),
          _p("cap", "Cap", "", False, None, None,
             "A top plate grown from the lattice top at the strut angle until it closes, then dense layers.", "bool"),
          _p("cap_layers", "Cap plate layers", "", 4, 1, 200, "Dense layers of the cap once it has closed.", "int"),
          _p("trim_dia_um", "Trim to circle", "µm", None, 0.0, 20000.0,
             "Cut the lattice to an electrode circle of this diameter (AutoCAD-style trim; partial cells kept)."),
          _p("name", "Name", "", None, None, None,
             "Command / file stem; default from the family, cell and counts (e.g. Lattice_PS_X_400um_10x10x1).",
             "str")]
    return P


# --------------------------------------------------------------------------- #
# numbers from the profile
# --------------------------------------------------------------------------- #
#: logpile: the rods' edge gap is kept this far below the flat-overhang limit 6 × the allowed step [ASSUMED] (ours)
LOGPILE_GAP_MARGIN = 0.01
#: cap growth per layer = this × dz / tan(strut angle) — a 2 % margin under the allowed step [ASSUMED] (ours)
CAP_GROWTH_FACTOR = 0.98
#: cellular / logpile: walls up to this many line widths are ONE trace (the slicer's RING_WALL_MAX_LINES)
ONE_TRACE_MAX_LINES = 1.5
#: thick walls / wide rods: neighbouring traces this far apart, as a share of the line width (the pads' 15 % overlap)
TRACE_PITCH_FRACTION = 0.85
#: two drops closer than this (mm) on one layer are the same drop (node dedupe) (ours)
SAME_DROP_MM = 1e-7
#: disc / bead polygons of the design: segments per quarter circle (ours)
DESIGN_QUAD_SEGS = 8
#: v1.6: a contour loop's inset polygon lies at least (1 − this) × the inset from the region's outline — the
#: chords of an eroded corner (8 segments per quarter circle) fall short by 0.48 % (ours)
RING_INSET_TOL = 1e-2
_SQ3 = math.sqrt(3.0)


def _allowed_step_mm(profile: ProcessProfile) -> float:
    """The SUPPORT rule's allowed step per layer, dz / tan(θc) (mm) — dz at the growth SUPPORT judges at (the layer
    height, or with a fitted growth range the lowest low end: `ProcessProfile.lean_dz_mm`)."""
    return profile.lean_dz_mm(profile.layer_height_mm, None) / math.tan(math.radians(profile.critical_angle_deg))


def _profile_text(profile: ProcessProfile) -> str:
    lab = profile.preset_label or str(profile.nozzle_um)
    return f"preset {profile.nozzle_um} ({lab})"


def strut_angle(profile: ProcessProfile, strut_angle_deg: Optional[float] = None) -> tuple[float, float, str]:
    """(angle °, XY step per layer mm, where the angle comes from) of the struts. Default: the smallest angle that meets
    the profile's critical angle AND (with a measured preset) its lean step per drop; a given angle below either raises
    ValueError naming the limit.  The step is taken at the growth the leans are judged at (the layer height, or with a
    fitted growth range the low end of the pillars': `ProcessProfile.lean_dz_mm`), so the angle holds there."""
    crit = float(profile.critical_angle_deg)
    dz = profile.lean_dz_mm(profile.layer_height_mm, "pillar")
    lim = profile.max_lean_step_um / 1000.0 if profile.max_lean_step_um else None
    a_step = math.degrees(math.atan2(dz, lim)) if lim else None
    if strut_angle_deg is None:
        if a_step is not None and a_step > crit:
            at = (f"the {profile.layer_height_um:g} µm layer" if dz == profile.layer_height_mm else
                  f"{dz * 1000.0:.3g} µm per layer ({profile.lean_growth_text('pillar')})")
            ang, src = a_step, (f"the measured lean step {profile.max_lean_step_um:g} µm per drop at {at} (steeper "
                                f"than the critical angle {crit:g}°)")
        else:
            ang, src = crit, f"= the critical angle {crit:g}° of {_profile_text(profile)} (default)"
    else:
        ang = float(strut_angle_deg)
        if not 0.0 < ang <= 90.0:
            raise ValueError(f"strut_angle_deg must be in (0, 90] degrees from the substrate (got {ang:g})")
        if profile.below_critical(ang):
            raise ValueError(f"strut angle {ang:g}° is below the critical angle {crit:g}° of the active profile "
                             f"({_profile_text(profile)}): struts lean at the critical angle or MORE "
                             f"— nearest valid: {crit:g}°")
        if a_step is not None and ang < a_step - 1e-9:
            raise ValueError(f"strut angle {ang:g}° steps {dz / math.tan(math.radians(ang)) * 1000:.3f} µm per drop, "
                             f"above the measured lean step {profile.max_lean_step_um:g} µm of {_profile_text(profile)}"
                             f" (STEP) — nearest valid: {a_step:.2f}°")
        src = f"asked (≥ the critical angle {crit:g}°)"
    if ang >= 90.0 - 1e-9:
        raise ValueError("a 90° strut cannot span from node to node — use an angle below 90° (struts lean; pillars "
                         "are the vertical members)")
    step = dz / math.tan(math.radians(ang))
    if lim is not None:
        step = min(step, lim)
    return ang, step, src


def _layers_for(span_mm: float, step_mm: float) -> int:
    """Layers a strut needs to cross `span_mm` with at most `step_mm` per layer."""
    return max(1, int(math.ceil(span_mm / step_mm - 1e-9)))


def _angle_of(span_mm: float, layers: int, dz: float) -> float:
    return 90.0 if span_mm <= 1e-12 else math.degrees(math.atan2(layers * dz, span_mm))


# --------------------------------------------------------------------------- #
# grids
# --------------------------------------------------------------------------- #
class _Grid:
    """Nodes (N × 2, mm, centred on 0, 0), edges (i, j) and cells ((ids…), centre) of a square or hex grid."""

    def __init__(self, shape: str, a: float, nx: int, ny: int):
        self.shape, self.a = shape, a
        self.nx, self.ny = int(nx), int(ny)
        pts, idx = [], {}
        if shape == "square":
            for j in range(ny + 1):
                for i in range(nx + 1):
                    idx[(i, j)] = len(pts)
                    pts.append(((i - nx / 2.0) * a, (j - ny / 2.0) * a))
            nb = [((i, j), (i + 1, j)) for j in range(ny + 1) for i in range(nx)] + \
                 [((i, j), (i, j + 1)) for j in range(ny) for i in range(nx + 1)]
            cells = [((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)) for j in range(ny) for i in range(nx)]
        else:                                           # hex = triangular lattice: odd rows shifted by a/2
            h = a * _SQ3 / 2.0
            sh = a / 4.0 if ny >= 1 else 0.0
            for j in range(ny + 1):
                for i in range(nx + 1):
                    idx[(i, j)] = len(pts)
                    pts.append(((i - nx / 2.0) * a + (a / 2.0 if j % 2 else 0.0) - sh, (j - ny / 2.0) * h))
            nb = [((i, j), (i + 1, j)) for j in range(ny + 1) for i in range(nx)]
            cells = []
            for j in range(ny):
                for i in range(nx + 1):
                    if j % 2 == 0:
                        up, dn = [(i, j), (i + 1, j), (i, j + 1)], [(i, j + 1), (i + 1, j + 1), (i + 1, j)]
                        nb += [((i, j), (i, j + 1)), ((i, j), (i - 1, j + 1))]
                    else:
                        up, dn = [(i, j), (i + 1, j), (i + 1, j + 1)], [(i, j + 1), (i + 1, j + 1), (i, j)]
                        nb += [((i, j), (i, j + 1)), ((i, j), (i + 1, j + 1))]
                    for tri in (up, dn):
                        if all(t in idx for t in tri):
                            cells.append(tuple(tri))
            nb = [e for e in nb if e[0] in idx and e[1] in idx]
        self.pts = np.array(pts, dtype=float)
        self.edges = sorted({(min(idx[a_], idx[b_]), max(idx[a_], idx[b_])) for a_, b_ in nb})
        self.cells = []
        seen = set()
        for c in cells:
            ids = tuple(idx[t] for t in c)
            key = tuple(sorted(ids))
            if key in seen:
                continue
            seen.add(key)
            self.cells.append((ids, tuple(self.pts[list(ids)].mean(axis=0))))


# --------------------------------------------------------------------------- #
# drop columns under construction
# --------------------------------------------------------------------------- #
class _Col:
    __slots__ = ("id", "pts", "r", "layer", "role", "ends")

    def __init__(self, cid: str, r: float, layer: str, role: str):
        self.id, self.r, self.layer, self.role = cid, r, layer, role
        self.pts: dict = {}                     # k -> (x, y)
        self.ends: tuple = ()                   # a strut's two end nodes ((x, y, k), (x, y, k)) — designed junctions


#: two end nodes / drops are the same node when their centres agree to this (mm; they are computed from the same grid
#: points, so they agree to float rounding)
NODE_MATCH_MM = 1e-6


def _designed_junctions(cols: list, pairs: set) -> frozenset:
    """The pairs of columns this lattice joins ON PURPOSE (designed junctions are exempt — the
    CLEARANCE / CONVERGE checks skip exactly these pairs, `rules.constraints.designed_junctions`): a strut with every
    column that has a drop, or an end node, on either of its end nodes (the pillar / node drop it leaves from or lands
    on, and the other struts of that node), plus `pairs` recorded while building (the two struts of an X crossing,
    struts sharing a crossing drop). Two columns that only pass close to each other are NOT in it."""
    q = 1.0 / NODE_MATCH_MM
    at: dict = {}
    for c in cols:
        for k, (x, y) in c.pts.items():
            at.setdefault((k, round(x * q), round(y * q)), set()).add(c.id)
        for (x, y, k) in c.ends:
            at.setdefault((k, round(x * q), round(y * q)), set()).add(c.id)
    ids = {c.id for c in cols}
    out = set()
    for c in cols:
        for (x, y, k) in c.ends:
            for other in at.get((k, round(x * q), round(y * q)), ()):
                if other != c.id:
                    out.add((c.id, other) if c.id <= other else (other, c.id))
    for a_, b_ in pairs:
        if a_ != b_ and a_ in ids and b_ in ids:
            out.add((a_, b_) if a_ <= b_ else (b_, a_))
    return frozenset(out)


def _strut(cid: str, a_xy, ka: int, b_xy, kb: int, r: float, node: str) -> _Col:
    """A strut from node A (layer ka) to node B (layer kb > ka): one drop per layer on the straight line, the end
    nodes' own drops left to the node (plain) — with node="overlap" the strut's last drop lands ON node B as well."""
    c = _Col(cid, r, "PILLAR_STRUT", "strut")
    m = kb - ka
    ax, ay = a_xy
    bx, by = b_xy
    last = kb if node == "overlap" else kb - 1
    for k in range(ka + 1, last + 1):
        t = (k - ka) / m
        c.pts[k] = (ax + (bx - ax) * t, ay + (by - ay) * t)
    c.ends = ((float(ax), float(ay), int(ka)), (float(bx), float(by), int(kb)))
    return c


def _check_cancel(cancel) -> None:
    if cancel is not None:
        cancel.check()


def _dedupe_drops(cols: list, keep_double: bool, step_lim: Optional[float] = None,
                  pairs: Optional[set] = None, *, cancel=None) -> int:
    """Two struts' drops on the same spot of the same layer (an X crossing) are one drop (plain nodes): the later
    column skips it — unless the step it then makes from its drop below to its drop above (two layers in one printed
    drop) is above the measured lean step `step_lim` (STEP; the double drop stays). Returns how many were merged.
    `pairs` (v1.1) collects the (id, id) pairs that share a spot — designed junctions — whether merged or kept."""
    if keep_double and pairs is None:
        return 0
    seen: dict = {}
    n = 0
    q = 1.0 / SAME_DROP_MM
    for c in cols:
        _check_cancel(cancel)
        if c.role != "strut":
            for k, (x, y) in c.pts.items():
                seen[(k, round(x * q), round(y * q))] = c.id
    for c in cols:
        _check_cancel(cancel)
        if c.role != "strut":
            continue
        for k in sorted(c.pts):
            x, y = c.pts[k]
            key = (k, round(x * q), round(y * q))
            if key in seen and seen[key] != c.id:
                if pairs is not None:
                    pairs.add((seen[key], c.id))
                if keep_double:
                    continue
                lo, hi = c.pts.get(k - 1), c.pts.get(k + 1)
                if step_lim is not None and lo is not None and hi is not None and \
                        math.hypot(hi[0] - lo[0], hi[1] - lo[1]) > step_lim * (1.0 + 1e-9):
                    continue                    # a skipped drop would step too far per printed drop: keep both
                del c.pts[k]
                n += 1
            else:
                seen[key] = c.id
    return n


def _trim_cols(cols: list, R: float) -> tuple[list, int, int]:
    """AutoCAD-style trim of the drop columns to the electrode circle: each drop's outer edge inside radius R (centre
    within R − its radius). A strut keeps its one inside run (a straight strut crosses a circle once); a column
    entirely outside goes. Returns (columns, struts cut, columns removed)."""
    out, cut, gone = [], 0, 0
    for c in cols:
        Rt = R - c.r
        ins = {k: xy for k, xy in c.pts.items() if math.hypot(*xy) <= Rt + 1e-12}
        if not ins:
            gone += 1
            continue
        if len(ins) != len(c.pts):              # a straight strut crosses a circle once: its inside drops are one run
            cut += 1
        c.pts = ins
        out.append(c)
    return out, cut, gone


def _ground(cols: list, k_base: int, allowed: float) -> int:
    """Every column whose first drop has no drop below it within the allowed step (radius-aware) gets a vertical
    stack of drops under it down to the lattice base ("rim pillars" under struts entering the trim circle, or nodes
    left without the struts that held them). Returns how many columns were grounded."""
    by_k: dict = {}
    for c in cols:
        for k, (x, y) in c.pts.items():
            by_k.setdefault(k, []).append((x, y, c.r))
    n = 0
    for c in sorted(cols, key=lambda c: (min(c.pts), c.id)):
        k1 = min(c.pts)
        if k1 <= k_base:
            continue
        x, y = c.pts[k1]
        below = by_k.get(k1 - 1, [])
        ok = any(math.hypot(x - bx, y - by_) + max(0.0, c.r - br) <= allowed * (1.0 + 1e-9) + 1e-12
                 for bx, by_, br in below)
        if ok:
            continue
        for k in range(k_base, k1):
            c.pts[k] = (x, y)
            by_k.setdefault(k, []).append((x, y, c.r))
        if c.role == "strut":
            c.role = "strut+rim"
        n += 1
    return n


def _columns(cols: list, *, cancel=None) -> list[Column]:
    out = []
    for c in cols:
        _check_cancel(cancel)
        if not c.pts:
            continue
        ks = sorted(c.pts)
        centers = [(k, float(c.pts[k][0]), float(c.pts[k][1])) for k in ks]
        layer = "PILLAR_RIM" if c.role == "strut+rim" else c.layer
        out.append(Column(id=c.id, centers=centers, radius_mm=float(c.r), base_xy=(centers[0][1], centers[0][2]),
                          layer_name=layer))
    out.sort(key=lambda c: (c.k_start, c.id))
    return out


# --------------------------------------------------------------------------- #
# strut families
# --------------------------------------------------------------------------- #
def canonical_cell(kind: str, cell: Optional[str]) -> Optional[str]:
    """The cell type as built: None → the family's default (the first of CELL_TYPES), an alias (`CELL_ALIASES`, the
    old truss "bcc") → its cell. ValueError for a cell the family does not have."""
    if kind not in CELL_TYPES:
        return None
    if cell is None:
        return CELL_TYPES[kind][0]
    c = CELL_ALIASES.get(kind, {}).get(cell, cell)
    if c not in CELL_TYPES[kind]:
        raise ValueError(f"cell must be one of {', '.join(CELL_TYPES[kind])} (got {cell!r})")
    return c


def cell_span(kind: str, cell: str, shape: str, a: float) -> tuple[float, int]:
    """(horizontal span of one strut mm, strut levels per tier) of a strut cell of width `a` (mm) — v1.2 (items 4 /
    5). The tier is `levels` × the layers one strut needs at the strut angle, so its height h ≥ levels · span ·
    tan θ (ours):

    * node (both families): corners → a node over the cell centre at half height → corners: span = a/√2 (square),
      a/√3 (hex), 2 levels → h ≥ √2 · tan θ · a (square), 2 tan θ · a / √3 (hex);
    * diamond (truss, square grid): every member along ⟨111⟩ projected, span = √2 · a / 4, 4 levels → h ≥ √2 · tan θ · a
      (the z stretch s = tan θ / tan 35.26°: 1.187 at 40°, 2.020 at 55°);
    * x (pillar-strut): pillar to pillar, span = a, 1 level → h ≥ tan θ · a;
    * pyramid (pillar-strut): span = corner → centre, 1 level; octet (truss): span = a / 2, 2 levels."""
    cc = a / math.sqrt(2.0) if shape == "square" else a / _SQ3
    if kind == "pillar_strut":
        if cell == "x":
            return a, 1
        if cell == "node":
            return cc, 2
        return cc, 1                                         # pyramid
    if cell == "node":
        return cc, 2
    if cell == "diamond":
        return math.sqrt(2.0) * a / 4.0, 4
    return a / 2.0, 2                                        # octet


def _split(T: int, parts: int) -> list:
    """Layer offsets of the `parts` + 1 strut levels of a tier of T layers (as even as whole layers allow; every part ≥
    T // parts; the spare layers go to the upper parts, so a node sits at T // 2 as in v1.1)."""
    base, extra = divmod(int(T), int(parts))
    out, k = [0], 0
    for q in range(parts):
        k += base + (1 if q >= parts - extra else 0)
        out.append(k)
    return out


def _tiers(T_min: list, nz: int, height_layers: Optional[int], halves, what: str, dz_um: float,
           span_txt: str) -> list:
    """Layers per tier: the minimum each, or `height_layers` (the body's layer steps) shared by the tiers (the struts
    steepen to fit). `halves`: each tier is two half-tiers that must each reach T_min[0] (True), or (v1.2) an int: the
    number of strut levels per tier (diamond: 4)."""
    parts = (2 if halves else 1) if isinstance(halves, bool) else int(halves)
    need = parts * T_min[0]
    if height_layers is None:
        return [need] * nz
    if height_layers < need * nz:
        max_nz = height_layers // need
        raise ValueError(f"height {(height_layers + 1) * dz_um:g} µm is too low for {nz} tier(s) of {what}: each "
                         f"tier needs ≥ {need} layers ({need * dz_um:g} µm) for its struts to reach {span_txt} at the "
                         f"strut angle — nearest valid: height ≥ {(need * nz + 1) * dz_um:g} µm"
                         + (f", or nz ≤ {max_nz}" if max_nz >= 1 else "") + ", or a smaller cell")
    base, extra = divmod(height_layers, nz)
    return [base + (1 if t < extra else 0) for t in range(nz)]


def _build_struts(kind: str, cell: str, g: _Grid, *, k_base: int, nz: int, height_layers: Optional[int],
                  step: float, dz: float, r_strut: float, r_pillar: float, node: str, dz_um: float,
                  cancel=None) -> dict:
    """Pillars / struts / nodes of a pillar_strut or truss lattice (k from k_base). Returns {"cols", "spans",
    "tiers", "top_k", "counts"}."""
    a = g.a
    cols: list[_Col] = []
    spans: list[tuple[float, int]] = []                 # (span mm, layers) of every strut type built
    counts = {"pillars": 0, "struts": 0, "nodes": 0}
    crossings: set = set()                              # designed crossings (v1.1, the X cells' strut pairs)

    def node_col(cid, xy, k) -> None:
        c = _Col(cid, r_strut, "PILLAR_NODE", "node")
        c.pts[k] = (float(xy[0]), float(xy[1]))
        cols.append(c)
        counts["nodes"] += 1

    def strut(cid, axy, ka, bxy, kb) -> None:
        cols.append(_strut(cid, axy, ka, bxy, kb, r_strut, node))
        spans.append((math.hypot(bxy[0] - axy[0], bxy[1] - axy[1]), kb - ka))
        counts["struts"] += 1

    P = g.pts
    cell = canonical_cell(kind, cell)
    span, parts = cell_span(kind, cell, g.shape, a)
    if kind == "pillar_strut":
        tiers = _tiers([_layers_for(span, step)], nz, height_layers, parts,
                       f"{cell} cells" if cell == "node" else f"{cell.upper()} cells", dz_um,
                       f"{span * 1000:.1f} µm" + (" per half tier" if parts == 2 else ""))
        k = k_base
        bounds = [k]
        for m in tiers:
            k += m
            bounds.append(k)
        top = bounds[-1]
        for i, (x, y) in enumerate(P):
            _check_cancel(cancel)
            c = _Col(f"POST{i:04d}", r_pillar, "PILLAR_POST", "pillar")
            for kk in range(k_base, top + 1):
                c.pts[kk] = (float(x), float(y))
            cols.append(c)
        counts["pillars"] = len(P)
        for t in range(nz):
            _check_cancel(cancel)
            k0, k1 = bounds[t], bounds[t + 1]
            if cell == "x":
                for e, (i, j) in enumerate(g.edges):
                    _check_cancel(cancel)
                    strut(f"S{t}E{e:04d}a", P[i], k0, P[j], k1)
                    strut(f"S{t}E{e:04d}b", P[j], k0, P[i], k1)
                    crossings.add((f"S{t}E{e:04d}a", f"S{t}E{e:04d}b"))     # the X: they cross on purpose
            elif cell == "node":                          # v1.2: corners → node at half height → corners
                km = k0 + _split(k1 - k0, 2)[1]
                for ci, (ids, ctr) in enumerate(g.cells):
                    _check_cancel(cancel)
                    node_col(f"NODE{t}_{ci:04d}", ctr, km)
                    for n_, i in enumerate(ids):
                        strut(f"S{t}C{ci:04d}_{n_}u", P[i], k0, ctr, km)
                        strut(f"S{t}C{ci:04d}_{n_}d", ctr, km, P[i], k1)
            else:
                for ci, (ids, ctr) in enumerate(g.cells):
                    _check_cancel(cancel)
                    if t % 2 == 0:                        # corners (bottom) → apex over the centre (top)
                        for n_, i in enumerate(ids):
                            strut(f"S{t}C{ci:04d}_{n_}", P[i], k0, ctr, k1)
                        node_col(f"APEX{t}_{ci:04d}", ctr, k1)
                    else:                                 # apex (bottom) → corners (top): the inverted pyramid
                        for n_, i in enumerate(ids):
                            strut(f"S{t}C{ci:04d}_{n_}", ctr, k0, P[i], k1)
        return {"cols": cols, "spans": spans, "tiers": tiers, "top_k": top, "counts": counts, "pairs": crossings}
    # truss: struts only, nodes are shared drops
    if cell in SQUARE_ONLY_CELLS and g.shape != "square":
        raise ValueError(f"{cell} cells need a square grid (the [001] orientation: every strut along ⟨111⟩) — nearest "
                         "valid: cell_shape square")
    half_min = _layers_for(span, step)
    tiers = _tiers([half_min], nz, height_layers, parts, f"{cell} cells", dz_um,
                   f"{span * 1000:.1f} µm per " + ("half" if parts == 2 else "quarter") + " tier")
    k = k_base
    bounds = [k]
    for m in tiers:
        k += m
        bounds.append(k)
    top = bounds[-1]
    if cell == "diamond":
        _diamond(g, nx=g.nx, ny=g.ny, bounds=bounds, tiers=tiers, node_col=node_col, strut=strut)
    else:
        for t in range(nz + 1):                           # corner nodes at every tier boundary
            for i, xy in enumerate(P):
                node_col(f"N{t}_{i:04d}", xy, bounds[t])
    for t in range(nz):
        k0, k1 = bounds[t], bounds[t + 1]
        km = k0 + _split(tiers[t], 2)[1]
        if cell == "diamond":
            continue
        if cell == "node":                                # (the v1.1 "bcc": corners → body centre → corners)
            for ci, (ids, ctr) in enumerate(g.cells):
                node_col(f"BC{t}_{ci:04d}", ctr, km)
                for n_, i in enumerate(ids):
                    strut(f"S{t}C{ci:04d}_{n_}u", P[i], k0, ctr, km)
                    strut(f"S{t}C{ci:04d}_{n_}d", ctr, km, P[i], k1)
        else:                                             # octet: corners / cell centres ↔ edge midpoints
            if g.shape == "square":                     # face-centre nodes (deduped below at shared boundaries)
                for t2 in (t, t + 1):
                    for ci, (ids, ctr) in enumerate(g.cells):
                        node_col(f"FC{t2}_{ci:04d}", ctr, bounds[t2])
            edge_cells: dict = {}
            for ci, (ids, ctr) in enumerate(g.cells):
                for n_ in range(len(ids)):
                    e = (min(ids[n_], ids[(n_ + 1) % len(ids)]), max(ids[n_], ids[(n_ + 1) % len(ids)]))
                    edge_cells.setdefault(e, []).append(ctr)
            for e, (i, j) in enumerate(g.edges):
                mid = tuple((P[i] + P[j]) / 2.0)
                node_col(f"EM{t}_{e:04d}", mid, km)
                for side, xy in (("i", P[i]), ("j", P[j])):
                    strut(f"S{t}E{e:04d}{side}u", xy, k0, mid, km)
                    strut(f"S{t}E{e:04d}{side}d", mid, km, xy, k1)
                if g.shape == "square":
                    for n_, ctr in enumerate(edge_cells.get((i, j), [])):
                        strut(f"S{t}E{e:04d}c{n_}u", ctr, k0, mid, km)
                        strut(f"S{t}E{e:04d}c{n_}d", mid, km, ctr, k1)
    # one node drop per (spot, layer): face-centre nodes of neighbouring tiers coincide at the shared boundary
    uniq, seen = [], set()
    for c in cols:
        if c.role == "node":
            (kk, (x, y)), = c.pts.items()
            key = (kk, round(x * 1e7), round(y * 1e7))
            if key in seen:
                counts["nodes"] -= 1
                continue
            seen.add(key)
        uniq.append(c)
    return {"cols": uniq, "spans": spans, "tiers": tiers, "top_k": top, "counts": counts, "pairs": crossings}


#: v1.2: the diamond lattice in the [001] orientation, in quarters of the cell width: the atoms of each of the four
#: levels of a cubic cell (two FCC sublattices offset by (a/4, a/4, a/4)), and the two up-bonds of an atom on an even
#: (FCC "A") or odd ("B") level — every member along ⟨111⟩ projected, 2 up + 2 down per atom (ours)
DIAMOND_LEVEL_SITES = (((0, 0), (2, 2)), ((1, 1), (3, 3)), ((0, 2), (2, 0)), ((1, 3), (3, 1)))
DIAMOND_UP_BONDS = (((1, 1), (-1, -1)), ((1, -1), (-1, 1)))


def diamond_sites(nx: int, ny: int, nz: int) -> tuple[list, list]:
    """The atoms and bonds of an nx × ny × nz diamond lattice in quarter-cell integer coordinates: (atoms, bonds),
    atoms = [(j, qx, qy)] for levels j = 0 … 4·nz, bonds = [((j, qx, qy), (j + 1, qx', qy'))]. Only atoms inside the
    footprint [0, 4nx] × [0, 4ny]; an atom above the bottom level with no bond from below (it would start in mid-air),
    and an atom with no bond at all, is left out with its bonds (bottom to top, so nothing is left hanging)."""
    sites = []
    for j in range(4 * nz + 1):
        lv = set()
        for ox, oy in DIAMOND_LEVEL_SITES[j % 4]:
            for qx in range(ox, 4 * nx + 1, 4):
                for qy in range(oy, 4 * ny + 1, 4):
                    lv.add((qx, qy))
        sites.append(lv)
    kept = [set() for _ in sites]
    bonds = []
    kept[0] = set(sites[0])
    for j in range(4 * nz):
        ups = DIAMOND_UP_BONDS[j % 2]
        for (qx, qy) in sorted(kept[j]):
            for dx, dy in ups:
                q = (qx + dx, qy + dy)
                if q in sites[j + 1]:
                    bonds.append(((j, qx, qy), (j + 1, q[0], q[1])))
                    kept[j + 1].add(q)
    used = {b[0] for b in bonds} | {b[1] for b in bonds}
    atoms = sorted(a_ for a_ in used)
    return atoms, bonds


def _diamond(g: "_Grid", *, nx: int, ny: int, bounds: list, tiers: list, node_col, strut) -> None:
    """The diamond truss on the square grid `g` (`diamond_sites`): one node drop per atom at its level's layer, one
    strut per bond. Level j of tier t = j // 4 sits at bounds[t] + `_split`(tiers[t], 4)[j % 4]."""
    a = g.a
    X0, Y0 = -nx * a / 2.0, -ny * a / 2.0
    nz = len(tiers)
    level_k = []
    for t in range(nz):
        sp = _split(tiers[t], 4)
        level_k += [bounds[t] + sp[q] for q in range(4)]
    level_k.append(bounds[nz])
    atoms, bonds = diamond_sites(nx, ny, nz)

    def xy(qx: int, qy: int) -> tuple[float, float]:
        return (X0 + qx * a / 4.0, Y0 + qy * a / 4.0)
    for (j, qx, qy) in atoms:
        node_col(f"D{j}_{qx}_{qy}", xy(qx, qy), level_k[j])
    for (j, qx, qy), (j1, px, py) in bonds:
        strut(f"S{j}D{qx}_{qy}_{px}_{py}", xy(qx, qy), level_k[j], xy(px, py), level_k[j1])


# --------------------------------------------------------------------------- #
# trace families
# --------------------------------------------------------------------------- #
def _circle_path(R: float, k: int, pid: str, layer: str, start_deg: float = 0.0) -> PathFeature:
    """A full circle as ONE closed 2-bulge LWPOLYLINE (the pads' outline form)."""
    a = math.radians(start_deg)
    v = [(-R * math.cos(a), -R * math.sin(a)), (R * math.cos(a), R * math.sin(a))]
    return PathFeature(k=k, kind="outline", vertices=v, bulges=[1.0, 1.0], closed=True, layer_name=layer, id=pid)


def _clip_lines(lines: list, clip) -> list:
    """Straight polylines (lists of (x, y)) clipped to `clip` (a polygon) → the inside pieces."""
    out = []
    for ln in lines:
        g = shapely.intersection(LineString(ln), clip)
        for part in shapely.get_parts(g):
            if part.geom_type == "LineString" and part.length > 1e-9:
                out.append([tuple(map(float, q)) for q in part.coords])
    return out


def _chains(segments: list) -> list:
    """Collinear consecutive segments merged into long straight lines (square / triangle walls)."""
    q = 1e7
    key = lambda p: (round(p[0] * q), round(p[1] * q))
    by_dir: dict = {}
    for a_, b_ in segments:
        ang = round(math.degrees(math.atan2(b_[1] - a_[1], b_[0] - a_[0])) % 180.0, 6) % 180.0
        by_dir.setdefault(ang, []).append((a_, b_))
    out = []
    for ang, segs in sorted(by_dir.items()):
        d = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
        nxt, has_prev = {}, set()
        pos = {}
        for a_, b_ in segs:
            if (b_[0] - a_[0]) * d[0] + (b_[1] - a_[1]) * d[1] < 0:
                a_, b_ = b_, a_
            nxt[key(a_)] = key(b_)
            has_prev.add(key(b_))
            pos[key(a_)], pos[key(b_)] = a_, b_
        for s in sorted(k for k in nxt if k not in has_prev):
            line = [pos[s]]
            cur = s
            while cur in nxt:
                cur = nxt[cur]
                line.append(pos[cur])
            out.append([line[0], line[-1]])
    return out


def _euler_paths(segments: list) -> list:
    """Every segment drawn exactly once with as few open paths as the graph allows (odd nodes paired by virtual edges,
    an Euler circuit split at them): the honeycomb's walls. Returns [(vertices, closed)]."""
    import networkx as nx
    q = 1e7
    key = lambda p: (round(p[0] * q), round(p[1] * q))
    G = nx.MultiGraph()
    pos = {}
    for a_, b_ in segments:
        ka, kb = key(a_), key(b_)
        if ka == kb:
            continue
        pos[ka], pos[kb] = a_, b_
        G.add_edge(ka, kb, real=True)
    out = []
    for comp in sorted(nx.connected_components(G), key=lambda s: min(s)):
        H = G.subgraph(comp).copy()
        odd = sorted((n for n in H.nodes if H.degree(n) % 2), key=lambda n: (n[1], n[0]))
        for i in range(0, len(odd), 2):
            H.add_edge(odd[i], odd[i + 1], real=False)
        start = odd[0] if odd else min(H.nodes)
        cur: list = []
        circuit = list(nx.eulerian_circuit(H, source=start, keys=True))
        if odd:                                   # rotate the circuit to start just after a virtual edge
            j = next(i for i, (u, v, kk) in enumerate(circuit) if not H.edges[u, v, kk]["real"])
            circuit = circuit[j + 1:] + circuit[:j + 1]
        for u, v, kk in circuit:
            if not H.edges[u, v, kk]["real"]:
                if len(cur) >= 2:
                    out.append(([pos[n] for n in cur], False))
                cur = []
                continue
            if not cur:
                cur = [u]
            cur.append(v)
        if len(cur) >= 2:
            closed = not odd and cur[0] == cur[-1]
            out.append(([pos[n] for n in (cur[:-1] if closed else cur)], closed))
    return out


def _ring_paths(region, inset0: float, pitch: float, k: int, prefix: str, layer: str) -> list:
    """Contour-parallel loops of `region` at insets inset0, inset0 + pitch, … (the slicer's thick-wall style)."""
    out = []
    j = 0
    bnd = None
    while True:
        inset = inset0 + j * pitch
        g = region.buffer(-inset, quad_segs=8)
        if g.is_empty or g.area <= 1e-12:
            break
        n = 0
        for poly in shapely.get_parts(g):
            if poly.geom_type != "Polygon":
                continue
            # v1.6 (D2): GEOS 3.14's negative buffer of a many-vertex region can return slivers OUTSIDE it
            # (a cap section at k 213: parts 58 µm past its outline, ours) — a loop there would print outside the
            # outline.  Only parts inside the region, the inset away from its outline (less the facets), are loops.
            if bnd is None:
                bnd = region.boundary
            if not region.contains(poly.representative_point()) or \
                    bnd.distance(poly) < inset * (1.0 - RING_INSET_TOL):
                continue
            for ring in [poly.exterior] + list(poly.interiors):
                c = list(ring.coords)[:-1]
                if len(c) >= 3:
                    out.append(PathFeature(k=k, kind="wall", vertices=[tuple(map(float, p)) for p in c],
                                           bulges=[0.0] * len(c), closed=True, layer_name=layer,
                                           id=f"{prefix}_r{j}_{n}"))
                    n += 1
        j += 1
        if j > 10000:
            break
    return out


def _wall_segments(shape: str, a: float, nx: int, ny: int) -> tuple[list, float]:
    """Centre lines of the cell walls (segments) and the cell opening factor: opening = a·f − wall (the diameter of
    the circle inscribed in a cell)."""
    if shape == "square":
        X0, Y0 = -nx * a / 2.0, -ny * a / 2.0
        segs = [((X0 + i * a, Y0 + j * a), (X0 + (i + 1) * a, Y0 + j * a)) for j in range(ny + 1) for i in range(nx)]
        segs += [((X0 + i * a, Y0 + j * a), (X0 + i * a, Y0 + (j + 1) * a)) for j in range(ny) for i in range(nx + 1)]
        return segs, 1.0
    if shape == "triangle":
        g = _Grid("hex", a, nx, ny)
        return [(tuple(g.pts[i]), tuple(g.pts[j])) for i, j in g.edges], 1.0 / _SQ3
    # honeycomb: centres on a triangular lattice (pitch a = across flats), pointy-top hexagons
    h = a * _SQ3 / 2.0
    rv = a / _SQ3
    segs = []
    cx0 = -(nx - 1) * a / 2.0 - (a / 4.0 if ny > 1 else 0.0)
    cy0 = -(ny - 1) * h / 2.0
    q = 1e7
    seen = set()
    for j in range(ny):
        for i in range(nx):
            cx, cy = cx0 + i * a + (a / 2.0 if j % 2 else 0.0), cy0 + j * h
            vs = [(cx + rv * math.cos(math.radians(90 + 60 * n)), cy + rv * math.sin(math.radians(90 + 60 * n)))
                  for n in range(6)]
            for n in range(6):
                p0, p1 = vs[n], vs[(n + 1) % 6]
                kk = tuple(sorted(((round(p0[0] * q), round(p0[1] * q)), (round(p1[0] * q), round(p1[1] * q)))))
                if kk in seen:
                    continue
                seen.add(kk)
                segs.append((p0, p1))
    return segs, 1.0


def _bead_union(lines: list, half_w: float):
    if not lines:
        return Polygon()
    return shapely.union_all([LineString(ln).buffer(half_w, quad_segs=DESIGN_QUAD_SEGS) for ln in lines])


# --------------------------------------------------------------------------- #
# the self-check
# --------------------------------------------------------------------------- #
def _layer_sig(items: list) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for it in sorted(items):
        h.update(repr(it).encode())
    return h.digest()


def check_lattice(plan: BuildPlan, *, cancel=None) -> list[Flag]:
    """The lattice self-check, REPLACING plan.flags (like `rules.constraints.run_all_checks`, which it includes):
    ANGLE / STEP / OVERLAP / CLEARANCE / CONVERGE / SHUTTER on the plan's columns and paths, plus SUPPORT from the
    cross-sections of what each layer deposits (`slicer.support.check_support` on the deposit footprints: beads of the
    line width, drops of ArcR; identical layer transitions are checked once), plus the FOOTPRINT WARN. The GUI calls
    this instead of run_all_checks for a lattice (run_all_checks alone would drop the SUPPORT flags)."""
    import dataclasses
    import re
    from .model import SliceLayer
    from .rules.constraints import run_all_checks
    from .slicer.support import ANGLE_WINDOW_LAYERS, check_support
    _check_cancel(cancel)
    flags = list(run_all_checks(plan, cancel=cancel))
    _check_cancel(cancel)
    n = plan.n_layers
    p = plan.profile
    info = getattr(plan, "lattice_info", None) or {}
    sec_layers = set(info.get("section_layers", ()))       # cap layers: judged on their design sections (slicer)
    # per-layer deposit signatures → each distinct (k, k-1, k-w) transition is checked once
    per_k: dict = {}
    q = 1e7
    rows = [(k, x, y, c.radius_at(k), 1.0 if k == c.k_start else 0.0) for c in plan.columns for (k, x, y) in c.centers]
    if rows:
        A = np.array(rows, dtype=float)
        A[:, 1:4] = np.round(A[:, 1:4] * q)
        A = A[np.lexsort((A[:, 4], A[:, 2], A[:, 1], A[:, 0]))]
        ks_, starts = np.unique(A[:, 0].astype(np.int64), return_index=True)
        ends = list(starts[1:]) + [len(A)]
        for k, a0, a1 in zip(ks_.tolist(), starts.tolist(), ends):
            per_k.setdefault(k, []).append(("c", hashlib.blake2b(A[a0:a1, 1:].tobytes(), digest_size=16).hexdigest()))
    for pf in plan.paths:
        v = np.round(np.asarray(pf.vertices, dtype=float) * q).tobytes()
        b = np.round(np.asarray(pf.bulges, dtype=float), 9).tobytes()
        per_k.setdefault(pf.k, []).append(("p", bool(pf.closed), hashlib.blake2b(v + b, digest_size=16).hexdigest()))
    for k in sec_layers:
        g = (plan.design or {}).get(k)
        per_k.setdefault(k, []).append(("s", hashlib.blake2b(g.wkb, digest_size=16).hexdigest() if g is not None
                                        else ""))
    sig = {k: _layer_sig(v) for k, v in per_k.items()}
    groups: dict = {}
    for k in range(1, n):
        _check_cancel(cancel)
        if k not in per_k:
            continue
        w = max(1, min(ANGLE_WINDOW_LAYERS, k))
        key = (sig.get(k), sig.get(k - 1), sig.get(k - w), w, k in sec_layers, (k - 1) in sec_layers,
               (k - w) in sec_layers)
        groups.setdefault(key, []).append(k)
    picked = sorted(v[0] for v in groups.values())
    if picked:
        dz = p.layer_height_mm
        need = set(picked) | {0}
        for k in picked:                                  # the section layers the picked checks read
            for kk in (k - 1, k - max(1, min(ANGLE_WINDOW_LAYERS, k))):
                if kk in sec_layers:
                    need.add(kk)
        layers = []
        for k in sorted(need):
            _check_cancel(cancel)
            polys = []
            if k in sec_layers and (plan.design or {}).get(k) is not None:
                polys = [g for g in shapely.get_parts(plan.design[k]) if g.geom_type == "Polygon"]
            layers.append(SliceLayer(k=k, z_mm=(k + 0.5) * dz, polygons=polys))
        shadow = BuildPlan(name=plan.name, profile=p, layers=layers, columns=plan.columns, paths=plan.paths,
                           cal_box_mm=None)
        # the checks of layers that are not picked would read missing layers: keep only the picked jobs
        rep = check_support(shadow, on_layer=(lambda *_a: cancel.check()) if cancel is not None else None)
        rep_flags = [f for f in rep.flags if f.k in set(picked)]
        by_first = {}
        for f in rep_flags:
            by_first.setdefault(f.k, []).append(f)
        for key, ks in groups.items():
            for f in by_first.get(ks[0], []):
                flags.append(f)
                for k in ks[1:]:
                    flags.append(dataclasses.replace(f, k=k, message=re.sub(r"\bk=%d\b" % ks[0], f"k={k}",
                                                                            f.message)))
        plan.lattice_support = {"layers_checked": len(picked), "transitions": sum(len(v) for v in groups.values()),
                                "fail": sum(1 for f in flags if f.code == "SUPPORT" and f.severity == Severity.FAIL),
                                "basis": "deposit footprints (beads of the line width, drops of ArcR); cap layers: "
                                         "their design sections (ours)"}
    fp = info.get("footprint_mm")
    if fp and max(fp) > FOOTPRINT_MAX_MM + 1e-9:
        flags.append(Flag(Severity.WARN, "FOOTPRINT",
                          f"footprint {fp[0] * 1000:.0f} x {fp[1] * 1000:.0f} µm is larger than "
                          f"{FOOTPRINT_MAX_MM * 1000:.0f} µm (rule of thumb: no more than 8 mm wide)"))
    for w in info.get("warn_flags", ()):
        flags.append(Flag(Severity.WARN, w[0], w[1]))
    plan.flags = flags
    return flags


# --------------------------------------------------------------------------- #
# limits (the GUI card's live hints; lattice() raises with the same numbers)
# --------------------------------------------------------------------------- #
def _line_mm(profile: ProcessProfile) -> float:
    return profile.line_width_mm


def _rod_traces(width_mm: float, lw: float) -> tuple[int, float]:
    """(traces per rod / wall, the printed width) for a designed width: one trace up to 1.5 line widths, else parallel
    traces TRACE_PITCH_FRACTION × lw apart."""
    if width_mm <= ONE_TRACE_MAX_LINES * lw + 1e-12:
        return 1, lw
    p = TRACE_PITCH_FRACTION * lw
    n = int(math.ceil((width_mm - lw) / p - 1e-9)) + 1
    return n, lw + (n - 1) * p


def lattice_limits(kind: str, profile: ProcessProfile, **params) -> dict:
    """The valid ranges of `kind` at `profile` for the given parameters (the GUI card's live hints; the same numbers
    `lattice` raises with): {"strut_angle_min_deg", "step_per_layer_um", "allowed_step_um", "tier_layers",
    "tier_height_um", "max_cell_um" (logpile), "min_wall_um" (cellular), "trim_min_cells" (logpile / cellular with
    trim_dia_um), "footprint_um", "notes": [...]}; keys that do not apply to the family are absent."""
    if kind not in LATTICE_KINDS:
        raise ValueError(f"unknown lattice kind {kind!r}; one of {', '.join(LATTICE_KINDS)}")
    dz = profile.layer_height_mm
    L = _allowed_step_mm(profile)
    lw = _line_mm(profile)
    out: dict = {"allowed_step_um": L * 1000.0, "critical_angle_deg": float(profile.critical_angle_deg),
                 "layer_height_um": float(profile.layer_height_um), "line_width_um": lw * 1000.0, "notes": []}
    cell = float(params.get("cell_um") or next(p["default"] for p in lattice_params(kind) if p["name"] == "cell_um"))
    a = cell / 1000.0
    if kind in ("pillar_strut", "truss"):
        ang, step, src = strut_angle(profile, params.get("strut_angle_deg"))
        shape = params.get("cell_shape") or CELL_SHAPES[kind][0]
        ctype = canonical_cell(kind, params.get("cell"))
        if ctype in SQUARE_ONLY_CELLS and shape != "square":
            raise ValueError(f"{ctype} cells need a square grid (the [001] orientation: every strut along ⟨111⟩) — "
                             "nearest valid: cell_shape square")
        # v1.2 (items 4 / 5): a tier = `parts` strut levels, each the fewest whole layers that keep its strut at ≥ the
        # strut angle → the cell height h ≥ parts · span · tan θ (node: √2 tan θ a square, 2 tan θ a / √3 hex;
        # diamond: √2 tan θ a; x: tan θ a), rounded up per strut level (ours)
        span, parts = cell_span(kind, ctype, shape, a)
        m1 = _layers_for(span, step)
        m = parts * m1
        out.update(strut_angle_min_deg=float(profile.critical_angle_deg), strut_angle_deg=ang,
                   strut_angle_source=src, step_per_layer_um=step * 1000.0, span_um=span * 1000.0,
                   tier_layers=m, tier_height_um=m * profile.layer_height_um,
                   strut_angle_built_deg=_angle_of(span, m1, profile.lean_dz_mm(dz, "pillar")), cell=ctype,
                   strut_levels=parts,
                   cell_height_um=m * profile.layer_height_um,
                   cell_height_min_um=parts * span / step * dz * 1000.0)
        if profile.max_lean_step_um:
            out["strut_angle_min_deg"] = max(out["strut_angle_min_deg"],
                                             math.degrees(math.atan2(dz, profile.max_lean_step_um / 1000.0)))
    if kind == "logpile":
        w = params.get("wall_um")
        n_tr, w_rod = _rod_traces(w / 1000.0 if w else lw, lw)
        gmax = 6.0 * L * (1.0 - LOGPILE_GAP_MARGIN)
        out.update(rod_width_um=w_rod * 1000.0, rod_traces=n_tr, max_gap_um=gmax * 1000.0,
                   max_cell_um=(w_rod + gmax) * 1000.0, min_cell_um=w_rod * 1000.0)
        out["notes"].append("each rod set bridges the gaps of the set below: a gap of 6 × the allowed step or more is "
                            "a flat overhang (SUPPORT FAIL: bridges are near impossible)")
    if kind == "cellular":
        out.update(min_wall_um=lw * 1000.0, one_trace_max_wall_um=ONE_TRACE_MAX_LINES * lw * 1000.0)
    trim = params.get("trim_dia_um")
    if trim and kind in ("logpile", "cellular"):           # a trimmed trace grid must cover the circle (rim / frame)
        R = float(trim) / 2000.0
        if kind == "logpile":
            Rt = R - out["rod_width_um"] / 2000.0
            out["trim_min_cells"] = int(math.ceil(2.0 * Rt / a - 1e-9))
        else:
            Rt = R - lw / 2.0
            clip = Point(0, 0).buffer(Rt, quad_segs=64)
            shape = params.get("cell_shape") or "hex"
            n_ = 1
            while n_ < 2000 and not shapely.MultiPoint(
                    [q for sg in _wall_segments(shape, a, n_, n_)[0] for q in sg]).convex_hull.buffer(1e-9).contains(clip):
                n_ += 1
            out["trim_min_cells"] = n_
        out["notes"].append(f"trimmed to {float(trim):g} µm: nx and ny ≥ {out['trim_min_cells']} so the grid covers the "
                            "circle")
    nx, ny = params.get("nx"), params.get("ny")
    if nx and ny:
        out["footprint_um"] = _nominal_footprint(kind, params.get("cell_shape") or CELL_SHAPES[kind][0], a,
                                                 int(nx), int(ny), params.get("trim_dia_um"))
    return out


def _nominal_footprint(kind: str, shape: str, a: float, nx: int, ny: int, trim_um) -> tuple[float, float]:
    if trim_um:
        return (float(trim_um), float(trim_um))
    if kind == "cellular" and shape == "hex":
        return ((nx + 0.5) * a * 1000.0, ((ny - 1) * a * _SQ3 / 2.0 + 2.0 * a / _SQ3) * 1000.0)
    if shape == "hex" or (kind == "cellular" and shape == "triangle"):
        return ((nx + (0.5 if ny >= 1 else 0.0)) * a * 1000.0, ny * a * _SQ3 / 2.0 * 1000.0)
    return (nx * a * 1000.0, ny * a * 1000.0)


# --------------------------------------------------------------------------- #
# the generator
# --------------------------------------------------------------------------- #
_SHORT = {"pillar_strut": "PS", "truss": "TR", "logpile": "LP", "cellular": "CW"}


def _default_name(kind: str, cell: str, shape: str, cell_um: float, nx: int, ny: int, nz: int, n_layers: int,
                  trim_um, pad: bool, cap: bool) -> str:
    c = f"{cell_um:g}".replace(".", "p")
    if kind in ("pillar_strut", "truss"):
        s = f"Lattice_{_SHORT[kind]}_{cell.upper()}{'_Sq' if shape == 'square' else '_Hex'}_{c}um_{nx}x{ny}x{nz}"
    elif kind == "logpile":
        s = f"Lattice_LP_{c}um_{nx}x{ny}x{nz}"
    else:
        s = f"Lattice_CW_{shape.capitalize()}_{c}um_{nx}x{ny}_x{n_layers}"
    if trim_um:
        s += "_D" + f"{trim_um / 1000.0:g}".replace(".", "p") + "mm"
    if pad:
        s += "_Pad"
    if cap:
        s += "_Cap"
    return s


def _check_int(name_: str, v, lo: int, hi: Optional[int] = None) -> int:
    try:
        iv = int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name_} must be a whole number (got {v!r})") from None
    if iv != v and not (isinstance(v, float) and v.is_integer()):
        raise ValueError(f"{name_} must be a whole number (got {v!r})")
    if iv < lo or (hi is not None and iv > hi):
        rng = f"{lo}–{hi}" if hi is not None else f"≥ {lo}"
        raise ValueError(f"{name_} must be {rng} (got {v})")
    return iv


def _choice(name_: str, v, allowed) -> str:
    if v not in allowed:
        raise ValueError(f"{name_} must be one of {', '.join(map(str, allowed))} (got {v!r})")
    return v


def merge_parts(geoms: list):
    """Union of many polygons that mostly do not touch (the drops of a lattice layer): only the clusters that overlap
    are unioned; the result is one valid (Multi)Polygon."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return Polygon()
    if len(geoms) == 1:
        return geoms[0]
    arr = np.array(geoms, dtype=object)
    tree = shapely.STRtree(arr)
    a_, b_ = tree.query(arr, predicate="intersects")
    parent = list(range(len(arr)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(a_.tolist(), b_.tolist()):
        if i < j:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    comp: dict = {}
    for i in range(len(arr)):
        comp.setdefault(find(i), []).append(i)
    parts = []
    for ids in comp.values():
        if len(ids) == 1 and arr[ids[0]].geom_type == "Polygon":
            parts.append(arr[ids[0]])
            continue
        g = arr[ids[0]] if len(ids) == 1 else shapely.union_all(arr[ids])
        parts += [q for q in shapely.get_parts(g) if q.geom_type == "Polygon" and not q.is_empty]
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def _design_of(cols: list[Column], paths: list[PathFeature], lw: float, *, cancel=None) -> dict:
    """Per-layer design = what the layer deposits: drop discs of ArcR ∪ beads of the line width (identical path layers
    share one geometry)."""
    from .preview.coverage import bulge_polyline
    by_k: dict = {}
    for c in cols:
        for (k, x, y) in c.centers:
            by_k.setdefault(k, ([], [], []))[0].append((x, y))
            by_k[k][1].append(c.radius_at(k))
    cache: dict = {}
    for pf in paths:
        key = (bool(pf.closed), tuple(map(tuple, pf.vertices)), tuple(pf.bulges))
        if key not in cache:
            pts = bulge_polyline(pf.vertices, pf.bulges, pf.closed)
            if len(pts) >= 2:
                ln = LineString([tuple(q) for q in pts] + ([tuple(pts[0])] if pf.closed else []))
                cache[key] = ln.buffer(lw / 2.0, quad_segs=DESIGN_QUAD_SEGS)
            else:
                cache[key] = Point(*pf.vertices[0]).buffer(lw / 2.0, quad_segs=DESIGN_QUAD_SEGS)
        by_k.setdefault(pf.k, ([], [], []))[2].append(key)
    out: dict = {}
    seen: dict = {}
    for k in sorted(by_k):
        _check_cancel(cancel)
        xy, rr, keys = by_k[k]
        if not xy:
            sk = tuple(sorted(keys, key=repr))
            if sk in seen:
                out[k] = seen[sk]
                continue
            out[k] = seen[sk] = merge_parts([cache[q] for q in keys])
            continue
        discs = list(shapely.buffer(shapely.points(np.asarray(xy, dtype=float)), np.asarray(rr, dtype=float),
                                    quad_segs=DESIGN_QUAD_SEGS))
        out[k] = merge_parts(discs + [cache[q] for q in keys])
    return out


def _hull(geoms) -> Polygon:
    """Convex hull of several geometries (each one's hull first; shared objects once)."""
    pts, seen = [], set()
    for g in geoms:
        if g is None or g.is_empty or id(g) in seen:
            continue
        seen.add(id(g))
        pts.append(shapely.get_coordinates(g.convex_hull))
    return shapely.MultiPoint(np.concatenate(pts)).convex_hull if pts else Polygon()


def lattice(kind: str, profile: ProcessProfile, *, cell_um: float, nx: int, ny: int, nz: int = 1,
            height_um: float | None = None, strut_angle_deg: float | None = None, strut_drops: int = 1,
            node: str = "plain", base_pad: bool = False, cap: bool = False, trim_dia_um: float | None = None,
            wall_um: float | None = None, cell_shape: str = "hex", name: str | None = None,
            cancel=None, **opts) -> BuildPlan:
    """A parametric lattice as a BuildPlan (mm), checked to 0 FAIL with `profile`.

    kind: one of LATTICE_KINDS. cell_um: the cell / pitch (µm, see `lattice_params`). nx, ny: cells in x and y
    (centred on 0, 0). nz: tiers (pillar_strut / truss) or rod pairs (logpile). height_um: optional height of the
    lattice body (without pad / cap). strut_angle_deg: the smallest strut angle (default θc; below θc raises).
    strut_drops: strut diameter in droplets (1–3). node: NODE_STYLES. base_pad / cap / trim_dia_um: see the module
    notes. wall_um: rod / wall thickness (logpile, cellular). cell_shape: CELL_SHAPES[kind]. name: the command / file
    stem (default derived, e.g. Lattice_PS_X_Hex_400um_10x10x1).

    opts: cell (CELL_TYPES), pillar_drops, rods_layers, offset (logpile), layers (cellular), pad_layers, pad_pitch
    ("auto" | "group" | mm), cap_layers.

    The plan carries ``design`` (per-layer area, for coverage and `electrode.electrode_metrics`), the flags of
    `check_lattice`, header lines (kind, cell, the strut angle asked and as built ≥ θc, counts, the (ours) numbers)
    and ``plan.lattice_info`` (a dict: kind, parameters as built, angles, tier layers, footprint geometry, counts).
    ValueError when a parameter is out of range or a combination would FAIL (the message names the limit and the
    nearest valid value)."""
    from .generators import pad_2d
    from .rules.constraints import validate_name
    _choice("kind", kind, LATTICE_KINDS)
    known = {"cell", "pillar_drops", "rods_layers", "offset", "layers", "pad_layers", "pad_pitch", "cap_layers"}
    bad = sorted(set(opts) - known)
    if bad:
        raise ValueError(f"unknown option(s) {', '.join(bad)} for lattice(); known: {', '.join(sorted(known))}")
    try:
        cell_um = float(cell_um)
    except (TypeError, ValueError):
        raise ValueError(f"cell_um must be a number in µm (got {cell_um!r})") from None
    if not cell_um > 0:
        raise ValueError(f"cell_um must be > 0 µm (got {cell_um:g})")
    nx = _check_int("nx", nx, 1, 2000)
    ny = _check_int("ny", ny, 1, 2000)
    nz = _check_int("nz", nz, 1, 5000)
    _choice("node", node, NODE_STYLES)
    if kind in CELL_SHAPES and cell_shape not in CELL_SHAPES[kind]:
        if kind in ("logpile",) and cell_shape == "hex":
            cell_shape = "square"                      # the API default "hex" means nothing for rods: square
        else:
            raise ValueError(f"cell_shape for {kind} must be one of {', '.join(CELL_SHAPES[kind])} (got "
                             f"{cell_shape!r})")
    if height_um is not None and not float(height_um) > 0:
        raise ValueError(f"height_um must be > 0 µm (got {height_um})")
    if trim_dia_um is not None and not float(trim_dia_um) > 0:
        raise ValueError(f"trim_dia_um must be > 0 µm (got {trim_dia_um})")
    if wall_um is not None and not float(wall_um) > 0:
        raise ValueError(f"wall_um must be > 0 µm (got {wall_um})")
    p = profile
    dz = p.layer_height_mm
    dz_um = float(p.layer_height_um)
    L = _allowed_step_mm(p)
    lw = _line_mm(p)
    a = cell_um / 1000.0
    pad_layers = _check_int("pad_layers", opts.get("pad_layers", 4), 1, 2000) if base_pad else 0
    cap_layers = _check_int("cap_layers", opts.get("cap_layers", 4), 1, 2000) if cap else 0
    R = float(trim_dia_um) / 2000.0 if trim_dia_um else None
    k_base = pad_layers
    header: list[str] = []
    notes: list[str] = []
    warn_flags: list[tuple[str, str]] = []
    designed: frozenset = frozenset()                   # v1.1: the junctions this lattice makes on purpose
    info: dict = {"kind": kind, "label": LATTICE_LABELS[kind], "cell_um": cell_um, "nx": nx, "ny": ny,
                  "profile": record_dict({"preset": str(p.nozzle_um), "critical_angle_deg": float(p.critical_angle_deg),
                                          "layer_height_um": dz_um, "arc_diameter_um": float(p.arc_diameter_um),
                                          "line_width_um": lw * 1000.0})}
    columns: list[Column] = []
    paths: list[PathFeature] = []
    top_geom = None
    footprint = None
    ctype = None
    if kind in ("pillar_strut", "truss"):
        cell_asked = opts.get("cell")
        ctype = canonical_cell(kind, cell_asked)
        if cell_asked is not None and cell_asked != ctype:
            info["cell_asked"] = cell_asked                # v1.2: an old name (truss "bcc" = the node cell)
        sd = _check_int("strut_drops", strut_drops, 1, STRUT_DROPS_MAX)
        pdrops = _check_int("pillar_drops", opts.get("pillar_drops", sd), 1, STRUT_DROPS_MAX)
        r_s, r_p = sd * p.droplet_mm / 2.0, pdrops * p.droplet_mm / 2.0
        ang, step, src = strut_angle(p, strut_angle_deg)
        g = _Grid(cell_shape, a, nx, ny)
        hl = None
        if height_um is not None:
            hl = int(round(float(height_um) / dz_um)) - 1
            if hl < 1:
                raise ValueError(f"height {height_um:g} µm is less than two layers of {dz_um:g} µm")
        res = _build_struts(kind, ctype, g, k_base=k_base, nz=nz, height_layers=hl, step=step, dz=dz, r_strut=r_s,
                            r_pillar=r_p, node=node, dz_um=dz_um, cancel=cancel)
        cols = res["cols"]
        jpairs: set = set(res.get("pairs", ()))
        merged = _dedupe_drops(cols, keep_double=(node == "overlap"),
                               step_lim=(p.max_lean_step_um / 1000.0) if p.max_lean_step_um else None,
                               pairs=jpairs, cancel=cancel)
        cut = gone = grounded = 0
        if R is not None:
            _check_cancel(cancel)
            cols, cut, gone = _trim_cols(cols, R)
            if not cols:
                raise ValueError(f"trim circle {trim_dia_um:g} µm across leaves nothing of the lattice")
        _check_cancel(cancel)
        grounded = _ground(cols, k_base, L)
        _check_cancel(cancel)
        designed = _designed_junctions(cols, jpairs)
        columns = _columns(cols, cancel=cancel)
        dz_lean = p.lean_dz_mm(dz, "pillar")           # the growth the struts' angles are judged at (ANGLE's)
        built = [_angle_of(s, m, dz_lean) for s, m in res["spans"] if s > 1e-12]
        # the angles of the struts as they are in the plan (after trim / ground): from their columns' steps
        col_angles = []
        for c in columns:
            if c.layer_name not in ("PILLAR_STRUT", "PILLAR_RIM"):
                continue
            for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:]):
                h_ = math.hypot(x1 - x0, y1 - y0)
                if h_ > 1e-12:
                    col_angles.append(math.degrees(math.atan2((k1 - k0) * dz_lean, h_)))
        top_k = max(c.k_end for c in columns) - 1
        a_lo = min(col_angles) if col_angles else 90.0
        a_hi = max(col_angles) if col_angles else 90.0
        info.update(cell=ctype, cell_shape=cell_shape, nz=nz, strut_drops=sd, pillar_drops=pdrops,
                    strut_arc_r_um=r_s * 1000.0, strut_angle_asked_deg=ang, strut_angle_source=src,
                    step_per_layer_um=step * 1000.0, strut_angle_built_deg=[a_lo, a_hi], tiers_layers=res["tiers"],
                    counts=dict(res["counts"], columns=len(columns), merged_crossing_drops=merged,
                                trimmed_struts=cut, removed_outside=gone, rim_pillars=grounded),
                    node=node)
        header.append(f"lattice: {LATTICE_LABELS[kind]} — {ctype.upper()} cells on a {cell_shape} grid, cell "
                      f"{cell_um:g} µm, {nx} x {ny} cells x {nz} tier(s); node {node}")
        header.append(f"struts: angle asked {ang:.2f}° ({src}); built {a_lo:.2f}°–{a_hi:.2f}° from the substrate "
                      f"(every strut ≥ the critical angle {p.critical_angle_deg:g}°, "
                      f"or MORE); ≤ {step * 1000:.3f} µm per layer; tiers {res['tiers']} layers (ours)"
                      + (f"; angles {p.lean_growth_text('pillar')}" if p.lean_growth_text("pillar") else ""))
        header.append(f"counts: {res['counts']['pillars']} pillars, {res['counts']['struts']} struts, "
                      f"{res['counts']['nodes']} node drops → {len(columns)} drop columns; strut ArcR "
                      f"{r_s * 1000:g} µm ({sd} drop(s)), pillar ArcR {r_p * 1000:g} µm"
                      + (f"; {merged} crossing drop(s) shared by two struts" if merged else ""))
        if R is not None:
            header.append(f"trim: {trim_dia_um:g} µm diameter electrode circle, each drop's outer edge inside it "
                          f"(centre ≤ R - ArcR, as the wavy walls' trim); {cut} strut(s) cut, {gone} column(s) outside removed, "
                          f"{grounded} rim pillar(s) added under struts / nodes that enter the circle from outside "
                          "(they would start in mid-air)")
    elif kind == "logpile":
        rl = _check_int("rods_layers", opts.get("rods_layers", 1), 1, 2000)
        off = _choice("offset", opts.get("offset", "none"), LOGPILE_OFFSETS)
        w_design = float(wall_um) / 1000.0 if wall_um else lw
        if w_design < lw - 1e-12:
            raise ValueError(f"rod width {w_design * 1000:g} µm is thinner than one printed trace "
                             f"({lw * 1000:g} µm line width of {_profile_text(p)}) — nearest valid: {lw * 1000:g} µm")
        n_tr, w_rod = _rod_traces(w_design, lw)
        gap = a - w_rod
        gmax = 6.0 * L * (1.0 - LOGPILE_GAP_MARGIN)
        if gap <= 0:
            raise ValueError(f"rod pitch {cell_um:g} µm is not wider than the rod ({w_rod * 1000:.1f} µm): no gap "
                             f"left — nearest valid: a pitch in ({w_rod * 1000:.1f}, {(w_rod + gmax) * 1000:.1f}] µm")
        if gap > gmax:
            raise ValueError(f"rod pitch {cell_um:g} µm leaves a {gap * 1000:.1f} µm gap that the next set must "
                             f"bridge: a flat overhang ≥ 3 × the allowed step {L * 1000:.2f} µm on each side (SUPPORT "
                             f"FAIL at {p.critical_angle_deg:g}°: bridges are near impossible) — "
                             f"nearest valid: pitch ≤ {(w_rod + gmax) * 1000:.1f} µm (gap ≤ {gmax * 1000:.1f} µm)")
        if height_um is not None:
            sets = int(round(float(height_um) / (rl * dz_um)))
            if sets < 1:
                raise ValueError(f"height {height_um:g} µm is less than one rod set ({rl} layer(s) of {dz_um:g} µm)")
        else:
            sets = 2 * nz
        X0, X1, Y0, Y1 = -nx * a / 2.0, nx * a / 2.0, -ny * a / 2.0, ny * a / 2.0
        # interior rods only: the outermost rods are the frame (untrimmed) / the rim (trimmed), a trace on every layer
        # that every rod end lands on — round rod ends below cannot hold the outer half of an edge rod (ours)
        xs_full = [X0 + i * a for i in range(1, nx)]
        ys_full = [Y0 + j * a for j in range(1, ny)]
        xs_half = [X0 + a / 2.0 + i * a for i in range(nx)]
        ys_half = [Y0 + a / 2.0 + j * a for j in range(ny)]
        offs = [(t - (n_tr - 1) / 2.0) * TRACE_PITCH_FRACTION * lw for t in range(n_tr)]
        Rt = (R - w_rod / 2.0) if R is not None else None
        if Rt is not None and (X1 < Rt - 1e-12 or Y1 < Rt - 1e-12):
            need = int(math.ceil(2.0 * Rt / a - 1e-9))
            raise ValueError(f"the {nx} x {ny} rod grid ({nx * cell_um:g} x {ny * cell_um:g} µm) does not cover the "
                             f"{trim_dia_um:g} µm trim circle: rods would end in mid-air short of the rim — nearest "
                             f"valid: nx ≥ {need} and ny ≥ {need} (or a smaller trim circle)")
        clip = shapely.Point(0, 0).buffer(Rt, quad_segs=256) if Rt is not None else None
        frame = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)]
        k = k_base
        n_rods = 0
        for s in range(sets):
            _check_cancel(cancel)
            horiz = s % 2 == 0                             # set 0: rods along x
            shifted = off == "half" and (s // 2) % 2 == 1
            pos = (ys_half if shifted else ys_full) if horiz else (xs_half if shifted else xs_full)
            lines = []
            for v in pos:
                for o in offs:
                    lines.append([(X0, v + o), (X1, v + o)] if horiz else [(v + o, Y0), (v + o, Y1)])
            if clip is not None:
                lines = _clip_lines(lines, clip)
            for kk in range(k, k + rl):
                if Rt is not None:
                    paths.append(_circle_path(Rt, kk, f"RIM_{kk}", "PATH_RIM", start_deg=(kk * 137.5077640500378)))
                else:
                    m4 = kk % 4                            # the frame's start corner turns each layer (shutter)
                    fv = frame[m4:] + frame[:m4]
                    for o in offs:
                        fo = [(x + (o if x > 0 else -o), y + (o if y > 0 else -o)) for x, y in fv] if o else fv
                        paths.append(PathFeature(k=kk, kind="wall", vertices=fo, bulges=[0.0] * 4, closed=True,
                                                 layer_name="PATH_RIM", id=f"FRAME_{kk}" + (f"_{o:+.4f}" if o else "")))
                for i, ln in enumerate(lines):
                    paths.append(PathFeature(k=kk, kind="wall", vertices=ln, bulges=[0.0] * len(ln), closed=False,
                                             layer_name="PATH_ROD", id=f"ROD_S{s}_{i:04d}"))
            n_rods += len(lines)
            k += rl
        top_k = k - 1
        info.update(rods_layers=rl, offset=off, sets=sets, rod_width_um=w_rod * 1000.0, rod_traces=n_tr,
                    gap_um=gap * 1000.0, max_gap_um=gmax * 1000.0, counts={"rods": n_rods, "sets": sets})
        header.append(f"lattice: {LATTICE_LABELS[kind]} — rod pitch {cell_um:g} µm, {nx} x {ny} cells, {sets} rod "
                      f"set(s) of {rl} layer(s) turned 90° each set, offset {off}; "
                      + ("a rim trace on the trim circle" if R is not None else "a frame trace around the footprint")
                      + " on every layer carries the rod ends")
        header.append(f"rods: {n_tr} trace(s) per rod → {w_rod * 1000:.1f} µm wide; gap {gap * 1000:.1f} µm ≤ "
                      f"{gmax * 1000:.1f} µm (6 × the allowed step {L * 1000:.2f} µm at {p.critical_angle_deg:g}°, "
                      f"less {LOGPILE_GAP_MARGIN:.0%} [ASSUMED]): each set bridges the gaps below within the SUPPORT rule "
                      "(ours)")
        if R is not None:
            header.append(f"trim: {trim_dia_um:g} µm diameter electrode circle; rods cut at the circle inset by half a rod "
                          f"({w_rod * 500:.1f} µm) and a rim trace on that circle every layer, so every rod end lands "
                          "on it")
    else:                                                  # cellular
        w_design = float(wall_um) / 1000.0 if wall_um else lw
        if w_design < lw - 1e-12:
            raise ValueError(f"wall {w_design * 1000:g} µm is thinner than one printed trace ({lw * 1000:g} µm line "
                             f"width of {_profile_text(p)}) — nearest valid: {lw * 1000:g} µm")
        if "layers" in opts and opts["layers"] is not None:
            n_lay = _check_int("layers", opts["layers"], 1, 100000)
            if height_um is not None and int(round(float(height_um) / dz_um)) != n_lay:
                raise ValueError(f"layers {n_lay} and height {height_um:g} µm disagree ({n_lay * dz_um:g} µm) — give "
                                 "one")
        elif height_um is not None:
            n_lay = int(round(float(height_um) / dz_um))
            if n_lay < 1:
                raise ValueError(f"height {height_um:g} µm is less than one {dz_um:g} µm layer")
        else:
            n_lay = 20
        segs, f_open = _wall_segments(cell_shape, a, nx, ny)
        one = w_design <= ONE_TRACE_MAX_LINES * lw + 1e-12
        w_print = lw if one else w_design
        opening = a * f_open - w_print
        if opening <= 0:
            raise ValueError(f"cell {cell_um:g} µm leaves no opening inside {w_print * 1000:.1f} µm walls — nearest "
                             f"valid: cell > {w_print / f_open * 1000:.1f} µm")
        clr = p.clearance_at_um(n_lay)
        if opening * 1000.0 < clr:
            warn_flags.append(("CLEARANCE", f"cell openings {opening * 1000:.0f} µm across are narrower than the "
                                            f"clearance {clr:.0f} µm at {n_lay} layers: they may close (overspray)"))
        if R is not None:
            Rt = R - lw / 2.0
            clip = Point(0, 0).buffer(Rt, quad_segs=256)
            hull = shapely.MultiPoint([q for sg in segs for q in sg]).convex_hull
            if not hull.buffer(1e-9).contains(clip):
                n_ = max(nx, ny)
                while n_ < 2000 and not shapely.MultiPoint(
                        [q for sg in _wall_segments(cell_shape, a, n_, n_)[0] for q in sg]).convex_hull.buffer(
                        1e-9).contains(clip):
                    n_ += 1
                raise ValueError(f"the {nx} x {ny} {cell_shape} grid does not cover the {trim_dia_um:g} µm trim "
                                 f"circle: the rim would stand apart from the cells — nearest valid: nx ≥ {n_} and "
                                 f"ny ≥ {n_} (or a smaller trim circle)")
            lines = _clip_lines([[a_, b_] for a_, b_ in segs], clip)
            seg2 = [(ln[0], ln[-1]) for ln in lines]
        else:
            Rt = None
            seg2 = segs
        layer_paths: list[PathFeature] = []
        if one:
            if cell_shape == "hex":
                pieces = _euler_paths(seg2)
                for i, (v, closed) in enumerate(pieces):
                    layer_paths.append(PathFeature(k=0, kind="wall", vertices=v, bulges=[0.0] * len(v), closed=closed,
                                                   layer_name="PATH_WALL", id=f"WALL_{i:04d}"))
            else:
                for i, ln in enumerate(_chains(seg2)):
                    layer_paths.append(PathFeature(k=0, kind="wall", vertices=ln, bulges=[0.0] * len(ln),
                                                   closed=False, layer_name="PATH_WALL", id=f"WALL_{i:04d}"))
            if Rt is not None:
                layer_paths.append(_circle_path(Rt, 0, "RIM", "PATH_RIM"))
            design1 = None
        else:
            region = shapely.union_all([LineString([a_, b_]).buffer(w_design / 2.0, quad_segs=DESIGN_QUAD_SEGS)
                                        for a_, b_ in segs])
            if R is not None:
                region = shapely.union_all([region.intersection(Point(0, 0).buffer(R, quad_segs=256)),
                                            Point(0, 0).buffer(R, quad_segs=256).difference(
                                                Point(0, 0).buffer(R - w_design, quad_segs=256))])
            layer_paths = _ring_paths(region, lw / 2.0, TRACE_PITCH_FRACTION * lw, 0, "WALL", "PATH_WALL")
            design1 = region
        for kk in range(k_base, k_base + n_lay):
            _check_cancel(cancel)
            for pf in layer_paths:
                paths.append(PathFeature(k=kk, kind=pf.kind, vertices=pf.vertices, bulges=pf.bulges, closed=pf.closed,
                                         layer_name=pf.layer_name, id=pf.id + ("" if kk == k_base else f"_k{kk}")))
        top_k = k_base + n_lay - 1
        info.update(cell_shape=cell_shape, wall_um=w_print * 1000.0, wall_traces="one" if one else "loops",
                    layers=n_lay, opening_um=opening * 1000.0,
                    counts={"paths_per_layer": len(layer_paths), "layers": n_lay})
        header.append(f"lattice: {LATTICE_LABELS[kind]} — {cell_shape} cells {cell_um:g} µm, {nx} x {ny} cells, "
                      f"{n_lay} layers (≈ {n_lay * dz_um:g} µm at {dz_um:g} µm per layer [ASSUMED])")
        header.append(f"walls: {'one trace on the centre line' if one else 'contour loops'} → {w_print * 1000:.1f} µm; "
                      f"{len(layer_paths)} path(s) per layer, each layer the same (the walls stack on themselves); "
                      f"openings {opening * 1000:.1f} µm across (ours)")
        if R is not None:
            header.append(f"trim: {trim_dia_um:g} µm diameter electrode circle; walls cut at the circle inset by half a line "
                          f"and a rim trace on it closes the partial cells")
        if design1 is not None:
            info["_design_one"] = design1
    # ---------------- footprint, pad, design ----------------
    design = _design_of(columns, paths, lw, cancel=cancel)
    if info.get("_design_one") is not None:
        d1 = info.pop("_design_one")
        for k in list(design):
            design[k] = d1
    top_geom = design.get(top_k)
    body_hull = _hull(design.values())
    footprint = Point(0, 0).buffer(R, quad_segs=256) if R is not None else body_hull
    bx = footprint.bounds
    fp_mm = (bx[2] - bx[0], bx[3] - bx[1]) if not footprint.is_empty else (0.0, 0.0)
    pad_plan = None
    if base_pad:
        _check_cancel(cancel)
        if R is not None:
            pad_d = 2.0 * R
        else:
            hc = shapely.get_coordinates(body_hull)
            pad_d = 2.0 * float(np.max(np.hypot(hc[:, 0], hc[:, 1])))
        pitch = opts.get("pad_pitch", "auto")
        pad_plan = pad_2d(pad_d, None, p, pitch=pitch, layers=pad_layers, name="LatticePad")
        for pf in pad_plan.paths:
            pf.id = "PAD_" + pf.id
        paths = list(pad_plan.paths) + paths
        for kk, g_ in pad_plan.design.items():
            design[kk] = g_
        if R is None:
            footprint = shapely.union_all([footprint, Point(0, 0).buffer(pad_d / 2.0, quad_segs=256)])
            bx = footprint.bounds
            fp_mm = (bx[2] - bx[0], bx[3] - bx[1])
        info["pad"] = {"layers": pad_layers, "diameter_um": pad_d * 1000.0, "scale_note": pad_plan.scale_note,
                       "rotation": getattr(pad_plan, "pad_rotation", None)}
        header.append(f"base pad: {pad_d * 1000:.0f} µm diameter, {pad_layers} layer(s) under the lattice (layers 0–"
                      f"{pad_layers - 1}; the lattice starts on layer {pad_layers}); {pad_plan.scale_note}")
        header += [ln for ln in pad_plan.extra_header]
    cap_ks: list = []
    if cap:
        if top_geom is None or top_geom.is_empty:
            raise ValueError("cap: the lattice has no top layer to grow from")
        _check_cancel(cancel)
        # v1.6 (M1 / D2): the cap grows from what the top layer PRINTS, inside the hull of what the body prints
        cap_clip = Point(0, 0).buffer(R, quad_segs=256) if R is not None else _printed_hull(p, columns, body_hull)
        top_print = _printed_footprint(p, columns, paths, top_k)
        top_start = top_geom if top_print is None else shapely.intersection(top_print, cap_clip)
        cap_res = _cap(p, top_start, cap_clip, top_k, strut_angle(p, strut_angle_deg)[0], cap_layers,
                       name or "LatticeCap", top_print=top_print, cancel=cancel)
        paths += cap_res["paths"]
        columns += cap_res["columns"]
        designed = designed | cap_res["designed"]
        for kk, g_ in cap_res["design"].items():
            design[kk] = g_
        cap_ks = sorted(cap_res["design"])
        info["cap"] = {k_: v for k_, v in cap_res.items() if k_ not in ("paths", "columns", "design", "designed")}
        header.append(f"cap: grown from what the lattice top prints {cap_res['grow_layers']} layer(s) at "
                      f"{cap_res['grow_um']:.3f} µm per layer ({cap_res['angle_deg']:.2f}° ≥ the critical angle; "
                      f"{CAP_GROWTH_FACTOR:.0%} of the step at the strut angle [ASSUMED]) until it closes, then "
                      f"{cap_layers} dense layer(s); deposits: contour loops of each section (the slicer's thick-wall style), "
                      "a drop where a core is left and its printed disc fits inside, "
                      f"{cap_res['one_line_drops']} one-line drop(s) where a section is narrower than a line and the "
                      "layer below holds it; the cap layers are judged on their sections (as the slicer judges sliced "
                      "sections)")
    # ---------------- the plan ----------------
    n_layers_total = max([c.k_end for c in columns] + [pf.k + 1 for pf in paths])
    nm = name or _default_name(kind, ctype or "", cell_shape, cell_um, nx, ny, nz,
                               info.get("layers", n_layers_total), trim_dia_um, base_pad, cap)
    probs = validate_name(nm)
    if probs:
        raise ValueError("; ".join(probs))
    plan = BuildPlan(name=nm, profile=p, columns=sorted(columns, key=lambda c: (c.k_start, c.id)), paths=paths,
                     passes=1, cal_box_mm=None, order="rows")
    plan.design = design
    plan.designed_junctions = designed
    info.update(footprint=footprint, footprint_mm=fp_mm, n_layers=n_layers_total,
                height_um=n_layers_total * dz_um, body_layers=[k_base, top_k], section_layers=cap_ks,
                trim_dia_um=float(trim_dia_um) if trim_dia_um else None, base_pad=bool(base_pad), has_cap=bool(cap),
                warn_flags=warn_flags, notes=notes)
    plan.lattice_info = info
    plan.layer_count = n_layers_total
    plan.scale_note = (f"{LATTICE_LABELS[kind]}: cell {cell_um:g} µm, {nx} x {ny}"
                       + (f" x {nz}" if kind in ("pillar_strut", "truss", "logpile") else "")
                       + f", footprint {fp_mm[0] * 1000:.0f} x {fp_mm[1] * 1000:.0f} µm, {n_layers_total} layers "
                         f"≈ {n_layers_total * dz_um:g} µm tall at {dz_um:g} µm per layer [ASSUMED]")
    if max(fp_mm) > FOOTPRINT_MAX_MM + 1e-9:
        header.append(f"footprint {fp_mm[0] * 1000:.0f} x {fp_mm[1] * 1000:.0f} µm > {FOOTPRINT_MAX_MM * 1000:.0f} µm "
                      "(FOOTPRINT WARN: the rule of thumb is no more than 8 mm wide)")
    check_lattice(plan, cancel=cancel)
    fails = [f for f in plan.flags if f.severity == Severity.FAIL]
    if fails:
        raise ValueError(f"this {kind} lattice would FAIL ({len(fails)} FAIL flag(s); first: {fails[0].code} "
                         f"{fails[0].message}) — change the parameters (a steeper strut angle, a smaller cell or "
                         "span, no cap); nothing is clamped")
    from .electrode import electrode_metrics
    _check_cancel(cancel)                                  # 1.9: a cancelled Generate stops between its long steps
    m = electrode_metrics(plan, p, cancel=cancel)
    info["metrics"] = {k_: v for k_, v in m.items() if k_ not in ("lines",)}
    header.append(f"electrode (ours, from the layer sections at the {dz_um:g} µm layer estimate [ASSUMED]): solid "
                  f"{m['solid_volume_mm3']:.4g} mm³ in {m['footprint_area_mm2']:.3g} mm² x {m['height_um']:.0f} µm → "
                  f"solid fraction {m['solid_fraction']:.3f} (porosity {m['porosity']:.3f}); surface / footprint "
                  f"{m['surface_area_per_footprint']:.2f}; areal loading {m['loading_status']}")
    _check_cancel(cancel)
    pt = print_time_estimate(plan, cancel=cancel)
    info["print_time"] = {k_: v for k_, v in pt.items()}
    header.append(f"print time (ours): {pt['text']}" + (f" — {pt['warn']}" if pt["warn"] else ""))
    n_fl = summarize_flags(plan.flags)
    header.append(f"self-check: 0 FAIL ({n_fl}) — {getattr(plan, 'lattice_support', {}).get('layers_checked', 0)} "
                  "distinct layer transitions checked for SUPPORT on the deposit footprints (ours)")
    plan.extra_header = header
    return plan


#: a lattice whose estimated print time (ours) is above this gets a plain warning line — the user
#: specifies the cells, with a warning about the overall print time that results (the cell counts are never capped)
#: [ASSUMED] threshold
LONG_PRINT_WARN_S = 3600.0


def print_time_estimate(plan: BuildPlan, *, cancel=None) -> dict:
    """The overall print time of a plan (ours): deposition + travel + shutter cycles, as the app's print-time tile
    (`pipeline.print_time_block` with `lisp.order.plan_travel`). Returns {"seconds", "text", "features", "warn"}:
    `warn` is a plain sentence when the time is above LONG_PRINT_WARN_S, else None. `cancel` (1.9, optional): a
    cancel token checked before the travel and before the deposition time."""
    from .lisp.order import plan_travel
    from .pipeline import print_time_block
    _check_cancel(cancel)
    travel = plan_travel(plan)
    _check_cancel(cancel)
    pt = print_time_block(plan, travel=travel)
    sec = pt.get("total_seconds") or pt.get("seconds")
    n = plan.predicted_features()
    text = pt.get("total_text") or pt.get("text") or "[MISSING] (no scan speed in the profile)"
    warn = None
    if sec and sec > LONG_PRINT_WARN_S:
        warn = (f"long print: about {sec / 3600.0:.1f} h (ours) for {n:,} features — fewer cells, fewer tiers or a "
                f"smaller trim circle print faster (warning above {LONG_PRINT_WARN_S / 3600.0:g} h [ASSUMED])")
    return {"seconds": sec, "text": text, "features": n, "warn": warn, "basis": pt.get("basis_total") or
            pt.get("basis")}


def summarize_flags(flags) -> str:
    c: dict = {}
    for f in flags:
        if f.severity == Severity.INFO:
            continue
        c[f"{f.severity.value.upper()} {f.code}"] = c.get(f"{f.severity.value.upper()} {f.code}", 0) + 1
    return ", ".join(f"{v} {k}" for k, v in sorted(c.items())) or "no WARN"


#: v1.6: printed discs of the cap's own geometry — segments per quarter circle, as `slicer.support` draws a
#: drop's printed disc (so the cap's first section and the check's disc below are the same polygon) (ours)
CAP_DISC_QUAD_SEGS = 16
#: v1.6: a core drop fits inside its region when the room is at least (1 − this) × its printed radius: the
#: polygon facets of a region eroded by that radius (16 segments per quarter circle) fall short by 0.12 % (ours)
CAP_FIT_TOL = 2e-3


def _printed_footprint(p: ProcessProfile, cols: list, paths: list, k: int):
    """v1.6 (M1): what layer k PRINTS — each drop's printed disc (`model.printed_arc_radius_for`: stroke / 2 +
    ArcR − droplet / 2, the v1.6 drop model) ∪ each path's bead of the line width.  None when nothing is on layer k."""
    from .model import printed_arc_radius_for
    from .preview.coverage import bulge_polyline
    lw = _line_mm(p)
    geoms = []
    for c in cols:
        xy = c.center_at(k)
        if xy is not None:
            geoms.append(Point(*xy).buffer(printed_arc_radius_for(p, c.radius_at(k)), quad_segs=CAP_DISC_QUAD_SEGS))
    for pf in paths:
        if pf.k != k:
            continue
        pts = bulge_polyline(pf.vertices, pf.bulges, pf.closed)
        if len(pts) >= 2:
            ln = LineString([tuple(q) for q in pts] + ([tuple(pts[0])] if pf.closed else []))
            geoms.append(ln.buffer(lw / 2.0, quad_segs=DESIGN_QUAD_SEGS))
        else:
            geoms.append(Point(*pf.vertices[0]).buffer(lw / 2.0, quad_segs=DESIGN_QUAD_SEGS))
    g = merge_parts(geoms)
    return None if g.is_empty else g


def _printed_hull(p: ProcessProfile, cols: list, design_hull):
    """v1.6 (D2): the convex hull of what the body prints — `design_hull` (the design discs of ArcR and the
    beads) ∪ every drop's printed disc (`model.printed_arc_radius_for`). The outer edge of the printed drops is the
    model's outline (D2); a cap clipped to the ArcR hull would cut the rim posts' printed discs."""
    from .model import printed_arc_radius_for
    parts = [] if design_hull is None or design_hull.is_empty else [design_hull]
    by_r: dict = {}
    for c in cols:
        for k, x, y in c.centers:                      # (v1.6: each drop at its own size)
            by_r.setdefault(round(printed_arc_radius_for(p, c.radius_at(k)), 12), []).append((x, y))
    for r, pts in by_r.items():
        hull = shapely.MultiPoint(np.unique(np.round(np.asarray(pts, dtype=float), 12), axis=0)).convex_hull
        parts.append(hull.buffer(r, quad_segs=CAP_DISC_QUAD_SEGS))
    return _hull(parts) if parts else Polygon()


def _cap(p: ProcessProfile, top_geom, footprint, top_k: int, angle_deg: float, cap_layers: int, name: str,
         top_print=None, cancel=None) -> dict:
    """The cap: sections grown from the lattice's top by CAP_GROWTH_FACTOR × dz / tan(angle) per layer, clipped to
    the footprint, until they cover it; then `cap_layers` layers of the whole footprint. The openings shrink by less
    than the allowed step every layer and close continuously (the slicer would print over an opening narrower than
    the min trace in ONE layer — a ≈ d/2 flat step, SUPPORT FAIL). Deposits: each region's contour-parallel loops
    (inset half a line, then TRACE_PITCH_FRACTION lines apart — the slicer's thick-wall style).

    v1.6 (D2 and M1: the check of what prints): `top_geom` is what the lattice's top layer PRINTS
    (`_printed_footprint`: its drops' printed discs, at least one line wide) and `footprint` the hull of what the body
    prints (`_printed_hull`), so every region holds a loop from the first cap layer and every bead sits inside its
    region.  A core the loops leave gets a drop only where its printed disc (`model.printed_arc_radius_for`) fits
    inside the region (it covers, it is no rule: corner slivers stay to the loops).  A region narrower than one line
    (a trim circle can cut one) prints one drop one line wide, centred, only where the layer below holds that drop
    within the allowed step (the agreed one-line exception); otherwise the region is left out of this layer and the cap
    grows on from the rest (it prints nothing there, so its section does not claim it).  (Was: a region too small for a
    loop printed one Arc of its equivalent radius clamped to [d/2, 3d/2], and a core drop the same: under M1 each
    printed at least a line wide, outside the region and past the layer below — FAILs at k 155–446.)"""
    from .model import arc_radius_for_printed, printed_arc_radius_for
    dz = p.layer_height_mm
    d = p.droplet_mm
    lw = _line_mm(p)
    r_one = printed_arc_radius_for(p, d / 2.0)                    # a one-line drop (ArcR = droplet / 2) prints this
    r_max = printed_arc_radius_for(p, 1.5 * d)                    # the widest one Arc prints (the ArcR clamp)
    lim = _allowed_step_mm(p) * CAP_GROWTH_FACTOR                 # what the layer below may be passed by (margin 2 %)
    grow = CAP_GROWTH_FACTOR * dz / math.tan(math.radians(angle_deg))
    tiny = 1e-6 * max(footprint.area, 1e-12)
    paths, cols, design = [], [], {}
    n_drops = n_one = n_left = 0
    designed: set = set()
    below = top_geom if top_print is None else top_print          # what printed on the layer below (design ∪ drops)
    S = top_geom
    n_grow = 0
    plate = False
    k = top_k
    while True:
        _check_cancel(cancel)                              # 1.9: per cap layer
        k += 1
        if not plate:
            S = shapely.intersection(S.buffer(grow, quad_segs=CAP_DISC_QUAD_SEGS), footprint)
            n_grow += 1
            if n_grow > 5000:
                raise ValueError("cap: the top does not close within 5000 layers — use a smaller cell")
        n_cols0 = len(cols)
        reps: list = []                                 # one ring id per region (a region's loops are one feature)
        held = below.buffer(lim, quad_segs=CAP_DISC_QUAD_SEGS) if below is not None else None
        kept, printed = [], []
        for n, poly in enumerate(q for q in shapely.get_parts(S) if q.geom_type == "Polygon" and q.area > 1e-12):
            rings = _ring_paths(poly, lw / 2.0, TRACE_PITCH_FRACTION * lw, k, f"CAP{k}_{n}", "FILL")
            if rings:
                kept.append(poly)
                for r_ in rings:
                    r_.kind = "fill"
                paths += rings
                if rings[0].id:
                    reps.append(rings[0].id)
                # a core the innermost loop's bead does not reach gets a drop (dense cap; coverage, not a rule) — only
                # where its printed disc stays inside the region (D2): a corner sliver is left to the loops
                beads = merge_parts([LineString(list(r_.vertices) + [r_.vertices[0]]).buffer(
                    lw / 2.0, quad_segs=DESIGN_QUAD_SEGS) for r_ in rings])
                inner = poly.buffer(-r_one, quad_segs=CAP_DISC_QUAD_SEGS)
                bnd = poly.boundary
                for m_, core in enumerate(q for q in shapely.get_parts(shapely.difference(poly, beads))
                                          if q.geom_type == "Polygon" and q.area > (lw / 4.0) ** 2):
                    room = core.intersection(inner)
                    if room.is_empty or room.area <= 0.0:
                        continue
                    ip = shapely.maximum_inscribed_circle(core, tolerance=1e-4)
                    cpt = Point(ip.coords[0])
                    if not room.buffer(1e-9).contains(cpt):
                        cpt = nearest_points(room, cpt)[0]
                    cx, cy = cpt.x, cpt.y
                    r_pr = min(max(math.sqrt(core.area / math.pi), r_one), r_max, float(bnd.distance(cpt)))
                    if r_pr < r_one * (1.0 - CAP_FIT_TOL):
                        continue                        # (no room for even a one-line drop inside the region)
                    r_pr = max(r_pr, r_one)
                    rr = min(max(arc_radius_for_printed(p, r_pr), d / 2.0), 1.5 * d)
                    cols.append(Column(id=f"CAP{k}_{n}_core{m_}", centers=[(k, float(cx), float(cy))], radius_mm=rr,
                                       base_xy=(float(cx), float(cy)), layer_name="PILLAR_CAP"))
                    printed.append(Point(cx, cy).buffer(printed_arc_radius_for(p, rr), quad_segs=CAP_DISC_QUAD_SEGS))
                    n_drops += 1
                continue
            # narrower than one line: one drop one line wide, centred on the region where it can be — only where the
            # layer below holds it (its centre in the region and in `held` eroded by its printed radius)
            c = poly.centroid
            ok = held.buffer(-r_one * (1.0 + CAP_FIT_TOL), quad_segs=CAP_DISC_QUAD_SEGS).intersection(poly) \
                if held is not None else Polygon()
            if not ok.is_empty and not ok.buffer(1e-9).contains(c):
                c = nearest_points(ok, c)[0]
            disc = Point(c.x, c.y).buffer(r_one, quad_segs=CAP_DISC_QUAD_SEGS)
            if not ok.is_empty:
                kept.append(poly.intersection(disc))    # the section claims only what the drop covers of the region
                cols.append(Column(id=f"CAP{k}_{n}_drop", centers=[(k, float(c.x), float(c.y))], radius_mm=d / 2.0,
                                   base_xy=(float(c.x), float(c.y)), layer_name="PILLAR_CAP"))
                printed.append(disc)
                n_drops += 1
                n_one += 1
            else:
                n_left += 1                             # prints nothing on this layer: not part of its section
        S = shapely.union_all(kept) if kept else Polygon()
        design[k] = S
        below = shapely.union_all([S] + printed) if (printed or not S.is_empty) else None
        # v1.1 designed junctions: the cap's drops and loops on one layer are ONE plate closing on purpose (its
        # regions merge as the openings close) — every drop and every region of the layer with every other one
        # (a region is represented by its first loop: the clearance check groups a region's loops as one feature)
        ids_k = [c_.id for c_ in cols[n_cols0:]] + reps
        for a_i, a_ in enumerate(ids_k):
            for b_ in ids_k[a_i + 1:]:
                designed.add((a_, b_) if a_ <= b_ else (b_, a_))
        if plate:
            if k - top_k - n_grow >= cap_layers:
                break
        elif shapely.difference(footprint, S).area <= tiny:
            plate = True
            S = footprint
            if cap_layers <= 0:
                break
        if S.is_empty:
            raise ValueError("cap: nothing of the top can be capped within the allowed step — use another cell")
    return {"paths": paths, "columns": cols, "design": design, "designed": frozenset(designed), "grow_layers": n_grow, "grow_um": grow * 1000.0,
            "angle_deg": math.degrees(math.atan2(dz, grow)), "plate_layers": cap_layers, "drops": n_drops,
            "one_line_drops": n_one, "regions_left_out": n_left}
