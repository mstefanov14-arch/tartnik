"""
ajslice.refset — a small reference set that any print file can carry: one vertical pillar and one one-trace wall.

Growth per layer and bead width differ from print to print, and a calibration coupon is printed rarely.  With the
reference set switched on at export (`--reference-set`; off by default) every file of the print carries one vertical
pillar (`P_REF`: one Arc per layer, a one-drop column) and one one-trace wall (`W_REF`: one straight polyline per
layer), printed on the file's own layers beside the part.  Their measured height and width (the measurement sheet
`<name>_reference.csv`, the coupon sheet's columns) give each print run its own numbers (`ajslice.runs`).

Where it sits.  Outside the design, to the right (+x) of the box around everything the design prints (columns at their
printed radius, paths at the larger of the bead width and the bead width at the plan's layer count, bulged segments by
their sagitta), at an edge gap of `REF_GAP_CLEARANCES` × the larger of the preset's leaning clearance and its clearance
at the set's layer count, bottom-aligned with the design.  The pillar sits at the bottom of its slot and the wall runs
along +y above it, one inner gap (`REF_INNER_CLEARANCES` × the same clearance) away.  With the calibration square on,
a set that would come within the gap of the square's outline is moved past the square's right edge.

Once per file.  Each file of a print carries one complete set on its own layers: the whole-plan file in slot 1; band i
(and multi-material file i) in slot i, side by side along +x, one slot pitch apart.  So a band of 30 layers carries a
pillar and a wall of 30 layers, printed from the plate at that band's arc diameter and speed beside the earlier bands'
sets: each band's set gives that band's own growth.  Unlike the calibration square (printed once, by file 1), every
file carries its set.  The file's copy passes copy the set with the rest of the file (its features count × passes, as
the design's do); its arcs are one drop per layer always (no growth matching).

Counted.  The set's features are counted in the predicted features (`BuildPlan.predicted_features`, the `.lsp`
header's count and its label), in the deposition time (`pipeline.deposit_length_mm`) and in the travel (the set is
printed at the end of each layer, after the design's features, whose order is unchanged).  The checks never judge the
set (it is attached after them and is not part of the design); `clearance` checks the set's printed outline against
the box around the design (a lower bound of the true edge gap): below the needed gap it is a FAIL (`REFSET`).

All numbers here are ours (calculated from the preset's values); nothing is measured.
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence

from .assumptions import Assumption, register
from .model import BandSpec, BuildPlan, Flag, Severity, bead_width_at_mm, printed_arc_radius_for

#: the reference set's fixed feature ids and its own AutoCAD layer.  P / W are the coupon sheet's letters for a pillar
#: and a wall, so the coupon's own fit reads the set's sheet rows as the pillar and the wall they are
REF_PILLAR_ID = "P_REF"
REF_WALL_ID = "W_REF"
REF_LAYER = "REF_SET"
#: the flag of a set that does not keep its clearance to the design (never raised for a set placed here)
REF_FLAG = "REFSET"

#: the pillar's Arc radius as a multiple of the file's arc diameter: one drop column, the smallest pillar the program
#: draws (a column of the parametric files), so its width is one stroke [ASSUMED]
REF_ARC_R_DIAMETERS = 0.5
#: the wall is at least this many bead widths long (the bead width at the set's layer count), so it prints as a wall
#: and not as a cone over a short stroke: the coupon's 600 µm one-trace walls, about 3.7 bead widths at 100 layers
#: with the 300-LFP width table, printed as walls (first look) — this is that with a margin [ASSUMED]
REF_WALL_BEADS = 6.0
#: … and at least this long, mm: the length of the calibration coupon's one-trace walls [ASSUMED]
REF_WALL_MIN_MM = 0.6
#: the edge gap from the set to the design, as a multiple of the larger of the leaning clearance and the clearance at
#: the set's layer count [ASSUMED]
REF_GAP_CLEARANCES = 2.0
#: the edge gap between the pillar and the wall of one set, and between two sets, as the same multiple [ASSUMED]
REF_INNER_CLEARANCES = 1.0

register(Assumption(
    "REF_ARC_R_DIAMETERS", __name__, lambda: REF_ARC_R_DIAMETERS, "× arc diameter",
    "the reference pillar's Arc radius (the reference set printed beside a part): a one-drop column at the "
    "file's arc diameter",
    "ours: the smallest column the program draws, the generators' own column (one stroke wide) [ASSUMED]",
    "the coupon's pillar ladder at the same ink"))
register(Assumption(
    "REF_WALL_BEADS", __name__, lambda: REF_WALL_BEADS, "× bead width",
    "the reference wall's least length, in bead widths at the set's layer count, so it prints as a wall and not as a "
    "cone over a short stroke",
    "ours: the coupon's 600 µm one-trace walls (about 3.7 bead widths at 100 layers with the 300-LFP width table) "
    "printed as walls, short strokes of under one bead width as cones (first look); this is the walls' with a margin "
    "[ASSUMED]", "the coupon's short-stroke ladder"))
register(Assumption(
    "REF_WALL_MIN_MM", __name__, lambda: REF_WALL_MIN_MM * 1000.0, "µm",
    "the reference wall's least length: the coupon's one-trace wall length",
    "ours: the calibration coupon's wall length (its walls printed as walls, first look) [ASSUMED]",
    "the coupon's short-stroke ladder"))
register(Assumption(
    "REF_GAP_CLEARANCES", __name__, lambda: REF_GAP_CLEARANCES, "× clearance",
    "the reference set's edge gap to the design, as a multiple of the larger of the leaning clearance and the "
    "clearance at the set's layer count (the check needs one of them)",
    "ours: twice the leaning columns' gap, so a part that leans or spreads at its top by one leaning clearance still "
    "keeps one from the set [ASSUMED]", ""))
register(Assumption(
    "REF_INNER_CLEARANCES", __name__, lambda: REF_INNER_CLEARANCES, "× clearance",
    "the edge gap between the reference pillar and wall, and between the sets of two files",
    "ours: one leaning clearance, the gap that keeps leaning columns apart [ASSUMED]", ""))


# --------------------------------------------------------------------------- #
# the set
# --------------------------------------------------------------------------- #
@dataclass
class ReferenceSet:
    """Where the set of every file sits (mm, the plan's absolute XY) and how big it is.

    Slot i (1-based) has its pillar at (x1 + (i − 1) · pitch, y) and its wall from (x_i, y + wall_dy) to
    (x_i, y + wall_dy + wall_len).  `slot` / `k_range` are the slot and the layers of a whole-plan file (None: layers
    0 … n_layers − 1); a band file uses its band's index and layers.  `width` is the widest printed width any file's
    pillar or wall can have (the placement's), `gap` the edge gap placed, `need` the gap the check asks for."""
    x1_mm: float
    y_mm: float
    pitch_mm: float
    wall_dy_mm: float
    wall_len_mm: float
    width_mm: float
    gap_mm: float
    need_mm: float
    inner_mm: float
    n_slots: int = 1
    slot: int = 1
    k_range: Optional[tuple] = None
    past_cal_box: bool = False
    clearance: list = field(default_factory=list)       # per file: {"file", "slot", "kept_um", "need_um", "ok"}
    sheet: str = ""                                     # the measurement sheet's file name

    # ---- one file
    def at(self, slot: int, k_range: Optional[tuple] = None) -> "ReferenceSet":
        """The same set as a whole-plan file in `slot` on layers `k_range` (a multi-material file's)."""
        return replace(self, slot=int(slot), k_range=None if k_range is None else (int(k_range[0]), int(k_range[1])),
                       clearance=list(self.clearance))

    def layers(self, plan: BuildPlan) -> tuple[int, int]:
        """The layers of a whole-plan file (k0, k1 exclusive)."""
        return (int(self.k_range[0]), int(self.k_range[1])) if self.k_range else (0, int(plan.n_layers))

    def file_range(self, plan: BuildPlan, band: Optional[BandSpec] = None) -> tuple[int, int, int]:
        """(slot, k0, k1) of the file written for `band` (None: the whole-plan file)."""
        if band is not None:
            return int(band.index), int(band.k_start), int(band.k_end)
        k0, k1 = self.layers(plan)
        return int(self.slot), k0, k1

    def pillar_xy(self, slot: int) -> tuple[float, float]:
        return (self.x1_mm + (int(slot) - 1) * self.pitch_mm, self.y_mm)

    def wall_ends(self, slot: int) -> tuple[tuple[float, float], tuple[float, float]]:
        x, y = self.pillar_xy(slot)
        return (x, y + self.wall_dy_mm), (x, y + self.wall_dy_mm + self.wall_len_mm)

    @staticmethod
    def arc_diameter_um(plan: BuildPlan, band: Optional[BandSpec] = None) -> float:
        return float(band.arc_diameter_um if band is not None else plan.profile.arc_diameter_um)

    def arc_r_mm(self, plan: BuildPlan, band: Optional[BandSpec] = None) -> float:
        """The pillar's commanded Arc radius in this file (mm): `REF_ARC_R_DIAMETERS` × the file's arc diameter."""
        return REF_ARC_R_DIAMETERS * self.arc_diameter_um(plan, band) / 1000.0

    def count(self, plan: BuildPlan, k_start: int = 0, k_end: Optional[int] = None) -> int:
        """Features of the whole-plan file's set on layers k_start … k_end − 1, one pass: one Arc and one polyline per
        layer (a band of those layers carries the same count in its own slot)."""
        k_end = plan.n_layers if k_end is None else k_end
        k0, k1 = self.layers(plan)
        return 2 * max(0, min(int(k_end), k1) - max(int(k_start), k0))

    def entities(self, plan: BuildPlan, k: int, band: Optional[BandSpec] = None, slot: Optional[int] = None) -> list:
        """The set's two entities on layer k, in print order (`lisp.order.Entity`): the pillar's Arc (start angle
        k · rotation, k global, as every column), then the wall."""
        from .lisp.order import Entity
        p = plan.profile
        s = self.file_range(plan, band)[0] if slot is None else int(slot)
        cx, cy = self.pillar_xy(s)
        r = self.arc_r_mm(plan, band)
        a0 = (k * math.radians(p.arc_rotation_deg)) % (2 * math.pi)
        a1 = a0 + math.radians(p.arc_sweep_deg)
        arc = Entity("arc", REF_LAYER, (cx + r * math.cos(a0), cy + r * math.sin(a0)),
                     (cx + r * math.cos(a1), cy + r * math.sin(a1)), cx=cx, cy=cy, r=r, a0=a0, a1=a1)
        v0, v1 = self.wall_ends(s)
        wall = Entity("path", REF_LAYER, v0, v1, vertices=[v0, v1], bulges=[0.0, 0.0], closed=False)
        return [arc, wall]

    def deposit_mm(self, plan: BuildPlan, band: Optional[BandSpec] = None) -> tuple[float, float]:
        """(arc mm, polyline mm) the file's set deposits in one pass."""
        _s, k0, k1 = self.file_range(plan, band)
        n = max(0, k1 - k0)
        sweep = math.radians(plan.profile.arc_sweep_deg)
        return self.arc_r_mm(plan, band) * sweep * n, self.wall_len_mm * n

    # ---- printed sizes
    def pillar_print_r_mm(self, plan: BuildPlan, band: Optional[BandSpec] = None) -> float:
        return printed_arc_radius_for(plan.profile, self.arc_r_mm(plan, band))

    def wall_half_mm(self, plan: BuildPlan, band: Optional[BandSpec] = None) -> float:
        _s, k0, k1 = self.file_range(plan, band)
        return bead_width_at_mm(plan.profile, max(1, k1 - k0) * max(1, int(plan.passes))) / 2.0

    def footprint(self, plan: BuildPlan, band: Optional[BandSpec] = None):
        """The printed outline of the file's set (shapely): the pillar's disc and the wall's band."""
        import shapely
        from shapely.geometry import LineString, Point
        s = self.file_range(plan, band)[0]
        disc = Point(*self.pillar_xy(s)).buffer(self.pillar_print_r_mm(plan, band), 64)
        wall = LineString(self.wall_ends(s)).buffer(self.wall_half_mm(plan, band), 64)
        return shapely.union_all([disc, wall])


# --------------------------------------------------------------------------- #
# placement
# --------------------------------------------------------------------------- #
def _need_mm(profile, n_layers: int) -> float:
    """The edge gap the check asks for: the larger of the leaning clearance and the clearance at the set's layers."""
    return max(float(profile.leaning_clearance_um), float(profile.clearance_at_um(max(1, int(n_layers))))) / 1000.0


def design_box(plan: BuildPlan, droplet_scale: float = 1.0) -> Optional[tuple[float, float, float, float]]:
    """(x0, y0, x1, y1) mm around everything the design prints, made large rather than small: every column's centres
    ± its printed radius at its widest Arc (× `droplet_scale`, a band's arc taper), every path's vertices ± the larger
    of the bead width and the bead width at the plan's layer count, a bulged segment by the disc that holds its
    arc (chord / 2 · max(1, |bulge|) around the chord's middle).  None for a
    plan that prints nothing."""
    import numpy as np
    p = plan.profile
    lo, hi = [], []
    for c in plan.columns:
        if not c.centers:
            continue
        rp = printed_arc_radius_for(p, float(c.max_radius_mm) * max(1.0, float(droplet_scale)))
        xy = np.asarray([(x, y) for _k, x, y in c.centers], dtype=float)
        lo.append(xy.min(axis=0) - rp)
        hi.append(xy.max(axis=0) + rp)
    hw = max(float(p.line_width_mm), bead_width_at_mm(p, max(1, plan.n_layers) * max(1, int(plan.passes)))) / 2.0
    for pf in plan.paths:
        if not len(pf.vertices):
            continue
        v = np.asarray(pf.vertices, dtype=float).reshape(-1, 2)
        lo.append(v.min(axis=0) - hw)
        hi.append(v.max(axis=0) + hw)
        b = np.abs(np.asarray(list(pf.bulges)[:len(v)], dtype=float))
        if b.size and b.any():
            nxt = np.roll(v, -1, axis=0)
            seg = np.arange(len(b))
            if not pf.closed:
                seg = seg[seg < len(v) - 1]
            seg = seg[b[seg] > 0]
            if seg.size:                 # an arc lies within chord / 2 · max(1, |bulge|) of its chord's middle
                a, c2 = v[seg], nxt[seg]
                mid = (a + c2) / 2.0
                rad = (np.hypot(*(c2 - a).T) / 2.0 * np.maximum(1.0, b[seg]) + hw)[:, None]
                lo.append((mid - rad).min(axis=0))
                hi.append((mid + rad).max(axis=0))
    if not lo:
        return None
    mn, mx = np.min(np.asarray(lo), axis=0), np.max(np.asarray(hi), axis=0)
    return (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))


def place(plans: Sequence[BuildPlan], n_slots: int = 1, droplets_um: Sequence[float] = ()) -> ReferenceSet:
    """Where the sets of a print sit, for `n_slots` files, outside every plan of `plans` (the files of one print: one
    plan, or the segments of a multi-material print), sized for the widest file (`droplets_um`: the bands' arc
    diameters, when they taper).  Pure arithmetic on the plans' geometry and their presets' values."""
    plans = [q for q in plans if q is not None]
    if not plans:
        raise ValueError("no plan to place the reference set beside")
    n_slots = max(1, int(n_slots))
    width = gap = need = inner = wall_len = 0.0
    boxes = []
    for q in plans:
        p = q.profile
        n = max(1, int(q.n_layers)) * max(1, int(q.passes))
        d_max = max([float(p.arc_diameter_um)] + [float(d) for d in droplets_um or ()])
        scale = d_max / float(p.arc_diameter_um) if p.arc_diameter_um > 0 else 1.0
        stroke = printed_arc_radius_for(p, REF_ARC_R_DIAMETERS * d_max / 1000.0) * 2.0
        bead = bead_width_at_mm(p, n)
        width = max(width, stroke, bead, float(p.line_width_mm))
        nd = _need_mm(p, n)
        need = max(need, nd)
        gap = max(gap, REF_GAP_CLEARANCES * nd)
        inner = max(inner, REF_INNER_CLEARANCES * nd)
        wall_len = max(wall_len, REF_WALL_MIN_MM, REF_WALL_BEADS * bead)
        b = design_box(q, scale)
        if b is not None:
            boxes.append(b)
    if boxes:
        x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
        x1 = max(b[2] for b in boxes)
    else:
        x0 = y0 = x1 = 0.0
    rs = ReferenceSet(x1_mm=x1 + gap + width / 2.0, y_mm=y0 + width / 2.0, pitch_mm=width + inner,
                      wall_dy_mm=width + inner, wall_len_mm=wall_len, width_mm=width, gap_mm=gap, need_mm=need,
                      inner_mm=inner, n_slots=n_slots)
    cal = max((float(q.cal_box_mm) for q in plans if getattr(q, "cal_box_mm", None)), default=0.0)
    if cal:
        rs = _past_cal_box(rs, cal, max(float(q.profile.line_width_mm) for q in plans))
    return rs


def _slots_outline(rs: ReferenceSet):
    """The printed outline of every slot at the placement's width (shapely)."""
    import shapely
    from shapely.geometry import LineString, Point
    parts = []
    for s in range(1, rs.n_slots + 1):
        parts.append(Point(*rs.pillar_xy(s)).buffer(rs.width_mm / 2.0, 64))
        parts.append(LineString(rs.wall_ends(s)).buffer(rs.width_mm / 2.0, 64))
    return shapely.union_all(parts)


def _past_cal_box(rs: ReferenceSet, cal_mm: float, line_mm: float) -> ReferenceSet:
    """A set that would come within its gap of the calibration square's outline moves past the square's right edge."""
    from shapely.geometry import Polygon
    h = cal_mm / 2.0
    ring = Polygon([(-h, -h), (h, -h), (h, h), (-h, h)]).exterior.buffer(line_mm / 2.0, 16)
    if _slots_outline(rs).distance(ring) >= rs.gap_mm - 1e-9:
        return rs
    x = h + line_mm / 2.0 + rs.gap_mm + rs.width_mm / 2.0
    return replace(rs, x1_mm=max(rs.x1_mm, x), past_cal_box=True)


# --------------------------------------------------------------------------- #
# attaching it to a plan, checking it
# --------------------------------------------------------------------------- #
def attach(plan: BuildPlan, n_slots: int = 1, bands: Optional[Sequence[BandSpec]] = None) -> ReferenceSet:
    """Place the set beside `plan` for the whole-plan file and `bands` (one slot each), put it on the plan
    (`plan.reference_set`), check its clearance and add a FAIL to the plan's flags for a file that does not keep it.
    Call after the checks: they never see the set."""
    bands = list(bands or ())
    rs = place([plan], max(int(n_slots), len(bands), 1), [b.arc_diameter_um for b in bands])
    rs.sheet = f"{plan.name}_reference.csv"
    rs.clearance, flags = clearance(plan, rs, bands)
    plan.flags = [f for f in plan.flags if f.code != REF_FLAG] + flags
    plan.reference_set = rs
    return rs


def attach_print(plans: Sequence[BuildPlan], file_names: Sequence[str], sheet: str) -> ReferenceSet:
    """One set per file of a print written as several plans (multi-material segments by height, or ink runs by body):
    file i in slot i on its own layers, all placed outside every plan, each checked against all of them."""
    plans = list(plans)
    rs = place(plans, len(plans))
    rs.sheet = sheet
    boxes = [b for b in (design_box(q) for q in plans) if b is not None]
    for i, (q, fname) in enumerate(zip(plans, file_names), 1):
        r = rs.at(i)
        c, flags = _file_clearance(q, r, None, fname, boxes, q.cal_box_mm if i == 1 else None)
        r.clearance = [c]
        q.flags = [f for f in q.flags if f.code != REF_FLAG] + flags
        q.reference_set = r
    rs.clearance = [c for q in plans for c in q.reference_set.clearance]
    return rs


def _file_clearance(plan: BuildPlan, rs: ReferenceSet, band: Optional[BandSpec], fname: str, boxes: list,
                    cal_mm: Optional[float]) -> tuple[dict, list]:
    """One file's set against `boxes` (around the design; a lower bound of the true edge gap) and the calibration
    square's outline (`cal_mm`): ({"file", "slot", "layers", "kept_um", "need_um", "ok"}, [a FAIL flag or none])."""
    from shapely.geometry import Polygon, box as sbox
    s, k0, k1 = rs.file_range(plan, band)
    fp = rs.footprint(plan, band)
    kept = min((fp.distance(sbox(*b)) for b in boxes), default=float("inf"))
    if cal_mm:
        h = float(cal_mm) / 2.0
        ring = Polygon([(-h, -h), (h, -h), (h, h), (-h, h)]).exterior.buffer(plan.profile.line_width_mm / 2.0, 16)
        kept = min(kept, fp.distance(ring))
    need = _need_mm(plan.profile, max(1, k1 - k0) * max(1, int(plan.passes)))
    ok = kept >= need - 1e-9
    out = {"file": fname, "slot": s, "layers": [k0, k1 - 1],
           "kept_um": None if math.isinf(kept) else round(kept * 1000.0, 1), "need_um": round(need * 1000.0, 1),
           "ok": bool(ok)}
    flags = [] if ok else [Flag(Severity.FAIL, REF_FLAG,
                                f"reference set of {fname}: {kept * 1000.0:.0f} um from the design or the calibration "
                                f"square, needs >= {need * 1000.0:.0f} um (the larger of the leaning clearance and the "
                                "clearance at its layers)", xy_mm=rs.pillar_xy(s),
                                feature_ids=(REF_PILLAR_ID, REF_WALL_ID))]
    return out, flags


def clearance(plan: BuildPlan, rs: ReferenceSet, bands: Sequence[BandSpec] = (),
              name: Optional[str] = None) -> tuple[list, list]:
    """Each file's set (the whole-plan file, then the bands) against the box around the design (a lower bound of the
    true edge gap) and, in file 1 with the square on, against the square's outline: ([per file {"file", "slot",
    "layers", "kept_um", "need_um", "ok"}], [FAIL flags])."""
    name = name or plan.name
    out, flags = [], []
    files = [(None, f"{name}.lsp")] + [(b, f"{name}_{b.label}.lsp") for b in bands]
    for b, fname in files:
        scale = (float(b.arc_diameter_um) / float(plan.profile.arc_diameter_um)) if (b is not None and
                                                                          plan.profile.arc_diameter_um > 0) else 1.0
        db = design_box(plan, scale)
        c, f = _file_clearance(plan, rs, b, fname, [db] if db is not None else [],
                               plan.cal_box_mm if (b is None or int(b.index) <= 1) else None)
        out.append(c)
        flags += f
    return out, flags


def _clearance_of(rs: ReferenceSet, fname: str) -> Optional[dict]:
    return next((c for c in rs.clearance if c.get("file") == fname), None)


# --------------------------------------------------------------------------- #
# the .lsp writer's part
# --------------------------------------------------------------------------- #
def merge_layers(plan: BuildPlan, band: Optional[BandSpec], layers_out: list, start: tuple) -> tuple:
    """The file's layers with the set's two entities at the end of each of its layers (a layer with nothing of the
    design on it gets the set alone), in k order, and the travel of that order from `start` (mm, one pass):
    (layers [(k, entities)], travel, set Arcs, set polylines).  The design's entities and their order are as given."""
    rs = plan.reference_set
    s, k0, k1 = rs.file_range(plan, band)
    by_k = {k: list(e) for k, e in layers_out}
    out, travel, pos = [], 0.0, (float(start[0]), float(start[1]))
    n_ref = 0
    for k in sorted(set(by_k) | set(range(k0, k1))):
        ents = by_k.get(k, [])
        if k0 <= k < k1:
            ents = ents + rs.entities(plan, k, band, s)
            n_ref += 1
        for e in ents:
            travel += math.hypot(e.start[0] - pos[0], e.start[1] - pos[1])
            pos = e.end
        out.append((k, ents))
    return out, travel, n_ref, n_ref


def file_travel(plan: BuildPlan, band: Optional[BandSpec] = None) -> float:
    """Travel of one file with its set, mm, one pass: the design's tours (`lisp.order.layer_entities`, as the writer
    makes them) with the set at the end of each layer."""
    from .lisp.order import layer_entities, plan_start, tour_cache
    k0 = band.k_start if band else 0
    k1 = band.k_end if band else plan.n_layers
    by_k: dict = {}
    for pf in plan.paths:
        if k0 <= pf.k < k1:
            by_k.setdefault(pf.k, []).append(pf)
    order = getattr(plan, "order", "rows") or "rows"
    start = plan_start(plan)
    pos = start
    cache = tour_cache(plan)
    layers = []
    for k in range(k0, k1):
        lp = by_k.get(k, [])
        if not lp and not any(c.center_at(k) is not None for c in plan.columns):
            continue
        ents, _t, pos = layer_entities(plan, k, band, order=order, paths=lp, start=start, pos=pos, cache=cache)
        layers.append((k, ents))
    return merge_layers(plan, band, layers, start)[1]


def header_lines(plan: BuildPlan, name: str, band: Optional[BandSpec] = None) -> list[str]:
    """The `.lsp` header's words for the file's set (UTF-8; the writer makes them ASCII)."""
    rs = plan.reference_set
    s, k0, k1 = rs.file_range(plan, band)
    (x, y), (w0, w1) = rs.pillar_xy(s), rs.wall_ends(s)
    passes = max(1, int(plan.passes))
    c = _clearance_of(rs, f"{name}.lsp")
    kept = ("" if c is None or c.get("kept_um") is None else
            f"; its clearance to the design {c['kept_um']:g} µm (at least; needs ≥ {c['need_um']:g} µm, the larger of "
            "the leaning clearance and the clearance at its layers)")
    n = max(0, k1 - k0)
    return [
        f"REFERENCE SET on layer {REF_LAYER} (not part of the design: the checks judge only its clearance to it): "
        f"{REF_PILLAR_ID} one vertical pillar, one Arc per layer, ArcR {rs.arc_r_mm(plan, band):.4f} mm "
        f"(= arc diameter / 2), at {x:.4f}, {y:.4f} mm; {REF_WALL_ID} one one-trace wall, one polyline per layer, "
        f"{rs.wall_len_mm * 1000.0:.0f} µm long from {w0[0]:.4f}, {w0[1]:.4f} to {w1[0]:.4f}, {w1[1]:.4f} mm; both on "
        f"layers {k0}-{k1 - 1} ({n} layer(s)), printed after the design's features on each layer"
        + (f", slot {s} (one set per file, side by side)" if rs.n_slots > 1 or s > 1 else "")
        + f"; counted above: {n} Arcs + {n} polylines x {passes} pass(es) = {2 * n * passes}" + kept
        + f"; measure them: {rs.sheet or plan.name + '_reference.csv'} (height, width or diameter, source) (ours)"]


# --------------------------------------------------------------------------- #
# the summary, the pending print record, the measurement sheet
# --------------------------------------------------------------------------- #
def _r(v: float, nd: int = 1) -> float:
    return round(float(v), nd) + 0.0


def file_block(plan: BuildPlan, fname: str, band: Optional[BandSpec] = None) -> dict:
    """One file's set: ids, layer, slot, layers, where (µm), sizes, counts and its clearance."""
    rs = plan.reference_set
    s, k0, k1 = rs.file_range(plan, band)
    (x, y), (w0, w1) = rs.pillar_xy(s), rs.wall_ends(s)
    n = max(0, k1 - k0)
    passes = max(1, int(plan.passes))
    um = lambda xy: [_r(xy[0] * 1000.0, 3), _r(xy[1] * 1000.0, 3)]
    return {"file": fname, "slot": s, "layers": [k0, k1 - 1], "n_layers": n, "passes": passes,
            "arc_diameter_um": _r(rs.arc_diameter_um(plan, band), 3),
            "features": [
                {"id": REF_PILLAR_ID, "kind": "pillar", "entity": "Arc", "count": n * passes, "xy_um": um((x, y)),
                 "arc_r_um": _r(rs.arc_r_mm(plan, band) * 1000.0, 3),
                 "printed_width_um": _r(2.0 * rs.pillar_print_r_mm(plan, band) * 1000.0, 2)},
                {"id": REF_WALL_ID, "kind": "wall", "entity": "LWPOLYLINE", "count": n * passes,
                 "from_um": um(w0), "to_um": um(w1), "length_um": _r(rs.wall_len_mm * 1000.0, 1),
                 "bead_width_um": _r(2.0 * rs.wall_half_mm(plan, band) * 1000.0, 2)}],
            "predicted_features": 2 * n * passes, "clearance": _clearance_of(rs, fname)}


def print_block(files: Sequence[tuple]) -> dict:
    """The summary JSON's `reference_set` block for the files [(plan, file name, band or None)] of one print."""
    rs = files[0][0].reference_set
    return {"layer": REF_LAYER, "ids": [REF_PILLAR_ID, REF_WALL_ID],
            "files": [file_block(q, fname, b) for q, fname, b in files],
            "placement": {"side": "+x of the design, bottom-aligned", "gap_um": _r(rs.gap_mm * 1000.0),
                          "need_um": _r(rs.need_mm * 1000.0), "inner_gap_um": _r(rs.inner_mm * 1000.0),
                          "slot_pitch_um": _r(rs.pitch_mm * 1000.0), "wall_length_um": _r(rs.wall_len_mm * 1000.0),
                          "moved_past_calibration_square": bool(rs.past_cal_box)},
            "sheet": rs.sheet or f"{files[0][0].name}_reference.csv",
            "note": ("one set per file on the file's own layers (slot i = file i); not part of the design: the checks "
                     "judge only its clearance to it; counted in predicted_features and the print time (ours)")}


def summary_block(plan: BuildPlan, bands: Optional[Sequence[BandSpec]] = None, name: Optional[str] = None) -> dict:
    """The summary JSON's `reference_set` block of one plan: the whole-plan file, then the bands."""
    name = name or plan.name
    return print_block([(plan, f"{name}.lsp", None)] + [(plan, f"{name}_{b.label}.lsp", b) for b in bands or ()])


def record_block(plan: Any) -> Optional[dict]:
    """The pending print record's `reference_set` entry (None without a set)."""
    rs = getattr(plan, "reference_set", None)
    if rs is None:
        return None
    b = file_block(plan, f"{plan.name}.lsp")
    return {"ids": [REF_PILLAR_ID, REF_WALL_ID], "layer": REF_LAYER, "file": b["file"], "layers": b["layers"],
            "features": b["features"], "sheet": rs.sheet or f"{plan.name}_reference.csv",
            "note": "measure the reference set (height, width / diameter, source) in the sheet, then store the run"}


def sheet_label(fname: str, plan_name: str) -> str:
    """'' for the whole-plan file, else the file's suffix ('B2', 'S1', 'R3')."""
    stem = fname[:-4] if fname.lower().endswith(".lsp") else fname
    return stem[len(plan_name) + 1:] if stem.startswith(plan_name + "_") else ""


def sheet_rows(plan: BuildPlan, bands: Optional[Sequence[BandSpec]] = None, name: Optional[str] = None,
               files: Optional[Sequence[tuple]] = None) -> list[dict]:
    """The set's measurement sheet: the coupon sheet's columns (`calibration.SHEET_COLUMNS`, `source` included), one
    row per measurement, `measured` and `source` blank.  Rows of the whole-plan file carry the plain ids; a band's
    (or a multi-material file's) carry its label (`P_REF_B2`).  `files` = [(plan, file name, band)] overrides."""
    name = name or plan.name
    if files is None:
        files = [(plan, f"{name}.lsp", None)] + [(plan, f"{name}_{b.label}.lsp", b) for b in bands or ()]
    rows = []
    many = len(files) > 1
    for q, fname, b in files:
        rs = q.reference_set
        s, k0, k1 = rs.file_range(q, b)
        nl, passes = max(0, k1 - k0), max(1, int(q.passes))
        n = nl * passes
        layers = f"{nl} layers" + (f" x {passes} passes" if passes > 1 else "")
        lab = sheet_label(fname, name)
        suf = f"_{lab}" if lab else ""
        where = f"file {fname}" + (" (measure only the files you printed)" if many else "")
        pd = (f"reference pillar, one drop per layer (ArcR {rs.arc_r_mm(q, b) * 1000.0:g} µm, arc diameter "
              f"{rs.arc_diameter_um(q, b):g} µm), {layers}, {fname}")
        wd = f"reference wall, one trace {rs.wall_len_mm * 1000.0:.0f} µm long, {layers}, {fname}"

        def add(fid, group, design, measure, notes):
            rows.append(dict(feature_id=fid, group=group, n_layers=n, design=design, measure=measure, unit="µm",
                             measured="", notes=f"{where}: {notes}", source=""))
        add(REF_PILLAR_ID + suf, "pillar", pd, "height", "height profile or tilt view of the pillar's top")
        add(REF_PILLAR_ID + suf, "pillar", pd, "diameter", "top view at mid-height")
        add(REF_WALL_ID + suf, "wall", wd, "height", "height profile or tilt view, mid-length")
        add(REF_WALL_ID + suf, "wall", wd, "width", "top view, mid-length")
    return rows


def sheet_csv(rows: Sequence[dict]) -> str:
    from .calibration import SHEET_COLUMNS
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SHEET_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in SHEET_COLUMNS})
    return buf.getvalue()


def is_reference_row(row: dict) -> bool:
    """True for a row of a reference set's sheet (its id is P_REF / W_REF, with or without a file label)."""
    f = str(row.get("feature_id") or "").strip()
    return any(f == i or f.startswith(i + "_") for i in (REF_PILLAR_ID, REF_WALL_ID))


def row_label(row: dict) -> str:
    """The file label of a reference sheet row ('' = the whole-plan file)."""
    f = str(row.get("feature_id") or "").strip()
    for i in (REF_PILLAR_ID, REF_WALL_ID):
        if f.startswith(i + "_"):
            return f[len(i) + 1:]
    return ""


__all__ = ["REF_PILLAR_ID", "REF_WALL_ID", "REF_LAYER", "REF_FLAG", "REF_ARC_R_DIAMETERS", "REF_WALL_BEADS",
           "REF_WALL_MIN_MM", "REF_GAP_CLEARANCES", "REF_INNER_CLEARANCES", "ReferenceSet", "design_box", "place",
           "attach", "attach_print", "clearance", "print_block", "merge_layers", "file_travel", "header_lines", "file_block", "summary_block",
           "record_block", "sheet_rows", "sheet_csv", "is_reference_row", "row_label", "sheet_label"]
