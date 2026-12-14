"""
ajslice.rules.constraints — the fabrication rules, as code.

Every rule here was learned the hard way in AJ300 printing
(see docs/AJD_AutoLISP_Reference_Prompt.md).
Keep this module free of geometry libraries (numpy only) so it can be
unit-tested in isolation.

Flag codes produced here (consumers render any code generically):

    ANGLE      FAIL  column lean below the critical angle (fact 2; lean uses the
                     user's layer-height ESTIMATE, fact 4 — or, with a fitted preset's
                     growth range, the low end of the pillars' growth: `lean_z_lookup`)
               WARN  1.8: the step's printed drop juts past the
                     allowed step but under 3 of them, within the angle over a 2-5
                     layer window — the band of RULES P-4, as any section (`drop_step_band`)
    OVERLAP    WARN  layer-to-layer overlap below OVERLAP_MIN (also per band
                     through a droplet taper, fact 6 -> check_band_overlap)
    DRIFT      INFO  total tip drift of a leaning column
    CLEARANCE  WARN  two DISTINCT features closer than clearance_um on the same
                     layer (overspray fuse risk, fact 7): pillar-pillar,
                     pillar-path and path-path; feature_ids = both ids
    (v1.6: every edge gap is measured edge to edge of what PRINTS — a drop's printed disc, M1 —
    against `clearance_um`, the calibration gap comb's smallest gap that stayed open, else the preset's.)
    CONVERGE   WARN  two columns on a collision course: the edge gap falls below
                     clearance_um while the centres approach (fact 7)
               INFO  two columns, at least one leaning, start closer than
                     leaning_clearance_um (angled sweeps used 300-500 um, fact 7)
    SUBTRACE   WARN  contours narrower than min trace were dropped (fact 8)
    SHUTTER    WARN  arc sweep is not the 350 deg standard, or the per-layer
                     start rotation is not 90 deg (fact 10)
    STEP       FAIL  v0.7: a column's lateral step per drop is above the measured
                     limit `max_lean_step_um` (NMC coupon 2026-10-28: 1.16 um
                     stood, 1.68 um split into a fan) — only with a measured preset

Every critical-angle comparison goes through `ProcessProfile.below_critical`
(an angle equal to the critical angle within float noise PASSES).

Thresholds that are OUR choices (not lab facts) are module constants marked
[ASSUMED] below; every one is a tolerance or a display cap, none changes
what is emitted.  numpy only at import; the path CLEARANCE check imports
shapely (a package dependency) lazily for its STRtree.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Optional, Sequence

import numpy as np

from ..model import (BandSpec, BuildPlan, Column, Flag, PathFeature, ProcessProfile, Severity, check_layer_count,
                     checks_by_layers, printed_arc_radius_for)

# --------------------------------------------------------------------------- #
# Tolerances / caps (ours)
# --------------------------------------------------------------------------- #
#: Layer-to-layer overlap below which OVERLAP warns.  [ASSUMED: carried over from the
#: v0.1 starter; no lab source found — for the maintainer to confirm.  The 2026-10-23 SUPPORT
#: rule (any angled build) uses the same 50 %.]
OVERLAP_MIN = 0.5
#: A column whose base->tip effective lean is within this many degrees of vertical is
#: treated as NOT leaning for the CONVERGE INFO rule.  [ASSUMED: numerical tolerance (ours)]
LEAN_TOL_DEG = 1.0
#: Minimum net decrease of a pair's centre distance (mm) before the pair counts as
#: converging = 1 um.  [ASSUMED: tolerance (ours); 100x the 0.01 um print precision of
#: the .lsp (5 dp in mm), so rounding never fakes a convergence.]
CONVERGE_TOL_MM = 0.001
#: v1.6.0: a printed edge gap equal to the clearance is clear — compared with 1 nm of slack, so float
#: error never says "edge gap 60 µm < 60 µm" (the upright struts stand exactly one clearance apart)
CLEARANCE_TOL_MM = 1e-6
#: Individual CONVERGE INFO flags before they are aggregated into one summary flag.
#: [ASSUMED: display cap (ours); the total is always reported.]
MAX_PAIR_INFO = 100
#: Overlap equal to OVERLAP_MIN within float noise passes (same idea as model.ANGLE_EPS_DEG).
#: [ASSUMED: numerical tolerance (ours)]
OVERLAP_EPS = 1e-9
#: Individual pillar-path / path-path CLEARANCE WARNs before the rest are aggregated into one
#: WARN with the total.  [ASSUMED: display cap (ours); the total is always reported.]
MAX_PATH_CLEARANCE_FLAGS = 100
#: Bulge arcs are expanded into chords of at most this included angle for the path CLEARANCE
#: distances (a ±1 semicircle → 18 chords; sagitta error ≤ 0.4 % of the arc radius).
#: [ASSUMED: geometric tolerance (ours)]
BULGE_CHORD_DEG = 10.0


#: A per-layer XY step must exceed the critical-angle limit dz/tan(crit) by more than this before it
#: counts as below critical: sliced section centroids carry ~1e-8 mm noise (seen on the top layer of
#: blind-test struts built at exactly the critical angle: 1.7e-8 mm → 39.9998° at crit 40°).
#: [ASSUMED: numerical tolerance (ours) — 10x trimesh's 1e-8 mm vertex-merge tolerance, 100x below the
#: 1e-5 mm print resolution of the .lsp; ≈ 0.001° at 2 µm layers]
STEP_EPS_MM = 1e-7


def step_below_critical(profile: ProcessProfile, dx_mm: float, dy_mm: float, dz_mm: float) -> bool:
    """True when the step (dx, dy) over dz leans below the critical angle by more than noise: the lean
    is below critical (`ProcessProfile.below_critical`, ANGLE_EPS_DEG) AND it stays below with the
    step shortened by STEP_EPS_MM (slicer centroid noise)."""
    if not profile.below_critical(lean_angle_deg(dx_mm, dy_mm, dz_mm)):
        return False
    h = max(math.hypot(dx_mm, dy_mm) - STEP_EPS_MM, 0.0)
    return profile.below_critical(lean_angle_deg(h, 0.0, dz_mm))


def _overlap_below_min(ov: float) -> bool:
    """True only when the overlap is below OVERLAP_MIN by more than float noise (OVERLAP_EPS)."""
    return ov < OVERLAP_MIN - OVERLAP_EPS

# --------------------------------------------------------------------------- #
# Naming
# --------------------------------------------------------------------------- #
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_name(name: str) -> list[str]:
    """AutoLISP command == file stem. No spaces, no leading digit (AutoCAD reads
    a leading digit as numeric input), underscores only (fact 9)."""
    problems = []
    if not _NAME_RE.match(name):
        problems.append(f"'{name}': only letters/digits/underscore, must not start with a digit")
    if len(name) > 48:
        problems.append(f"'{name}': keep command names under 48 chars")
    return problems


# --------------------------------------------------------------------------- #
# Angles
# --------------------------------------------------------------------------- #
def lean_angle_deg(dx_mm: float, dy_mm: float, dz_mm: float) -> float:
    """Angle from the SUBSTRATE plane of a step (dx,dy) over one layer dz.
    90 = vertical.  Convention confirmed in the pillar study (fact 2)."""
    h = math.hypot(dx_mm, dy_mm)
    if h <= 1e-12:
        return 90.0
    return math.degrees(math.atan2(dz_mm, h))


def dx_for_angle(angle_deg: float, dz_mm: float) -> float:
    """Per-layer drift that gives `angle_deg` from the substrate."""
    if angle_deg >= 89.999:
        return 0.0
    return dz_mm / math.tan(math.radians(angle_deg))


def overlap_ratio(dx_mm: float, droplet_mm: float) -> float:
    """Fraction of the droplet diameter that lands on the previous droplet (linear, ours)."""
    if droplet_mm <= 0:
        return 0.0
    return max(0.0, (droplet_mm - dx_mm) / droplet_mm)


def _z_lookup(plan: BuildPlan):
    """dz(k0, k1) in mm: real slice Z spacing when the plan was sliced from a mesh,
    otherwise (parametric plans) the profile's layer-height ESTIMATE."""
    z_of: dict[int, float] = {L.k: L.z_mm for L in plan.layers} if plan.layers else {}
    lh = plan.profile.layer_height_mm

    def _dz(k0: int, k1: int) -> float:
        if k0 in z_of and k1 in z_of:
            return z_of[k1] - z_of[k0]
        return (k1 - k0) * lh
    return _dz


#: Public name for the dz(k0, k1) lookup (the emitter's header lean uses the same dz as check_columns).
z_lookup = _z_lookup


def lean_z_lookup(plan: BuildPlan, kind: Optional[str] = "pillar"):
    """The growth over layers k0 → k1 a lean is judged at, in mm: `z_lookup` scaled by the profile's
    `lean_growth_factor(kind)` (the low end of a fitted preset's growth range, less the growth margin).  Without a range
    and a margin the factor is 1 and this IS `z_lookup(plan)`: every lean as before."""
    _dz = _z_lookup(plan)
    f = plan.profile.lean_growth_factor(kind)
    if f == 1.0:
        return _dz
    return lambda k0, k1: _dz(k0, k1) * f


def _basis(p: ProcessProfile) -> str:
    judged = p.lean_growth_text("pillar")
    if judged is not None:
        return f"lean {judged}"
    if str(p.preset_notes.get("layer_height_um", "")).startswith("measured") and "layer_height_um" not in p.user_supplied:
        return f"lean from the measured {p.layer_height_um:g} um layer height"
    return f"lean from the {p.layer_height_um:g} um layer-height estimate [ASSUMED]"


def path_clearance_mm(plan: BuildPlan, k: Optional[int] = None) -> float:
    """v0.7: the clearance for features as tall as this plan — the measured clearance grown by the width growth of a
    stack this many layers tall (`ProcessProfile.clearance_at_um`); the plain clearance without a width table.
    With `width_by_layers_in_checks` and a layer `k`: grown to the stack height under layer k instead
    (`model.check_layer_count`); off, `k` changes nothing."""
    return plan.profile.clearance_at_mm(check_layer_count(plan.profile, plan.n_layers, k))


def clearance_text(plan: BuildPlan, k: Optional[int] = None) -> str:
    """'75 µm' or '133 µm (clearance at 120 layers)' — with `width_by_layers_in_checks` and a layer `k`, at the stack
    height under layer k."""
    p = plan.profile
    n = check_layer_count(p, plan.n_layers, k)
    c = p.clearance_at_mm(n) * 1000.0
    return f"{p.clearance_um:g} µm" if abs(c - p.clearance_um) < 1e-6 else f"{c:.0f} µm (clearance at {n} layers)"


def by_layer_clearance(plan: BuildPlan) -> bool:
    """True when the checks read the clearance layer by layer: `width_by_layers_in_checks` on and a width growth to
    read (a width table and the layer count the clearance was measured at, so `clearance_at_um` differs by layer)."""
    return checks_by_layers(plan.profile)


def clearance_text_all(plan: BuildPlan) -> str:
    """The clearance as a summary line names it: `clearance_text(plan)`, or, read layer by layer, 'the clearance at
    each layer's stack height (up to 133 µm)'."""
    if not by_layer_clearance(plan):
        return clearance_text(plan)
    return f"the clearance at each layer's stack height (up to {path_clearance_mm(plan) * 1000.0:.0f} µm)"


# --------------------------------------------------------------------------- #
# Checks that produce Flags
# --------------------------------------------------------------------------- #
def drop_step_band(p: ProcessProfile, c: Column, k0: int, k1: int, dz) -> tuple:
    """1.8 (RULES P-4; docs/explanation/slicing-and-rules.md): the verdict on a column's step from its drop on
    layer k0 to its drop on layer k1 whose centre steps past the allowed step — the same band as any section's jut
    (`slicer.support`, D5): one rule for everything that prints.

    The jut is how far the drop's printed disc reaches past the printed disc below: centre step + the change of the
    printed radius (`model.printed_arc_radius_for`), so a drop that grows or shrinks is judged by what prints.
    * within the allowed step δ = dz / tan(critical angle) (`step_below_critical` on the jut): ``("pass",)`` — a drop
      that narrows as it steps;
    * from `support.FLAT_STEP_ALLOWED` × δ (or past the preset's measured ledge, when it has one), or with no run of
      j = 2 … `support.ANGLE_WINDOW_LAYERS` layers of the column below within the angle: ``("fail",)``;
    * else ``("warn", jut mm, δ mm, j)`` with j the longest run within the angle — the disc on layer k1 reaches past
      the column's disc on layer k1 − j by at most what the angle allows over those layers.
    ``dz(ka, kb)``: the growth the step is judged at (`lean_z_lookup`: the layers' spacing without a fitted growth
    range).  No new number: the band and the window are SUPPORT's."""
    from ..slicer.support import ANGLE_WINDOW_LAYERS, FLAT_STEP_ALLOWED, _measured_ledge_mm
    pos = {k: (x, y) for (k, x, y) in c.centers}
    x1, y1 = pos[k1]
    r1 = printed_arc_radius_for(p, c.radius_at(k1))

    def jut(kb: int) -> float:
        xb, yb = pos[kb]
        return math.hypot(x1 - xb, y1 - yb) + r1 - printed_arc_radius_for(p, c.radius_at(kb))

    def within(j_mm: float, dz_mm: float) -> bool:
        return j_mm <= 0.0 or not step_below_critical(p, j_mm, 0.0, dz_mm)
    dz1 = dz(k0, k1)
    j1 = jut(k0)
    if within(j1, dz1):
        return ("pass",)
    lim = dz1 / math.tan(math.radians(p.critical_angle_deg)) if dz1 > 0 else 0.0
    ledge = _measured_ledge_mm(p)
    if (j1 >= FLAT_STEP_ALLOWED * lim) if ledge is None else (j1 > ledge):
        return ("fail",)
    for j in range(int(ANGLE_WINDOW_LAYERS), 1, -1):
        kb = k1 - j
        if kb < k0 and kb in pos and within(jut(kb), dz(kb, k1)):
            return ("warn", j1, lim, j)
    return ("fail",)


def check_columns(plan: BuildPlan, *, cancel=None) -> list[Flag]:
    """Critical-angle, overlap and drift checks for every tracked pillar.

    Authoritative for `Column.lean_deg` / `min_lean_deg` after `run_all_checks`.
    """
    p = plan.profile
    flags: list[Flag] = []
    # the growth each step is judged at: the layer spacing, or with a fitted growth range the low end of the pillars'
    # (less the growth margin) — the same lean in `Column.lean_deg`, the flags and the DRIFT line (`lean_z_lookup`)
    _dz = lean_z_lookup(plan, "pillar")
    # v0.7: the measured lateral-step limit per drop, checked on the drops that get PRINTED (slicer.growth): one per
    # layer, or the growth-matched schedule — an extra drop sits at the same centre (the layer's whole step is one
    # drop's step), a left-out drop puts two layer steps into the next printed one
    step_lim = (p.max_lean_step_um / 1000.0) if p.max_lean_step_um else None
    if step_lim is not None:
        from ..slicer.growth import pillar_drop_counts
    for c in plan.columns:
        if cancel is not None:
            cancel.check()
        c.lean_deg = []
        low_col = False
        low_step = False
        for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:]):
            dz = _dz(k0, k1)
            ang = lean_angle_deg(x1 - x0, y1 - y0, dz)
            c.lean_deg.append(ang)
            step = math.hypot(x1 - x0, y1 - y0) / max(1, (k1 - k0))
            if step_below_critical(p, x1 - x0, y1 - y0, dz):   # equal to critical within noise → PASS
                # 1.8 (docs/explanation/slicing-and-rules.md): the drop's step is judged as any jut (RULES P-4)
                band = drop_step_band(p, c, k0, k1, _dz)
                if band[0] == "pass":                  # its printed disc stays within the step (a drop that narrows)
                    pass
                elif band[0] == "warn":
                    _, jut, lim, j = band
                    from ..slicer.support import _ledge_text
                    flags.append(Flag(Severity.WARN, "ANGLE",
                                      f"{c.id}: {ang:.1f}° < critical {p.critical_angle_deg:g}° at k={k1} — its "
                                      f"printed drop juts {jut * 1000:.2f} µm in one layer; the angle allows "
                                      f"{lim * 1000:.2f} µm (a warning, not a FAIL: under {_ledge_text(p, lim * 1000)}, "
                                      f"and within the angle over the last {j} layers, RULES P-4; {_basis(p)}; "
                                      "lean (ours))",
                                      k=k1, xy_mm=(x1, y1), feature_id=c.id))
                else:
                    low_col = True
                    flags.append(Flag(Severity.FAIL, "ANGLE",
                                      f"{c.id}: {ang:.1f}° < critical {p.critical_angle_deg:g}° at k={k1} "
                                      f"({_basis(p)}; lean (ours))",
                                      k=k1, xy_mm=(x1, y1), feature_id=c.id))
            ov = overlap_ratio(step, 2 * c.radius_at(k1))                # v1.6: the drop on layer k1
            if _overlap_below_min(ov):
                flags.append(Flag(Severity.WARN, "OVERLAP",
                                  f"{c.id}: layer-to-layer overlap {ov:.0%} < {OVERLAP_MIN:.0%} at k={k1} "
                                  "(linear overlap (ours))",
                                  k=k1, xy_mm=(x1, y1), feature_id=c.id))
        if step_lim is not None and len(c.centers) > 1:
            ndrops = pillar_drop_counts(plan, c)
            printed = [ctr for ctr, n in zip(c.centers, ndrops) if n > 0]
            # 1.8: an ANGLE FAIL is the step's one verdict; an ANGLE warning leaves the measured
            # per-drop limit its FAIL (a step under three allowed steps can still split into a fan)
            ang_ks = {f.k for f in flags if f.code == "ANGLE" and f.feature_id == c.id and f.severity == Severity.FAIL}
            for (k0, x0, y0), (k1, x1, y1) in zip(printed, printed[1:]):
                step = math.hypot(x1 - x0, y1 - y0)
                if step > step_lim + STEP_EPS_MM and k1 not in ang_ks:   # steep enough, but too far per drop
                    low_step = True
                    over = f" over {k1 - k0} layers (a drop left out)" if k1 - k0 > 1 else ""
                    flags.append(Flag(Severity.FAIL, "STEP",
                                      f"{c.id}: lateral step {step * 1000:.2f} µm per drop{over} > "
                                      f"{p.max_lean_step_um:g} µm at k={k1} (measured limit: columns split into a fan "
                                      "above it; lean (ours))",
                                      k=k1, xy_mm=(x1, y1), feature_id=c.id))
        c.min_lean_deg = min(c.lean_deg) if c.lean_deg else 90.0
        if low_col and "ANGLE" not in c.flags:
            c.flags.append("ANGLE")
        if low_step and "STEP" not in c.flags:
            c.flags.append("STEP")
        (k0, x0, y0), (k1, x1, y1) = c.centers[0], c.centers[-1]
        drift = math.hypot(x1 - x0, y1 - y0)
        if drift > 0:
            flags.append(Flag(Severity.INFO, "DRIFT",
                              f"{c.id}: tip drifts {drift*1000:.0f} µm over {k1-k0+1} layers "
                              f"(effective {lean_angle_deg(x1-x0, y1-y0, _dz(k0, k1)):.1f}°)",
                              feature_id=c.id))
    return flags


#: v1.5 (B1: as close to the 3D body as possible): two features whose space between them is
#: material of the design on a layer at most this many layers above or below are ONE design shape there — their
#: CLEARANCE is information ("touching by design"), not a WARN (ours [ASSUMED]: the study's 5 layers, 10 µm at 2 µm)
BY_DESIGN_LAYERS = 5
#: the INFO text's head (tests and the optimizer read it)
BY_DESIGN_TEXT = "touching by design"


class _DesignLayers:
    """The design of each layer as one prepared geometry (cached): ``plan.design[k]`` (sections ∪ pillar drops) when
    the plan has it, else the union of the slice polygons; a plan without either has no design (nothing merges)."""

    def __init__(self, plan: BuildPlan) -> None:
        self.plan = plan
        self.cache: dict[int, object] = {}
        self.by_k = {L.k: L for L in (plan.layers or [])}

    def at(self, k: int):
        if k in self.cache:
            return self.cache[k]
        import shapely
        g = None
        d = getattr(self.plan, "design", None) or {}
        if k in d and d[k] is not None and not d[k].is_empty:
            g = d[k]
        else:
            L = self.by_k.get(k)
            ps = [q for q in (getattr(L, "polygons", None) or []) if q is not None and not q.is_empty] if L else []
            if ps:
                g = shapely.union_all(ps)
        if g is not None:
            shapely.prepare(g)
        self.cache[k] = g
        return g

    def same_body(self, k: int, xy) -> bool:
        """1.8 (F1): whether the two slice polygons of layer k nearest to the point xy (the middle of a gap) are one
        body — connected through the model's layers (`slicer.slice._polygon_bodies`, the rule of
        `optimize.skeleton.section_bodies`).  False when layer k has fewer than two polygons near it."""
        if not hasattr(self, "_body"):
            from ..slicer.slice import _polygon_bodies
            ks = sorted(self.by_k)
            self._ks = {k_: i for i, k_ in enumerate(ks)}
            self._polys = [[q for q in (self.by_k[k_].polygons or []) if q is not None and not q.is_empty] for k_ in ks]
            ok = all(b == a + 1 for a, b in zip(ks, ks[1:]))
            self._body = _polygon_bodies(self._polys) if ok else {}
        i = self._ks.get(k)
        if i is None or not self._body:
            return False
        import shapely
        ps = self._polys[i]
        if len(ps) < 2:
            return False
        pt = shapely.Point(float(xy[0]), float(xy[1]))
        a, b = sorted(range(len(ps)), key=lambda j: (ps[j].distance(pt), j))[:2]
        return self._body[(i, a)] == self._body[(i, b)]

    def holds(self, k: int, xy) -> bool:
        g = self.at(k)
        if g is None:
            return False
        import shapely
        return bool(shapely.intersects_xy(g, float(xy[0]), float(xy[1])))


def by_design(layers: _DesignLayers, mids: dict, gaps: dict, reach: int = BY_DESIGN_LAYERS,
              closing: bool = False) -> Optional[str]:
    """v1.5 (B1): why a CLEARANCE run between two features is "touching by design", or None (a real near miss).

    ``mids`` / ``gaps``: layer k of the run → the midpoint of the shortest line between the two features' centrelines
    (pillar: its centre) and their edge gap (mm).  The run is by design when
    * their beads already overlap on a layer of the run (edge gap ≤ 0) where that layer's design holds the midpoint
      (the model joins them there): they print as one piece there, so the spray joining them elsewhere along the same
      run adds no new join; or
    * every layer of the run has, within `reach` layers above or below and outside the run, a layer whose design holds
      that layer's midpoint — the space between them is material there: they merge into one design shape.
    * 1.8 (``closing=True``): the run is a closing (`closes_within_angle`) — however many layers
      it takes.
    Anything else stays a WARN (ours).  (2026-11-09: beads that overlap across a gap the model keeps — two walls 6 µm
    apart, each under one line — are the overspray fuse itself, not a join by design: they stay a WARN.)"""
    if not mids:
        return None
    for kk in sorted(k for k, g in gaps.items() if g <= 0.0):
        if kk in mids and layers.holds(kk, mids[kk]):
            return f"their beads already overlap at k={kk}, where the model joins them"
    ks = sorted(mids)
    run = set(ks)
    lo, hi = ks[0] - reach, ks[-1] + reach
    joins: list[int] = []
    for k in ks:
        hit = None
        for d in range(1, reach + 1):
            for j in (k - d, k + d):
                if j in run or j < max(0, lo) or j > hi:
                    continue
                if layers.holds(j, mids[k]):
                    hit = j
                    break
            if hit is not None:
                break
        if hit is None:
            return closes_within_angle(layers, mids, gaps, reach) if closing else None
        joins.append(hit)
    j0 = min(joins, key=lambda j: min(abs(j - k) for k in ks))
    return f"they join into one shape at layer {j0}"


def closes_within_angle(layers: _DesignLayers, mids: dict, gaps: dict, reach: int = BY_DESIGN_LAYERS
                        ) -> Optional[str]:
    """1.8 (the "pencil tip", 2026-11-13; calculus §4; `docs/explanation/slicing-and-rules.md`): why a
    CLEARANCE run is a closing — two faces that close in within the critical angle and meet — or None.

    The run is a closing when (all three):
    * its layers follow one another and, going up, the edge gap shrinks on every layer (it closes; it never stays or
      opens), by at most two allowed steps a layer, 2 δ with δ = the layers' spacing / tan(critical angle) — each side
      moves in at most one step (RULES P-3), up to `CLEARANCE_TOL_MM` of float noise;
    * on its top layer the edge gap is narrower than the minimum trace t — the last gap, which one trace closes by
      itself (a wider gap roofed in one layer is a bridge, not a closing);
    * on its top layer the two sides are ONE body (`_DesignLayers.same_body` at the gap's middle): the slicer never
      treats a gap between two separate bodies (a ball and its socket, a pin and its bore) as a closing;
    * within `reach` layers above its top layer, the design holds the top layer's midpoint: the faces join there.
    Then it is one design shape however many layers it takes; anything else is left as it was (ours)."""
    if not mids:
        return None
    ks = sorted(mids)
    p = layers.plan.profile
    tanc = math.tan(math.radians(p.critical_angle_deg))
    if tanc <= 0 or any(k not in gaps for k in ks):
        return None
    for a, b in zip(ks, ks[1:]):
        if b != a + 1:
            return None
        La, Lb = layers.by_k.get(a), layers.by_k.get(b)
        dz = (Lb.z_mm - La.z_mm) if (La is not None and Lb is not None) else p.layer_height_mm
        dz = p.lean_dz_mm(dz, None)            # the growth the faces' lean is judged at (without a range: the spacing)
        if dz <= 0:
            return None
        shrink = gaps[a] - gaps[b]
        if not (shrink > 0.0 and shrink <= 2.0 * dz / tanc + CLEARANCE_TOL_MM):
            return None
    top = ks[-1]
    if not gaps[top] < p.min_trace_mm:
        return None
    if not layers.same_body(top, mids[top]):
        return None
    for j in range(top + 1, top + reach + 1):
        if layers.holds(j, mids[top]):
            return f"they close in within the critical angle and join at layer {j} (a closing, not a near miss)"
    return None


def by_design_flag(ids: tuple, kind: str, gap0: float, k0: int, xy, why: str, clr_txt: str) -> Flag:
    """The INFO line of a by-design pair (v1.5 B1)."""
    return Flag(Severity.INFO, "CLEARANCE",
                f"{ids[0]}–{ids[1]}: {BY_DESIGN_TEXT} — {why} ({kind}edge gap {gap0 * 1000:.0f} µm < {clr_txt} at "
                f"k={k0}; one design shape, not an overspray risk (ours))",
                k=k0, xy_mm=xy, feature_id=ids[0], feature_ids=tuple(ids))


_RUN_RE = re.compile(r"on (\d+) layer\(s\) k=(\d+)–(\d+)")
#: the thin-wall traces' path ids (`slicer.widen._TRACE_ID`): N<k>_<polygon>_<trace>
_TRACE_ID = re.compile(r"^N(\d+)_(\d+)_(\d+)$")
_GAP0_RE = re.compile(r"edge gap (-?\d+(?:\.\d+)?) µm")
_CLOSEST_RE = re.compile(r"closest (-?\d+(?:\.\d+)?) µm at k=(\d+)")


def settle_clearance(plan: BuildPlan, flags: Optional[list] = None) -> int:
    """v1.5 (B1): the CLEARANCE WARNs of `flags` (changed in place; default ``plan.flags``, replaced by a new list) that
    the thin-wall traces' check made (`slicer.widen.thin_wall_clearance_flags`: a trace id N<k>_<i>_<j> in the pair;
    same wording and layer runs as `check_path_clearance`) — judged by
    `by_design` from what the flag carries: its first layer, run (``k=a–b``), first and closest edge gap and the
    midpoint at its first layer (``xy_mm``, used for every layer of the run).  A by-design one becomes the INFO line.
    Returns how many changed.  (`check_clearance`'s own flags are judged layer by layer as it finds them.)"""
    own = flags is None
    flags = list(plan.flags) if own else flags
    layers = None
    n = 0
    for i, f in enumerate(flags):
        if f.code != "CLEARANCE" or f.severity != Severity.WARN or len(f.feature_ids) != 2 or f.k is None \
                or f.xy_mm is None or BY_DESIGN_TEXT in f.message \
                or not any(_TRACE_ID.match(str(i)) for i in f.feature_ids):
            continue                                   # (check_clearance's own lines are judged as it finds them)
        m0 = _GAP0_RE.search(f.message)
        if m0 is None:
            continue
        g0 = float(m0.group(1)) / 1000.0
        mr = _RUN_RE.search(f.message)
        k0, k1 = (int(mr.group(2)), int(mr.group(3))) if mr else (int(f.k), int(f.k))
        mc = _CLOSEST_RE.search(f.message)
        gaps = {k: g0 for k in range(k0, k1 + 1)}
        if mc is not None:
            gaps[int(mc.group(2))] = float(mc.group(1)) / 1000.0
        mids = {k: f.xy_mm for k in range(k0, k1 + 1)}
        if layers is None:
            layers = _DesignLayers(plan)
        why = by_design(layers, mids, gaps)
        if why is None:
            continue
        kind = "path–path " if "path–path" in f.message else ("path–pillar " if "path–pillar" in f.message else "")
        flags[i] = by_design_flag(tuple(f.feature_ids), kind, g0, int(f.k), f.xy_mm, why,
                                  clearance_text(plan, int(f.k)))      # off: the plan's clearance, as before
        n += 1
    if own and n:
        plan.flags = flags                             # a new list: the result's layer statuses are counted again
    return n


def check_clearance(plan: BuildPlan, *, cancel=None) -> list[Flag]:
    """Overspray: separate features closer than `clearance` fuse into a block (fact 7:
    36 µm centres fused; default clearance ~60 µm edge to edge).  Edge gaps between DISTINCT features on the same
    layer: pillar–pillar (`check_column_clearance`) and pillar–path / path–path
    (`check_path_clearance`).  One WARN per pair, `feature_ids` = both ids.  v1.5 (B1): a pair that touches or joins
    by design (`by_design`) is one INFO line instead.
    """
    flags = check_column_clearance(plan, cancel=cancel) + check_path_clearance(plan, cancel=cancel)
    flags.sort(key=lambda f: (f.k if f.k is not None else -1, f.feature_ids))
    return flags


def designed_junctions(plan: BuildPlan) -> frozenset:
    """v1.1 (designed junctions, such as lattice nodes, are exempt): the pairs of
    column ids a generator joins ON PURPOSE (a lattice strut and the pillar / node it leaves from or lands on, the two
    struts of an X crossing). Set by the generator as `plan.designed_junctions` (sorted id pairs); empty for sliced
    parts and every other plan. CLEARANCE (pillar–pillar) and CONVERGE skip exactly these pairs; every other pair —
    including two struts that merely pass close — is checked as before. Not a FAIL rule: nothing that FAILs changes."""
    dj = getattr(plan, "designed_junctions", None)
    return dj if dj else frozenset()


def check_designed_junctions(plan: BuildPlan) -> list[Flag]:
    """One INFO line saying how many designed junctions the CLEARANCE / CONVERGE checks did not flag, so the
    exemption is visible (never silent)."""
    dj = designed_junctions(plan)
    if not dj:
        return []
    return [Flag(Severity.INFO, "CLEARANCE",
                 f"{len(dj)} designed junction pair(s) — struts meeting their pillars / nodes or crossing, and the "
                 "regions of a closing cap, joined on purpose — are not flagged as CLEARANCE / CONVERGE (they merge "
                 "by design). Every other pair is checked as usual.")]


def check_column_clearance(plan: BuildPlan, *, cancel=None) -> list[Flag]:
    """Pillar–pillar CLEARANCE on column centres per layer; one WARN per pair at the first
    layer it happens, `feature_ids` = both ids.  Edge gap = centre distance − r_a − r_b.
    1.8: against the clearance for a stack this tall (`path_clearance_mm`), as every other pair
    of printed edges (was the plain clearance).

    Spatial hash per layer (cell = clearance + 2 × largest radius) → O(n) per layer
    instead of the v0.1 all-pairs loop.  Pairs in `designed_junctions(plan)` are skipped (v1.1).
    """
    p = plan.profile
    clr = path_clearance_mm(plan)          # 1.8: one clearance, grown with the stack (was c)
    per_k = by_layer_clearance(plan)       # switch on: the clearance at each layer's stack height
    flags: list[Flag] = []
    designed = designed_junctions(plan)
    by_k: dict[int, list[tuple[str, float, float, float]]] = {}
    for c in plan.columns:
        if cancel is not None:
            cancel.check()
        for (k, x, y) in c.centers:
            by_k.setdefault(k, []).append((c.id, x, y, printed_arc_radius_for(p, c.radius_at(k))))   # M1 /
    # v1.5 (B1): a pair whose conflicts so far all touch or join by design is followed over every layer it conflicts
    # on; its first real near miss is its WARN, else it ends as one INFO line
    pending: dict[tuple[str, str], dict] = {}
    layers = _DesignLayers(plan)
    for k in sorted(by_k):
        if cancel is not None:
            cancel.check()
        items = by_k[k]
        if len(items) < 2:
            continue
        if per_k:
            clr = path_clearance_mm(plan, k)
        rmax = max(it[3] for it in items)
        cell = max(clr + 2 * rmax, 1e-6)
        grid: dict[tuple[int, int], list[int]] = {}
        for i, (_, x, y, _) in enumerate(items):
            grid.setdefault((math.floor(x / cell), math.floor(y / cell)), []).append(i)
        for (gx, gy), members in grid.items():
            near = [j for ox in (-1, 0, 1) for oy in (-1, 0, 1) for j in grid.get((gx + ox, gy + oy), ())]
            for i in members:
                a = items[i]
                for j in near:
                    if j <= i:
                        continue
                    b = items[j]
                    key = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
                    if key in designed:
                        continue
                    d = math.hypot(a[1] - b[1], a[2] - b[2])
                    gap = d - a[3] - b[3]
                    if gap < clr - CLEARANCE_TOL_MM:
                        if a[0] != key[0]:
                            a, b = b, a
                        # the middle of the gap between the two discs (their centres when they overlap)
                        t = 0.5 if d <= 1e-12 else min(1.0, max(0.0, (a[3] + 0.5 * gap) / d))
                        mid = (a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
                        rec = pending.setdefault(key, {"k": k, "gap": gap, "xy": ((a[1] + b[1]) / 2,
                                                                                  (a[2] + b[2]) / 2),
                                                       "gaps": {}, "mids": {}})
                        rec["gaps"][k] = gap
                        rec["mids"][k] = mid
    clr_txt = clearance_text(plan)
    for key, rec in pending.items():
        why = by_design(layers, rec["mids"], rec["gaps"], closing=True)
        txt = clearance_text(plan, rec["k"]) if per_k else clr_txt
        if why is not None:
            flags.append(by_design_flag(key, "", rec["gap"], rec["k"], rec["xy"], why, txt))
            continue
        flags.append(Flag(Severity.WARN, "CLEARANCE",
                          f"{key[0]}–{key[1]}: edge gap {rec['gap']*1000:.0f} µm < {txt} "
                          f"at k={rec['k']} (overspray fuse risk)",
                          k=rec["k"], xy_mm=rec["xy"], feature_id=key[0], feature_ids=key))
    flags.sort(key=lambda f: (f.k, f.feature_ids))
    return flags


# --------------------------------------------------------------------------- #
# CLEARANCE beyond pillars — pillar–path and path–path (fact 7)
# --------------------------------------------------------------------------- #
#: Slicer path ids are "<kind letter(s)><k>_<i>[_...]" (O12_3 outline, H12_3_0 hole, F12_3_… fill,
#: W12_3_0 / W12_3_c0 wall / chained thick-wall rings): every path of slice polygon i on layer k.
_SLICER_PATH_ID = re.compile(r"^[A-Za-z]+(\d+)_(\d+)(?:_|$)")


def path_feature_key(plan: BuildPlan, pf: PathFeature) -> str:
    """The FEATURE a path belongs to, for CLEARANCE (a feature never conflicts with itself).

    * sliced plans: every path cut from one slice polygon on one layer — its outline, hole outlines,
      fill, wall branches and the chained rings of a thick wall — is ONE feature (`S<k>_<i>`);
    * parametric plans (no slice layers): every path on a layer is one designed structure
      (`PARAM_<k>`: the pad's outline + spiral, the wavy wall's outline + rows) [ASSUMED (ours)];
    * anything else: the path's own id.
    """
    m = _SLICER_PATH_ID.match(pf.id or "")
    if m and int(m.group(1)) == pf.k:
        return f"S{pf.k}_{m.group(2)}"
    if not plan.layers:
        return f"PARAM_{pf.k}"
    return pf.id or f"path@{id(pf)}"


def bulge_points(vertices: Sequence[tuple[float, float]], bulges: Sequence[float], closed: bool,
                 max_chord_deg: float = BULGE_CHORD_DEG) -> list[tuple[float, float]]:
    """Vertex list with every bulge arc (AutoCAD bulge = tan(θ/4)) expanded into chords of at most
    `max_chord_deg` included angle; straight segments are kept as they are.  Units as given (mm)."""
    pts = [(float(x), float(y)) for x, y in vertices]
    n = len(pts)
    if n < 2:
        return pts
    out = [pts[0]]
    segs = n if closed else n - 1
    step = math.radians(max_chord_deg)
    for i in range(segs):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        b = float(bulges[i]) if i < len(bulges) else 0.0
        theta = 4.0 * math.atan(b)
        if abs(theta) > step:
            L = math.hypot(x1 - x0, y1 - y0)
            if L > 0.0:
                ux, uy = (x1 - x0) / L, (y1 - y0) / L
                off = (L / 2.0) * (1.0 - b * b) / (2.0 * b)        # signed, centre on the left for b > 0
                cx, cy = (x0 + x1) / 2.0 - uy * off, (y0 + y1) / 2.0 + ux * off
                R = math.hypot(x0 - cx, y0 - cy)
                a0 = math.atan2(y0 - cy, x0 - cx)
                m = int(math.ceil(abs(theta) / step))
                out.extend((cx + R * math.cos(a0 + theta * t / m), cy + R * math.sin(a0 + theta * t / m))
                           for t in range(1, m))
        out.append((x1, y1))
    return out


def _path_geom(pf: PathFeature):
    import shapely
    pts = bulge_points(pf.vertices, pf.bulges, pf.closed)
    if len(pts) == 1:
        return shapely.Point(pts[0])
    if pf.closed and len(pts) >= 3 and pts[0] != pts[-1]:
        pts = pts + [pts[0]]
    return shapely.LineString(pts)


def _bbox_touch(a: tuple, b: tuple, pad: float) -> bool:
    return not (a[0] - pad > b[2] or b[0] - pad > a[2] or a[1] - pad > b[3] or b[1] - pad > a[3])


def check_path_clearance(plan: BuildPlan, *, cancel=None) -> list[Flag]:
    """CLEARANCE between DISTINCT features on the same layer where at least one is a path
    (pillar–path, path–path; pillar–pillar is `check_column_clearance`).

    Deposits (ours, [ASSUMED]): a path = its centreline (bulge arcs expanded) with a bead of the
    printed LINE width (`ProcessProfile.line_width_mm`, 55 µm preset — one wall trace makes
    a 50–60 µm wall; v0.2–v0.4 used the droplet), i.e. half-width line_width/2; a pillar Arc = its printed disc, of
    radius stroke / 2 + ArcR − droplet / 2 (`model.printed_arc_radius_for`, the v1.6 drop model, as pillar–pillar;
    2026-11-30, 1.8 D4: this line said "a disc of its arc radius").  Edge gap = centreline/centre distance − both
    half-widths; a WARN when it is < the clearance for a stack this tall (`path_clearance_mm`, v0.7).  Features: `path_feature_key` (a slice polygon's paths are one feature;
    a feature never conflicts with itself); a feature that has outlines is represented by its
    outlines only (its fill lies inside them).

    Per layer: one geometry per feature in a shapely STRtree, queried with each feature's bounding
    box grown by clearance + both half-widths (bbox prefilter), exact distances on the candidates.
    The same pair is reported ONCE: a conflict on layer k continues the one on layer k−1 when the
    pillar ids are equal and the path features' bounding boxes overlap layer to layer; the WARN sits
    at the first layer and names the layer run.  More than MAX_PATH_CLEARANCE_FLAGS conflicts →
    one aggregate WARN with the total.
    """
    if not plan.paths:
        return []
    import shapely

    p = plan.profile
    clr = path_clearance_mm(plan)                 # v0.7: grows with the plan's height when the preset has a width table
    clr_txt = clearance_text(plan)
    per_k = by_layer_clearance(plan)              # switch on: the clearance at each layer's stack height
    if per_k:
        clr_txt = clearance_text_all(plan)
    hw_path = p.line_width_mm / 2.0
    paths_by_k: dict[int, list[PathFeature]] = {}
    for pf in plan.paths:
        paths_by_k.setdefault(pf.k, []).append(pf)
    cols_by_k: dict[int, list[tuple[str, float, float, float]]] = {}
    for c in plan.columns:
        if cancel is not None:
            cancel.check()
        for (k, x, y) in c.centers:
            if k in paths_by_k:
                cols_by_k.setdefault(k, []).append((c.id, x, y, printed_arc_radius_for(p, c.radius_at(k))))  # M1

    runs: list[dict] = []
    active: list[dict] = []
    designed = designed_junctions(plan)               # v1.1: pairs joined on purpose are not conflicts
    for k in sorted(paths_by_k):
        if cancel is not None:
            cancel.check()
        if per_k:
            clr = path_clearance_mm(plan, k)
        groups: dict[str, list[PathFeature]] = {}
        for pf in paths_by_k[k]:
            groups.setdefault(path_feature_key(plan, pf), []).append(pf)
        feats: list[tuple[str, Optional[str], object, float]] = []   # (label, column id | None, geom, half-width)
        member_ids: list[tuple] = []                                  # the ids each feature stands for (designed)
        for key, members in groups.items():
            member_ids.append(tuple(m.id for m in members if m.id))
            outl = [m for m in members if m.kind == "outline"]
            parts = [_path_geom(m) for m in (outl or members)]
            if len(parts) == 1:
                geom = parts[0]
            elif all(g.geom_type == "LineString" for g in parts):
                geom = shapely.MultiLineString(parts)
            else:
                geom = shapely.GeometryCollection(parts)
            feats.append((members[0].id or key, None, geom, hw_path))
        for cid, x, y, r in cols_by_k.get(k, ()):
            feats.append((cid, cid, shapely.Point(x, y), r))
            member_ids.append((cid,))
        if len(feats) < 2:
            active = []
            continue
        geoms = np.array([f[2] for f in feats], dtype=object)
        hws = np.array([f[3] for f in feats])
        bounds = shapely.bounds(geoms)
        reach = clr + hws + hws.max()
        boxes = shapely.box(bounds[:, 0] - reach, bounds[:, 1] - reach, bounds[:, 2] + reach, bounds[:, 3] + reach)
        tree = shapely.STRtree(geoms)
        qi, qj = tree.query(boxes)
        keep = qi < qj
        qi, qj = qi[keep], qj[keep]
        is_col = np.array([f[1] is not None for f in feats])
        keep = ~(is_col[qi] & is_col[qj])                     # pillar–pillar: check_column_clearance
        qi, qj = qi[keep], qj[keep]
        if len(qi) == 0:
            active = []
            continue
        gaps = shapely.distance(geoms[qi], geoms[qj]) - hws[qi] - hws[qj]
        hit = gaps < clr - CLEARANCE_TOL_MM
        # v1.5 (B1): the middle of each conflict's shortest line (the space between the two features)
        hl = shapely.shortest_line(geoms[qi[hit]], geoms[qj[hit]]) if hit.any() else []
        mids_k = shapely.get_coordinates(shapely.line_interpolate_point(hl, 0.5, normalized=True)) \
            if len(hl) else np.zeros((0, 2))
        conflicts = []
        for (i, j, g), mxy in zip(zip(qi[hit], qj[hit], gaps[hit]), mids_k):
            i, j = int(i), int(j)
            if designed and any(((a_, b_) if a_ <= b_ else (b_, a_)) in designed
                                for a_ in member_ids[i] for b_ in member_ids[j]):
                continue
            if feats[j][0] < feats[i][0]:
                i, j = j, i
            conflicts.append((i, j, float(g), (float(mxy[0]), float(mxy[1]))))
        new_active: list[dict] = []
        used: set[int] = set()
        for i, j, g, mxy in sorted(conflicts, key=lambda t: (feats[t[0]][0], feats[t[1]][0])):
            fa, fb = feats[i], feats[j]
            ba, bb = tuple(bounds[i]), tuple(bounds[j])
            run = None
            for R in active:
                if id(R) in used or R["k_last"] != k - 1:
                    continue
                for (sa, sb, xa, xb) in ((fa, fb, ba, bb), (fb, fa, bb, ba)):
                    ok_a = (sa[1] == R["col"][0]) if (sa[1] or R["col"][0]) else _bbox_touch(xa, R["bbox"][0], hw_path)
                    ok_b = (sb[1] == R["col"][1]) if (sb[1] or R["col"][1]) else _bbox_touch(xb, R["bbox"][1], hw_path)
                    if ok_a and ok_b:
                        run = R
                        R["bbox"] = (xa, xb)
                        break
                if run is not None:
                    break
            if run is None:
                line = shapely.shortest_line(fa[2], fb[2])
                (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
                run = {"k0": k, "ids": (fa[0], fb[0]), "col": (fa[1], fb[1]), "bbox": (ba, bb), "gap0": g,
                       "gap_min": g, "k_min": k, "xy": ((x0 + x1) / 2.0, (y0 + y1) / 2.0), "n": 0, "k_last": k,
                       "kinds": ("pillar" if fa[1] else "path", "pillar" if fb[1] else "path"),
                       "gaps": {}, "mids": {}}
                runs.append(run)
            used.add(id(run))
            run["gaps"][k] = g
            run["mids"][k] = mxy
            run["n"] += 1
            run["k_last"] = k
            if g < run["gap_min"]:
                run["gap_min"], run["k_min"] = g, k
            new_active.append(run)
        active = new_active

    runs.sort(key=lambda R: (R["k0"], tuple(sorted(R["ids"]))))
    flags: list[Flag] = []
    # v1.5 (B1): a run that touches or joins by design is one INFO line, outside the WARN cap
    layers = _DesignLayers(plan)
    real, joined = [], []
    for R in runs:
        why = by_design(layers, R["mids"], R["gaps"], closing=True)
        if why is None:
            real.append(R)
            continue
        joined.append(R)
        if len(joined) > MAX_PATH_CLEARANCE_FLAGS:
            continue
        ids = tuple(sorted(R["ids"]))
        flags.append(by_design_flag(ids, "–".join(sorted(R["kinds"])) + " ", R["gap0"], R["k0"], R["xy"], why,
                                    clearance_text(plan, R["k0"]) if per_k else clr_txt))
    if len(joined) > MAX_PATH_CLEARANCE_FLAGS:
        rest = joined[MAX_PATH_CLEARANCE_FLAGS:]
        flags.append(Flag(Severity.INFO, "CLEARANCE",
                          f"{len(joined)} pillar–path / path–path pairs closer than {clr_txt} are {BY_DESIGN_TEXT} in "
                          f"total; first {MAX_PATH_CLEARANCE_FLAGS} listed, {len(rest)} more from k={rest[0]['k0']} "
                          f"(ours)", k=rest[0]["k0"]))
    runs = real
    for R in runs[:MAX_PATH_CLEARANCE_FLAGS]:
        ids = tuple(sorted(R["ids"]))
        what = "–".join(sorted(R["kinds"]))
        span = (f"on {R['n']} layer(s) k={R['k0']}–{R['k_last']}" if R["n"] > 1 else "on this layer only")
        flags.append(Flag(Severity.WARN, "CLEARANCE",
                          f"{ids[0]}–{ids[1]}: {what} edge gap {R['gap0']*1000:.0f} µm < "
                          f"{clearance_text(plan, R['k0']) if per_k else clr_txt} "
                          f"at k={R['k0']} (overspray fuse risk); closest {R['gap_min']*1000:.0f} µm at "
                          f"k={R['k_min']}, {span} (edge gap (ours): bead = line width {p.line_width_mm * 1000:g} µm, "
                          f"pillar = its printed drop)",                    # v1.6 (was: the arc radius)
                          k=R["k0"], xy_mm=R["xy"], feature_id=ids[0], feature_ids=ids))
    if len(runs) > MAX_PATH_CLEARANCE_FLAGS:
        rest = runs[MAX_PATH_CLEARANCE_FLAGS:]
        flags.append(Flag(Severity.WARN, "CLEARANCE",
                          f"{len(runs)} pillar–path / path–path clearance conflicts < {clr_txt} in "
                          f"total; first {MAX_PATH_CLEARANCE_FLAGS} listed, {len(rest)} more from k={rest[0]['k0']} "
                          f"to k={max(R['k_last'] for R in rest)} (edge gap (ours))",
                          k=rest[0]["k0"]))
    return flags


# --------------------------------------------------------------------------- #
# CONVERGE — leaning columns on a collision course (fact 7)
# --------------------------------------------------------------------------- #
class _Track:
    __slots__ = ("col", "ks", "xs", "ys", "r", "rs", "leaning", "bbox")

    def __init__(self, col: Column, dz, profile: Optional[ProcessProfile] = None) -> None:
        self.col = col
        pr = (lambda r: r) if profile is None else (lambda r: printed_arc_radius_for(profile, r))   # v1.6 M1 / D1
        arr = np.asarray(col.centers, dtype=float).reshape(-1, 3)
        order = np.argsort(arr[:, 0], kind="stable")
        arr = arr[order]
        self.ks = arr[:, 0].astype(np.int64)
        self.xs, self.ys = arr[:, 1], arr[:, 2]
        self.r = float(pr(col.max_radius_mm))           # v1.6: the widest (= the radius, one size), printed
        self.rs = (np.array([pr(col.radius_at(int(k))) for k in self.ks], dtype=float) if getattr(col, "radii", None)
                   else None)                           # its printed drop per layer, only when it has one
        k0, k1 = int(self.ks[0]), int(self.ks[-1])
        drift = math.hypot(self.xs[-1] - self.xs[0], self.ys[-1] - self.ys[0])
        self.leaning = (len(self.ks) >= 2 and
                        lean_angle_deg(drift, 0.0, dz(k0, k1)) < 90.0 - LEAN_TOL_DEG)
        self.bbox = (float(self.xs.min()), float(self.xs.max()), float(self.ys.min()), float(self.ys.max()))


def _candidate_pairs(tracks: list[_Track], margin: list[float]) -> list[tuple[int, int]]:
    """Sort-and-sweep on x over bounding boxes expanded by `margin[i]` (mm), then y and k
    overlap tests.  Only pairs that could possibly come within reach are returned."""
    lo = [t.bbox[0] - m for t, m in zip(tracks, margin)]
    hi = [t.bbox[1] + m for t, m in zip(tracks, margin)]
    order = sorted(range(len(tracks)), key=lambda i: lo[i])
    active: list[int] = []
    out: list[tuple[int, int]] = []
    for i in order:
        active = [j for j in active if hi[j] >= lo[i]]
        ti = tracks[i]
        for j in active:
            tj = tracks[j]
            if (ti.bbox[2] - margin[i] > tj.bbox[3] + margin[j] or
                    tj.bbox[2] - margin[j] > ti.bbox[3] + margin[i]):
                continue
            if ti.ks[0] > tj.ks[-1] or tj.ks[0] > ti.ks[-1]:
                continue
            out.append((min(i, j), max(i, j)))
        active.append(i)
    out.sort()
    return out


def check_convergence(plan: BuildPlan, *, cancel=None) -> list[Flag]:
    """CONVERGE flags for pairs of columns that share layers.

    For every candidate pair (bounding-box prefilter, see `_candidate_pairs`) the centre
    distance d(k) and edge gap g(k) = d(k) − r_a − r_b are evaluated on the layers both
    columns print.  Closest approach = min d(k).

    * WARN — the closest-approach gap is below the clearance AND the centres converge (1.8:
      the clearance for a stack this tall, `path_clearance_mm`, as every pair of printed edges; was `clearance_um`)
      (d at closest approach < d at the first shared layer − CONVERGE_TOL_MM).  k is the
      first layer of the violation run that contains the closest approach, xy the centre
      midpoint there, `feature_ids` both ids.  An ascending-dx order that DIVERGES
      (d grows from the base) never warns — the reference sweep relies on it (fact 7).
    * INFO — at least one of the two columns leans (base→tip effective lean more than
      LEAN_TOL_DEG off vertical) and their centres START closer than
      `leaning_clearance_um` (angled sweeps used 300–500 µm; colleague array 500 µm).
      More than MAX_PAIR_INFO such pairs are aggregated into one INFO with the total.

    A pair needs ≥ 2 shared layers (one layer has no direction).  Static spacing problems
    of vertical columns are CLEARANCE's job, not this rule's.
    """
    p = plan.profile
    clr = path_clearance_mm(plan)          # 1.8: one clearance, grown with the stack (was c)
    clr_txt = clearance_text(plan)
    per_k = by_layer_clearance(plan)       # switch on: the clearance per layer (the prefilter keeps the largest)
    clr_k = np.array([path_clearance_mm(plan, k) for k in range(max(1, plan.n_layers))]) if per_k else None
    lclr = p.leaning_clearance_um / 1000.0
    dz = _z_lookup(plan)
    tracks = [_Track(c, dz, p) for c in plan.columns if c.centers]
    if len(tracks) < 2:
        return []
    margin = [max(t.r + clr / 2.0, lclr / 2.0) for t in tracks]
    warns: list[Flag] = []
    infos: list[Flag] = []
    n_info = 0
    designed = designed_junctions(plan)
    for i, j in _candidate_pairs(tracks, margin):
        if cancel is not None:
            cancel.check()
        a, b = tracks[i], tracks[j]
        ida, idb = (a.col.id, b.col.id) if a.col.id <= b.col.id else (b.col.id, a.col.id)
        if (ida, idb) in designed:                       # v1.1: a junction the generator made on purpose
            continue
        shared, ia, ib = np.intersect1d(a.ks, b.ks, assume_unique=True, return_indices=True)
        if len(shared) < 2:
            continue
        dxs = a.xs[ia] - b.xs[ib]
        dys = a.ys[ia] - b.ys[ib]
        d = np.hypot(dxs, dys)
        gap = (d - a.r - b.r) if a.rs is None and b.rs is None else \
            (d - (a.r if a.rs is None else a.rs[ia]) - (b.r if b.rs is None else b.rs[ib]))   # v1.6
        i_min = int(np.argmin(d))
        converging = bool(d[i_min] < d[0] - CONVERGE_TOL_MM)
        # switch on: the clearance at each shared layer's stack height (a number per layer); off: the plan's
        cl = clr_k[np.clip(shared, 0, len(clr_k) - 1)] if per_k else clr
        if gap[i_min] < (cl[i_min] if per_k else cl) and converging:
            i0 = i_min
            while i0 > 0 and gap[i0 - 1] < (cl[i0 - 1] if per_k else cl):
                i0 -= 1
            k_first, k_min = int(shared[i0]), int(shared[i_min])
            mid = (float((a.xs[ia[i0]] + b.xs[ib[i0]]) / 2), float((a.ys[ia[i0]] + b.ys[ib[i0]]) / 2))
            warns.append(Flag(
                Severity.WARN, "CONVERGE",
                f"{ida}–{idb}: converging columns — edge gap {gap[i0]*1000:.0f} µm < clearance "
                f"{clearance_text(plan, k_first) if per_k else clr_txt} at k={k_first}; closest approach "
                f"{gap[i_min]*1000:.0f} µm edge gap "
                f"(centres {d[i_min]*1000:.0f} µm) at k={k_min}, started {d[0]*1000:.0f} µm apart at "
                f"k={int(shared[0])} (order columns so the lean diverges, or widen the spacing)",
                k=k_first, xy_mm=mid, feature_id=ida, feature_ids=(ida, idb)))
        if (a.leaning or b.leaning) and d[0] < lclr:
            n_info += 1
            if len(infos) < MAX_PAIR_INFO:
                k0 = int(shared[0])
                mid0 = (float((a.xs[ia[0]] + b.xs[ib[0]]) / 2), float((a.ys[ia[0]] + b.ys[ib[0]]) / 2))
                trend = "converging" if converging else "not converging"
                infos.append(Flag(
                    Severity.INFO, "CONVERGE",
                    f"{ida}–{idb}: leaning column(s) start {d[0]*1000:.0f} µm apart at k={k0} < leaning "
                    f"clearance {p.leaning_clearance_um:g} µm (angled sweeps used 300–500 µm); {trend}",
                    k=k0, xy_mm=mid0, feature_id=ida, feature_ids=(ida, idb)))
    if n_info > len(infos):
        infos.append(Flag(Severity.INFO, "CONVERGE",
                          f"{n_info} leaning-column pairs start closer than {p.leaning_clearance_um:g} µm; "
                          f"first {len(infos)} listed individually"))
    warns.sort(key=lambda f: (f.k, f.feature_ids))
    return warns + infos


def check_subtrace(plan: BuildPlan) -> list[Flag]:
    """Sub-trace contours are dropped AND counted, never silently (fact 8)."""
    flags = []
    total = sum(L.dropped_subtrace for L in plan.layers)
    if total:
        flags.append(Flag(Severity.WARN, "SUBTRACE",
                          f"{total} contour(s) narrower than min trace {plan.profile.min_trace_um:g} µm were dropped"))
    return flags


def check_shutter_gap(plan: BuildPlan) -> list[Flag]:
    """The 350° sweep leaves a 10° gap and the arc start rotates 90° per layer — both
    intentional (fact 10).  Warn only if someone changed them."""
    p = plan.profile
    out = []
    s = p.arc_sweep_deg
    if not (340.0 <= s <= 355.0):
        out.append(Flag(Severity.WARN, "SHUTTER",
                        f"arc sweep {s:g}° — group standard is 350° (10° shutter gap); confirm this is intended"))
    if abs(p.arc_rotation_deg - 90.0) > 1e-9:
        out.append(Flag(Severity.WARN, "SHUTTER",
                        f"arc start rotates {p.arc_rotation_deg:g}° per layer — group standard is 90°; "
                        "confirm this is intended"))
    return out


def check_band_overlap(plan: BuildPlan, bands: Sequence[BandSpec]) -> list[Flag]:
    """OVERLAP lost through a per-band droplet taper (fact 6).

    dx stays constant across bands (the emitter never rescales XY); only the arc radius
    tapers by band.arc_diameter_um / profile.arc_diameter_um.  A step is reported only when the
    TAPER causes the problem: overlap with the band's diameter < OVERLAP_MIN while the
    untapered overlap was ≥ OVERLAP_MIN (steps already below at full size are
    `check_columns`' OVERLAP flags — never reported twice).  Bands with no taper (or a
    larger droplet) cannot lose overlap and are skipped.  One WARN per column per band, at
    the worst step inside the band (including the step across the boundary into it).
    """
    p = plan.profile
    flags: list[Flag] = []
    if not bands or p.arc_diameter_um <= 0:
        return flags
    for b in bands:
        scale = b.arc_diameter_um / p.arc_diameter_um
        if scale >= 1.0:
            continue
        for c in plan.columns:
            dia_full = 2.0 * c.radius_mm
            dia = dia_full * scale
            worst: Optional[tuple[float, int, float, float]] = None
            for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:]):
                if not (b.k_start <= k1 < b.k_end):
                    continue
                if c.radii:                              # v1.6: the drop on layer k1
                    dia_full = 2.0 * c.radius_at(k1)
                    dia = dia_full * scale
                step = math.hypot(x1 - x0, y1 - y0) / max(1, k1 - k0)
                ov = overlap_ratio(step, dia)
                if (_overlap_below_min(ov) and not _overlap_below_min(overlap_ratio(step, dia_full))
                        and (worst is None or ov < worst[0])):
                    worst = (ov, k1, x1, y1)
            if worst is not None:
                flags.append(Flag(Severity.WARN, "OVERLAP",
                                  f"{c.id}: band {b.index} ({b.arc_diameter_um:g} µm droplet) layer-to-layer overlap "
                                  f"{worst[0]:.0%} < {OVERLAP_MIN:.0%} at k={worst[1]} — lost to the taper "
                                  "(dx kept constant, fact 6; linear overlap (ours))",
                                  k=worst[1], xy_mm=(worst[2], worst[3]), feature_id=c.id))
    return flags


def run_all_checks(plan: BuildPlan, *, cancel=None) -> list[Flag]:
    """All plan-level rules; REPLACES plan.flags (callers prepend their own flags after)."""
    flags = []
    flags += check_shutter_gap(plan)
    if cancel is not None:
        cancel.check()
    flags += check_columns(plan, cancel=cancel)
    if cancel is not None:
        cancel.check()
    flags += check_clearance(plan, cancel=cancel)
    if cancel is not None:
        cancel.check()
    flags += check_convergence(plan, cancel=cancel)
    if cancel is not None:
        cancel.check()
    flags += check_designed_junctions(plan)
    if cancel is not None:
        cancel.check()
    flags += check_subtrace(plan)
    plan.flags = flags
    return flags


def summarize(flags: Iterable[Flag]) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in flags:
        out[f"{f.severity.value}:{f.code}"] = out.get(f"{f.severity.value}:{f.code}", 0) + 1
    return out
