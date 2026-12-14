"""ajslice.slicer.deposit_support — does each printed piece land on what prints below it?  A warning, off by default.

Why (docs/explanation/slicing-and-rules.md §2): the SUPPORT check (`slicer.support`) judges the sliced SECTIONS (with the
printed discs of column drops).  What prints is the deposit: every path drawn as a bead of the printed line width,
every drop as its printed disc (`review.deposit`, the one deposit model of the program).  Where a narrow section is
printed as a wider bead, a piece of the deposit can start where nothing is printed below it, while its section
passes.  There are no removable supports in aerosol-jet printing (RULES P-1): such a piece has nothing to land on.

The rule, in the calculus's terms (docs/explanation/slicing-and-rules.md; `rules.morph`): P(k) = the deposit of layer
k, δ = (z_k − z_{k−1}) / tan θc (`morph.allowed_step`, the real slice spacing as SUPPORT uses it).  For each island I
of P(k) (`morph.polygons`), k above the plan's first layer:

* **starts over nothing** — I does not meet P(k−1) ⊕ δ (an intersection of area above `support.AREA_EPS_MM2`): the
  *start* event of `morph.island_graph` with the δ link;
* **starts mostly over nothing** — it meets it, but more than `DEPOSIT_MOSTLY_SHARE` of I's area lies farther than δ
  from P(k−1) for certain (I \\ (P(k−1) ⊕ δ′), δ′ = `morph.outer_radius(δ)`, as `morph.reaches_beyond` judges);
* nothing else: an ordinary overhang stays the SUPPORT check's business.

A piece smaller than the SUPPORT check's noise area ((d / 2)², `support.NOISE_AREA_DROPLETS2` × d²: 225 µm² at
d = 30 µm) is not judged: no bead or drop prints so small a piece (the smallest is a disc of the printed stroke), so it
is a seam of the union of the beads (one of 0.1 µm² was measured, docs/explanation/slicing-and-rules.md).

Each finding is one WARN flag (code `DEPOSIT_SUPPORT`) with a plain message.  Never a FAIL, and nothing here changes
a design.  The pipeline runs it only when asked (``deposit_support=True``; the command line's ``--deposit-support``);
off, the program does exactly what it did before (docs/explanation/slicing-and-rules.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..model import Flag, Severity
from ..rules import morph as M
from .support import AREA_EPS_MM2, NOISE_AREA_DROPLETS2, QUAD_SEGS

#: the flag code of a finding (a WARN)
CODE = "DEPOSIT_SUPPORT"
#: a printed piece that touches what prints below it "starts mostly over nothing" when more than this share of its area
#: lies past the allowed step from it.  Chosen from the shares measured on the 62 synthetic models (presets 300 and
#: 300-LFP) and the Benchy test model's slice and designs (docs/explanation/slicing-and-rules.md, "The threshold") [ASSUMED] (ours)
DEPOSIT_MOSTLY_SHARE = 0.5


@dataclass
class DepositFinding:
    """One printed piece that starts (mostly) over nothing."""

    k: int
    kind: str                  # "nothing" | "mostly"
    area_mm2: float            # the piece's area
    share: float               # share of its area farther than δ from P(k−1) (1.0 for "nothing")
    xy_mm: tuple               # where: the piece's centre ("nothing"), the centre of its part over nothing ("mostly")
    step_mm: float             # δ of this layer

    def message(self) -> str:
        a = self.area_mm2 * 1e6
        x, y = self.xy_mm[0] * 1000.0, self.xy_mm[1] * 1000.0
        d = self.step_mm * 1000.0
        if self.kind == "nothing":
            return (f"layer {self.k}: a printed piece of {a:,.0f} µm² starts over nothing at x {x:.1f}, y {y:.1f} µm: "
                    f"it has nothing to land on (nothing prints within the allowed {d:.2f} µm step on the layer "
                    "below; as printed, not as sliced)")
        return (f"layer {self.k}: a printed piece of {a:,.0f} µm² starts mostly over nothing at x {x:.1f}, y {y:.1f} µm: "
                f"{self.share * 100:.0f} % of it lies past the allowed {d:.2f} µm step from what prints on the layer "
                "below (as printed, not as sliced)")


@dataclass
class DepositSupportReport:
    findings: list = field(default_factory=list)      # DepositFinding, by layer then piece order
    n_layers: int = 0                                 # layers checked (above the first)
    n_pieces: int = 0                                 # pieces checked
    shares: list = field(default_factory=list)        # (k, area_mm2, share) of every piece checked with share > 0
    threshold: float = DEPOSIT_MOSTLY_SHARE

    @property
    def n_nothing(self) -> int:
        return sum(1 for f in self.findings if f.kind == "nothing")

    @property
    def n_mostly(self) -> int:
        return sum(1 for f in self.findings if f.kind == "mostly")

    def layers(self) -> list:
        return sorted({f.k for f in self.findings})


#: with ``fast=True`` (the command line's --deposit-support-fast, off by default) the check draws its beads and drops
#: with round ends and joins of this many segments per quarter circle instead of the deposit model's
#: (`preview.coverage.QUAD_SEGS`, 4): the same strokes at the same widths, drawn finer.  On 68 synthetic slices it
#: found the same pieces on the same layers and built the long beads of the frustums at 300-LFP 2-6 times faster;
#: a piece's area was up to 1.9 % larger (a lone drop's disc), so a share near the threshold can fall on the other
#: side (docs/explanation/slicing-and-rules.md, "Cost, 2026-12-13") [ASSUMED] (ours)
DEPOSIT_FAST_QUAD_SEGS = 8

#: the plan's own caches `review.deposit` fills (`preview.coverage._cache`, `lisp.order.tour_cache`)
_CACHES = ("_coverage_cache", "_tour_cache")


def _where(g):
    """The centroid of `g` when it lies in g, else a point inside g (a C-shaped piece's centroid lies outside)."""
    c = g.centroid
    return c if g.intersects(c) else g.representative_point()


def _judge(P, below, step: float, thr: float, *, quad_segs: int, area_eps: float, floor: float) -> tuple:
    """The rule on one layer: (pieces judged, [(area, share, kind or None, where or None)] of every piece judged with
    share > 0, in piece order).  ``kind`` "nothing" / "mostly" marks a finding; None a share that is only recorded."""
    link = M.grow(below, step, quad_segs=quad_segs)                                       # P(k−1) ⊕ δ
    sure = M.grow(below, M.outer_radius(step, quad_segs), quad_segs=quad_segs)            # holds the exact one
    n, out = 0, []
    for q in M.polygons(P):
        a = float(q.area)
        if a <= floor:
            continue
        n += 1
        if link is None or q.intersection(link).area <= area_eps:
            out.append((a, 1.0, "nothing", tuple(_where(q).coords[0])))
            continue
        rest = q.difference(sure)
        ra = 0.0 if rest.is_empty else float(rest.area)
        if ra <= area_eps:
            continue
        sh = ra / a
        out.append((a, sh, "mostly", tuple(_where(rest).coords[0])) if sh > thr else (a, sh, None, None))
    return n, out


def _add(rep: DepositSupportReport, k: int, step: float, judged: tuple) -> None:
    n, out = judged
    rep.n_layers += 1
    rep.n_pieces += n
    for a, sh, kind, xy in out:
        rep.shares.append((k, a, sh))
        if kind is not None:
            rep.findings.append(DepositFinding(k, kind, a, sh, xy, step))


def deposit_findings(layers: Sequence, z_mm: Sequence, critical_angle_deg: float, *, first: int = 0,
                     share: Optional[float] = None, quad_segs: int = QUAD_SEGS,
                     area_eps: float = AREA_EPS_MM2, min_piece_mm2: float = 0.0) -> DepositSupportReport:
    """The rule on a stack: ``layers[i]`` = P(first + i) (a geometry, or None for a layer that prints nothing),
    ``z_mm[i]`` its height.  The first layer is never judged (it lands on the substrate).  Pieces of at most
    `min_piece_mm2` are not judged (`check_deposit_support` passes the noise area)."""
    thr = DEPOSIT_MOSTLY_SHARE if share is None else float(share)
    rep = DepositSupportReport(threshold=thr)
    floor = max(area_eps, min_piece_mm2)
    for i in range(1, len(layers)):
        P = layers[i]
        if P is None or P.is_empty:
            continue
        step = M.allowed_step(float(z_mm[i]) - float(z_mm[i - 1]), critical_angle_deg)
        below = layers[i - 1]
        if below is not None and below.is_empty:
            below = None
        _add(rep, first + i, step, _judge(P, below, step, thr, quad_segs=quad_segs, area_eps=area_eps, floor=floor))
    return rep


def _layer_inputs(plan, k: int, c: dict, by_k: dict) -> tuple:
    """Everything layer k's deposit is made of except where the print head stands when the layer starts: every path of
    the layer as drawn (open / closed, every vertex and bulge, exactly) with the bead width it prints at, and every
    drop (centre, ArcR, arc phase; a drop printed twice counts twice, a drop left out not at all) — as
    `preview.coverage._sequence` and `lisp.order.layer_entities` read them."""
    import math

    import numpy as np

    from ..lisp.order import _arc_entities
    from ..preview.coverage import _n_at, bead_width_mm
    prof = plan.profile
    last = max(1, int(plan.passes)) - 1
    lp = by_k.get(k, [])
    # 1.9: a sliced plan prints every path of a layer at the layer's own count (`_n_at` reads only k there), so its
    # width is worked out once per layer; a plan built directly counts per path
    w1 = float(bead_width_mm(prof, _n_at(plan, lp[0], k, last, c))) if plan.layers and lp else None
    paths = tuple((bool(pf.closed), np.asarray(pf.vertices, dtype=float).tobytes(),
                   np.asarray(list(pf.bulges), dtype=float).tobytes(),
                   w1 if w1 is not None else float(bead_width_mm(prof, _n_at(plan, pf, k, last, c)))) for pf in lp)
    a0 = (k * math.radians(prof.arc_rotation_deg)) % (2 * math.pi)
    drops = tuple((float(e.cx), float(e.cy), float(e.r))
                  for e in _arc_entities(plan, k, None, a0, a0 + math.radians(prof.arc_sweep_deg)))
    return paths, drops, (a0 if drops else None)


def _fast_deposit(plan, k: int):
    """Layer k's deposit for ``fast=True``: the strokes `review.deposit` unions (the layer's last copy pass, in print
    order: `preview.coverage`), each bead and drop drawn with `DEPOSIT_FAST_QUAD_SEGS` segments per quarter circle."""
    import shapely

    from ..preview.coverage import _bead, _last_pass
    gs = [_bead(s.points, s.width_mm, quad_segs=DEPOSIT_FAST_QUAD_SEGS) for s in _last_pass(plan, k)
          if s.kind != "travel" and s.width_mm > 0]
    return shapely.union_all(gs) if gs else None


def check_deposit_support(plan, *, share: Optional[float] = None, reuse: bool = True,
                          fast: bool = False) -> DepositSupportReport:
    """The rule on a `BuildPlan`: P(k) = `review.deposit(plan, k)` for every layer of the plan (in k order; a layer
    number missing from the plan prints nothing).  The caches the call leaves on the plan (the deposit's and the
    print order's) are taken off again when there were none before, so the plan is as it was.

    1.8 (E8): a layer that repeats an earlier layer exactly — the same paths, vertex for vertex, at the same bead
    widths, the same drops and arc phase (`_layer_inputs`), and the print head at the same place when it starts
    (`preview.coverage._head_before`) — prints the same strokes in the same order, so its deposit IS that layer's
    deposit (the same geometry, not a copy), and a pair (layer, layer below) already judged is not judged again: both
    are reused instead of built again (a lattice repeats one layer hundreds of times).  The report is the
    same in every field; ``reuse=False`` builds every layer (docs/explanation/slicing-and-rules.md, "Cost, 2026-12-03").

    1.9: ``fast=True`` (off by default) builds each layer's deposit with `DEPOSIT_FAST_QUAD_SEGS` segments per quarter
    circle (`_fast_deposit`) instead of `review.deposit`: faster on long beads, but not the deposit model's own
    geometry, so a share near the threshold can differ (docs/explanation/slicing-and-rules.md, "Cost, 2026-12-13")."""
    from ..preview.coverage import _cache, _head_before, _paths_by_k
    from ..review import deposit
    build = (lambda k: _fast_deposit(plan, k)) if fast else (lambda k: deposit(plan, k))
    had = {key for key in _CACHES if key in plan.__dict__}
    thr = DEPOSIT_MOSTLY_SHARE if share is None else float(share)
    try:
        zs = {int(L.k): float(L.z_mm) for L in plan.layers}
        if not zs:
            return DepositSupportReport(threshold=thr)
        k0, k1 = min(zs), max(zs)
        d = float(plan.profile.droplet_mm)
        crit = float(plan.profile.critical_angle_deg)
        floor = max(AREA_EPS_MM2, NOISE_AREA_DROPLETS2 * d * d)
        rep = DepositSupportReport(threshold=thr)
        c = _cache(plan) if reuse else None
        by_k = _paths_by_k(plan, c) if reuse else None
        prev_g, prev_z = None, zs[k0]                     # the layer below: its deposit (None: nothing) and height
        built: dict = {}                                  # (inputs, head) of a layer → its deposit
        memo: dict = {}                                   # (id(P), id(below), δ) → the judgement of that pair
        for k in range(k0, k1 + 1):
            if k not in zs:                               # prints nothing; the next layer is judged against nothing
                prev_g = None
                continue
            if reuse:
                cur_in = (_layer_inputs(plan, k, c, by_k), _head_before(plan, k, c))
                if cur_in in built:                       # the same strokes in the same order: the same deposit
                    g = built[cur_in]
                else:
                    g = build(k)
                    g = built[cur_in] = None if g is None or g.is_empty else g
            else:
                g = build(k)
                g = None if g is None or g.is_empty else g
            z = zs[k]
            if k > k0 and g is not None:
                # (at SUPPORT's growth: the spacing, or with a fitted growth range its lowest low end)
                step = M.allowed_step(plan.profile.lean_dz_mm(z - prev_z, None), crit)
                key = (id(g), id(prev_g), step)
                if key not in memo:                       # (the pair is kept with it: the ids stay theirs)
                    memo[key] = (g, prev_g, _judge(g, prev_g, step, thr, quad_segs=QUAD_SEGS, area_eps=AREA_EPS_MM2,
                                                   floor=floor))
                _add(rep, k, step, memo[key][2])
                if not reuse:
                    memo.clear()
            prev_g, prev_z = g, z
        return rep
    finally:
        for key in _CACHES:
            if key not in had:
                plan.__dict__.pop(key, None)


def deposit_support_flags(report: DepositSupportReport) -> list:
    """One WARN flag per finding (never a FAIL)."""
    return [Flag(Severity.WARN, CODE, f.message(), k=int(f.k), xy_mm=(float(f.xy_mm[0]), float(f.xy_mm[1])))
            for f in report.findings]
