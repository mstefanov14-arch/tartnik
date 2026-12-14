"""
ajslice.optimize.candidates — "Slice as is, or optimize?" (v1.0; docs/PLAN_v1.0.md §3 E, H).

`diagnose(result)` groups the FAIL / WARN layers of a slice by flag code into `Reason`s (layer range, the numbers for
the rationale dropdown, a plain sentence, the operators that address it).

`optimize(source, profile, *, intent, …)` makes 2–3 redesigned candidates of an unprintable design and ranks them:

* the source (a mesh, a `pipeline.SliceResult` or a `SectionStack`) is scaled to the target envelope
  (~500 µm tall, ≤ 8 mm wide — the user decides) and cut into sections (`stack.stack_from_mesh`);
* the original is sliced (`pipeline.slice_sections` with its mesh: the same verdict as a normal slice) and diagnosed;
* operator chains run per intent, each only with the operators registered in this build (`registry.load_all()`; a
  missing one is skipped with a note in ``Candidate.ops[0].warnings`` / the log):
    - "solid" (3D battery style — max infill): 2D coarsening "utilization" (+ scallops) → widen_below(solid), plus a
      steeper-support variant (+5°: the 55° of 300-LFP is [ASSUMED]) and lowpoly_rigid when it is there;
    - "preserve" (keep the look): 2D "fine" / scallops → abstract_members → widen_below(shell), plus the solid
      support, lowpoly_rigid / articulate_chevron when they apply;
    - both lattice variants appear when the lattice operator changes the design (both are offered for the coasters);
    - trim_unsupported only with ``allow_removal=True`` (no detail removal by default);
* every candidate is sliced with `slice_sections`; v1.1 (no optimized geometry may FAIL):
  what still FAILs is repaired locally (`repair.repair_until_printable`: cones / chamfers at ≥ the active critical
  angle, straight struts, filled hollows, re-angled drop columns — never removing material, never closing a joint gap
  or a kept opening), inside the chain's budget; a design still failing is dropped with its reason in ``notes``, and
  ``optimize`` never returns a candidate with a FAIL layer (asserted at its end) — when none prints, the result's
  ``why`` says so in one sentence and names what would work;
* every candidate is scored with `metrics.compare`; the ranking is printability (0 FAIL layers first), then volume IoU
  ("the overall volume is key"), then silhouette IoU, then print time;
* an articulated design (linked bodies) gets exactly two outputs: "Solid body (links fused)" (G4)
  and "Jointed (N of M links move)" (G5); one profile — the one passed in — is used everywhere (v1.1 A2);
* ``progress`` gets `progress.ProgressEvent`s (stage, message, overall fraction) and ``cancel`` (a
  `progress.CancelToken` or a callable returning True) stops it with `progress.Cancelled`, as `services.jobs.SliceJob`
  expects.  Stages: "load", "slice" (the original), "diagnose", "operators", "slice" (each candidate), "score",
  "done".

`save_candidate(candidate, folder)` writes the STL (`stack.stack_to_mesh`, every body its own shell), the plan.json, the .lsp and the
summary.json, each with an "optimized: …" provenance line (operators + parameters).  The source file is never
written.  v1.6 (D4): the plan holds the design and is checked to reopen to the same build first; the STL comes
last, and a refused one leaves the other three files with the reason ("stl_refused").
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .contracts import (DEFAULT_MAX_WIDTH_MM, DEFAULT_TARGET_HEIGHT_MM, INTENT_LABELS, INTENTS, Candidate,
                        Diagnosis, OpReport, Reason, SectionStack)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# diagnosis
# --------------------------------------------------------------------------- #
#: flag code → operators that address it (brief B3 §5; contracts.OPERATOR_NAMES)
CODE_OPS = {
    "SUPPORT": ("widen_below", "lowpoly_rigid"),
    "OVERHANG": ("widen_below", "lowpoly_rigid"),
    "ANGLE": ("widen_below", "lowpoly_rigid"),
    "STEP": ("widen_below", "lowpoly_rigid"),
    "OVERLAP": ("widen_below",),
    "GAP": ("lattice_coarsen", "contour_harmonics", "thicken_strokes"),
    "DROPPED": ("thicken_strokes", "lattice_coarsen", "contour_harmonics"),
    "CLEARANCE": ("lattice_coarsen", "contour_harmonics", "thicken_strokes"),
    "CONVERGE": ("lattice_coarsen", "thicken_strokes"),
}
THREE_D_CODES = ("SUPPORT", "OVERHANG", "ANGLE", "STEP", "OVERLAP")
TWO_D_CODES = ("GAP", "DROPPED", "CLEARANCE", "CONVERGE")
#: the order operators are suggested / chained in
OP_ORDER = ("contour_harmonics", "lattice_coarsen", "thicken_strokes", "abstract_members", "widen_below",
            "lowpoly_rigid", "articulate_chevron", "trim_unsupported")
#: a failing 3D range with at least this many strut columns or widened (sub-trace) features is a thin truss → G3
TRUSS_MIN_COLUMNS = 3
TRUSS_MIN_WIDENED = 10

#: one plain, non-technical sentence per code (a brief non-technical explanation); services/plain.py may
#: reword — the numbers are in Reason.detail
PLAIN = {
    "SUPPORT": "Layers {r}: part of the shape sticks out too far over the layer below to be built.",
    "OVERHANG": "Layers {r}: the surface faces down too steeply to build on the layer below.",
    "ANGLE": "Layers {r}: thin pillars lean over too far to stand.",
    "STEP": "Layers {r}: thin pillars step sideways more than a drop can.",
    "OVERLAP": "Layers {r}: a layer only half-overlaps the one below.",
    "GAP": "Layers {r}: the pattern is finer than one printed line at this size, so its openings close.",
    "DROPPED": "Layers {r}: some details are thinner than the narrowest line the nozzle prints.",
    "CLEARANCE": "Layers {r}: separate features sit closer than the printer can keep apart.",
    "CONVERGE": "Layers {r}: features grow together as the print gets taller.",
    "OPEN_MESH": "Layers {r}: the model has holes in its surface, so some of it is missing.",
}


def _plain_fallback(code: str, severity: str) -> str:
    """A code with no sentence in PLAIN (STRUT_DROP, SUBTRACE, FILL_GAP, SKELETON, SHUTTER, FILLET, …): the app's own
    plain sentence (`services.plain.code_sentence`), never the code itself (v1.1)."""
    from ..services.plain import code_sentence
    return code_sentence(code, severity).replace("{", "{{").replace("}", "}}")


def _strut_drop_plain(result, k0: int, k1: int) -> str:
    """The STRUT_DROP run k0..k1 told as the slicer tells it (`services.plain.strut_drop_sentence`): the least and most share
    of a section its drop covers, from the flags' own numbers (v1.1 F9)."""
    from ..services import plain as P
    fl = [f for f in result.plan.flags if f.code == "STRUT_DROP" and f.k is not None and k0 <= int(f.k) <= k1]
    runs = P.strut_drop_runs(fl)
    lo = min((r.lo for r in runs if r.lo is not None), default=None)
    hi = max((r.hi for r in runs if r.hi is not None), default=None)
    return P.strut_drop_sentence([(k0, k1)], lo, hi, plural=any(r.plural for r in runs))


def _range_text(k0: int, k1: int) -> str:
    return f"{k0}" if k0 == k1 else f"{k0}–{k1}"


def _code_ranks(result) -> list[dict]:
    """Per layer {code: rank} (2 warn, 3 fail) as layer_status counts them."""
    try:
        return list(result._layer_ranks()[1])
    except Exception:                                   # a stand-in result: from the flags
        from ..model import Severity
        n = result.plan.n_layers
        out: list[dict] = [dict() for _ in range(n)]
        for f in result.plan.flags:
            if f.k is None or not 0 <= int(f.k) < n or f.severity == Severity.INFO:
                continue
            r = 3 if f.severity == Severity.FAIL else 2
            out[int(f.k)][f.code] = max(out[int(f.k)].get(f.code, 0), r)
        return out


def _detail(result, code: str, k0: int, k1: int) -> dict:
    p = result.plan.profile
    lay = result.plan.layers
    z0 = float(lay[k0].z_mm) if k0 < len(lay) else k0 * p.layer_height_mm
    z1 = float(lay[k1].z_mm) if k1 < len(lay) else k1 * p.layer_height_mm
    tanc = math.tan(math.radians(p.critical_angle_deg)) if 0 < p.critical_angle_deg < 90 else math.inf
    d: dict[str, Any] = {"layers": k1 - k0 + 1, "z0_um": round(z0 * 1000, 2), "z1_um": round(z1 * 1000, 2),
                         "critical_angle_deg": float(p.critical_angle_deg),
                         "layer_height_um": float(p.layer_height_um),
                         "allowed_step_um": round(p.layer_height_um / tanc, 3) if tanc != math.inf else None}
    flags = [f for f in result.plan.flags if f.code == code and f.k is not None and k0 <= f.k <= k1]
    d["flags"] = len(flags)
    if code == "SUPPORT" and result.support is not None:
        recs = [r for k, r in result.support.layers.items() if k0 <= k <= k1 and r.spots]
        prots = [s.protrusion_um for r in recs for s in r.spots if math.isfinite(s.protrusion_um)]
        slopes = [s.slope_deg for r in recs for s in r.spots]
        kinds: dict[str, int] = {}
        for r in recs:
            for kd in r.spot_kind:
                kinds[kd] = kinds.get(kd, 0) + 1
        d.update({"worst_reach_um": round(max(prots), 2) if prots else None,
                  "flattest_slope_deg": round(min(slopes), 1) if slopes else None, "spots": kinds})
        worst = max(((s, r.k) for r in recs for s in r.spots if math.isfinite(s.protrusion_um)),
                    key=lambda t: t[0].protrusion_um, default=None)
        if worst is not None:
            d["worst_at"] = {"k": int(worst[1]), "xy_um": [round(worst[0].xy_mm[0] * 1000, 1),
                                                           round(worst[0].xy_mm[1] * 1000, 1)]}
    elif code in ("ANGLE", "STEP"):
        ids = {f.feature_id for f in flags if f.feature_id}
        leans = [r.get("min_lean_deg") for r in result.lean_report if r.get("id") in ids]
        leans = [x for x in leans if x is not None]
        d.update({"columns": len(ids), "flattest_lean_deg": round(min(leans), 1) if leans else None})
    elif code == "OVERHANG" and result.overhang is not None:
        oh = result.overhang
        d.update({"surface_below_critical": round(float(oh.fraction_below), 4),
                  "worst_angle_deg": round(float(oh.worst_angle_deg), 1)})
    elif code in TWO_D_CODES:
        w = result.widen or {}
        d.update({k: w.get(k) for k in ("features", "merged_features", "gaps_closed", "gaps_narrowed",
                                        "keep_gaps_factor") if w.get(k) is not None})
        if code == "DROPPED":
            d["dropped_area_um2"] = round(sum(float(getattr(L, "dropped_area_mm2", 0.0) or 0.0)
                                              for L in lay[k0:k1 + 1]) * 1e6, 1)
    cols = sum(1 for c in result.plan.columns if c.k_start <= k1 and c.k_end > k0)
    wid = sum(len(getattr(L, "widened_polygons", None) or []) for L in lay[k0:k1 + 1])
    d["columns_in_range"], d["widened_in_range"] = cols, wid
    return d


def _n_bodies(result) -> int:
    rep = getattr(result, "mesh_report", None) or {}
    if rep.get("n_components"):
        return int(rep["n_components"])
    return 1


def detail_reasons(stack: SectionStack, profile) -> list:
    """The DETAIL reasons (an edge detail finer than one printed line) — `contour.detail_reasons`, which
    decides the printable scallop count with the SAME rule F1 rebuilds with (v1.1 A6: `contour.printable_scallops`
    when that build has it), at the given (active) profile; [] when the contour module is not in this build."""
    try:
        from . import contour
    except Exception:                                   # pragma: no cover - B2 not in this build
        return []
    fn = getattr(contour, "detail_reasons", None)
    return list(fn(stack, profile)) if fn is not None else []


def diagnose(result, stack: Optional[SectionStack] = None) -> Diagnosis:
    """Why a slice (of the ORIGINAL) is not printable: one `Reason` per flag code and run of layers (worst first),
    with the rationale numbers and the operators that address it (contract).  `stack` = the design that was sliced
    (default: rebuilt from the plan) for the DETAIL reasons; the profile is always the slice's own (v1.1 A2)."""
    ranks = _code_ranks(result)
    n = len(ranks)
    reasons: list[Reason] = []
    codes = sorted({c for r in ranks for c in r})
    for code in codes:
        k = 0
        while k < n:
            if code not in ranks[k]:
                k += 1
                continue
            j = k
            while j + 1 < n and code in ranks[j + 1]:
                j += 1
            sev = "fail" if max(ranks[q][code] for q in range(k, j + 1)) >= 3 else "warn"
            det = _detail(result, code, k, j)
            ops = list(CODE_OPS.get(code, ()))
            if code in THREE_D_CODES and (det["columns_in_range"] >= TRUSS_MIN_COLUMNS
                                          or det["widened_in_range"] >= TRUSS_MIN_WIDENED):
                ops.insert(1, "abstract_members")           # thin trusses → G3 first, then the support
            if code == "STRUT_DROP":
                # v1.1 F9: the share the drop covers, as the slicer's own sentence says it ("covers only
                # 49–50 % of its section — slow the print speed well down at these layers")
                det["plain"] = _strut_drop_plain(result, k, j)
            else:
                det["plain"] = PLAIN.get(code, "Layers {r}: " + _plain_fallback(code, sev) + ".").format(
                    r=_range_text(k, j))
            reasons.append(Reason(code=code, k0=k, k1=j, severity=sev, detail=det, suggested_ops=tuple(ops)))
            k = j + 1
    try:                                    # B2: an edge detail finer than a printed line (F1 "DETAIL", warn)
        from .stack import stack_from_plan
        reasons += detail_reasons(stack if stack is not None else stack_from_plan(result.plan), result.plan.profile)
    except Exception:                       # pragma: no cover - never let the detail check break a diagnosis
        log.debug("diagnose: contour.detail_reasons failed", exc_info=True)
    reasons.sort(key=lambda r: (r.severity != "fail", -(r.k1 - r.k0 + 1), r.k0))
    try:
        counts = result.layer_status_counts()
        n_fail = int(counts.get("fail", 0))
    except Exception:
        n_fail = sum(1 for r in reasons if r.severity == "fail")
    w = getattr(result, "widen", None) or {}
    pattern_lost = bool(w.get("merged_features")) or any(r.code == "GAP" and r.severity in ("warn", "fail")
                                                         for r in reasons)
    ops = {o for r in reasons for o in r.suggested_ops}
    if _n_bodies(result) >= 2:
        ops.add("articulate_chevron")
    suggested = tuple(o for o in OP_ORDER if o in ops)
    return Diagnosis(reasons=reasons, printable=(n_fail == 0 and not pattern_lost), suggested_ops=suggested)


# --------------------------------------------------------------------------- #
# progress / cancel
# --------------------------------------------------------------------------- #
class _Cancel:
    """CancelToken-like adapter for a `cancel` that is a token, a callable or None."""

    def __init__(self, cancel) -> None:
        self.src = cancel

    @property
    def cancelled(self) -> bool:
        c = self.src
        if c is None:
            return False
        if hasattr(c, "cancelled"):
            return bool(c.cancelled)
        return bool(c()) if callable(c) else False

    def check(self) -> None:
        if self.cancelled:
            from ..progress import Cancelled
            raise Cancelled("optimizer cancelled by the user")

    def __call__(self) -> bool:
        return self.cancelled

    def user_stop_of(self):
        """The user's own cancel (`progress.user_stop`)."""
        return self.src


class _Progress:
    def __init__(self, cb: Optional[Callable], cancel: _Cancel) -> None:
        import time
        self.cb, self.cancel = cb, cancel
        self.t0 = time.perf_counter()
        self.last = 0.0

    def emit(self, stage: str, message: str, fraction: Optional[float]) -> None:
        import time
        self.cancel.check()
        if fraction is not None:
            fraction = max(self.last, min(1.0, float(fraction)))
            self.last = fraction
        el = time.perf_counter() - self.t0
        log.info("optimize %s: %s", stage, message)
        if self.cb is None:
            return
        from ..progress import ProgressEvent
        eta = el * (1 - fraction) / fraction if (fraction and 0.02 <= fraction < 1.0 and el > 0.5) else None
        self.cb(ProgressEvent(stage=stage, message=message, fraction=fraction, elapsed_s=el, eta_s=eta))

    def sub(self, lo: float, hi: float, prefix: str) -> Callable:
        """A ProgressCallback for a nested slice: fractions mapped into [lo, hi], messages prefixed."""
        def cb(ev) -> None:
            f = None if ev.fraction is None else lo + (hi - lo) * float(ev.fraction)
            try:
                self.emit(ev.stage if ev.stage != "done" else "slice", f"{prefix}{ev.message}", f)
            except Exception:
                if self.cancel.cancelled:
                    raise
        return cb


# --------------------------------------------------------------------------- #
# operators
# --------------------------------------------------------------------------- #
def available_ops() -> tuple[dict, dict]:
    """(registry.OPERATORS, load report {module: "ok" | why})."""
    from . import registry
    rep = registry.load_all()
    return dict(registry.OPERATORS), rep


def _changed(a: SectionStack, b: SectionStack, rep: Optional[OpReport]) -> bool:
    """Did the operator change the design?  Decided on the geometry (sections within 0.1 µm, pillars), not on the
    report: an operator may fill its element counts differently when it changes nothing."""
    if a is b:
        return False
    if a.n_layers != b.n_layers or len(a.pillars or []) != len(b.pillars or []):
        return True
    if any(pa != pb for pa, pb in zip(a.pillars or [], b.pillars or [])):
        return True
    from .stack import same_shape
    return any(not same_shape(x, y) for x, y in zip(a.sections, b.sections))


#: the pattern operators the element guard checks: they must COARSEN (fewer, larger repeats), never delete.  The 3D
#: operators fill voids by design (a cavity under a flat roof cannot print; G3 turns a truss into a solid that keeps
#: the outline — merged into a solid that keeps the outline), and G4 fuses links on purpose ("joined instead
#: of linked"), so they are not checked here; their reports say what they merged.
GUARDED_OPS = ("contour_harmonics", "lattice_coarsen", "thicken_strokes")


def lost_elements(a: SectionStack, b: SectionStack, op: str, profile=None) -> str:
    """'' when `b` keeps the design elements of `a`, else what it deletes: a body (two bodies fused), every opening
    through the top view, or every hole of the layers.  Fewer, larger openings / holes (coarsening by a factor) are
    allowed; all of them gone is not.  Only for `GUARDED_OPS`."""
    if op not in GUARDED_OPS:
        return ""
    from .metrics import bodies, holes_per_layer, openings_top
    lw = float(profile.line_width_mm) if profile is not None else 0.0563
    amin = (lw / 2.0) ** 2
    ba, bb = bodies(a), bodies(b)
    if bb < ba:
        return f"fuse {ba} bodies into {bb}"
    oa, ob = openings_top(a, amin), openings_top(b, amin)
    if oa > 0 and ob == 0:
        return f"close all {oa} openings seen from above"
    ha, hb = max(holes_per_layer(a, amin) or [0]), max(holes_per_layer(b, amin) or [0])
    if ha > 0 and hb == 0:
        return f"fill all {ha} holes of the layers"
    return ""


def _same_stack(a: SectionStack, b: SectionStack) -> bool:
    from .stack import same_shape
    if a.n_layers != b.n_layers or len(a.pillars or []) != len(b.pillars or []):
        return False
    return all(same_shape(x, y) for x, y in zip(a.sections, b.sections))


# --------------------------------------------------------------------------- #
# what kind of design: linked bodies (articulated), own patterns, a truss
# --------------------------------------------------------------------------- #
#: a body has its OWN pattern when one of its layers has at least this many empty holes — holes that hold no part of
#: another body (a joint socket, or the clearance gap around a link's tongue, is not a pattern) (ours)
OWN_PATTERN_HOLES = 3
#: G3 runs only on a truss: at least this many brace paths in the slice graph (`skeleton._brace_paths`; the truss
#: tower has 24, the manta 2 — its wings are plates, and G3 there grew 0.47 mm spikes) (ours)
TRUSS_MIN_BRACES = 3


class BodyInfo:
    """bodies, linked (bodies in at least one G5 link), own_pattern (a linked design's body has a pattern of its own)."""

    def __init__(self, bodies: int, linked: int = 0, own_pattern: bool = False, links: int = 0) -> None:
        self.bodies, self.linked, self.own_pattern, self.links = int(bodies), int(linked), bool(own_pattern), int(links)
        #: how many of its parts the ORIGINAL holds (`original_held`; None until `optimize` checks it)
        self.held: Optional[int] = None

    @property
    def articulated(self) -> bool:
        return self.linked >= 2

    @property
    def separate(self) -> bool:
        """Linked bodies the original holds none of: separate parts, not articulated."""
        return self.articulated and self.held == 0

    def __repr__(self) -> str:
        return (f"BodyInfo(bodies={self.bodies}, linked={self.linked}, links={self.links}, "
                f"own_pattern={self.own_pattern})")


def body_info(stack: SectionStack, profile) -> BodyInfo:
    """Which bodies are LINKED — an articulated design — by G5's own test (`joints._find_links`): two bodies whose top
    views come within the joint gap g and overlap there (one passes over / through the other) or come closer than g on
    a layer (the manta: 6 bodies, 5 links).  Bodies farther apart (the 9 coasters) are separate designs.  For a
    linked design, also whether a body has its own pattern of empty openings (`OWN_PATTERN_HOLES`)."""
    import shapely
    from .envelope import label_bodies
    parts, ids, nb = label_bodies(stack)
    if nb < 2:
        return BodyInfo(nb)
    try:
        from .joints import joint_gap_mm
        g, _ = joint_gap_mm(profile, "ceramic", n_layers=stack.n_layers)
    except Exception:                                  # G5 not in this build: clearance + half a line
        g = float(profile.clearance_at_mm(max(1, stack.n_layers))) + 0.5 * float(profile.line_width_mm)
    per: list[list] = [[] for _ in range(nb)]
    for k, (ps, bs) in enumerate(zip(parts, ids)):
        for p, b in zip(ps, bs):
            per[b].append((k, p))
    boxes = []
    for b in range(nb):
        bx = [p.bounds for _, p in per[b]]
        boxes.append((min(x[0] for x in bx), min(x[1] for x in bx), max(x[2] for x in bx), max(x[3] for x in bx))
                     if bx else None)

    def near_boxes(a: int, b: int) -> bool:
        p, q = boxes[a], boxes[b]
        if p is None or q is None:
            return False
        dx = max(0.0, max(p[0], q[0]) - min(p[2], q[2]))
        dy = max(0.0, max(p[1], q[1]) - min(p[3], q[3]))
        return math.hypot(dx, dy) < g

    projs: dict = {}

    def proj(b: int):
        if b not in projs:
            tol = 0.05 * g
            projs[b] = shapely.union_all([shapely.Polygon(p.exterior).simplify(tol) for _, p in per[b]])
        return projs[b]

    linked: set = set()
    n_links = 0
    for a in range(nb):
        for b in range(a + 1, nb):
            if not near_boxes(a, b) or proj(a).distance(proj(b)) >= g:
                continue
            ov = proj(a).intersection(proj(b))
            hit = (not ov.is_empty and ov.area > 1e-12)
            if not hit:                                # side by side: as close as g on a shared layer?
                la: dict = {}
                for k, p in per[a]:
                    la.setdefault(k, []).append(p)
                lb: dict = {}
                for k, p in per[b]:
                    lb.setdefault(k, []).append(p)
                hit = any(shapely.union_all(la[k]).distance(shapely.union_all(lb[k])) < g for k in la if k in lb)
            if hit:
                linked.update((a, b))
                n_links += 1
    own = False
    if len(linked) >= 2:
        others_of = {b: shapely.union_all([proj(o) for o in range(nb) if o != b and near_boxes(o, b)] or
                                          [shapely.Polygon()]) for b in range(nb)}
        for b in range(nb):
            oth = others_of[b]
            for k, p in per[b]:
                empty = 0
                for r in p.interiors:
                    h = shapely.Polygon(r)
                    if oth.is_empty or not h.intersects(oth) or h.intersection(oth).area <= 0.01 * h.area:
                        empty += 1
                if empty >= OWN_PATTERN_HOLES:
                    own = True
                    break
            if own:
                break
    return BodyInfo(nb, len(linked), own, n_links)


def original_held(stack: SectionStack, profile, cancel=None) -> int:
    """How many of the design's parts the ORIGINAL holds to another part: the hold check (`hold.hold_check`, every
    straight way out of each part against the others) on the joint code's parts as modelled — the check G5 starts
    from; a part counts when one of its pairs is locked (`hold.original_holds`).  0: no pair is locked, so two parts
    that only come close, or that only hook (one way off), are separate parts, not a link
    (separate, not articulated; a part that can leave one way is a separate part)."""
    from .hold import hold_check, original_holds
    from .joints import _body_sections
    from .skeleton import sanitize_stack, section_bodies
    st = sanitize_stack(stack)
    r = hold_check(_body_sections(st, section_bodies(st.sections)), float(profile.layer_height_mm), cancel=cancel)
    # a part counts as held when the original holds it to another part: their pair is locked.  v1.7: a hooked
    # pair (it comes away one way, up or down) no longer counts — earlier it counted, so that SYNTH_v170_hooked kept
    # its pin; Separate parts was chosen knowing that
    held = {x for (a, b), rec in (r.pairs or {}).items() if original_holds(rec) for x in (a, b)}
    return len(held)


def truss_found(stack: SectionStack, profile) -> bool:
    """A truss of thin members (G3's job): at least TRUSS_MIN_BRACES brace paths in B4's slice graph."""
    try:
        from .skeleton import _brace_paths, slice_graph
        return len(_brace_paths(slice_graph(stack, profile))) >= TRUSS_MIN_BRACES
    except Exception:                                  # B4 not in this build / a geometry it cannot read
        log.debug("truss_found failed", exc_info=True)
        return False


# --------------------------------------------------------------------------- #
# the silhouette guard
# --------------------------------------------------------------------------- #
#: an operator's output may reach this many line widths past the original's front / side view, filled downward (the
#: zone under the design where a G1 slope goes) — G3's "solid legs" grew pillars 0.47 mm tall over 0.25 mm wings
SILHOUETTE_TOL_L = 1.0
#: operators whose output may rise out of the views by design — a chevron joint's arch roofs over the tongue it captures
#: (the manta: two arches up to ~120 µm over its shoulders in the front view); their report says by how much
GUARD_EXEMPT = ("articulate_chevron",)


def _view_bins(stack: SectionStack, frame: dict):
    """(front (n, nx), side (n, ny)) occupancy from each part's bounds — a connected part projects to one interval —
    plus the number of layer parts that fall outside the frame."""
    import numpy as np
    import shapely
    from .stack import layer_geometry
    n, nx, ny, x0, y0, p = stack.n_layers, frame["nx"], frame["ny"], frame["x0"], frame["y0"], frame["pitch"]
    front = np.zeros((n, nx), dtype=bool)
    side = np.zeros((n, ny), dtype=bool)
    outside = 0
    for k in range(n):
        g = layer_geometry(stack, k)
        if g is None or g.is_empty:
            continue
        for q in shapely.get_parts(g):
            if q.is_empty:
                continue
            a, b, c, d = q.bounds
            i0, i1 = int(math.floor((a - x0) / p)), int(math.floor((c - x0) / p))
            j0, j1 = int(math.floor((b - y0) / p)), int(math.floor((d - y0) / p))
            if i0 < 0 or j0 < 0 or i1 >= nx or j1 >= ny:
                outside += 1
            front[k, max(0, i0):max(0, min(nx, i1 + 1))] = True
            side[k, max(0, j0):max(0, min(ny, j1 + 1))] = True
    return front, side, outside


def silhouette_envelope(stack: SectionStack, profile) -> Optional[dict]:
    """Where an operator's output may be seen from the front and the side: the original's views filled downward, one
    line width up and to the sides (SILHOUETTE_TOL_L)."""
    from .stack import bounds_xy
    bb = bounds_xy(stack)
    if bb is None or stack.n_layers == 0:
        return None
    lw = float(profile.line_width_mm)
    tol = SILHOUETTE_TOL_L * lw
    pitch = lw / 4.0
    pad = 2.0 * tol
    frame = {"x0": bb[0] - pad, "y0": bb[1] - pad, "pitch": pitch,
             "nx": int(math.ceil((bb[2] - bb[0] + 2 * pad) / pitch)) + 1,
             "ny": int(math.ceil((bb[3] - bb[1] + 2 * pad) / pitch)) + 1}
    front, side, _ = _view_bins(stack, frame)
    out = {"frame": frame, "tol_mm": tol, "nz": int(math.ceil(tol / max(float(stack.layer_height_mm), 1e-9))),
           "r": int(math.ceil(tol / pitch))}
    out["front"], out["side"] = _zone(front, out), _zone(side, out)
    return out


def _zone(v, env: dict):
    """A view's allowed zone: filled downward (the G1 slope zone under the design), `nz` layers up, `r` bins aside."""
    import numpy as np
    from scipy.ndimage import binary_dilation
    nz, r = env["nz"], env["r"]
    fill = np.logical_or.accumulate(v[::-1], axis=0)[::-1]            # fill[k] = anything at or above k
    up = np.vstack([np.repeat(fill[:1], nz, axis=0), fill])[:len(fill)] if nz > 0 else fill
    return binary_dilation(up, structure=np.ones((1, 2 * r + 1), dtype=bool)) if r > 0 else up


def sticks_out(env: Optional[dict], stack: SectionStack, base: Optional[SectionStack] = None) -> str:
    """'' when `stack` stays inside the envelope, else how it sticks out (front / side view, how high).  With `base`
    (the operator's input), only what the operator added counts: a G1 support after a chevron joint is not blamed
    for the joint's arches."""
    if env is None or stack.n_layers != env["front"].shape[0]:
        return ""
    front, side, outside = _view_bins(stack, env["frame"])
    if base is not None and base.n_layers == stack.n_layers:
        bf, bs, b_out = _view_bins(base, env["frame"])
        allowed = {"front": env["front"] | _zone(bf, env), "side": env["side"] | _zone(bs, env)}
        outside = max(0, outside - b_out)
    else:
        allowed = {"front": env["front"], "side": env["side"]}
    msgs = []
    for name, v in (("front", front), ("side", side)):
        bad = v & ~allowed[name]
        rows = bad.any(axis=1)
        if int(rows.sum()) >= 2:
            k_top = int(max(i for i, x in enumerate(rows) if x))
            msgs.append(f"stick out of the original's {name} view on {int(rows.sum())} layers "
                        f"(up to {float(stack.z_mm[k_top]) * 1000:.0f} µm high)")
    if outside >= 2 and not msgs:
        msgs.append(f"reach past the original's outline by more than {env['tol_mm'] * 1000:.0f} µm on {outside} parts")
    return "; ".join(msgs)


#: a static pattern of separate bodies has at least this many like bodies (`static_pattern`) [ASSUMED] (ours: two like
#: bodies are a pair, as SYNTH_parts_apart, not a pattern) [VERIFY: maintainer]
PATTERN_MIN_BODIES = 3


def static_pattern(stack: SectionStack) -> Optional[dict]:
    """A static pattern of like separate bodies (a design case like the coasters), read
    from the model alone — no preset value, no angle [VERIFY: maintainer]: at least PATTERN_MIN_BODIES bodies; every body
    congruent to the first (its top-view width, depth and height, and its volume) within tol = half the smallest
    top-view gap between two bodies; their centres on a regular grid (the x and the y values each evenly spaced, within
    tol); no two bodies overlapping in top view (nothing passes through or hooks another).  {"n", "nx", "ny", "gap_um"}
    or None."""
    import itertools
    import shapely
    from .joints import _body_sections
    from .skeleton import section_bodies
    bodies = _body_sections(stack, section_bodies(stack.sections))
    n = len(bodies)
    if n < PATTERN_MIN_BODIES or stack.n_layers < 2:
        return None
    h = float(stack.z_mm[1] - stack.z_mm[0])
    tops, rec = [], []
    for b in bodies:
        geo = [x for x in b if x is not None and not x.is_empty]
        if not geo:
            return None
        t = shapely.union_all(geo)
        ks = [k for k, x in enumerate(b) if x is not None and not x.is_empty]
        x0, y0, x1, y1 = t.bounds
        c = t.centroid
        tops.append(t)
        rec.append((sorted((x1 - x0, y1 - y0)), (max(ks) - min(ks) + 1) * h, sum(float(x.area) for x in geo) * h,
                    float(c.x), float(c.y)))
    gaps = []
    for i, j in itertools.combinations(range(n), 2):
        if tops[i].intersection(tops[j]).area > 1e-12:
            return None
        gaps.append(tops[i].distance(tops[j]))
    g = min(gaps)
    if g <= 0:
        return None
    tol = 0.5 * g
    (w0, d0), z0, v0 = rec[0][0], rec[0][1], rec[0][2]
    for (w, d), z, v, _, _ in rec:
        if abs(w - w0) > tol or abs(d - d0) > tol or abs(z - z0) > tol or abs(v - v0) > v0 * 3.0 * tol / max(w0, d0, z0):
            return None

    def even(vals: list) -> Optional[int]:
        grp: list = []
        for x in sorted(vals):
            if grp and abs(x - grp[-1][-1]) <= tol:
                grp[-1].append(x)
            else:
                grp.append([x])
        cs = [sum(q) / len(q) for q in grp]
        steps = [b_ - a_ for a_, b_ in zip(cs, cs[1:])]
        if steps and max(steps) - min(steps) > tol:
            return None
        return len(cs)
    nx, ny = even([r[3] for r in rec]), even([r[4] for r in rec])
    if nx is None or ny is None:
        return None
    return {"n": n, "nx": nx, "ny": ny, "gap_um": round(g * 1000.0, 1)}


def cut_shares(reps, stack: SectionStack) -> None:
    """A Separate parts design that cuts a part in place: each cut link's record gets ``cut_share`` (the share of the
    giving part, as modelled, that the cut removes) where the operator did not set it.  The
    giving part is the one the link's own text names ("part N gives way")."""
    import re
    from .joints import _body_sections
    from .skeleton import section_bodies
    rep = next((r for r in reps or [] if getattr(r, "op", "") == "articulate_chevron"), None)
    links = [e for e in ((getattr(rep, "params", None) or {}).get("links") or []) if isinstance(e, dict)]
    todo = [e for e in links if float(e.get("cut_mm3") or 0.0) > 0 and e.get("cut_share") is None]
    if not todo or stack.n_layers < 2:
        return
    h = float(stack.z_mm[1] - stack.z_mm[0])
    vols = [sum(float(x.area) for x in b if x is not None and not x.is_empty) * h
            for b in _body_sections(stack, section_bodies(stack.sections))]
    for e in todo:
        m = re.search(r"part (\d+) gives way", str(e.get("text") or ""))
        b = int(m.group(1)) - 1 if m else None
        if b is not None and 0 <= b < len(vols) and vols[b] > 0:
            e["cut_part"] = str(b + 1)
            e["cut_share"] = round(float(e["cut_mm3"]) / vols[b], 4)


def apart_support(reps, orig: SectionStack, design: SectionStack) -> None:
    """A part laid apart ("printed apart, whole") that stands on support the operator added under it
    (`held_hooked`'s floating cup stood on the plate on material more than modelled — 5,118,083
    µm³ in a run of 2026-11-23 — and its line said only where it prints): its link's record gets
    ``apart_support_um3`` (the part as printed less the part as modelled), ``apart_support_part`` and a clause in its
    ``text`` — "part 3 stands on N µm³ of added support, from the plate up to its base (H µm up as
    modelled)".  The part is the body nearest the point the
    operator records for it (``assembly.bodies``) on that point's layer: moved by its offset in the design, unmoved in
    the original."""
    rep = next((r for r in reps or [] if getattr(r, "op", "") == "articulate_chevron"), None)
    params = getattr(rep, "params", None) or {}
    links = [e for e in (params.get("links") or []) if isinstance(e, dict)]
    todo = [e for e in links if e.get("apart") and e.get("moved_part") and e.get("apart_support_um3") is None
            and e.get("state") == "separate"]
    pts = {}
    for b in ((params.get("assembly") or {}).get("bodies") or []):
        if isinstance(b, dict) and b.get("point") is not None:
            for i in b.get("ids") or []:
                pts[int(i)] = (b["point"], b.get("offset_mm") or [0.0, 0.0])
    if not todo or not pts or orig.n_layers != design.n_layers or orig.n_layers < 2:
        return
    from shapely.geometry import Point
    from .joints import _body_sections
    from .skeleton import section_bodies
    h = float(orig.z_mm[1] - orig.z_mm[0])

    def find(stack: SectionStack, x: float, y: float, k: int):
        groups = section_bodies(stack.sections)
        if not 0 <= k < stack.n_layers:
            return None
        P = Point(float(x), float(y))
        best = None                                    # the body nearest the point on its layer (the point can lie
        for secs in _body_sections(stack, groups):     # in a cup's hollow: G5's point is the part's centre there)
            if secs[k] is None or secs[k].is_empty:
                continue
            dist = float(secs[k].distance(P))
            if best is None or dist < best[0]:
                vol = sum(float(x_.area) for x_ in secs if x_ is not None and not x_.is_empty) * h
                ks = [kk for kk, x_ in enumerate(secs) if x_ is not None and not x_.is_empty]
                best = (dist, vol, min(ks))
        return None if best is None else best[1:]

    for e in todo:
        p = int(e["moved_part"]) - 1
        if p not in pts:
            continue
        (x, y, k), off = pts[p]
        a, b = find(orig, x, y, int(k)), find(design, x + float(off[0]), y + float(off[1]), int(k))
        if a is None or b is None or a[0] <= 0:
            continue
        add = b[0] - a[0]
        if add <= 0 or b[1] >= a[1]:                 # support: the part as printed starts below its own base
            continue
        e["apart_support_um3"] = round(add * 1e9)
        e["apart_support_part"] = str(p + 1)
        e["apart_support_from_layer"] = int(b[1])
        where = ("from the plate" if b[1] == 0 else f"from layer {b[1]}") + \
            f" up to its base ({a[1] * h * 1000:.0f} µm up as modelled)"
        e["text"] = (str(e.get("text") or "").rstrip() + f"; part {p + 1} stands on {add * 1e9:,.0f} µm³ of added "
                     f"support, {where}")


def repair_broke_hold(st_pre: SectionStack, reps_pre: list, reps: list, profile, cancel=None) -> str:
    """1.7a (scorecard `tilt45` × 1.5 at preset 300): a Jointed design whose links held as
    it came out of its operator — the hold gate passed — and do not once the repair has stood support under its failing
    layers (the support falls in the room the other part takes once assembled).  The words that say so, with the
    repair's volume, for the end of the hold gate's note ('' when the repair did not run, or the links did not hold
    before it either)."""
    rep = next((r for r in reps or [] if getattr(r, "op", "") == "repair"), None)
    if rep is None or any(getattr(r, "op", "") == "repair" for r in reps_pre or []):
        return ""
    from .hold import hold_gate
    why0, _info = hold_gate(st_pre, reps_pre, profile, cancel=cancel)
    if why0 is not None:
        return ""
    pa = rep.params or {}
    nf = pa.get("fail_layers_before")
    add = float(getattr(rep, "added_mm3", 0.0) or 0.0) * 1e9
    return (f" — before its repair the links held as it says; the repair holds its "
            + (f"{int(nf)} failing layer{'s' if int(nf) != 1 else ''} " if nf is not None else "failing layers ")
            + f"with {add:,.0f} µm³ of support that stands where the other part goes once assembled, and a repair "
            "never makes room for it")


def cut_words(reps) -> str:
    """What the cuts of a Separate parts design remove, per link: "link 1: part 1 loses 11,045,000 µm³ (26 % of it)"."""
    rep = next((r for r in reps or [] if getattr(r, "op", "") == "articulate_chevron"), None)
    out = []
    for e in ((getattr(rep, "params", None) or {}).get("links") or []):
        if not isinstance(e, dict) or float(e.get("cut_mm3") or 0.0) <= 0:
            continue
        who = e.get("cut_part") or e.get("tongue")
        sh = e.get("cut_share")
        out.append(f"link {e.get('link')}: part {who} loses {float(e['cut_mm3']) * 1e9:,.0f} µm³"
                   + (f" ({100.0 * float(sh):.0f} % of it)" if sh is not None else ""))
    return "; ".join(out)


def separate_summary(rep) -> str:
    """v1.7: the Separate parts design's detail text begins "Separate parts · 2
    parts", not with G5's Jointed title ("Jointed · 2 separate parts")."""
    text = str(getattr(rep, "summary", "") or "")
    p = getattr(rep, "params", None) or {}
    old = str((getattr(rep, "elements_after", None) or {}).get("title") or p.get("jointed_label") or "")
    nb = (getattr(rep, "elements_before", None) or {}).get("bodies")
    if not old or not text.startswith(old) or not nb:
        return text
    return f"{SEPARATE_CHAIN} · {int(nb)} part{'s' if int(nb) != 1 else ''}" + text[len(old):]


def _chains(intent: str, diag: Diagnosis, ops: dict, crit: float, allow_removal: bool,
            bodies, *, truss: Optional[bool] = None) -> list[tuple[str, list[tuple[str, dict]]]]:
    """[(candidate name, [(operator, opts), …])] per intent (module doc).  `bodies` is a `BodyInfo` (or a count: one
    body per count, none linked)."""
    info = bodies if isinstance(bodies, BodyInfo) else BodyInfo(int(bodies))
    codes = {r.code for r in diag.reasons}
    three_d = bool(codes & set(THREE_D_CODES))
    truss = ("abstract_members" in diag.suggested_ops) if truss is None else bool(truss)
    # an articulated design's holes are its joints: the pattern operators run only on a pattern of a body's own
    # (empty openings) that does not print
    pattern_ok = (not info.articulated) or (info.own_pattern and bool(codes & set(TWO_D_CODES)))

    def pre2d(variant: str) -> list:
        # always tried: they change nothing on a design without scallops / a hole pattern, and the lattice variants
        # are a redesign choice even for a pattern that prints (fewer unit cells and
        # higher thickness — maximum infill for high electrode utilization — or smaller unit cells, and more of them)
        if not pattern_ok:
            return []
        out = [("contour_harmonics", {}), ("lattice_coarsen", {"variant": variant})]
        if "DROPPED" in codes or "GAP" in codes:
            out.append(("thicken_strokes", {}))
        return out

    g3 = [("abstract_members", {})] if truss else []
    steep = min(89.0, crit + 5.0)
    if info.separate:
        # Separate, not articulated: the original holds none of its parts — one design of separate parts, no
        # Jointed / Solid body pair.  v1.7: G5 reads a link the original only hooks as separate parts too
        # (``join_hooked`` False), as `original_held` does.  Every part keeps its whole shape —
        # where it is when it already prints apart there, else laid apart on the plate (``separate_apart``).  Only
        # when that gives no design (SEPARATE_CUT_LAST, B-14): the parts cut apart in place, as 1.6 made them (G5's
        # pin design, every link separate), then cut in place where that leaves no overhang (the Loose parts design)
        chains = [(SEPARATE_CHAIN, [("articulate_chevron", {"loose_only": True, "join_hooked": False,
                                                            "separate_apart": True})])]
        if SEPARATE_CUT_LAST:
            chains += [(SEPARATE_CUT_CHAIN, [("articulate_chevron", {"joints": "pins", "join_hooked": False})]),
                       (SEPARATE_FALLBACK_CHAIN, [("articulate_chevron", {"loose_only": True, "join_hooked": False,
                                                                          "separate_apart": False})])]
        return chains
    if info.articulated:
        # The manta: exactly two options — the links joined into one rigid low-poly body, or kept
        # articulated with chevron joints.  A support alone cannot build next to the other bodies (manta: FAIL
        # 106 of 128), so it is not offered; "solid" fuses first.
        # G4 and G5 end with their own support pass (skeleton.make_printable: slopes toward the material below that
        # keep the joint gaps and the carved openings open); a G1 pass after them filled Benchy's cabin door
        # (holes 7 → 1) and left a 4.9 µm ledge at a manta joint (FAIL 1, B4 final round) — so no G1 after them
        mode = "solid" if intent == "solid" else "shell"
        # v1.2 B2 (the outer edges joined with a fillet; filling links is fine): the
        # Solid body is the design with its links BRIDGED; the low-poly remake (G4) runs only when the bridged design
        # gives no candidate (SOLID_FALLBACK_CHAIN), and its details say why
        g4b = (SOLID_BRIDGE_CHAIN, [("lowpoly_rigid", {"mode": "bridge"})])
        g4 = (SOLID_FALLBACK_CHAIN, [("lowpoly_rigid", {})])
        # v1.3.1: the Jointed design is pin-and-hole joints on every link
        # (`pins.articulate_pins`) — no chevron, hook, bayonet, dovetail or C-socket hinge any more
        # v1.7: in a model with a locked link, a link the original only hooks is
        # separate parts (``join_hooked`` False): its part prints apart, the locked links keep their joints
        g5 = (JOINTED_PINS_CHAIN, [("articulate_chevron", {"joints": "pins", "join_hooked": False})])
        # v1.3: the Jointed half's fallback — every link loose parts — runs only when the joints give no
        # printable design ("A Jointed design that is all loose parts is still offered, named honestly")
        g5f = (JOINTED_FALLBACK_CHAIN, [("articulate_chevron", {"loose_only": True, "join_hooked": False})])
        # the pin design with its loose links cut apart in place, as 1.6.0 made it — last, only when neither the pin
        # design that lays them apart nor the Loose parts design gives a printable Jointed design (B-14)
        g5c = (JOINTED_INPLACE_CHAIN, [("articulate_chevron", {"joints": "pins", "loose_in_place": True,
                                                                "join_hooked": False})])
        chains = [g4b, g4, g5, g5f, g5c] if intent == "solid" else [g5, g5f, g5c, g4b, g4]
        # (no "own pattern" variant: on the manta F2 turned its 8 gill slits into 2–4, still below the opening width,
        # and that variant displaced the plain options in the ranking — exactly these two are asked for; and no trim
        # chain either, v1.1: two outputs)
        # v1.2 B2 (COMMON rule: "Articulated STLs get exactly two outputs, Jointed and Solid body, every time"): no
        # support-only last resort any more — a half that cannot be made is returned as a "not offered" entry
        # (`Candidates.not_offered`) that says why
        del mode
        return chains
    one_body = info.bodies < 2
    if intent == "solid":
        chains = [("Solid support only", [("widen_below", {"mode": "solid"})]),
                  ("Solid support", pre2d("utilization") + [("widen_below", {"mode": "solid"})]),
                  (f"Solid support, steeper ({steep:g}°)",
                   pre2d("utilization") + [("widen_below", {"mode": "solid", "angle_deg": steep})])]
        chains.append(("Finer pattern, solid support", pre2d("fine") + [("widen_below", {"mode": "solid"})]))
        if g3:                                         # a truss: G3 merges the braces into solid legs (B4, "solid")
            chains.insert(1, ("Solid legs, solid support", g3 + [("widen_below", {"mode": "solid"})]))
    else:
        chains = [("Hollow support only", g3 + [("widen_below", {"mode": "shell"})]),
                  ("Hollow support (keeps the look)", pre2d("fine") + g3 + [("widen_below", {"mode": "shell"})]),
                  ("Solid support", pre2d("fine") + g3 + [("widen_below", {"mode": "solid"})]),
                  # the 55° of 300-LFP is [ASSUMED]: a steeper support is a real alternative even when the solid and
                  # the hollow support are the same shape (a small part has no room for a cavity)
                  (f"Hollow support, steeper ({steep:g}°)",
                   g3 + [("widen_below", {"mode": "shell", "angle_deg": steep})])]
        chains.append(("Bolder pattern, hollow support",
                       pre2d("utilization") + g3 + [("widen_below", {"mode": "shell"})]))
        if three_d and one_body:                       # a fallback (FALLBACK_OPS); separate bodies are never fused
            # its own support pass keeps the openings (Benchy's door) but may leave a layer; with G1 after it, it
            # prints but G1 fills the door — both offered, the ranking and its warnings tell them apart
            chains.append(("Low-poly body", [("lowpoly_rigid", {})]))
            chains.append(("Low-poly body + hollow support", [("lowpoly_rigid", {}), ("widen_below", {"mode": "shell"})]))
    if three_d and STRUT_OP in ops:
        # v1.6 (2026-11-10; nothing may lose a 1.5 capability): one more way to hold
        # a ceiling — angled drop struts, each ending in a cone — tried last, so every chain before it runs as in 1.5,
        # and offered BESIDE the designs the others give (`_pick_keeping_socket`), never in place of one
        chains.append((STRUT_CHAIN, [(STRUT_OP, {})]))
    if allow_removal and three_d:
        chains.append(("Trimmed to what can be built", [("trim_unsupported", {"allow_removal": True})]))
    return chains


def _release_memory() -> None:
    """Hand freed memory back to the system between candidates: Python's cycles collected, glibc's free heap trimmed
    (it keeps what one candidate freed, and the next one's peak came on top: the Eiffel, solid then preserve in one
    process, crossed 2.3 GB).  A no-op where malloc_trim does not exist."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _fingerprint(st: SectionStack) -> tuple:
    """A cheap identity for a design that was dropped (its stack is gone): layer count, pillars, areas to 0.01 µm²."""
    return (st.n_layers, len(st.pillars or []),
            tuple(round(float(s.area) * 1e8) if s is not None else 0 for s in st.sections))


def _prefix_key(chain: list, j: int) -> tuple:
    return tuple((name, tuple(sorted(opts.items()))) for name, opts in chain[:j])


def _prune_cache(cache: dict, remaining: list) -> None:
    """Keep only the chain prefixes a remaining chain starts with (each cached stack holds a whole design: the Eiffel's
    intermediate designs were a large share of its memory) — v1.6.0: and every prefix a remaining chain can reach when
    some of its operators change nothing (`_run_chain`'s reuse: the operators that did change the design, in order)."""
    need = set()
    for c in remaining:
        for j in range(1, len(c) + 1):
            need.add(_prefix_key(c, j))
            head = list(range(j - 1))
            if len(head) > 8:                          # (never on a real chain: at most a few operators)
                continue
            for mask in range(1 << len(head)):         # the subsequences that end in operator j
                sub = [c[i] for b, i in enumerate(head) if mask >> b & 1] + [c[j - 1]]
                need.add(_prefix_key(sub, len(sub)))
    for k in [k for k in cache if k not in need]:
        del cache[k]


def _run_chain(stack: SectionStack, profile, intent: str, chain: list, ops: dict, cancel: _Cancel,
               cache: dict, env: Optional[dict] = None, guarded: Optional[dict] = None,
               exempt: Sequence[str] = GUARD_EXEMPT) -> tuple[SectionStack, list[OpReport], list[str]]:
    """Apply a chain; a missing / failing / no-op operator is skipped with a note, and so is one whose output deletes
    a design element (`lost_elements`) or sticks out of the original's front / side view (`sticks_out`, against
    `env`).  `cache` memoises chain prefixes.  `guarded` (v1.1) remembers an operator the silhouette guard rejected
    on the ORIGINAL: later chains skip it at once (G3 on Benchy: 23–50 s per chain, rejected every time — on a run
    whose every candidate now also pays for its repair)."""
    reports: list[OpReport] = []
    notes: list[str] = []
    cur = stack
    done: list = []                                    # v1.6.0: the operators that changed the design, in order
    for j, (name, opts) in enumerate(chain):
        cancel.check()
        key = _prefix_key(chain, j + 1)                        # every chain starts from the same original
        if key in cache:
            cur, rep = cache[key]
            if rep is not None:
                reports.append(rep)
                done.append((name, opts))
            continue
        # v1.6.0 (the 1.5-regression gate): when the operators before this one changed nothing, this operator meets
        # the design another chain already gave it — its result is reused, not computed again (the sand-dune pot at
        # 500 µm: "keeps the look" re-ran the 40 s hollow support of "Hollow support only" and gave the same design)
        ekey = _prefix_key(done + [(name, opts)], len(done) + 1)
        if ekey != key and ekey in cache:
            new_e, rep_e = cache[ekey]
            if rep_e is not None:
                cur = new_e
                reports.append(rep_e)
                done.append((name, opts))
                cache[key] = (cur, rep_e)
            else:
                cache[key] = (cur, None)
            continue
        if guarded is not None and name in guarded:
            notes.append(f"{name} would {guarded[name]} — not used (the design's look is kept; as on the original)")
            cache[key] = (cur, None)
            continue
        fn = ops.get(name)
        if fn is None:
            notes.append(f"{name} is not available in this build — skipped")
            cache[key] = (cur, None)
            continue
        opts0 = opts                                   # (the chain's own options: the cache's key)
        if name == "widen_below" and "keep_openings" not in opts:
            opts = {**opts, "keep_openings": True}   # v1.1 F1: every support of a chain keeps the see-through openings
        from ..workmeter import count_geoms
        count_geoms("op_vertices", cur.sections)       # the optimizer's work meter: the design an operator works on
        try:
            new, rep = fn(cur, profile, intent=intent, cancel=cancel, **opts)
        except Exception as exc:
            from ..progress import Cancelled
            if isinstance(exc, Cancelled):
                raise
            notes.append(f"{name} could not run on this design ({exc.__class__.__name__}: {exc}) — skipped")
            log.warning("optimize: %s failed: %s", name, exc, exc_info=True)
            cache[key] = (cur, None)
            continue
        if not _changed(cur, new, rep):
            # v1.6.0: the operator's own reason when it gives one, not its code name
            why = (getattr(rep, "summary", "") or "").strip() if rep is not None else ""
            if not why.lower().startswith(("nothing", "no ")):     # only a summary that says why nothing changed
                why = ""
            left = next((d for d in (getattr(rep, "details", None) or []) if str(d).startswith("Left as it was")), "")
            notes.append((why + (f" ({left})" if left else "")) if why else f"{name}: nothing to change on this design")
            cache[key] = (cur, None)
            continue
        lost = lost_elements(cur, new, name, profile)
        if lost:
            notes.append(f"{name} would {lost} — not used (no design element may be deleted)")
            log.info("optimize: %s rejected: it would %s", name, lost)
            cache[key] = (cur, None)
            continue
        out = sticks_out(env, new, cur)
        if out and name in exempt and (str((rep.params or {}).get("joints") or "").startswith("pins")
                                       or (rep.params or {}).get("loose_only")):
            notes.append(f"{name}: the parts {out} (they print apart, beside where they sit in the model)")
        elif out and name in exempt:
            notes.append(f"{name}: the joint roofs {out.replace('stick out', 'rise out')} (a chevron arch must roof "
                         "over the part it captures)")
        elif out:
            notes.append(f"{name} would {out} — not used (the design's look is kept)")
            log.info("optimize: %s rejected: it would %s", name, out)
            if guarded is not None and cur is stack:
                guarded[name] = out
            cache[key] = (cur, None)
            continue
        cache[key] = (new, rep)
        cur = new
        reports.append(rep)
        done.append((name, opts0))
    return cur, reports, notes


def _fmt_params(params: dict) -> str:
    return ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in (params or {}).items()
                     if v is not None and not isinstance(v, (dict, list)))


def optimized_line(stack: SectionStack, intent: str, reports: Optional[list] = None) -> str:
    """The provenance header line: "optimized: op(k=v, …) -> op(…) | intent … | from <source> x<scale>" — from the
    candidate's OpReports when given, else from ``stack.meta["ops"]`` (dicts {op, params} or plain strings)."""
    meta = stack.meta or {}
    if reports:
        ops = [f"{r.op}({_fmt_params(r.params)})" for r in reports]
    else:
        ops = []
        for o in meta.get("ops", []) or []:
            if isinstance(o, dict):
                ops.append(f"{o.get('op')}({_fmt_params(o.get('params') or {})})")
            else:
                ops.append(str(o))
    src = meta.get("source") or "the design"
    sc = meta.get("scale")
    zs = meta.get("z_scale")                           # v1.3: the height scaled separately (a box)
    return (f"optimized: {' -> '.join(ops) if ops else 'no change'} | intent {intent} "
            f"({INTENT_LABELS.get(intent, intent)}) | from {src}" + (f" x{float(sc):.6g}" if sc else "")
            + (f" (z x{float(zs):.6g})" if zs else "")
            + " | the source file is unchanged (ajslice v1.0 optimizer)")


#: a G1 support that adds less than this share of the design's volume is a touch-up, left out of the candidate's
#: name (it is still listed in "What changed") — the flat coasters got "+ solid support" for +0.01 % (v1.0)
MINOR_SUPPORT_RATIO = 0.01


#: v1.5 (S3, honest labels): a Preserve-design candidate that keeps fewer than this share of the original's openings is
#: not called "Preserve design" — what is rejected (`lost_elements`: every opening gone) does not change [ASSUMED]
PRESERVE_OPENINGS_SHARE = 0.5
#: the openings counted (`Metrics.elements` keys): through the top, from the front and the side, and the bores
OPENING_KEYS = ("holes_top", "openings_front", "openings_side", "bores")
#: the label such a candidate gets instead
SIMPLIFIED_LABEL = "Simplified design"


def openings_kept(c) -> Optional[tuple[int, int]]:
    """(kept, the original's) openings of a candidate (`Metrics.elements`: (original, candidate) per kind of
    `OPENING_KEYS`; more of a kind than the original counts as all kept); None when the original has none or they
    were not counted."""
    el = getattr(getattr(c, "metrics", None), "elements", None) or {}
    orig = kept = 0
    for k in OPENING_KEYS:
        v = el.get(k)
        if not isinstance(v, (tuple, list)) or len(v) != 2:
            continue
        try:
            o, n = int(v[0] or 0), int(v[1] or 0)
        except (TypeError, ValueError):
            continue
        orig += o
        kept += min(n, o)
    return (kept, orig) if orig > 0 else None


def intent_label(c) -> tuple[str, str]:
    """(label, tooltip) of a candidate's intent as the app shows it: `INTENT_LABELS`, except that a Preserve-design
    candidate keeping fewer than `PRESERVE_OPENINGS_SHARE` of the original's openings is a `SIMPLIFIED_LABEL` (the
    coasters' 60 → 1 was still called "Preserve design"); the tooltip then says how many it keeps."""
    intent = str(getattr(c, "intent", "") or "")
    lab = INTENT_LABELS.get(intent, "")
    if intent != "preserve":
        return lab, ""
    ko = openings_kept(c)
    if ko is not None and ko[0] < PRESERVE_OPENINGS_SHARE * ko[1]:
        return SIMPLIFIED_LABEL, (f"Preserve design was asked; this design keeps {ko[0]:,} of the original's "
                                  f"{ko[1]:,} openings — under half.")
    return lab, ""


def candidate_name(reps: list, profile, *, kept_openings: Optional[int] = None) -> str:
    """A plain name from what the operators actually changed, e.g. "Fewer, larger cells + solid support".
    `kept_openings` (v1.1 F1): how many of a free-form pattern's openings the finished candidate still has — the name
    never claims openings it does not keep ("wider gaps" is left out when it keeps none)."""
    crit = float(profile.critical_angle_deg)
    bits = []
    quiet = []                                         # what changed but is left out of a name that has other words
    for r in reps:
        p = r.params or {}
        if r.op in ("repair",) + KEEP_OPS:              # v1.1: in "What changed", not in the name (the repair only adds
            quiet.append(r)                            # what the slice still needed; an opened bore keeps the look)
            continue
        if r.op == "widen_below":
            ratio = p.get("added_ratio")
            if ratio is not None and float(ratio) < MINOR_SUPPORT_RATIO and len(reps) > 1:
                quiet.append(r)           # a touch-up (< 1 % of the volume): in "What changed", not in the name
                continue
            ang = float(p.get("angle_deg", crit))
            if p.get("built") == "wall":               # v1.6: a wall under the overhang, said as such
                bits.append("wall under the overhang" + (f", rising at {ang:g}°" if abs(ang - crit) > 1e-9 else ""))
                continue
            bits.append(("hollow support" if p.get("mode") == "shell" else "solid support")
                        + (f" at {ang:g}°" if abs(ang - crit) > 1e-9 else ""))
        elif r.op == "lattice_coarsen":
            if p.get("kind") == "art":                 # a free-form pattern keeps its openings: their gaps open up
                ha = p.get("holes_after")
                if kept_openings is not None:
                    ha = min(int(ha), int(kept_openings)) if ha is not None else int(kept_openings)
                    if ha <= 0:
                        continue                       # none of them is still open: no claim (v1.1 F1)
                bits.append("wider gaps" + (f" ({int(ha)} opening{'s' if int(ha) != 1 else ''})"
                                            if ha is not None else ""))
            else:
                bits.append("more, smaller cells" if p.get("variant") == "fine" else "fewer, larger cells")
        else:
            if r.op == STRUT_OP:                       # v1.6
                bits.append("upright struts" if float(p.get("lean_deg", 0.0) or 0.0) >= 89.0 else "angled struts")
                continue
            bits.append({"contour_harmonics": "fewer, larger scallops", "thicken_strokes": "thicker strokes",
                         "abstract_members": "solid legs",
                         "lowpoly_rigid": "solid body (bridged)" if p.get("mode") == "bridge" else "low-poly body",
                         "articulate_chevron": ("pin joints, loose parts cut in place" if p.get("loose_in_place")
                                                else "pin joints") if str(p.get("joints") or "").startswith("pins")
                         else "loose parts" if p.get("loose_only") else "chevron joints",
                         "trim_unsupported": "trimmed to what can be built"}.get(r.op)
                        or _network_name_bit(r.op))
    if not bits:                                       # v1.1 fix round 2 (F4): never "No change" for a
        bits = quiet_name_bits(quiet)                  # changed design — then the quiet changes name it
    out = " + ".join(bits) if bits else "no change"
    return out[:1].upper() + out[1:]


def _network_name_bit(op: str) -> str:
    """1.9 (rows D1d, D1b, D1g): a thin-bar network's design in plain words (`networks.NAME_BITS`)."""
    from .networks import NAME_BITS
    return NAME_BITS.get(op, op)


def quiet_name_bits(reps: list) -> list[str]:
    """The name of a design changed only by what a name usually leaves out (v1.1 fix round 2, F4): an opened bore
    ("bore opened", "2 bores opened") and the support a touch-up or the repair added ("support") — e.g. Benchy's
    chimney: "Bore opened + support"."""
    bits: list[str] = []
    support = False
    for r in reps:
        p = r.params or {}
        if r.op == "widen_bores":
            n = int(p.get("bores") or 1)
            if not any(b.startswith(("bore", f"{n} bores")) for b in bits):
                bits.append("bore opened" if n == 1 else f"{n} bores opened")
        elif r.op == "widen_holes":                    # v1.1 fix round 3 (E1)
            n = int(p.get("holes") or 1)
            bits.append("hole opened" if n == 1 else f"{n} holes opened")
        elif r.op == "support_spaces":
            if p.get("column"):                        # the column version of a clear socket
                n = int(p.get("sockets") or 1)
                bits.append("socket on a column" if n == 1 else f"{n} sockets on columns")
                continue
            nc = int(p.get("sockets_clear") or 0)
            ns = int(p.get("sockets_column") or 0)
            n = int(p.get("spaces") or 1) - nc - ns
            if nc:
                bits.append("socket kept clear" if nc == 1 else f"{nc} sockets kept clear")
            if ns:
                bits.append("socket on a column" if ns == 1 else f"{ns} sockets on columns")
            if n > 0:
                # v1.1 F9 (10): the room has one name everywhere ("Room under a roof" on the pane)
                bits.append("room kept open" if n == 1 else f"{n} rooms kept open")
        elif r.op == "point_hollows":                  # 1.8 (E6 stage B): a hollow kept with a pointed top
            nc, na = int(p.get("cut") or 0), int(p.get("add") or 0)
            if nc:
                bits.append("hollow kept, pointed top cut above" if nc == 1
                            else f"{nc} hollows kept, pointed tops cut above")
            if na:
                bits.append("hollow kept, pointed ceiling added inside" if na == 1
                            else f"{na} hollows kept, pointed ceilings added inside")
        elif r.op == "widen_below" or (r.op == "repair" and float(getattr(r, "added_mm3", 0.0) or 0.0) > 0):
            support = True
    if support:
        bits.append("support")
    return bits


#: v1.1 fix round 3 (E1): the element redesign every chain starts from (`openings.redesign`) — in "What changed", in
#: a name only when nothing else names the candidate
KEEP_OPS = ("widen_bores", "widen_holes", "support_spaces", "point_hollows")   # (1.8 E6: point_hollows)
#: v1.6: the angled-strut operator, its chain, and the meta key of its design (`optimize.strut_support`)
STRUT_OP = "strut_support"
STRUT_CHAIN = "Struts under the roof"      # v1.6.0 (UI review UI-10): the family; a design is "Upright / Angled struts"
STRUT_META = "strut_support"


def is_strut_design(c) -> bool:
    """v1.6: the design of the Angled struts chain (offered beside the others, never in place of one)."""
    st = getattr(c, "stack", None)
    return bool(((getattr(st, "meta", None) or {}).get(STRUT_META)))
#: the chain of the element redesign alone (no operator after it)
REDESIGN_CHAIN = "Element redesign"
#: beside a socket kept clear, the same redesign with a column in it
SOCKET_COLUMN_CHAIN = "Element redesign, a column in the socket"


class _BaseOnly(Exception):
    """(internal) the element redesign alone fails on more layers than a local repair works on."""


class _HeldBack(Exception):
    """(internal) a chain held back: its design already closes an element the gate keeps (`_optimize`)."""


class _Restart(Exception):
    """(internal) a first pass that held chains back must show its answer after all: it is run again, nothing held."""


def _retiled_kinds(reps) -> tuple:
    """The kinds `elements.judge` leaves out for a chain's reports (a pattern operator re-tiled the holes; 1.9: a
    thin-bar network's design re-tiles its own holes, `networks.skip_kinds`)."""
    from .networks import skip_kinds as _net_kinds
    net = _net_kinds(reps)
    if net:
        return net
    return ("hole",) if any(r.op == "lattice_coarsen" and (r.params or {}).get("kind") != "art" for r in reps) else ()
#: the element redesign of the last design and profile (`openings.redesign`: one slice), for the other intent
_KEEP_CACHE: dict = {}
#: the slicer's view of the original's layers, from its diagnosis slice to the redesign (then dropped)
_VIEWS0: dict = {}
#: operators run on a ONE-body design only when no support candidate prints yet (G4 rebuilds the whole surface: minutes
#: per run — 22 min of the mushroom's 'preserve' run on shared CPUs, and its result ranked below the supports); with
#: two or more bodies G4 always runs (it fuses linked bodies: manta, option a)
FALLBACK_OPS = ("lowpoly_rigid",)
#: a chain built around one of these is dropped when it did not apply (rejected, failed, or no change): the manta's
#: "chevron joints" chain otherwise came out as a support alone (FAIL 106) when G5 was not used
KEY_OPS = ("lowpoly_rigid", "articulate_chevron")
#: the chain name of a linked design's support-only fallback: it runs only when no other chain gave a candidate
LAST_RESORT = "Support only (fallback)"
#: v1.2 B2: the articulated Solid body chains — the links bridged first; the low-poly remake only when the bridged one
#: gave no candidate
SOLID_BRIDGE_CHAIN = "Solid body (bridged)"
SOLID_FALLBACK_CHAIN = "Low-poly body"
#: v1.3: the Jointed half's fallback chain — G5 with every link loose parts — when the joints give no design
JOINTED_FALLBACK_CHAIN = "Loose parts"
#: v1.3.1: the Jointed chain's name (1.0–1.3: "Chevron joints")
JOINTED_PINS_CHAIN = "Pin joints"
#: the pin chain's fallback: its loose links cut apart in place (1.6.0's way) when laying them apart does not print
JOINTED_INPLACE_CHAIN = "Pin joints, loose parts cut in place"
#: the first chain, and the design's name, of linked bodies the original holds none of (`BodyInfo.separate`): every
#: part whole — where it is, else laid apart on the plate
SEPARATE_CHAIN = "Separate parts"
#: the last fallbacks of `SEPARATE_CHAIN`, tried only when it gives no design: 1.6's cut in place (B-14), then the cut
#: in place only where it leaves no overhang (else laid apart)
SEPARATE_CUT_CHAIN = "Separate parts, cut in place"
SEPARATE_FALLBACK_CHAIN = "Separate parts, cut in place where it leaves no overhang"
#: whether a Separate parts design may still cut a part in place when laying it apart gives no design.  Off: loose
#: parts and designs such as the manta may be split and spread a bit more, when the STL has distinct gaps between
#: separate bodies.  A Separate parts
#: model is an STL of distinct bodies: they are spread, never cut; one that cannot be laid apart gets no design and
#: says why.  True brings back 1.6's cut as the last fallback (B-14) [VERIFY: maintainer — the reading of "split and spread"]
SEPARATE_CUT_LAST = False
#: the operators that STATE the new count of what they coarsen (F1 scallops, F2 cells): their changes to holes,
#: openings and symmetry are a stated factor, not a loss (docs/V10_QA_REPORT.md M4, the blind element test)
STATING_OPS = ("contour_harmonics", "lattice_coarsen")
#: "preserve": a candidate that loses an opening, a hole, its symmetry or a detail in print counts this many FAIL
#: layers worse — it ranks below one that keeps them when that one is within 2 FAIL layers
LOSS_PENALTY = 2.5
#: an optimize run (one intent) aims at this many seconds (v1.1: not counting the repairs): once over it, no new chain
#: starts if a candidate is in hand;
#: one chain may take CHAIN_BUDGET_S and the process MEM_BUDGET_MB, or that chain is stopped and the others go on (the
#: manta, the Eiffel and FlyinProp ran 10–19 min and 2–4.9 GB)
TIME_BUDGET_S = 180.0
#: v1.1: at most this much of the repairs' time is left out of the run's aim (a run then aims at ≤ 2 × TIME_BUDGET_S)
REPAIR_TIME_CREDIT_S = 180.0
#: v1.6.0 (2026-11-12; nothing may revert a function of 1.5): at most this
#: much of the scoring's time (the volume match on the voxel grid, the deviation) is left out of the run's aim too.  The
#: 1.5-regression gate: on the sand-dune pot 1.6 spent its 180 s on one design (scoring 113 s, the new slender-ledge
#: walls 29 s) and never tried the 45° hollow support 1.5 offered (×1.60 against ×3.38); on Benchy the 1.5 route
#: offered one design where 1.5 offered two.  A run then aims at ≤ TIME_BUDGET_S + both credits (ours).
SCORE_TIME_CREDIT_S = 180.0
CHAIN_BUDGET_S = 240.0                   # since 2026-11-04 (was 180)
#: v1.1 F1: the two articulated chains (Jointed, Solid body) get their own time budget [ASSUMED] —
#: both options are offered; the manta's Jointed output at 300-LFP took 267 s of CPU (a blind test, a
#: scratch run) and was dropped at 180 s.  The optimizer runs in its own process (`worker.py`), so the app's safety no
#: longer rests on this watchdog; the memory budget is unchanged
ARTICULATED_CHAIN_BUDGET_S = 600.0
#: `optimize(chain_budget_s=…)`: the default — CHAIN_BUDGET_S per chain, ARTICULATED_CHAIN_BUDGET_S for the two
#: articulated chains; a number overrides every chain's time budget, None removes the time limit (the GUI's "Run it
#: without the time limit"); the memory budget always holds
CHAIN_BUDGET_AUTO = "auto"
MEM_BUDGET_MB = 1300.0
#: two candidates with the same FAIL layers and at least this volume IoU between them are one design (three
#: manta candidates at IoU 0.9987 with the same 106 FAIL layers)
SAME_DESIGN_IOU = 0.995


def _key_op(c: Candidate) -> Optional[str]:
    """The articulated output a candidate is (G4 "lowpoly_rigid" | G5 "articulate_chevron"), None otherwise."""
    return next((r.op for r in c.ops if r.op in KEY_OPS), None)


def merges_bodies(c: Candidate) -> bool:
    """True when the original had two or more bodies and the candidate has fewer (fused)."""
    m = c.metrics
    b = (m.elements or {}).get("bodies") if m is not None else None
    if not b or len(b) != 2 or b[0] is None or b[1] is None:
        return False
    return int(b[0]) >= 2 and int(b[1]) < int(b[0])


#: the plain word for an element kind of `elements.judge` (element_losses' kinds)
_ELEMENT_KIND = {"front": "openings", "side": "openings", "hole": "holes", "bore": "bores"}


def element_losses(c: Candidate) -> list[tuple[str, str]]:
    """[(kind, plain sentence)] for every design element `c` loses against the original (v1.1 F1 per element):
    "bodies" joined; "openings" (front / side see-through openings), "holes" and "bores" closed in the candidate's
    own slice while the original's own slice prints them (`elements.judge`, kept in ``stack.meta["elements_judged"]``
    by `optimize`); "symmetry" lost.  A stating operator (F1 scallops, F2 cells) covers only what it states — the
    scallop count, the cells of its pattern and with them the symmetry — never the front / side openings or the bores.
    Without a judgement (a candidate built outside `optimize`) the element counts decide, kind by kind."""
    m = c.metrics
    el = (m.elements or {}) if m is not None else {}

    def pair(k: str):
        v = el.get(k)
        if not v or len(v) != 2 or v[0] is None or v[1] is None:
            return None, None
        return int(v[0]), int(v[1])
    out: list[tuple[str, str]] = []
    # v1.6.0 (the bodies detected are the bodies made, unless fused together): an offered Jointed design never fuses a link (`jointed_fused_links`, the gate
    # in `optimize`), so the element count's merge (its loose parts as they sit together) is not said as a loss
    if merges_bodies(c) and not (_kind_of(c) == "jointed" and not jointed_fused_links(c)):
        b0, b1 = pair("bodies")
        out.append(("bodies", f"joins {b0} bodies into {b1}"))
    stating = bool({r.op for r in c.ops} & set(STATING_OPS))
    judged = (c.stack.meta or {}).get("elements_judged") if c.stack is not None else None
    if judged is not None:
        for j in judged:
            if j.get("status") == "lost":
                out.append((_ELEMENT_KIND.get(j.get("kind"), "holes"), str(j.get("text"))))
    else:
        for key, word in (("openings_front", "front openings"), ("openings_side", "side openings"),
                          ("bores", "bores")):
            a, b = pair(key)
            if a and b is not None and b < a:
                out.append(("bores" if key == "bores" else "openings", f"closes {a - b} of {a} {word}"))
        if not stating:
            t0, t1 = pair("holes_top")
            h0, h1 = pair("holes")
            if t0 and t1 is not None and t1 < t0:
                out.append(("openings", f"closes {t0 - t1} of {t0} openings"))
            elif h0 and h1 is not None and h1 < h0:
                out.append(("holes", f"fills {h0 - h1} of {h0} holes"))
    if not stating:
        s0, s1 = pair("symmetry")
        if s0 and s0 >= 3 and s1 is not None and s1 < s0:
            out.append(("symmetry", f"loses its {s0}-fold symmetry" + (f" ({s1}-fold now)" if s1 > 1 else "")))
    return out


def _detail_lost(c: Candidate) -> bool:
    return bool((c.stack.meta or {}).get("detail_lost"))


def _rank_key(c: Candidate):
    """The ranking.  "solid": printable first (0 FAIL layers, then fewer), then elements kept, volume
    IoU, silhouette IoU, print time — fusing the links into one printable body beats a support that cannot build
    between them.  "preserve": bodies kept first (articulation is a design element: a candidate that joins bodies never
    ranks above one that keeps them), then FAIL layers with LOSS_PENALTY for an opening, hole, symmetry or detail lost
    in print, then the same scores.  v1.6 (the deviation first): the scores start with how
    close what the candidate PRINTS lies to the original's skin (`metrics.deviation_rank`: the as-printed match, ties
    within `metrics.DEVIATION_TIE` go on to the volume match)."""
    from .metrics import deviation_rank, silhouette_mean
    m = c.metrics
    if m is None:
        return (True, 10 ** 6, True, True, math.inf, 10 ** 6, 1.0, 0.0, 0.0, math.inf)
    pt = float(m.print_time_s) if m.print_time_s is not None else math.inf
    losses = element_losses(c)
    n_loss = len(losses) + (1 if _detail_lost(c) else 0)
    viou, sil = -round(float(m.volume_iou), 4), -round(silhouette_mean(m), 4)
    dev = deviation_rank(m)[0]                         # v1.6: the deviation first
    fail = float(m.fail_layers)
    if c.intent == "solid":
        # v1.1 fix round 2 (F4): the Solid / max infill intent lists an articulated design's Solid body
        # (G4, links fused) before its Jointed version — its fused links are the point, never a loss that ranks it down
        solid_body = 0 if _key_op(c) == "lowpoly_rigid" else 1
        # 1.7a: a design that sets no joint ranks below any that keeps one —
        # in the same place as under "preserve", before the FAIL terms (it came after the FAIL count here, so a
        # design with no joint and 0 FAIL ranked above a Jointed one with a FAIL layer)
        return (False, 0, no_joint(c), fail > 0, fail, solid_body, n_loss, dev, viou, sil, pt)
    joins = any(k == "bodies" for k, _ in losses)
    # among candidates that join bodies, the one that keeps MORE of them apart first (the manta: chevron joints keep
    # 3 of 6 bodies, the low-poly 1 — in "preserve" the articulation is the design element)
    b = (m.elements or {}).get("bodies")
    try:
        joined = max(0, int(b[0]) - int(b[1])) if joins and b is not None else 0
    except (TypeError, ValueError, IndexError):
        joined = 0
    other = any(k != "bodies" for k, _ in losses) or _detail_lost(c)
    eff = fail + (LOSS_PENALTY if other else 0.0)
    # A socket with a column in it no longer takes a pin — the clear one first
    n_loss += sum(1 for j in ((c.stack.meta or {}).get("elements_judged") or [])
                  if j.get("socket") and j.get("status") == "supported")
    # 1.7a: a Jointed design that sets no joint (every link loose)
    # ranks below any design that keeps a joint; a design that joins bodies (the Solid body) still ranks below both
    return (joins, joined, no_joint(c), eff > 0, eff, n_loss, dev, viou, sil, pt)


def _pick_keeping_socket(out: list, n: int, **kw) -> list:
    """`_pick`, but the column version of a socket kept clear is always offered beside it
    (the column print is offered anyway), last.  v1.6 (nothing may lose a 1.5 capability):
    the Angled struts design is picked BESIDE the others — they are picked from the rest exactly as before, in the same
    order — and goes in at its rank (first when it keeps the model closer); it is left out in "preserve" when it loses
    an element while a picked design keeps them all (as `_pick` does)."""
    extra = [c for c in out if is_strut_design(c)][:1]
    # 1.9 (rows D1d, D1b, D1g): a thin-bar network's designs are offered BESIDE the others, one of each kind, in their
    # rank — the others are picked from the rest exactly as before
    from .networks import network_op as _net_op
    net: dict = {}
    for c in out:
        if _net_op(c.ops) and not is_strut_design(c):
            net.setdefault(_net_op(c.ops), c)
    rest = [c for c in out if not any(c is e for e in extra) and not any(c is e for e in net.values())]
    col = [c for c in rest if (c.stack.meta or {}).get("socket_column")]
    picked = _pick(rest, n, **kw)
    if col and not any(c is col[0] for c in picked):
        picked = (picked[:max(0, n - 1)] if len(picked) >= n else list(picked)) + [col[0]]
    if net:
        picked = list(picked)
        for e in sorted(net.values(), key=_rank_key):
            ke = _rank_key(e)
            pos = sum(1 for c in picked if not (col and c is col[0]) and _rank_key(c) <= ke)
            picked.insert(pos, e)
    if extra:
        e = extra[0]
        if not (e.intent != "solid" and not kw.get("articulated") and not keeps_everything(e)
                and any(keeps_everything(c) and c.metrics is not None and c.metrics.fail_layers == 0
                        for c in picked)):
            # in its rank among the others, whose order stays as it was (the socket's column version still last)
            ke = _rank_key(e)
            pos = sum(1 for c in picked if not (col and c is col[0]) and _rank_key(c) <= ke)
            picked = list(picked)
            picked.insert(pos, e)
    return picked


def keeps_everything(c: Candidate) -> bool:
    return not element_losses(c) and not _detail_lost(c)


def lattice_variant(c: Candidate) -> Optional[str]:
    """The lattice_coarsen variant a candidate used ("utilization" | "fine"), None when F2 did not change it."""
    for r in c.ops:
        if r.op == "lattice_coarsen":
            if (r.params or {}).get("kind") == "art":   # free-form art: both variants only open its gaps — no cell
                return None                            # choice to offer twice (Benchy's "(2)" pairs)
            return str(r.params.get("variant") or "") or None
    return None


def _pick(ranked: list[Candidate], n: int, *, articulated: bool = False) -> list[Candidate]:
    """The best `n` in rank order — but when the lattice operator changed the design, the best candidate of EACH
    variant is kept (both fewer unit cells with a higher thickness, and smaller unit cells, more of them).  In
    "preserve", a candidate that loses an element is shown only when no candidate that keeps them all prints — except
    on an articulated design, whose two outputs (the solid body joins the links by design) are always both offered."""
    if ranked and ranked[0].intent != "solid" and not articulated and any(
            keeps_everything(c) and c.metrics is not None and c.metrics.fail_layers == 0 for c in ranked):
        ranked = [c for c in ranked if keeps_everything(c)]
    keep: list[Candidate] = []
    seen: set = set()
    for c in ranked:
        v = lattice_variant(c)
        if v is not None and v not in seen:
            seen.add(v)
            keep.append(c)
    for c in ranked:
        if len(keep) >= max(n, len(seen)):
            break
        if c not in keep:
            keep.append(c)
    return sorted(keep, key=lambda c: ranked.index(c))[:max(n, len(seen))]


def _stack_iou(a: SectionStack, b: SectionStack) -> float:
    """Volume IoU of two stacks on the same layers (exact, per layer; pillar drops included)."""
    import shapely
    from .stack import layer_geometry
    inter = union = 0.0
    for k in range(min(a.n_layers, b.n_layers)):
        x, y = layer_geometry(a, k), layer_geometry(b, k)
        x = x if x is not None else shapely.Polygon()
        y = y if y is not None else shapely.Polygon()
        if x.is_empty and y.is_empty:
            continue
        i = float(shapely.intersection(x, y).area) if not (x.is_empty or y.is_empty) else 0.0
        inter += i
        union += float(x.area) + float(y.area) - i
    return inter / union if union > 0 else 1.0


def _near_same(a: Candidate, b: Candidate) -> bool:
    """Same FAIL layers and ≥ SAME_DESIGN_IOU volume IoU between them (pre-filtered on their scores)."""
    ma, mb = a.metrics, b.metrics
    if ma is None or mb is None or ma.fail_layers != mb.fail_layers or a.stack.n_layers != b.stack.n_layers:
        return False
    if abs(float(ma.volume_iou) - float(mb.volume_iou)) > 0.01 or abs(float(ma.volume_ratio) - float(mb.volume_ratio)) > 0.02:
        return False
    return _stack_iou(a.stack, b.stack) >= SAME_DESIGN_IOU


class Candidates(list):
    """optimize()'s result: the candidates, best first (a plain list), plus `diagnosis` (why the original does not print
    — its DETAIL reasons too), `original` (FAIL / WARN layers and the reasons' plain sentences), `notes` (chains
    stopped by the time / memory budget, chains whose design still failed after repair, …), and for an empty result
    `why` (one plain sentence) and `suggestions` (what would work) — so a caller can explain it (v1.1 A3)."""

    def __init__(self, items=(), *, diagnosis: Optional[Diagnosis] = None, original: Optional[dict] = None,
                 notes: Optional[list] = None, why: str = "", suggestions: Optional[list] = None,
                 skipped: Optional[list] = None) -> None:
        super().__init__(items)
        self.diagnosis = diagnosis
        self.original = original or {}
        self.notes = list(notes or [])
        #: v1.1: when empty, the plain sentence why (one sentence) and what would work
        #: (a larger size, the other intent, allowing removal) — also the first of `notes`
        self.why = why
        self.suggestions = list(suggestions or [])
        #: the same sentence as a list — the sheet reads `run.reasons` (gui.optimizer.NoCandidate)
        self.reasons = [why] if why else []
        #: v1.1 F1: every chain that did not give a candidate, as plain dicts (they pickle through the worker):
        #: {"output": "jointed" | "solid_body" | None, "chain": name, "reason": "time" | "memory" | "fails" |
        #: "elements" | "run_time" | …, "seconds": float, "budget_s": float | None, "text": the plain sentence}
        self.skipped = list(skipped or [])
        #: v1.1 F1: `why` as the command line says it (the removal option by its flag, `cli_text`)
        self.why_cli = cli_text(why)
        #: v1.1 fix round 2 (F4): the height (µm) `why` names as what could work, else None — the sheet's Try button
        self.size_um = named_height_um(why)
        #: v1.1 F1: {"intent", "candidates", "reason", "design"} — pass it as the other intent's run's `other_outcome`
        self.outcome: dict = {}
        #: v1.2 B2: True for an articulated design (its two halves, Jointed and Solid body, are always accounted for)
        self.articulated = False
        #: linked bodies the original holds none of: one design of separate parts
        self.separate = False
        #: v1.2 B2: for an articulated design, one entry per half that is NOT in the list (`not_offered_entries`):
        #: {"output", "name", "reason", "why", "time", "height_um"?} — len(self) of those halves + len(not_offered) == 2
        self.not_offered: list = []
        #: v1.3: a size probe with no printable design — the closest attempt (fewest FAIL layers), NEVER
        #: offered, written or exported: shown read-only, marked not printable (`_closest_candidate`); else None
        self.closest: Optional[Candidate] = None
        #: design routes that raised (a defect of the program, not a reason about the design), each
        #: {"route": what was tried, "why": the error in plain words} — said as a count in the app and the command line
        self.failed_routes: list = []
        #: v1.8 (E5b): when finding the model's design elements raised, the run's one sentence (no design could be
        #: checked for keeping them, so none is offered; the designs not offered named after it), else ""
        self.elements_unchecked = ""
        #: v1.8 (E5c): the designs not offered because a check of theirs could not be completed ({"chain", "check",
        #: "error"}), and whether that defect alone left the run empty (with `elements_unchecked`'s case)
        self.check_defects: list = []
        self.defects_only = False
        #: the run's work counts ({"budget", "units", "parts", "steps": per step its work and CPU s}, ours)
        self.work: dict = {}
        #: True when the user stopped the run and these are the designs scored by then (ranking not final)
        self.stopped_early = False
        #: 1.9 (D1a): True when no printable design kept every element and these designs print but lose some — each
        #: names them (``stack.meta["elements_lost"]``, `lost_lines`)
        self.lost_offered = False
        #: 1.9 (row D1d): the thin-bar network found in the model (`networks.BarNetwork.as_dict`), {} when none
        self.network: dict = {}


def _rss_mb() -> float:
    """This process's resident memory (MB): /proc (Linux), psutil when installed, GetProcessMemoryInfo (Windows); 0 when
    none of them answers (the memory guard is then off)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    try:
        import psutil
        return float(psutil.Process().memory_info().rss) / 2 ** 20
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize) / 2 ** 20
    except Exception:
        pass
    return 0.0


class _Budget(_Cancel):
    """The cancel a chain's operators and slice see: the user's cancel, plus the chain's time and memory budget.
    When the budget is spent it reports cancelled, and `why` says which.  An operator that polls rarely (G4 / G5
    on FlyinProp: 268 s on a 180 s budget, 2.2 GB) is stopped by a watchdog thread that raises `Cancelled` in the
    optimizer's thread at its next Python step (CPython's async exception); `close()` ends the watch and settles a
    pending stop, so a stop never lands after the chain."""

    WATCH_S = 0.5

    def __init__(self, user: _Cancel, seconds: Optional[float], mem_mb: float) -> None:
        import threading
        import time
        super().__init__(user)
        self.user, self.mem_mb = user, float(mem_mb)
        #: None = no time limit (v1.1 F1: "Run it without the time limit"); the memory budget still holds
        self.seconds = None if seconds is None else float(seconds)
        #: v1.1 F1: the budget counts this process's CPU time [ASSUMED] (`time.process_time`, every thread): on a busy
        #: machine a chain is no longer stopped for the time other programs took (the shared 2-CPU build box ran at a
        #: load of 5–7 while a blind test's 180 s stopped Benchy's chains; the manta's Jointed output needs ≈ 270 s of
        #: CPU, ours) — on an idle laptop it is the same as the wall clock
        #: under optimize(budget="work") the clock is the run's work meter (`workmeter.work_seconds`, the
        #: same on every machine) and the watchdog thread looks at the memory only — the work is judged where the run
        #: polls its cancel, so a stop lands at the same step on every machine
        from ..workmeter import by_work, clock
        self.by_work = by_work()
        self._clock = clock(time.process_time)
        self.t0 = self._clock()
        self.t_end = math.inf if self.seconds is None else self.t0 + self.seconds
        self.kind: Optional[str] = None              # "time" | "memory" once spent
        #: the memory budget is the chain's GROWTH over the process at its start, not the process total: the desktop
        #: app (Qt, the loaded mesh) or a long test session can sit above the budget before the chain does anything —
        #: an absolute limit stopped every chain there (full suite 2026-10-31: 2,769 MB > 1,300 MB, no candidate)
        self.rss0 = _rss_mb()
        self.why: Optional[str] = None
        self._lock = threading.Lock()
        self._done = False
        self._fired = False
        self._paused = False
        self._tid = threading.get_ident()
        import weakref                               # the watch holds the budget weakly: a budget nobody closed and
        threading.Thread(target=_Budget._watch_ref, args=(weakref.ref(self),),   # nobody holds any more stops its
                         daemon=True, name="optimize-budget").start()            # watch instead of firing later

    def _over(self, watch: bool = False) -> Optional[str]:
        if not (watch and self.by_work) and self._clock() > self.t_end:
            self.kind = "time"                       # (the app's "Run it without the time limit" lifts both)
            if self.by_work:
                return f"over its work budget ({self.seconds:.0f} s of work at the reference speed)"
            return f"over its time budget ({self.seconds:.0f} s of CPU)"
        rss = _rss_mb()
        if rss - self.rss0 > self.mem_mb:
            self.kind = "memory"
            return f"over the memory budget (+{rss - self.rss0:.0f} MB > {self.mem_mb:.0f} MB for this chain)"
        return None

    def elapsed(self) -> float:
        """CPU seconds this chain has taken (the budget's own clock: under budget="work", seconds of work)."""
        return self._clock() - self.t0

    @staticmethod
    def _watch_ref(ref) -> None:
        import time
        while True:
            time.sleep(_Budget.WATCH_S)
            me = ref()
            if me is None or not me._tick():
                return
            del me

    def _tick(self) -> bool:
        """One look at the budget; False when the watch is over (closed, or the stop fired)."""
        import ctypes
        from ..progress import Cancelled
        with self._lock:
            if self._done:
                return False
            if self._paused:
                return True
            if self.user.cancelled:                  # the user's stop ends the watch: the run is leaving through
                return False                         # its own stop points (a budget never fires after it)
            why = self.why or self._over(watch=True)
            if why is None:
                return True
            self.why = why
            self._fired = True
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self._tid), ctypes.py_object(Cancelled))
            return False

    def paused(self):
        """A block the budget does not watch (v1.1 G: the offer gate's slice is not the chain's own work): the CPU time
        and the memory it takes are left out of the chain's budget after it."""
        import contextlib

        @contextlib.contextmanager
        def block():
            with self._lock:
                self._paused = True
                t0, m0 = self._clock(), _rss_mb()
            try:
                yield self
            finally:
                with self._lock:
                    self.t_end += self._clock() - t0
                    self.rss0 += max(0.0, _rss_mb() - m0)
                    self._paused = False
        return block()

    def close(self, *, settle: bool = True) -> None:
        """End the watch.  A stop that fired but has not landed yet is cleared and raised here (``settle``) — inside
        the caller's try — or just cleared (``settle=False``, from the handler)."""
        import ctypes
        with self._lock:
            self._done = True
            fired = self._fired
            if fired:
                ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self._tid), None)
        if fired and settle:
            from ..progress import Cancelled
            raise Cancelled(f"stopped: {self.why}")
        if settle and self.by_work and self.why is None and self._clock() > self.t_end:
            # under budget="work" a chain whose work passed its budget after its last poll is stopped here
            # (the watchdog does this for the time budget) — at the same step on every machine
            from ..progress import Cancelled
            self.kind = "time"
            self.why = f"over its work budget ({self.seconds:.0f} s of work at the reference speed)"
            raise Cancelled(f"stopped: {self.why}")

    @property
    def cancelled(self) -> bool:
        if self.user.cancelled:
            return True
        if self.why is None:
            why = self._over()
            if why is not None:
                self.why = why
        return self.why is not None

    def check(self) -> None:
        self.user.check()
        if self.cancelled:
            from ..progress import Cancelled
            raise Cancelled(f"stopped: {self.why}")

    def __call__(self) -> bool:
        return self.cancelled

    def user_stop_of(self):
        """The user's cancel without this chain's budget (`progress.user_stop`): a stop point never judges a budget."""
        return self.user


#: the original's diagnosis, kept for the next intent on the same design and profile (the GUI and the sweep run both
#: intents: the manta's original slice is 28 s); one entry, the diagnosis only (not the slice)
_DIAG_CACHE: dict = {}


def _profile_key(profile) -> tuple:
    return tuple(getattr(profile, k, None) for k in ("preset_label", "critical_angle_deg", "layer_height_um",
                                                     "line_width_mm", "min_trace_mm", "droplet_mm"))


def _source_stack(source, profile, target_height_mm, max_width_mm, name, box_mm=None, separate_z=False):
    """(original stack, the mesh for the original's slice or None, original result or None).  v1.3: with
    ``box_mm`` the mesh is fitted into that box (`stack.prepare_source`); a stack is used as it is."""
    from .stack import prepare_source, stack_from_plan, stack_from_prepared
    if isinstance(source, SectionStack):
        return source, None, None
    plan = getattr(source, "plan", None)
    mesh = getattr(source, "mesh", None) if plan is not None else source
    if plan is not None and mesh is None:                # a SliceResult without a mesh (a generated plan)
        st = stack_from_plan(plan, name=name or plan.name)
        return st, None, None
    if mesh is None or not hasattr(mesh, "faces"):
        raise TypeError("source must be a trimesh mesh, a pipeline.SliceResult or a contracts.SectionStack")
    if box_mm is not None:
        src = prepare_source(mesh, profile, box_mm=box_mm, separate_z=separate_z)
    else:
        src = prepare_source(mesh, profile, target_height_mm=target_height_mm, max_width_mm=max_width_mm)
    md = getattr(mesh, "metadata", None) or {}
    st = stack_from_prepared(src, profile, name=name or Path(str(md.get("file_name") or "Optimized")).stem,
                             source=md.get("file_name") or (plan.source_stl if plan is not None else None))
    if md.get("file_path"):
        st.meta["source_path"] = str(md.get("file_path"))
    return st, src.mesh, None


def _with_warnings(reps: list, extra: list) -> list:
    """The reports with `extra` sentences added to the first one's warnings (a copy: reports are cached and shared)."""
    if not extra:
        return reps
    import dataclasses
    return [dataclasses.replace(reps[0], warnings=list(reps[0].warnings) + list(extra))] + list(reps[1:])


#: a chain whose own slice fails on more than this share of its layers AND more than REPAIR_MAX_FAIL_LAYERS layers is
#: not repaired locally (it is no near miss: the manta's support-only fallback, FAIL 106 of 249 — its repair would spend
#: the chain's budget) — it is dropped with that reason (ours)
REPAIR_MAX_FAIL_SHARE = 0.4
REPAIR_MAX_FAIL_LAYERS = 60


def _prints(c: Candidate) -> bool:
    """0 FAIL layers in the candidate's own slice (the v1.1 guarantee)."""
    if c.metrics is None or int(c.metrics.fail_layers) != 0:
        return False
    if c.result is not None:
        try:
            return int(c.result.layer_status_counts().get("fail", 0)) == 0
        except Exception:                              # v1.8 (E5): a status that cannot be read is not "0 FAIL"
            log.warning("optimize: the layer status of %s could not be read", getattr(c, "name", "?"), exc_info=True)
            return False
    return True


def _check_error_text(check: str, exc: BaseException) -> str:
    """v1.8 (E5): one plain sentence for a design check that raised (as `pipeline.check_error_flag` words it)."""
    from ..pipeline import check_error_flag
    return check_error_flag(check, exc).message


def _check_error_text_of(flag) -> str:
    return str(flag.message)


def _elements_unchecked_text(exc: BaseException) -> str:
    """v1.8 (E5b): the run's one sentence when finding the original's design elements raised — no design can then be
    checked for keeping them, so none is offered (E5's rule), said once for the run (the designs follow as a list)."""
    said = str(exc).splitlines()[0] if str(exc) else ""
    return ("The element check (holes, bores, rooms kept) could not be completed: finding the model's holes, bores and "
            f"rooms failed with an error ({exc.__class__.__name__}{': ' + said if said else ''}). This is a defect of "
            "the program, not a finding about the model: no design could be checked for keeping them, so none is "
            "offered.")


#: v1.8 (E5b): a design's own line when the elements could not be found (its skipped record; the run says why once)
ELEMENTS_UNCHECKED_DESIGN = ("the model's holes, bores and rooms could not be found, so it could not be checked for "
                             "keeping them (a defect of the program)")


def _check_error_of(text: str, check: Optional[str], error: Optional[str]):
    """v1.8 (E5c): a `CheckError` that carries, as facts, which check could not be completed and the error (its name
    and first line) — the run's reason is decided from these, never from the sentence."""
    from ..pipeline import CheckError
    e = CheckError(text)
    e.ajslice_check, e.ajslice_error = check, error
    return e


def _error_said(exc: BaseException) -> str:
    said = str(exc).splitlines()[0] if str(exc) else ""
    return exc.__class__.__name__ + (f": {said}" if said else "")


def _check_error_from_flag(flag):
    return _check_error_of(_check_error_text_of(flag), getattr(flag, "ajslice_check", None),
                           getattr(flag, "ajslice_error", None))


def _raise_check_error(res) -> None:
    """v1.8 (E5): a design whose slice carries a CHECK_ERROR flag (a check that raised) is a defect of the program: it
    is skipped as one (`defect`), never repaired and never offered as printable."""
    from ..pipeline import check_errors
    errs = check_errors(res) if res is not None else []
    if errs:
        raise _check_error_from_flag(errs[0])


#: v1.8 (E5c): the reasons of `skipped` records that are a budget stop of one chain (a chain's own watchdog: "time",
#: "memory", or "budget" when it named no kind) and of the run (a chain not tried: "run_time")
CHAIN_STOP_REASONS = ("time", "memory", "budget")
RUN_STOP_REASONS = ("run_time",)


def _checks_words(defects: Sequence[dict]) -> str:
    checks = list(dict.fromkeys(str(d.get("check") or "a check of the design") for d in defects))
    return _join_words(["the " + c if not c.startswith("a ") else c for c in checks])


def check_defect_sentence(defects: Sequence[dict], *, all_lost: bool) -> str:
    """v1.8 (E5c): one plain sentence for the designs not offered because a check of theirs could not be completed (a
    defect of the program): the check(s), the designs listed once, then the first error.  ``all_lost``: no design is
    offered and nothing else stopped one (then it is the run's whole reason).  Its first sentence fits the app's one
    line (≤ 100 characters for one check)."""
    if not defects:
        return ""
    names = list(dict.fromkeys(str(d.get("chain")) for d in defects))
    err = next((str(d["error"]) for d in defects if d.get("error")), "")
    checks = _checks_words(defects)
    head = checks[:1].upper() + checks[1:]
    tail = (f" The error: {err}." if err else "") + " This is not a finding about the model."
    if all_lost:
        return (f"{head} could not be completed on any design, a defect of the program, so no design is offered. Not "
                f"offered for that reason: {', '.join(names)}." + tail)
    n = len(names)
    return (f"{head} could not be completed on {_plural(n, 'design')}, a defect of the program: "
            + ("it is" if n == 1 else "they are") + f" not offered ({', '.join(names)})." + tail)


def _pillar_size_um(res, profile, height_um: float) -> Optional[float]:
    """For ANGLE / STEP FAILs left on drop columns (compact sections the slicer prints as one drop per layer): the
    height (µm, rounded up to 10) at which those sections would be PILLAR_SIZE_MARGIN × the pillar size across —
    printed as walls, where no drop-column lean rule applies (ours [ASSUMED]: scaled uniformly; Benchy's cabin posts
    beside its windows at 500 µm).  None when no such FAIL is left."""
    try:
        from shapely.geometry import Point
        from .repair import fails_of
        pmax = float(profile.pillar_max_diam_mm)
        need = []
        for f in fails_of(res):
            if f.code not in ("ANGLE", "STEP") or f.xy is None or not 0 <= f.k < len(res.plan.layers):
                continue
            pt = Point(f.xy)
            ps = [q for q in (res.plan.layers[f.k].polygons or []) if q is not None and not q.is_empty]
            if not ps:
                continue
            q = min(ps, key=lambda q: q.distance(pt))
            d = 2.0 * math.sqrt(max(float(q.area), 0.0) / math.pi)
            if 0 < d < pmax:
                need.append(PILLAR_SIZE_MARGIN * pmax / d)
        if not need:
            return None
        return float(math.ceil(height_um * max(need) / 10.0) * 10.0)
    except Exception:
        log.debug("pillar size hint failed", exc_info=True)
        return None


#: a drop column wider than this × the pillar size prints as a wall (ours [ASSUMED])
PILLAR_SIZE_MARGIN = 1.1

#: v1.1 fix round 2 (F4): what a FAIL code means, in a few plain words for the why texts (the codes stay
#: in the slice's own flags and its Why details) — (one layer, several layers)
FAIL_WORDS = {
    "SUPPORT": ("part of the shape sticks out too far over the layer below",
                "parts of the shape stick out too far over the layers below"),
    "OVERHANG": ("the surface faces down too steeply", "the surface faces down too steeply"),
    "ANGLE": ("a thin pillar leans too far", "thin pillars lean too far"),
    "STEP": ("a thin pillar steps sideways too far", "thin pillars step sideways too far"),
    "OVERLAP": ("a layer only half-overlaps the one below", "layers only half-overlap the ones below"),
    "DROPPED": ("a detail is thinner than the narrowest line", "details are thinner than the narrowest line"),
    "GAP": ("the pattern's openings close", "the pattern's openings close"),
    "CLEARANCE": ("features sit too close together", "features sit too close together"),
    "CONVERGE": ("features grow together", "features grow together"),
}


def fail_words(codes, n_layers: int = 2) -> str:
    """The FAIL codes of a slice in plain words, joined: "thin pillars lean too far and parts of the shape stick out
    too far over the layers below" (unknown codes: "a check fails")."""
    many = int(n_layers) != 1
    bits = list(dict.fromkeys(FAIL_WORDS[c][1 if many else 0] if c in FAIL_WORDS else "a check fails"
                              for c in codes))
    if not bits:
        return "a check fails"
    return bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]


def _repaired(st: SectionStack, reps: list, res, profile, intent: str, allow_removal: bool, bud, cand_name: str,
              pr, frac: float, label: str, always: bool = False, hints: Optional[list] = None,
              inside_body: bool = False, info: Optional[dict] = None):
    """(stack, reports, result, skip): a chain's design with its FAIL layers repaired (`repair.repair_until_printable`,
    inside the chain's budget), or `skip` = the plain reason it is not offered (it still fails).  `hints` (v1.1 F1)
    gets the height that would let what still fails print, when there is one (`_pillar_size_um`).  ``inside_body``
    (1.9, D1e): the repair may close a gap inside one body when the rounds that keep every gap open leave a FAIL;
    ``info`` gets the repair's own record of that (`repair.repair_until_printable`)."""
    from ..pipeline import slice_sections
    from .repair import MAX_ROUNDS, fail_layers, fails_of, ledge_layers, repair_until_printable
    bad = fail_layers(res)
    if not bad and not ledge_layers(res):              # v1.6: a ledge WARN is repaired like a FAIL
        st, reps, res = steadied(st, reps, res, profile, bud, cand_name)
        return st, reps, res, None
    if not always and len(bad) > REPAIR_MAX_FAIL_SHARE * max(1, st.n_layers) and len(bad) > REPAIR_MAX_FAIL_LAYERS:
        return st, reps, res, (f"it fails on {len(bad)} of {st.n_layers} layers, too many to repair locally "
                               f"(first at layer {bad[0]})")
    pr.emit("operators", f"{label}: repairing {len(bad)} failing layer(s)" if bad else
            f"{label}: holding its ledges (a wall under each)", frac)
    from ..progress import Cancelled
    try:
        kw_in = {"close_inside_body": True, "info": info} if inside_body else {}   # (1.9, D1e: only when asked)
        st2, rreps, res2 = repair_until_printable(
            st, profile, res, intent=intent, max_rounds=MAX_ROUNDS, cancel=bud, allow_removal=allow_removal,
            slice_fn=lambda s_: slice_sections(s_, profile, name=cand_name, cancel=bud), **kw_in)
    except Cancelled:
        raise
    except Exception as exc:                           # a geometry the repair cannot handle: the design is not
        log.warning("optimize: repair failed on %s: %s", label, exc, exc_info=True)   # offered — never a crash
        return st, reps, res, (f"it fails on {len(bad)} layer(s) and the repair could not run on it "
                               f"({exc.__class__.__name__}: {str(exc)[:120]})")
    left = fail_layers(res2)
    if left:
        what = sorted({f.code for f in fails_of(res2)})
        if hints is not None:
            h = _pillar_size_um(res2, profile, float(st.n_layers) * float(profile.layer_height_um))
            if h is not None:
                hints.append(h)
        blocked = any("would close a joint gap or an opening" in str(d) for r in rreps for d in (r.details or []))
        # v1.1 fix round 2 (F4): plain words, no flag codes ("ANGLE at layer 138–139"), in the why
        n = len(left)
        at = f"layer {left[0]}" if n == 1 else f"layers {left[0]}–{left[-1]}"
        if inside_body and info is not None and "inside_body_s" in info:
            # 1.9 (D1e): the rounds that may close a gap inside one body ran too — never "which a repair never does"
            return st, reps, res, (f"it still fails on {n} layer{'s' if n != 1 else ''} after {MAX_ROUNDS} repair "
                                   f"rounds ({fail_words(what, n)} at {at}), also with a support allowed to close a "
                                   "gap inside one body")
        return st, reps, res, (f"it still fails on {n} layer{'s' if n != 1 else ''} after {MAX_ROUNDS} repair rounds "
                               f"({fail_words(what, n)} at {at})"
                               + ("; the support there would have to close the gap to another body or an "
                                  "opening, which a repair never does" if blocked else ""))
    if rreps:
        st2.meta["intent"] = intent
        st2.meta["candidate"] = st.meta.get("candidate")
    st2, reps2, res2 = steadied(st2, list(reps) + list(rreps), res2, profile, bud, cand_name)
    return st2, reps2, res2, None


def steadied(st: SectionStack, reps: list, res, profile, cancel, cand_name: str):
    """v1.5 (B1): a design with 0 FAIL layers whose posts step in radius, each post at one radius where it fits
    (`posts.steady_posts`) — kept only when its own slice confirms it: still 0 FAIL layers and fewer columns.  The
    posts left stepped are noted (``stack.meta["posts_left"]``, said in the candidate's warnings).  Never fatal:
    (stack, reports, result) as they were otherwise."""
    from ..pipeline import slice_sections
    from .posts import steady_posts
    from .repair import fail_layers
    from ..progress import Cancelled
    import contextlib
    # like the offer gate's slice, not the chain's own work: outside its time budget, the user's cancel only
    paused = cancel.paused() if hasattr(cancel, "paused") else contextlib.nullcontext()
    user = getattr(cancel, "user", cancel)
    try:
        with paused:
            new, rep, left = steady_posts(st, profile, res)
            if rep is None:
                st.meta["posts_left"] = list(left)    # (set every time: a chain prefix's stack may be shared)
                return st, reps, res
            res2 = slice_sections(new, profile, name=cand_name, cancel=user)
        if fail_layers(res2) or len(res2.plan.columns) >= len(res.plan.columns):
            log.info("optimize: steady posts not kept (%d FAIL layers, %d → %d columns)", len(fail_layers(res2)),
                     len(res.plan.columns), len(res2.plan.columns))
            st.meta["posts_left"] = [f"{rep.params.get('steady_posts', 0)} post(s) keep their stepped drop radii: one "
                                     "radius all the way up did not print (its slice failed or still stepped)"] + left
            return st, reps, res
        new.meta["posts_left"] = list(left)
        return new, list(reps) + [rep], res2
    except Cancelled:
        raise
    except Exception:                                  # never fatal: the design as it was
        log.warning("optimize: steady posts failed on %s", cand_name, exc_info=True)
        return st, reps, res


#: v1.1 G: the reason a candidate the offer gate drops is recorded under (`Candidates.skipped`)
STL_GATE = "stl"
#: … and the repair rounds of the one cheap redesign it tries first: at most this many more slices [ASSUMED]
STL_GATE_REPAIR_ROUNDS = 2


def _layers_text(ks: Sequence[int]) -> str:
    ks = sorted(int(k) for k in ks)
    return f"layer {ks[0]}" if len(ks) == 1 else f"layers {ks[0]}–{ks[-1]}"


def stl_gate(st: SectionStack, reps: list, res, profile, *, intent: str = "preserve", allow_removal: bool = False,
             cancel=None, name: Optional[str] = None, info: Optional[dict] = None):
    """THE OFFER GATE (v1.1 G: FlyinProp's Jointed at 300-LFP was offered, then Export refused its STL
    after 23 minutes; SYNTH_truss_tower at preserve passed its own slice only because the slicer is told its struts are
    struts).  (stack, reports, result, skip) of a candidate whose own slice has 0 FAIL layers.

    It is sliced once more as its STL reopens (`stack.plain_stack`: its plain sections, no strut the slicer is told
    about — an STL cannot carry one).  No FAIL layer its own slice does not have: offered as it is.  Else ONE cheap
    redesign is tried before it is dropped: that plain design itself (its struts part of the layers' sections, as the
    STL holds them), its new FAIL layers repaired (`repair.repair_until_printable`, ≤ STL_GATE_REPAIR_ROUNDS rounds:
    more material where the reopen needs it, a joint gap or an opening never closed) — offered when it prints, as
    sections only, so its STL reopens like it.  Else ``skip``: why, in plain words, with the layers.  ``info`` gets
    {"layers": the reopen's new FAIL layers, "redesigned": bool, "seconds": CPU time} (ours).

    v1.6 (D4): the STL no longer decides what is offered — the design's own plan does
    (`plan_reopen_check`, run on the designs offered).  When neither the design nor that one redesign reopens as an STL
    without a new FAIL, the design is still offered and written WITHOUT its STL: ``info["stl_refused"]`` = why (plain
    words, the layers), kept as the design's STL verdict (``meta["stl_check"]``), which the CLI's save and the app's
    Export both read (`verified_candidate_mesh`) — no STL is tried that this gate already knows would fail.  Only a
    design that already fails in its own slice is still dropped here.  The spaces its slice kept open
    (``meta["keep_open"]``, which an offered design's meta drops) are kept for its plan (``meta["plan_keep_open"]``)."""
    import time
    from ..pipeline import slice_sections
    from . import stack as S
    from .repair import fail_layers, fails_of, repair_until_printable
    t0 = time.process_time()
    info = info if info is not None else {}
    _keep_open_for_plan(st)
    own = set(fail_layers(res))
    flat = S.plain_stack(st, profile)
    # v1.6 (2026-11-11: an optimized design's STL reopens without a FAIL): an STL cannot carry
    # which parts are support (``meta["no_strut"]``) — the reopen is judged without it, as a user's reopen is
    flat.meta.pop("no_strut", None)
    res_f = slice_sections(flat, profile, name=name, cancel=cancel)
    new = sorted(set(fail_layers(res_f)) - own)
    info.update(layers=list(new), redesigned=False, struts=len(st.pillars or []))
    if not new:
        info["seconds"] = round(time.process_time() - t0, 1)
        keep_gate_slice(st, flat, profile, fail_layers(res_f))
        return st, reps, res, None
    codes = sorted({f.code for f in fails_of(res_f) if f.k in set(new)})
    why = ("the struts hold only as printed by this app; " if st.pillars else "") + \
        f"reopened as an STL, {_layers_text(new)} would fail ({fail_words(codes, len(new))})"
    rreps, res2, left = [], None, list(new)
    try:
        if not own:                                    # (a design that already failed is never offered anyway)
            st2, rreps, res2 = repair_until_printable(
                flat, profile, res_f, intent=intent, max_rounds=STL_GATE_REPAIR_ROUNDS, cancel=cancel,
                allow_removal=allow_removal, slice_fn=lambda s_: slice_sections(_no_support_hint(s_), profile,
                                                                               name=name, cancel=cancel))
            st2.meta.pop("no_strut", None)             # (v1.6: offered as its STL holds it — no support hint)
            left = fail_layers(res2)
    except Exception as exc:                           # never fatal: the design is then not offered, with why
        from ..progress import Cancelled
        if isinstance(exc, Cancelled):
            raise
        log.warning("optimize: the offer gate's redesign failed: %s", exc, exc_info=True)
        left = list(new)
    info["seconds"] = round(time.process_time() - t0, 1)
    if not left and rreps:
        n = len(st.pillars or [])
        add = sum(float(r.added_mm3 or 0.0) for r in rreps)
        note = OpReport(
            op="repair", params={"stl_gate": True, "struts": n, "layers": list(new)},
            summary=(f"Printed {_plural(n, 'strut')} as part of the layers' sections" if n else
                     "Redesigned as the exported STL holds it")
            + f", so the STL reopens like the design: as the STL alone, {_layers_text(new)} failed "
              f"({fail_words(codes, len(new))}) and are now supported (+{add:.3g} mm³)",
            details=[f"the design as printed by this app passed its own slice; {why} — the repair below holds them"])
        st2.meta["stl_gate"] = {"layers": list(new), "struts": n}
        _keep_open_for_plan(st2)
        info["redesigned"] = True
        return st2, list(reps) + [note] + list(rreps), res2, None
    tail = (f"; the redesign with them as plain sections still fails at {_layers_text(left)}" if rreps and left
            and st.pillars else "")
    if own:                                            # (its own slice fails: never offered, whatever its STL)
        return st, reps, res, why + tail
    info["stl_refused"] = why + tail                   # D4: offered, written without its STL, and said why
    st.meta["stl_check"] = {"key": _design_key(st, profile), "ok": False,
                            "reason": f"the design STL is not written: {why + tail} — the .lsp and the plan are the "
                                      "design"}
    return st, reps, res, None


def keep_gate_slice(st: SectionStack, flat: SectionStack, profile, fails) -> None:
    """1.9 (W22): keep, on the design offered as it is (in memory, never in its meta), the offer gate's slice of its
    plain stack: (`stack.slice_input_key` of what was sliced, its FAIL layers).  The STL check uses it instead of
    slicing the mesh's re-cut again ONLY when that re-cut is exactly the same input (`stack.known_fail_layers`); any
    other re-cut is sliced as always."""
    from . import stack as S
    try:
        st._gate_slice = (S.slice_input_key(flat, profile), tuple(sorted(int(k) for k in fails)))
    except Exception:                                  # no key: nothing kept (the check slices as always)
        log.warning("stl_gate: no content key", exc_info=True)


def _no_support_hint(st: SectionStack) -> SectionStack:
    """v1.6: `st` as its STL reopens — without ``meta["no_strut"]`` (the slicer finds walls and drop columns in the
    sections by itself)."""
    if not (st.meta or {}).get("no_strut"):
        return st
    out = SectionStack(sections=list(st.sections), z_mm=list(st.z_mm), layer_height_mm=float(st.layer_height_mm),
                       name=st.name, pillars=list(st.pillars or []), meta=dict(st.meta))
    out.meta.pop("no_strut", None)
    return out


def _keep_open_for_plan(st: SectionStack) -> None:
    """D4: ``meta["plan_keep_open"]`` = the stack's kept-open spaces as a WKB table (`_wkb_table`) — its slice used them
    (classify puts the bead inside the material next to them) and an offered design's meta drops "keep_open", so its
    plan keeps them here and reopens to the same build."""
    ko = (st.meta or {}).get("keep_open")
    if ko is None:
        st.meta.pop("plan_keep_open", None)
        return
    if isinstance(ko, dict):
        ko = [ko.get(k) for k in range(st.n_layers)]
    st.meta["plan_keep_open"] = _wkb_table(list(ko))


def _design_key(st: SectionStack, profile) -> str:
    """sha256 of a design (its sections' WKB, drop columns, z grid) and the profile it is judged with — what a
    recorded STL verdict (``meta["stl_check"]``) belongs to: a stack derived from this one (it copies the meta) is
    another design and gets its own check."""
    import hashlib

    import shapely
    h = hashlib.sha256()
    for g in st.sections:
        h.update(b"\x00none" if g is None else bytes(shapely.to_wkb(g)))
    h.update(json.dumps([[str(p.id), int(p.k0), float(p.radius_mm),
                          [None if c is None else [float(c[0]), float(c[1])] for c in p.centers]]
                         for p in st.pillars or []]).encode("utf-8"))
    h.update(json.dumps([[float(z) for z in st.z_mm], float(st.layer_height_mm)]).encode("utf-8"))
    if profile is not None:
        h.update(json.dumps(_profile_doc(profile), default=str, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


#: articulated STLs get two outputs: a solid-bodied version of the print instead of the joints, and a version where
#: joints are POSSIBLE — the two names (GUI brief A7).  v1.2 B2: the Solid body is the links bridged, "Solid body (5 links bridged)" (`lowpoly.solid_label`); the
#: low-poly remake, only as the fallback, is "Solid body (low-poly)" (SOLID_BODY_NAME, was "Solid body (links fused)")
SOLID_PREFIX = "Solid body"
SOLID_BODY_NAME = "Solid body (low-poly)"
JOINTED_PREFIX = "Jointed"


def is_solid_name(name: str) -> bool:
    """True for either Solid body name (bridged or low-poly)."""
    return str(name or "").startswith(SOLID_PREFIX)


def articulated_name(reps: list, fallback: str) -> str:
    """For G4 (`lowpoly_rigid`) its own label (v1.2 B2: "Solid body (5 links bridged)", or "Solid body (low-poly)" for
    the remake); for G5 its own label (v1.1.1 FIX11: only the links that hold and move are counted — "Jointed (2 of 5
    links locked, 3 hooked)", "Jointed (0 of 5 links move: 5 fused)", "Jointed (0 of 1 link move: separate parts, as in
    the original)" when the original holds none of its links; v1.2 B1: "Jointed (5 of 5 links: 5 to assemble)",
    `joints.jointed_label`), else "Jointed (N of M links move)" from an older report; else `fallback`."""
    ops = {r.op: r for r in reps}
    if "articulate_chevron" in ops:
        r = ops["articulate_chevron"]
        ea, pa = (r.elements_after or {}), (r.params or {})
        label = pa.get("jointed_label")                # G5's own label (v1.1.1: `joints.jointed_label`)
        if isinstance(label, str) and label.startswith("Jointed"):
            m_ = _LOOSE_TITLE.match(label)             # 1.7a: no joint set — named for what it is
            return NO_JOINT_NAME.format(n=m_.group(1)) if m_ else label
        try:
            nj = int(ea.get("moving_links", ea.get("joints", 0)) or 0)
            nf = int(ea.get("fused_links", pa.get("fused_links", 0)) or 0)
            m = ea.get("links", pa.get("links_total"))
            m = int(m) if isinstance(m, (int, float)) else nj + nf
        except (TypeError, ValueError):
            return "Jointed"
        return f"Jointed ({nj} of {m} links move)" if m else "Jointed"
    if "lowpoly_rigid" in ops:
        pa = ops["lowpoly_rigid"].params or {}
        label = pa.get("solid_label")
        if isinstance(label, str) and label.startswith(SOLID_PREFIX):
            return label
        if pa.get("mode") == "bridge":
            from .lowpoly import solid_label
            return solid_label(int(pa.get("links_bridged") or 0))
        return SOLID_BODY_NAME
    return fallback


#: the app's name for the removal option (app text names the checkbox, the CLI text names the flag); 1.9: the
#: box is named for what it does (`gui.optimizer.TRIM_LABEL`) — the command line's wording is unchanged
REMOVAL_APP = 'a design trimmed to what can be built (the "Also offer a trimmed design" box)'
REMOVAL_CLI = "allowing removal of material (--allow-removal)"


#: v1.1 fix round 2 (F4): when the cause is the time budget, what would work is no time limit — the
#: app's button / the command line's flag
UNLIMITED_APP = 'running it without the time limit (the "Run it without the time limit" button)'
UNLIMITED_CLI = "running it without the time limit (--no-time-limit)"


def cli_text(text: str) -> str:
    """`text` (the optimizer's app wording) as the command line says it: the checkbox / button named by its flag.
    v1.1 F9: every control the sentence names, by the command line's own flag — the size ("a larger
    size, about 580 µm tall (--height 580)"), the other intent (--intent), the preset (--preset 300), removal
    (--allow-removal), no time limit (--no-time-limit)."""
    s = str(text or "").replace(REMOVAL_APP, REMOVAL_CLI).replace(UNLIMITED_APP, UNLIMITED_CLI)
    s = re.sub(r"a larger size \(about ([\d,]+(?:\.\d+)?) µm tall\)",
               lambda m: f"a larger size, about {m.group(1)} µm tall (--height {m.group(1).replace(',', '')})", s)
    for key, label in INTENT_LABELS.items():
        s = re.sub(rf"\bthe {re.escape(label)} intent(?! \(--intent)", f"the {label} intent (--intent {key})", s)
    return re.sub(r"\(preset (\S+) prints at", r"(--preset \1 prints at", s)


def cli_suggestions(suggestions: Sequence[str]) -> list[str]:
    """An empty result's `suggestions` as the command line says them (`cli_text` of each; v1.1 F9)."""
    return [cli_text(s) for s in suggestions or ()]


#: what each articulated output is called in a sentence ("output" of `result.skipped`)
_OUTPUT_WORDS = {"jointed": "the jointed version", "solid_body": "the solid body"}


def _plural(n: int, one: str, many: Optional[str] = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _join_words(words: Sequence[str]) -> str:
    words = list(words)
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def _stopped_sentence(stops: Sequence[dict]) -> str:
    """Which chains a budget stopped, and where: "the jointed version, the solid body and the support were each
    stopped at their 0.5 s time budget (CPU time)" (v1.1 fix round 2, F4)."""
    names = []
    for s in stops:
        w = _OUTPUT_WORDS.get(str(s.get("output") or ""))
        if w is None:
            ch = str(s.get("chain") or "a redesign")
            w = "the support" if ch == LAST_RESORT else f"“{ch}”"
        if w not in names:
            names.append(w)
    t = [s for s in stops if s.get("reason") == "time"]
    mem = [s for s in stops if s.get("reason") != "time"]
    who = _join_words(names) if len(names) <= 4 else f"{len(stops)} redesigns"
    bits = []
    if t:
        bud = sorted({float(s["budget_s"]) for s in t if s.get("budget_s")})
        at = (f"{bud[0]:g} s" if len(bud) == 1 else f"{bud[0]:g}–{bud[-1]:g} s") if bud else ""
        if any(s.get("budget") == "work" for s in t):      # optimize(budget="work")
            bits.append(f"the work budget ({at} of work at the reference speed)" if at else "the work budget")
        else:
            bits.append(f"the time budget ({at} of CPU time)" if at else "the time budget")
    if mem:
        bits.append(f"the memory budget ({MEM_BUDGET_MB:.0f} MB)")
    return f"{who} {'were' if len(stops) > 1 else 'was'} stopped by " + " or ".join(bits)


def _is_lfp(profile) -> bool:
    return "LFP" in str(getattr(profile, "preset_label", "") or "").upper()


def no_candidate_reason(diag, original: dict, dropped: list, notes: list, intent: str,
                        allow_removal: bool, *, other_helps: bool = True, both_failed: Optional[str] = None,
                        size_um: Optional[float] = None, removal_helps: bool = True,
                        profile=None, wording: str = "cli", other_failed: Optional[str] = None,
                        closed: Sequence = (), stopped: Sequence = (), fused: Sequence = (),
                        pattern_joined: str = "") -> tuple[str, list[str]]:
    """(one plain sentence, [what would work]) for an empty result (the app says why in one sentence and names
    what would work: a size, a looser intent, or allowing removal).  v1.1 F1: never circular — the other intent is
    named only when its chains could help (`other_helps`: an operator this run's chains do not have) and it has not
    already failed the same way (`both_failed`: that reason, said once); removal only when a trim chain would run
    (`removal_helps`); every suggestion carries its number where there is one (`size_um`: a height that would keep
    what failed; the DETAIL heights; the profile's critical angle).  ``wording`` "cli" names the flag
    (--allow-removal), "app" the checkbox ("Also offer a trimmed design"); `optimize` writes the app's (`why`) and the
    command line's (`why_cli`).  v1.1 fix round 2 (F4, defects 10 / 15): every design made is counted — `dropped`
    (still failed after repair) and `closed` (closes a viable element: v1.1 fix round 3), each group with its reason; the
    chains a budget `stopped` (`result.skipped` records, reason "time" / "memory") are named; when the budget is the
    only cause the sentence says so and offers no time limit, never "a larger size" (it only takes longer).
    v1.8 (E5c): the reason is chosen from facts, never from words in a sentence — `stopped` (the `skipped` records:
    a chain's budget stop, reasons "time" / "memory" / "budget", or a chain not tried as the run was past its budget,
    "run_time"), `fused` (the notes of the Jointed designs not offered for a fused link) and `pattern_joined` (the
    pattern's note when its units print joined).  ``notes`` is kept for the callers and no longer read."""
    other = "solid" if intent == "preserve" else "preserve"
    closed = list(closed or ())
    stops = [s for s in (stopped or ()) if isinstance(s, dict) and s.get("reason") in ("time", "memory")]
    n_drop, n_closed = len(dropped), len(closed)
    budget_only = not n_drop and not n_closed and bool(stops)
    n_time = sum(1 for s in stops if s.get("reason") == "time")
    unlimited = UNLIMITED_APP if wording == "app" else UNLIMITED_CLI
    sug = []
    det = [r for r in (diag.reasons if diag is not None else []) if r.code == "DETAIL"]
    hs = []
    for r in det:                                      # the DETAIL heights (J's shared scallop rule): µm or mm keys
        dd = r.detail or {}
        for key, f in (("suggested_heights_um", 1.0), ("height_for_min_mm", 1000.0), ("height_for_all_mm", 1000.0)):
            v = dd.get(key)
            vs = v if isinstance(v, (list, tuple)) else [v]
            hs += [float(x) * f for x in vs if isinstance(x, (int, float)) and math.isfinite(float(x)) and x > 0]
    if size_um is not None and math.isfinite(size_um) and size_um > 0:
        hs.append(float(size_um))
    size_sug = None
    if hs:                                             # v1.1 F9: a size only with its number — a height
        size_sug = f"a larger size (about {min(hs):.0f} µm tall)"   # nobody computed is not said to work
        sug.append(size_sug)                           # (v1.8 E5c: kept as itself, never found again by its words)
    if other_helps and not both_failed and other_failed is None:
        sug.append(f"the {INTENT_LABELS.get(other, other)} intent")
    crit = float(getattr(profile, "critical_angle_deg", 0.0) or 0.0) if profile is not None else 0.0
    if (both_failed or other_failed is not None) and crit > 40.0 + 1e-9:
        sug.append(f"a profile with a lower critical angle than {crit:g}° (preset 300 prints at 40°)")
    if not allow_removal and removal_helps:
        sug.append(REMOVAL_APP if wording == "app" else REMOVAL_CLI)
    if both_failed:
        why = (f"Neither intent prints at this size: both fail the same way ({both_failed}).")
    elif n_drop and n_closed:
        why = (f"No redesign prints at this size and keeps its design elements: {n_drop + n_closed} designs were made "
               f"— {n_drop} still failed after repair ({dropped[0][1]}), and {n_closed} closed an element that prints "
               f"open, in the original or its redesign ({closed[0][1]}).")
    elif dropped:
        first = dropped[0][1]
        why = (f"No redesign prints without failing layers at this size: {_plural(n_drop, 'design')} "
               f"{'was' if n_drop == 1 else 'were'} made, but {'it' if n_drop == 1 else 'each'} still failed after "
               f"repair ({first}).")
    elif closed:
        why = (f"No redesign keeps its design elements at this size: {_plural(n_closed, 'design')} "
               f"{'was' if n_closed == 1 else 'were'} made, but {'it' if n_closed == 1 else 'each'} closes an element "
               f"that prints open, in the original or its redesign ({closed[0][1]}).")
    elif budget_only:
        kind = "time" if n_time == len(stops) else ("memory" if not n_time else "time / memory")
        why = f"No redesign finished within the {kind} budget at this size: {_stopped_sentence(stops)}."
        # the cause is the budget, not the size: a larger size only takes longer
        sug = [s_ for s_ in sug if s_ is not size_sug]
        if n_time:
            sug = [unlimited] + ([] if n_time == len(stops) else sug)
    elif any(isinstance(s_, dict) and s_.get("reason") in CHAIN_STOP_REASONS + RUN_STOP_REASONS
             for s_ in (stopped or ())):
        why = "No redesign finished within the time / memory budget at this size."
        sug = [s_ for s_ in sug if s_ is not size_sug]
    elif original.get("fail_layers", 0) == 0 and det:
        # it prints, but a detail prints smooth and no rebuild keeps it at this size (300-LFP trashbin at 500 µm):
        # say so and name the size that keeps it (J's shared scallop rule, the DETAIL heights) — never "no redesign
        # was needed"
        why = ("The design prints at this size (no failing layer), but no redesign keeps its edge detail here: "
               + str(det[0].detail.get("plain") or "").strip())
        sug = [s_ for s_ in sug if s_ is size_sug]
    elif fused:
        # v1.7: never "no redesign was needed" of a model whose parts would
        # print as one piece — no design kept them apart
        why = "No design keeps the parts apart at this size: " + str(fused[0]) + "."
    elif pattern_joined:
        # v1.7 (never "no redesign was needed" of a model whose parts would fuse): a
        # static pattern of separate units closer than the print gap (`static_pattern`)
        why = ("The units of this pattern come closer than the print gap, so they would print joined at this size; a "
               "redesign of such a pattern is not built yet.")
        sug = []
    elif original.get("fail_layers", 0) == 0:
        why = "The design already prints at this size: no redesign was needed."
        sug = []
    else:
        why = "No operator in this build could change this design into one that prints at this size."
    if stops and not budget_only:                      # every design is counted: the stopped ones too
        s_ = _stopped_sentence(stops)
        why += " " + s_[:1].upper() + s_[1:] + "."
        if n_time:
            sug.append(unlimited)
    if other_failed is not None and not both_failed:
        why += (f" The {INTENT_LABELS.get(other, other)} intent gave no candidate either"
                + (f" ({other_failed})." if other_failed else "."))
    if sug:
        why += " What could work: " + ", ".join(sug[:-1]) + (" or " if len(sug) > 1 else "") + sug[-1] + "."
    return why, sug


def _chain_ops(chains: list) -> set:
    """What a list of chains does, as (operator, mode / variant, steeper) — so an intent whose chains build something
    this run's do not (another operator, a solid instead of a hollow support, a steeper solid one) can be named, and
    one whose chains are the same (an articulated design: both intents run G4, G5 and the fallback) never is
    [ASSUMED: a different chain is one that can help]."""
    return {(op, str((opts or {}).get("mode") or (opts or {}).get("variant") or ""),
             (opts or {}).get("angle_deg") is not None) for _, ch in chains for op, opts in ch}


def _reason_key(dropped: list, notes: list, stopped: Sequence = ()) -> str:
    """What made a run come out empty, as one comparable phrase (v1.1 F1: "both intents fail the same way")."""
    if dropped:
        txt = dropped[0][1]
        m = re.search(r"\(([^()]+?) at (layers? [\d–]+)\)", txt)       # v1.1 fix round 2: plain words, no codes
        return (f"{m.group(1)} at {m.group(2)}" if m else txt[:80]) + (
            ", a support there would close the gap to another body or an opening" if "close the gap" in txt else "")
    if any(isinstance(s_, dict) and s_.get("reason") in CHAIN_STOP_REASONS for s_ in (stopped or ())):
        return "every redesign was stopped by the time / memory budget"     # v1.8 (E5c): a fact, not a word
    return ""


def _body_gap_size_um(stack: SectionStack, profile, height_um: float) -> Optional[float]:
    """The height (µm, rounded up to 10) at which the closest two bodies of `stack` would be as far apart as G1 / G5
    keep them (joints.joint_gap_mm at that size; the clearance grows with the layer count on some presets) — the
    number behind "a larger size" when a support had to stay out of the gap between two bodies (ours [ASSUMED]:
    scaled uniformly).  None for one body, or when no size reaches it."""
    try:
        import shapely
        from .envelope import label_bodies
        from .joints import joint_gap_mm
        parts, ids, nb = label_bodies(stack)
        if nb < 2:
            return None
        gmin = math.inf
        for ps, bs in zip(parts, ids):
            if len(set(bs)) < 2:
                continue
            per: dict = {}
            for p, b in zip(ps, bs):
                per.setdefault(b, []).append(p)
            geo = {b: shapely.union_all(v) for b, v in per.items()}
            keys = sorted(geo)
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    d = float(geo[a].distance(geo[b]))
                    if d > 0:
                        gmin = min(gmin, d)
        if not math.isfinite(gmin) or gmin <= 0:
            return None
        n = stack.n_layers
        sc = 1.0
        for _ in range(12):                            # fixed point: the gap the joint needs at the scaled height
            need, _how = joint_gap_mm(profile, "ceramic", n_layers=max(1, int(round(n * sc))))
            s2 = max(1.0, need / gmin)
            if abs(s2 - sc) < 1e-3:
                break
            sc = s2
        if sc <= 1.0 + 1e-6 or sc > 20.0:
            return None
        return float(math.ceil(height_um * sc / 10.0) * 10.0)
    except Exception:
        log.debug("body gap size failed", exc_info=True)
        return None


#: per (design, profile): {intent: (n candidates, reason key)} — so the second intent's run can tell that both intents
#: fail the same way (v1.1 F1: no circular suggestions); one design at a time
_OUTCOMES: dict = {}


def _output_kind(chain: list, articulated: bool) -> Optional[str]:
    """"jointed" / "solid_body" for the two articulated chains, else None."""
    if not articulated or not chain:
        return None
    return {"articulate_chevron": "jointed", "lowpoly_rigid": "solid_body"}.get(chain[0][0])


def _what_differs(c: Candidate, others: list) -> str:
    """A few words that tell `c` apart from `others` with the same name (v1.1 F1: never "(2)"): the lattice variant,
    the support's angle or kind, else the material ratio (a number)."""
    def sig(x: Candidate) -> dict:
        d: dict = {}
        for r in x.ops:
            p = r.params or {}
            if r.op == "lattice_coarsen" and p.get("kind") != "art":   # a free-form pattern has no cells to tell
                d["pattern"] = {"utilization": "coarser pattern", "fine": "finer pattern"}.get(str(p.get("variant")))
            elif r.op == "widen_below":
                d["support"] = f"{float(p.get('angle_deg', 0)):g}° {'hollow' if p.get('mode') == 'shell' else 'solid'}"
        return d
    mine = sig(c)
    theirs = [sig(o) for o in others]
    for key in ("pattern", "support"):
        v = mine.get(key)
        if v and all(t.get(key) != v for t in theirs):
            return v if key == "pattern" else f"{v} support"
    if c.metrics is not None:
        return f"material ×{float(c.metrics.volume_ratio):.2f}"
    return ""


def _name_apart(out: list) -> None:
    """Candidates that came out with the same name get what differs between them instead of a "(2)"."""
    groups: dict = {}
    for c in out:
        groups.setdefault(c.name, []).append(c)
    for name, cs in groups.items():
        if len(cs) < 2:
            continue
        tags = [_what_differs(c, [o for o in cs if o is not c]) for c in cs]
        if len(set(tags)) < len(tags):                 # still alike: the material ratio, then the rank
            tags = [f"material ×{float(c.metrics.volume_ratio):.2f}" if c.metrics is not None else "" for c in cs]
        if len(set(tags)) < len(tags):
            tags = [f"option {i}" for i in range(1, len(cs) + 1)]
        for c, t in zip(cs, tags):
            c.name = f"{name} ({t})" if t else name
            c.stack.meta["candidate"] = c.name


def _art_openings_kept(chain: list, cache: dict, start: SectionStack, final_views: list, profile) -> Optional[int]:
    """How many of the openings a free-form F2 opened are still open in the finished candidate (its print), or None
    when the chain has no free-form F2 (v1.1 F1: the name never claims openings it does not keep)."""
    from .elements import KEEP_SHARE, holes, open_share
    j = next((i for i, (o, _) in enumerate(chain) if o == "lattice_coarsen"), None)
    if j is None:
        return None
    hit = cache.get(_prefix_key(chain, j + 1))
    if not hit or hit[1] is None or (hit[1].params or {}).get("kind") != "art":
        return None
    f2 = hit[0]
    prev = cache.get(_prefix_key(chain, j), (start, None))[0] if j else start
    from .elements import design_views
    pv = design_views(prev)
    opened = [e for e in holes(f2, profile) if open_share(e, pv) < 0.999]      # the holes F2 widened
    return sum(1 for e in opened if open_share(e, final_views) >= KEEP_SHARE)


#: v1.3: the settings column's slice options that reach every slice of a run (`pipeline.slice_sections`'
#: keywords: fill edges, print order, widen thin features, growth matching)
SLICE_OPTION_KEYS = ("edge", "order", "thin", "growth")
#: v1.3: a *Find a size* probe's chain budget (CPU seconds) [ASSUMED]
PROBE_CHAIN_BUDGET_S = 120.0


def clean_slice_options(opts: Optional[dict]) -> dict:
    """The slice options a run passes on (only `SLICE_OPTION_KEYS`, no None), validated as `slice_sections` would."""
    out = {str(k): str(v) for k, v in dict(opts or {}).items() if k in SLICE_OPTION_KEYS and v is not None}
    from ..lisp.order import ORDERS
    from ..pipeline import THIN_MODES
    from ..slicer.classify import EDGE_MODES
    from ..slicer.growth import GROWTH_MODES
    allowed = {"edge": EDGE_MODES, "order": ORDERS, "thin": THIN_MODES, "growth": GROWTH_MODES}
    for k, v in out.items():
        if v not in allowed[k]:
            raise ValueError(f"slice option {k} must be one of {allowed[k]} (got {v!r})")
    return out


def slice_options_applied(opts: Optional[dict]):
    """v1.3: a block in which every `pipeline.slice_sections` call made on THIS thread (the original's slice,
    each chain's, the repairs', the gates' — they all import it at call time) gets ``opts`` as its default keywords —
    the settings column's fill edges, print order, widen and growth.  A keyword a caller passes itself wins.  Other
    threads are not touched; the module function is put back at the end."""
    import contextlib
    import threading

    @contextlib.contextmanager
    def block():
        o = clean_slice_options(opts)
        if not o:
            yield o
            return
        from .. import pipeline as PL
        real = PL.slice_sections
        tid = threading.get_ident()

        def slice_sections(stack, profile, **kw):
            if threading.get_ident() == tid:
                for k, v in o.items():
                    kw.setdefault(k, v)
            return real(stack, profile, **kw)
        slice_sections.__wrapped__ = real              # type: ignore[attr-defined]
        slice_sections.__doc__ = real.__doc__
        PL.slice_sections = slice_sections
        try:
            yield o
        finally:
            if PL.slice_sections is slice_sections:
                PL.slice_sections = real
    return block()


def assembled_stack(stack: SectionStack, reps: Sequence) -> Optional[SectionStack]:
    """v1.3: a Jointed design whose parts print laid apart on the plate, in its ASSEMBLED
    pose — every part that prints away from its place (G5's ``params["assembly"]["bodies"]``: each part's point as
    assembled and its offset) moved back by its offset, with the crumbs and drop columns inside its footprint; the
    other parts as they are.  None when no part prints apart (nothing to move).  Used for the scores only: the shown
    design, its slice and its print are the laid-apart one."""
    import shapely
    import shapely.affinity as aff
    from .hold import _body_at
    from .joints import _body_sections, _proj
    from .skeleton import section_bodies
    from .stack import as_section
    rep = next((r for r in reps or [] if getattr(r, "op", None) == "articulate_chevron"), None)
    asm = ((getattr(rep, "params", None) or {}).get("assembly") or {}) if rep is not None else {}
    allrec = [x for x in (asm.get("bodies") or []) if isinstance(x, dict) and x.get("point") is not None]
    recs = [x for x in allrec if math.hypot(*[float(v) for v in (x.get("offset_mm") or [0.0, 0.0])[:2]]) > 1e-9]
    # v1.4 (pins in loops): a part that prints in its own place may still sit up as assembled (on a pad)
    lifted = [x for x in allrec if int(x.get("dz_layers") or 0) > 0 and x not in recs]
    if (not recs and not lifted) or not stack.n_layers:
        return None
    k_lift = max(1, int(asm.get("lift_layers") or 0) or 1)

    def _air(dz: int) -> int:
        # (one layer of air per level: a part set on a pin rests on a pad — for the scores it must stay its own body;
        #  with pads on pads, each level keeps its own layer of air)
        return dz + max(1, dz // k_lift) if int(asm.get("lift_layers") or 0) else dz + 1
    bodies = _body_sections(stack, section_bodies(stack.sections))
    if not bodies:
        return None
    back: dict = {}
    lift: dict = {}                                    # v1.4 (pin and hole): body → layers up, as assembled
    for r_ in recs:
        p, off = r_["point"], [float(v) for v in r_["offset_mm"][:2]]
        bi = _body_at(bodies, [float(p[0]) + off[0], float(p[1]) + off[1], int(p[2])])
        if bi is not None:
            back.setdefault(bi, (off[0], off[1]))
            if int(r_.get("dz_layers") or 0) > 0:
                # (one more layer: the part set on a pin rests on its flange — for the scores it must stay its own
                #  body, so a layer of air keeps it from touching)
                lift.setdefault(bi, _air(int(r_["dz_layers"])))
    for r_ in lifted:
        p = r_["point"]
        bi = _body_at(bodies, [float(p[0]), float(p[1]), int(p[2])])
        if bi is not None:
            lift.setdefault(bi, _air(int(r_["dz_layers"])))
    if not back and not lift:
        return None
    g = float(asm.get("print_gap_um") or 0.0) / 1000.0
    projs = [_proj(b) for b in bodies]
    reach = {b: projs[b].buffer(0.5 * g) for b in back}
    big =max((projs[b].area for b in range(len(bodies))), default=0.0)
    for b in range(len(bodies)):                       # crumbs of a moved part (inside its footprint) move with it
        if b in back or projs[b].is_empty or projs[b].area > 0.01 * big:
            continue
        hit = [m for m, z in reach.items() if z.intersects(projs[b])]
        if len(hit) == 1:
            back[b] = back[hit[0]]
    for b in list(back):                               # (a moved part's crumbs lift with it)
        if b not in lift:
            src = next((m for m in lift if back.get(m) == back[b]), None)
            if src is not None:
                lift[b] = lift[src]
    top = max(lift.values(), default=0)
    n_out = stack.n_layers + top
    secs = []
    from ..progress import poll
    for k in range(n_out):
        poll()                                         # a stop point per layer: the user's stop only
        gs = []
        for b, body in enumerate(bodies):
            kk = k - lift.get(b, 0)
            if not 0 <= kk < len(body):
                continue
            s = body[kk]
            if s is None or s.is_empty:
                continue
            gs.append(aff.translate(s, -back[b][0], -back[b][1]) if b in back else s)
        secs.append(as_section(shapely.union_all(gs)) if gs else as_section(shapely.Polygon()))
    import copy
    from .contracts import PillarSpec
    pills = []
    for pl in stack.pillars or []:
        c0 = next((c for c in pl.centers if c is not None), None)
        mv = None
        if c0 is not None:
            pt = shapely.Point(float(c0[0]), float(c0[1]))
            mv = next((back[b] for b in back if reach.get(b, projs[b]).covers(pt) or projs[b].distance(pt) <= 0.5 * g),
                      None)
        if mv is None:
            pills.append(pl)
        else:
            dzp = next((lift[b] for b in back if back[b] == mv and b in lift), 0)
            pills.append(PillarSpec(id=pl.id, k0=pl.k0 + dzp, radius_mm=pl.radius_mm,
                                    centers=[None if c is None else (float(c[0]) - mv[0], float(c[1]) - mv[1])
                                             for c in pl.centers]))
    meta = copy.copy(stack.meta or {})
    meta["pose"] = "assembled"
    z = list(stack.z_mm)
    h_ = float(stack.layer_height_mm)
    z += [z[-1] + h_ * (i + 1) for i in range(top)] if z else []
    return SectionStack(sections=secs, z_mm=z, layer_height_mm=stack.layer_height_mm,
                        name=stack.name, pillars=pills, meta=meta)


def slotted_links(c) -> int:
    """v1.7: how many links of a Jointed candidate are slotted loops (its G5 report's ``links_slotted``)."""
    rep = next((r for r in (getattr(c, "ops", None) or []) if getattr(r, "op", None) == "articulate_chevron"), None)
    try:
        return int(((getattr(rep, "params", None) or {}).get("links_slotted")) or 0) if rep is not None else 0
    except (TypeError, ValueError):
        return 0


def turned_in_assembly(reps: Sequence) -> list[int]:
    """v1.7 round 2: the parts (1-based) a design prints turned (G5's ``params["poses"]``) when the design also
    assembles (a pin): `assembled_stack` moves a part back by its offset only, so a turned part is scored where and
    as it prints, not turned back — the case is reported (a run note), not hidden.  [] otherwise."""
    if not assembles(reps):
        return []
    rep = next((r for r in reps or [] if getattr(r, "op", None) == "articulate_chevron"), None)
    poses = (getattr(rep, "params", None) or {}).get("poses") or [] if rep is not None else []
    return sorted(int(p["part"]) for p in poses if isinstance(p, dict) and p.get("part") is not None)


def assembles(reps: Sequence) -> bool:
    """A Jointed design has something to assemble: a link of its G5 report that is neither loose nor separate.  A
    design of loose parts only is scored and counted as it prints (laid apart)."""
    rep = next((r for r in reps or [] if getattr(r, "op", None) == "articulate_chevron"), None)
    links = [e for e in ((getattr(rep, "params", None) or {}).get("links") or []) if isinstance(e, dict)]
    return any(e.get("state") not in ("loose", "separate") for e in links)


def joint_bodies(m, reps: Sequence, stack: SectionStack) -> None:
    """One count of parts everywhere: an articulated design's "bodies a → b" (``m.elements["bodies"]``) are the joint
    code's parts — the parts its G5 / G4 report started from, and the parts made (G4: its own count after bridging;
    G5: those parts less any that print fused, `jointed_fused_links`).  Left as `metrics.compare` counted them when
    the report has no count."""
    import types
    if m is None or not isinstance(getattr(m, "elements", None), dict):
        return
    for r in reps or []:
        op = getattr(r, "op", None)
        if op not in KEY_OPS:
            continue
        n0 = (getattr(r, "elements_before", None) or {}).get("bodies")
        if not n0:
            continue
        if op == "articulate_chevron":
            n1 = int(n0) - jointed_fused_links(types.SimpleNamespace(ops=list(reps), stack=stack))
        else:
            n1 = (getattr(r, "elements_after", None) or {}).get("bodies")
        if n1:
            m.elements["bodies"] = (int(n0), int(n1))
        return


def optimize(source, profile, *, intent: str, target_height_mm: Optional[float] = DEFAULT_TARGET_HEIGHT_MM,
             max_width_mm: Optional[float] = DEFAULT_MAX_WIDTH_MM, allow_removal: bool = False,
             progress: Optional[Callable] = None, cancel=None, max_candidates: int = 3,
             name: Optional[str] = None, operators: Optional[Sequence[str]] = None,
             chain_budget_s: Any = CHAIN_BUDGET_AUTO, other_outcome: Optional[dict] = None,
             infill: Any = None, box_mm: Optional[Sequence] = None, separate_z: bool = False,
             slice_options: Optional[dict] = None, probe: bool = False, budget: str = "time",
             on_design: Optional[Callable] = None, allow_loss: bool = True) -> list[Candidate]:
    """2–3 redesigned, sliced and scored candidates, best first (module doc; contract).  The list is a `Candidates`:
    its `diagnosis`, `original`, `notes` and `skipped` explain an empty result.  ``chain_budget_s`` (v1.1 F1): the
    time budget of every chain — CHAIN_BUDGET_AUTO (default: CHAIN_BUDGET_S, ARTICULATED_CHAIN_BUDGET_S for the two
    articulated chains), a number of seconds, or None for no time limit (then every chain is tried; the memory budget
    always holds).  ``other_outcome`` (v1.1 F1): the other intent's `Candidates.outcome` for the same design and
    profile when it ran in another process (the app's worker) — so an empty result says once that both intents fail
    the same way instead of naming the other intent back (in one process this is remembered by itself).

    v1.3 (a box set on the Size step carries over to *Optimize for AJ*): ``box_mm`` = (x, y, z) mm — the Size step's *Fit in a box* (None on an axis = no limit); the target height
    and max width are then not used; ``separate_z`` = its *Scale height separately* (X / Y one factor, Z its own —
    `sizing.fit_box`).  ``slice_options`` = the settings column's {"edge", "order", "thin", "growth"}: every slice of
    the run uses them (`slice_options_applied`).
    v1.3: ``probe=True`` is one height of *Find a size*: the run stops at the first printable design (no 3D
    mesh or heat map is made), and when none prints `result.closest` holds the closest attempt — the redesign with the
    fewest FAIL layers, never offered (its stack and metrics; ``stack.meta["closest_attempt"]`` its failing layers
    and what fails there).

    ``budget`` = "time" (the default: every limit in CPU seconds, as before) or "work" (every limit in seconds
    of work at the reference speed, `ajslice.workmeter`: no clock decides which designs come back, on any machine).
    ``on_design(candidate, info)`` is called with each design as it is scored (before the final checks and ranking;
    ``info`` = {"scored": n, "pass": 1 | 2}); a callback's own work never counts against the run.  A run the user
    cancels after a design was scored returns those designs, ranked as far as they are (`stopped_early_result`: the
    note "stopped early: N designs scored, the ranking is not final", ``result.stopped_early`` True) instead of
    raising; a run that finishes is the same as without these.  ``result.failed_routes`` lists the design routes that
    raised (a defect, not a reason about the design) and ``result.work`` the run's work counts (ours).

    1.9 (D1a, D1e) ``allow_loss`` — the app's *Allow elements that cannot print to be lost* (on by default): a design
    that prints (0 FAIL) but closes an element is no longer only withheld.  When no printable design keeps every
    element, the printable designs whose lost elements are fewest — no other printable design loses only a part of
    what they lose — are offered, ranked below any design that keeps them, each naming every element it loses (its
    kind, size and layers).  An element counts as "completely unprintable at this size" when no printable design of the
    run keeps it.  The repair may then also add a support that closes a gap inside one body (never between bodies;
    `repair.repair_until_printable`'s ``close_inside_body``).  ``result.lost_offered`` is True when the designs offered
    are such designs.  Off: every design that closes an element is withheld, as before.  Not used by a size probe."""
    from ..progress import Cancelled, stop_scope
    from ..workmeter import metering
    if budget not in ("time", "work"):
        raise ValueError(f"budget must be 'time' or 'work' (got {budget!r})")
    sink = _Handover(on_design) if not probe else None
    with metering(budget):
        try:
            with stop_scope(cancel):                   # the user's stop reaches the steps handed no cancel (`poll`)
                return _optimize_passes(source, profile, intent=intent, target_height_mm=target_height_mm,
                                        max_width_mm=max_width_mm, allow_removal=allow_removal, progress=progress,
                                        cancel=cancel, max_candidates=max_candidates, name=name, operators=operators,
                                        chain_budget_s=chain_budget_s, other_outcome=other_outcome, infill=infill,
                                        box_mm=box_mm, separate_z=separate_z, slice_options=slice_options,
                                        probe=probe, sink=sink, allow_loss=allow_loss)
        except Cancelled as exc:
            if sink is None or not sink.n_scored or not _Cancel(cancel).cancelled:
                if sink is not None:                   # (the work done so far, for a caller that reports it)
                    exc.work = _work_so_far(sink)
                    if getattr(sink, "elements_unchecked", None):   # v1.8 (E5c): no design could be checked, so
                        exc.elements_unchecked = sink.elements_unchecked   # none was scored: the stop says why
                raise                                  # nothing scored yet (or not the user's cancel): as before
            return stopped_early_result(sink)


def _optimize_passes(source, profile, *, slice_options, sink, **kw0) -> list[Candidate]:
    """`optimize`'s two passes (its doc)."""
    from ..slicepair import without_print_time
    # no slice of the run makes the print-time estimate its notes never read (`slicepair.without_print_time`);
    # every print time the run SHOWS is computed from the plan when asked (`metrics._from_result`, the table, the app)
    with without_print_time(), slice_options_applied(slice_options) as opts:
        kw = dict(kw0, slice_opts=opts, sink=sink)
        memo: dict = {}

        def fallback():
            if "alt" in memo:                          # 1.9 (D1a): its answer of designs that lose elements, kept
                return memo["alt"]                     # for the comparison after a restart (never run twice)
            log.info("optimize: no design keeps the room(s) held open on columns — trying the rooms as they are (1.5)")
            r_ = _optimize(source, profile, keep_rooms=False, **kw)
            if _lost_offered(r_):
                memo["alt"] = r_
            return r_
        try:
            res = _optimize(source, profile, fallback=fallback, **kw)
        except _Restart:                               # (docs/explanation/optimizer.md) its answer is shown after all:
            res = _optimize(source, profile, **kw)     # the first pass again, nothing held — as it ran before
        alt = getattr(res, "alt", None)               # (the 1.5 route already ran from inside the first pass)
        # 1.9 (D1a): designs that lose elements are no answer that ends the search: the 1.5 route is still tried, as
        # when this pass offered nothing
        if alt is None and ((len(res) and not _lost_offered(res)) or not getattr(res, "rooms_supported", False)):
            return res
        # v1.6 (nothing may revert a function of 1.5): the
        # element redesign now holds a room under a roof open on columns (the drops measured as they print); when
        # every design built on it fails or closes another opening, the 1.5 route is tried — the rooms as they are,
        # the support filling what it needs (each design says where; the Benchy at 470 µm, preset 300: 1.5.0 offered
        # its Hollow support, 1.6 without this nothing)
        if alt is None:
            alt = fallback()
        _carry_run_records(res, alt)                   # both passes' failed routes and work, on the one returned
        if not len(alt):
            return res
        if _lost_offered(alt) and len(res) and _fewest_lost(res) <= _fewest_lost(alt):
            return res                                 # (1.9, D1a: both lose elements — the one that loses fewer;
            #                                            the rooms held open on a tie)
        alt.notes.insert(0, "Holding the room under the roof open on columns gave no design that prints and keeps the "
                            "other openings at this size, so these designs let the support fill part of the room (as "
                            "1.5 did) — each design's warnings say how much of the room stays open.")
        return alt


def _lost_offered(res) -> bool:
    """1.9 (D1a): a result whose designs each lose an element no printable design of the run kept."""
    return bool(len(res) and getattr(res, "lost_offered", False))


def _fewest_lost(res) -> int:
    """1.9 (D1a): the fewest elements a design of `res` loses (0 for an empty result)."""
    return min((len(element_losses(c)) for c in res), default=0)


def _loss_key(j: dict) -> tuple:
    """1.9 (D1a): one element of the original as its judgement names it — the same element in every design's
    judgement (they all judge the one list of the original's elements)."""
    return (str(j.get("kind")), int(j.get("k0", 0)), int(j.get("k1", 0)), tuple(j.get("where_um") or ()),
            float(j.get("width_um") or 0.0))


def lost_set(c: Candidate) -> frozenset:
    """1.9 (D1a): the elements design `c` loses (its judgement's "lost" records), as `_loss_key`s."""
    js = ((c.stack.meta or {}).get("elements_judged") or []) if c.stack is not None else []
    return frozenset(_loss_key(j) for j in js if j.get("status") == "lost")


def least_lost(cands: Sequence[Candidate]) -> list[Candidate]:
    """1.9 (D1a): the designs no other design dominates — one whose lost elements include all of another's and more
    is dropped (it deletes an element that design keeps, and keeps nothing that one loses).  Order kept."""
    sets = [lost_set(c) for c in cands]
    return [c for c, s in zip(cands, sets) if not any(o < s for o in sets)]


#: 1.9 (D1a): the run's sentence when the designs offered lose elements (first of its notes)
LOST_OFFERED_NOTE = ("No design that keeps every element prints at this size, so the designs that print and lose the "
                     "fewest are offered; each names what it loses.")
#: 1.9 (D1e): … and when they keep every element but print only with a support that closes a gap inside one body
INSIDE_BODY_NOTE = ("No design that keeps every gap open prints at this size, so in the designs offered a support "
                    "closes a gap inside one body (never one between two bodies); each says where.")


def inside_words(reps: Sequence) -> str:
    """1.9 (D1e): where a design's repair closed a gap inside one body — "layers 18–20" (from its report)."""
    ks: list = []
    for r in reps or []:
        if getattr(r, "op", "") == "repair":
            ks += list((getattr(r, "params", None) or {}).get("closed_inside_body") or [])
    if not ks:
        return "where its last failing layer was"
    ks = sorted(set(int(k) for k in ks))
    return (f"layer {ks[0]}" if len(ks) == 1 else f"layers {ks[0]}–{ks[-1]}")


def keep_lossy(lossy: list, rec: dict, cap: int) -> None:
    """1.9 (D1a): keep one printable design that loses elements aside (`_optimize`): never one another design
    dominates (`least_lost`'s rule), one design under two names once (the better-ranked), at most `cap` (the
    best-ranked: the fewest lost first)."""
    c = rec["cand"]
    s_new = lost_set(c)
    if any(lost_set(r["cand"]) < s_new for r in lossy):
        return                                         # it deletes more than a design that already prints
    lossy[:] = [r for r in lossy if not s_new < lost_set(r["cand"])]
    dup = next((r for r in lossy if _near_same(r["cand"], c)), None)
    if dup is not None:
        if _rank_key(c) < _rank_key(dup["cand"]):
            lossy.remove(dup)
        else:
            return
    lossy.append(rec)
    if len(lossy) > cap:
        lossy.sort(key=lambda r: _rank_key(r["cand"]))
        del lossy[cap:]


def lost_records(c: Candidate, others: Sequence[Candidate]) -> list[dict]:
    """1.9 (D1a): every element design `c` loses — {"kind", "k0", "k1", "width_um", "text", "unprintable"}:
    "unprintable" is True when no other design that prints keeps it (completely unprintable at this size, as far
    as this run's designs show), False when one does (it then loses another element instead)."""
    js = ((c.stack.meta or {}).get("elements_judged") or []) if c.stack is not None else []
    sets = [lost_set(o) for o in others if o is not c]
    return [{"kind": j.get("kind"), "k0": j.get("k0"), "k1": j.get("k1"), "width_um": j.get("width_um"),
             "text": j.get("text"), "unprintable": not any(_loss_key(j) not in s_ for s_ in sets)}
            for j in js if j.get("status") == "lost"]


def offer_lossy(lossy: list, out: list, run_notes: list, skipped: list, closed: list, chain_of: dict) -> bool:
    """1.9 (D1a): put the designs of `lossy` no other one dominates into `out`, their "not offered" note, record and
    closing taken back, each with its lost elements (``stack.meta["elements_lost"]``).  True when one was put."""
    cands = [r["cand"] for r in lossy]
    keep = least_lost(cands)
    n = 0
    for r in lossy:
        c = r["cand"]
        if not any(c is k for k in keep):
            continue
        txt, rec, cl = r["said"]
        if txt in run_notes:
            run_notes.remove(txt)
        skipped[:] = [x for x in skipped if x is not rec]
        if cl in closed:
            closed.remove(cl)
        run_notes.extend(r.get("notes") or [])
        c.stack.meta["elements_lost"] = lost_records(c, cands)
        c.stack.meta["offered_lossy"] = True
        out.append(c)
        chain_of[id(c)] = r["chain"]
        n += 1
    return n > 0


def lost_label(text: str) -> str:
    """1.9 (D1a): the element's own words from its judgement's sentence — "the bore near (-115, -3) µm at layers 0–5
    (59 µm across)" from "closes the bore … (59 µm across) (11 % open in the original's print, …)"."""
    import re
    t = str(text or "")
    t = t[len("closes "):] if t.startswith("closes ") else t
    return re.sub(r" \(\d+ % open in the original's print.*$", "", t)


def lost_lines(c: Candidate) -> list[str]:
    """1.9 (D1a): one plain line per element design `c` loses (an empty list when it keeps them all): what it is, how
    big, on which layers, and whether any design that prints kept it."""
    out = []
    for e in (getattr(getattr(c, "stack", None), "meta", None) or {}).get("elements_lost") or []:
        why = ("no design that prints keeps it at this size" if e.get("unprintable") else
               "the design that keeps it loses another element")
        out.append(f"Loses {lost_label(e.get('text'))}: {why}")
    return out


def _optimize(source, profile, *, intent: str, target_height_mm: Optional[float], max_width_mm: Optional[float],
              allow_removal: bool, progress: Optional[Callable], cancel, max_candidates: int, name: Optional[str],
              operators: Optional[Sequence[str]], chain_budget_s: Any, other_outcome: Optional[dict], infill: Any,
              box_mm: Optional[Sequence], separate_z: bool, slice_opts: dict, probe: bool,
              keep_rooms: bool = True, sink: Optional["_Handover"] = None,
              fallback: Optional[Callable] = None, allow_loss: bool = False) -> list[Candidate]:
    """`optimize`'s run (its doc), inside the slice options' block.  ``keep_rooms=False`` (v1.6, the 1.5 route —
    `optimize`'s fallback): the element redesign holds no room under a roof open on columns; every other element is
    redesigned as before, and a room is judged as 1.5 judged one it could not keep (a support may fill it, said)."""
    import time
    from ..pipeline import CheckError, check_errors, safe_command_name, slice_sections   # (E5: the first two)
    from ..progress import Cancelled, stop_point
    from . import elements as EL
    from .metrics import compare, heatmap
    from .stack import stack_to_mesh
    if intent not in INTENTS:
        raise ValueError(f"intent must be one of {INTENTS} (got {intent!r})")
    from ..workmeter import by_work, clock
    #: the clock of the run's aim and of every chain's budget — CPU seconds (budget="time", as before) or
    #: the run's work in reference seconds (budget="work": the same on every machine)
    clk = clock(time.process_time)
    from ..workmeter import budget as _wbudget, parts as _wparts, units as _wunits
    ledger: list = []                                  # each step's work and CPU seconds (a report, ours)

    def mark(step: Optional[str]) -> None:
        """Close the open step of `ledger` and open ``step`` (None: close only).  Reads the CPU clock to report it."""
        now = (time.process_time(), _wunits(), _wparts())
        if ledger and "_at" in ledger[-1]:
            e = ledger[-1]
            c0, u0, p0 = e.pop("_at")
            e.update(cpu_s=round(now[0] - c0, 3), units=round(now[1] - u0, 3),
                     parts={k: v - p0.get(k, 0) for k, v in now[2].items() if v - p0.get(k, 0)})
        if step is not None:
            ledger.append({"step": step, "_at": now})
    failed: list = []                                  # routes that raised ({"route", "why"})

    def failed_route(route: str, exc: BaseException) -> None:
        said = str(exc).splitlines()[0] if str(exc) else ""
        failed.append({"route": route, "why": exc.__class__.__name__ + (f": {said}" if said else "")})
    if sink is not None:
        sink.begin_pass(2 if not keep_rooms else 1)
        sink.ledgers.append(ledger)                    # (a stopped run still reports its work)
    no_limit = chain_budget_s is None
    if not no_limit and chain_budget_s != CHAIN_BUDGET_AUTO:
        chain_budget_s = float(chain_budget_s)
        if not chain_budget_s > 0:
            raise ValueError(f"chain_budget_s must be > 0 s, None or {CHAIN_BUDGET_AUTO!r} (got {chain_budget_s!r})")

    def budget_of(key_chain: bool) -> Optional[float]:
        if no_limit:
            return None
        if chain_budget_s != CHAIN_BUDGET_AUTO:
            return float(chain_budget_s)
        return ARTICULATED_CHAIN_BUDGET_S if key_chain else CHAIN_BUDGET_S
    t_start = clk()
    mark("load and diagnosis")
    can = _Cancel(cancel)
    pr = _Progress(progress, can)
    pr.emit("load", "scaling the design to the target size and cutting its layers", 0.0)
    orig, mesh, _ = _source_stack(source, profile, target_height_mm, max_width_mm, name, box_mm=box_mm,
                                  separate_z=separate_z)
    from . import networks as NW                       # 1.9 (rows D1d, D1b, D1g): thin-bar networks
    net_genus = NW.mesh_genus(mesh)                    # (the mesh's own loop count, before the mesh is let go)
    base = safe_command_name(name or orig.name or "Optimized")
    orig.meta.setdefault("intent", intent)
    height_um = float(orig.n_layers) * float(profile.layer_height_um)
    pr.emit("load", f"{orig.n_layers} layers at {profile.layer_height_um:g} µm [ASSUMED layer height]", 0.03)
    # (v1.3: the slice options are part of the key — the diagnosis depends on them)
    dkey = (_fingerprint(orig), _profile_key(profile), mesh is not None, tuple(sorted(slice_opts.items())))
    if dkey in _DIAG_CACHE:
        diag, counts0, elems, elem_err = _DIAG_CACHE[dkey]
        pr.emit("diagnose", "the original was diagnosed for the other intent: reused", 0.2)
    else:
        res0 = slice_sections(orig, profile, name=base, mesh=mesh, progress=pr.sub(0.03, 0.2, "original: "),
                              cancel=can)
        pr.emit("diagnose", "finding why it does not print", 0.2)
        diag = diagnose(res0, stack=orig)
        counts0 = res0.layer_status_counts()
        elems = []
        elem_err = None                                # v1.8 (E5): the element check that could not run (text)
        try:                                           # v1.1 F1: the design elements, judged in the original's print
            elems = EL.find_elements(orig, profile)
            EL.classify_hollows(elems, orig, profile)  # v1.1 fix round 3 (E1): a recess or a space
            elems = EL.with_print_shares(elems, res0, profile)
            if any(e.is_space for e in elems):         # E1: the slicer's view (thin parts widened), for the room supports
                from .repair import _views_of
                _VIEWS0.clear()
                _VIEWS0[dkey] = _views_of(res0, orig.n_layers, float(profile.min_trace_mm))
        except Exception as exc:                       # never fatal: the element counts still decide
            log.warning("optimize: element finding failed", exc_info=True)
            failed_route("finding the design elements (holes, bores, rooms)", exc)
            elems = []
            if not isinstance(exc, Cancelled):         # v1.8 (E5): then no design is judged — none is offered as
                elem_err = _elements_unchecked_text(exc)   # keeping them (E5b: the run's one sentence)
        res0 = None
        _DIAG_CACHE.clear()
        _DIAG_CACHE[dkey] = (diag, counts0, elems, elem_err)
    if sink is not None and elem_err is not None:      # v1.8 (E5c): no design can then be scored, so a user's stop
        sink.unchecked(elem_err)                       # always comes before one: the stop says why (`optimize`)
    if dkey not in _OUTCOMES:
        _OUTCOMES.clear()
        _OUTCOMES[dkey] = {}
    mesh = None                                         # the original's slice and mesh are not needed again (memory)
    _release_memory()
    original = {"fail_layers": int(counts0.get("fail", 0)), "warn_layers": int(counts0.get("warn", 0)),
                "reasons": [r.detail.get("plain") for r in diag.reasons[:6]],
                "details": [r.detail.get("plain") for r in diag.reasons if r.code == "DETAIL"],
                "elements": EL.counts(elems)}
    ops, load = available_ops()
    if operators is not None:                         # an explicit subset (tests, power users)
        ops = {k: v for k, v in ops.items() if k in set(operators)}
    missing = sorted(m for m, s in load.items() if s != "ok")
    if missing:
        log.info("optimize: operator modules not in this build: %s", ", ".join(missing))
    info = body_info(orig, profile) if orig.n_layers else BodyInfo(1)
    if info.articulated:                               # the original's own hold decides whether parts are linked
        try:
            info.held = original_held(orig, profile, cancel=can)
        except Cancelled:
            raise
        except Exception as exc:                       # never fatal: articulated, as before
            log.warning("optimize: the original's hold check failed", exc_info=True)
            failed_route("how the original's parts hold together", exc)
    pattern_note = ""
    pattern_joined = False                             # v1.8 (E5c): the pattern's units print joined (a fact)
    if info.separate:
        # a static arrangement of like bodies closer than the print gap is a design case like the coasters: the
        # geometry is adjusted, keeping the unit cell count — a pattern, not loose parts to spread (`static_pattern`, [VERIFY: maintainer])
        try:
            pat = static_pattern(orig)
        except Exception as exc:                       # never fatal: separate parts, as before
            log.warning("optimize: the pattern check failed", exc_info=True)
            failed_route("the pattern check (like separate bodies)", exc)
            pat = None
        if pat is not None:
            info = BodyInfo(info.bodies)
            # v1.7: whether the units print joined is said plainly, against the print gap
            from .joints import joint_gap_mm
            g_pat, _ = joint_gap_mm(profile, "ceramic", n_layers=orig.n_layers)
            joined = float(pat["gap_um"]) < g_pat * 1000.0 - 1e-6
            pattern_joined = bool(joined)
            pattern_note = (f"the model is a pattern of {pat['n']} like separate bodies ({pat['nx']} × {pat['ny']}), "
                            f"{pat['gap_um']:.0f} µm apart where they come closest: they are not spread over the plate "
                            "as loose parts; a redesign of such a pattern (fewer, larger units, or the same count "
                            "resized so the gaps open) is not built yet, and "
                            + (f"its gaps are narrower than the {g_pat * 1000:.0f} µm print gap, so the units print "
                               "joined" if joined else
                               "where the gaps are narrower than the print gap the units print joined"))
    nb = info.bodies
    truss = ("abstract_members" in diag.suggested_ops and "abstract_members" in ops
             and truss_found(orig, profile))
    log.info("optimize: %r, truss %s", info, truss)
    crit = float(profile.critical_angle_deg)
    chains = _chains(intent, diag, ops, crit, allow_removal, info, truss=truss)
    # 1.9 (row D1d): a thin-bar network (a cage, a Voronoi shell, a lattice skin) is recognised; its three designs —
    # the bars thickened, the solid shape, a coarser pattern — are tried after every other chain, beside them
    net_find = None
    net_reps: dict = {}                                # the network operators' reports of this run, by kind
    if orig.n_layers and not info.articulated and not info.separate:
        try:
            net_find = NW.find_bar_network(orig, profile, cancel=can, genus=net_genus)
        except Cancelled:
            raise
        except Exception as exc:                       # never fatal: no network designs, said
            log.warning("optimize: the bar-network check failed", exc_info=True)
            failed_route("the thin-bar network check", exc)
            net_find = None
        if net_find is not None and net_find.found and all(o in ops for o in NW.NETWORK_OPS):
            chains = list(chains) + NW.chains(intent)
    env = silhouette_envelope(orig, profile)
    has_detail = any(r.code == "DETAIL" for r in diag.reasons)
    # v1.1 fix round 3 (E1, items 16–18): every chain starts from the redesign that keeps the design
    # elements — a bore or a hole the original prints mostly closed widened with a wall, a space (a room an opening
    # looks into, …) held open on a column with corbelled capitals — and one slice of it decides each element's
    # viability (`openings.redesign`; F1's `widen_bores` is its first step).  Cached for the other intent.
    start, keep_reps = orig, []
    alt_start, alt_reps = None, []
    mark("design-element redesign")
    t_rd = clk()
    rd_stop: Optional[str] = None                      # the redesign stopped by its budget: the line that says so
    if elems and not keep_rooms:
        # v1.6 (the 1.5 route, `optimize`'s fallback): the cached elements stay as the first run left them — this run
        # judges copies, every one unredesigned (viable None) until the redesign below, which leaves the rooms out
        import dataclasses
        elems = [dataclasses.replace(e, viable=None, redesign="", share_redesign=None, share_redesign_design=None,
                                     info={}) for e in elems]
    if elems:
        from . import openings as OPN
        rbud = None                                    # the redesign's own budget (the run's: as an articulated
        try:                                           # chain's), so a model with many holes never hangs the app
            rd = _KEEP_CACHE.get(dkey) if keep_rooms else None
            if rd is None:
                pr.emit("diagnose", "redesigning the design elements so they print (holes, bores, rooms)" if keep_rooms
                        else "redesigning the holes and bores so they print (the rooms as they are, as in 1.5)", 0.2)
                rbud = _Budget(can, budget_of(True), MEM_BUDGET_MB)
                rd = OPN.redesign(orig, profile, elems if keep_rooms else [e for e in elems if not e.is_space],
                                  height_um=height_um, cancel=rbud, views0=_VIEWS0.get(dkey),
                                  slice_fn=lambda s_: slice_sections(s_, profile, name=base, cancel=rbud))
                rbud.close()                           # a stop that fired but did not land is raised here
                rbud = None
                if keep_rooms:                         # (the 1.5 route's redesign is never cached: the first run's is)
                    _VIEWS0.clear()
                    _KEEP_CACHE.clear()
                    _KEEP_CACHE[dkey] = rd
            start, keep_reps = rd.stack, list(rd.reports)
            alt_start, alt_reps = rd.alt, list(rd.alt_reports or [])
        except Cancelled:
            if rbud is not None:
                rbud.close(settle=False)
            if rbud is None or can.cancelled or rbud.why is None:
                raise                                  # the user's cancel
            what = "memory" if rbud.kind == "memory" else ("work" if rbud.by_work else "time")
            amount = (f"{rbud.mem_mb:.0f} MB" if what == "memory" else
                      f"{rbud.seconds:g} s" if rbud.seconds is not None else "")
            rd_stop = (f"the design-element redesign stopped at its {what} budget"
                       + (f" ({amount})" if amount else "") + ", so every redesign starts from the design as it is")
            log.info("optimize: %s", rd_stop)
            start, keep_reps = orig, []
            for e in elems:
                e.viable = None
        except Exception as exc:
            if rbud is not None:
                rbud.close(settle=False)
            log.warning("optimize: the element redesign failed", exc_info=True)
            failed_route("the design-element redesign (every design then starts from the model as it is)", exc)
            start, keep_reps = orig, []
            for e in elems:
                e.viable = None
        _release_memory()
    t_redesign = clk() - t_rd
    if keep_reps and not info.articulated:            # the redesign alone is a candidate too (it keeps the most of the
        chains = [(REDESIGN_CHAIN, [])] + list(chains)  # elements; a support on top of it can fill part of a room)
        if alt_start is not None:                      # a socket kept clear: its column version too
            chains.insert(1, (SOCKET_COLUMN_CHAIN, []))
    out: list[Candidate] = []
    run_notes: list[str] = []
    unchecked: list[str] = []                          # v1.8 (E5b): designs not offered as the elements were not found
    defects: list[dict] = []                           # v1.8 (E5c): designs whose check could not be completed
    fused_notes: list[str] = []                        # v1.8 (E5c): the Jointed designs not offered for a fused link
    if pattern_note:
        run_notes.append(pattern_note)
    skipped: list[dict] = []
    dropped: list = []                                 # (chain, why) — chains whose design still failed after repair
    closed: list = []                                  # (chain, why) — chains whose design closes an element
    # 1.9 (D1a): the designs that print but close an element, scored aside — offered only when no printable design
    # keeps every element (`least_lost` of them); each {"cand", "said": its "not offered" note and record, "chain",
    # "notes"}.  Their scoring is left out of the run's aim (`t_lossy`): the chains tried are the ones tried before
    lossy: list = []
    t_lossy = [0.0]
    size_hints: list = []                              # heights (µm) that would let a dropped design print
    closest: dict = {}                                 # v1.3: a probe's best failing redesign (`_keep_closest`)
    t_repair = [0.0]                                   # seconds spent in repairs (left out of the run's aim)
    t_score = [0.0]                                    # v1.6.0: seconds spent scoring (left out, up to its credit)
    t_gate = [0.0]                                     # v1.1 G: seconds spent in the offer gate (left out too)
    # v1.6.0 (the 1.5-regression gate): two more shares left out, so a run tries at least the
    # chains 1.5.0 tried — the walls under ledges the support operator now adds (new in 1.6: `envelope.gusset_seconds`)
    # and the element redesign's own design (REDESIGN_CHAIN / SOCKET_COLUMN_CHAIN), whole: 1.6's repair now often
    # makes it print, and once it did, it alone held the run's aim (Benchy at 470 µm, the 1.5 route: its repair took
    # 551 s of CPU, and no chain with a support was tried — 1.5.0 offered two).  Nor does that design start the
    # budget: the chains after it run as they did when it did not print
    t_new = [0.0]
    t_alone = [0.0]
    t_hand = [0.0]                                     # the hand-over of scored designs (left out too)
    alone_ids: set = set()                             # the element redesign's own designs among `out` (by id)
    alone_snap: list = [None]                          # (CPU, repair, gate, score, new) when such a chain started
    from .envelope import gusset_seconds

    def settle_alone() -> None:
        """The element redesign's own chain is over: all of its time left out, none of its shares counted."""
        if alone_snap[0] is None:
            return
        c0, r0, g0, s0, n0, h0, l0 = alone_snap[0]
        alone_snap[0] = None
        t_alone[0] += clk() - c0
        t_repair[0], t_gate[0], t_score[0], t_new[0], t_hand[0], t_lossy[0] = r0, g0, s0, n0, h0, l0
    cache: dict = {}
    guarded: dict = {}                                 # operators the silhouette guard rejected on the original
    seen: set = set()                                  # fingerprints of every design scored (also the dropped ones)
    pins_small = None                                  # v1.6.0: the pin chain's "too small for pins" record (below)
    pins_apart = False                                 # the pin chain laid a loose part apart (its in-place fallback)
    pin_runs: dict = {}                                # 1.7a: each pin chain's links and fate
    chain_of: dict = {}                                # id(candidate) → the chain that made it
    n_keep = max(1, int(max_candidates))
    if info.separate:                                  # one design of separate parts
        n_keep = 1
    elif info.articulated:                             # both options are always offered
        n_keep = max(n_keep, 2)
    if sink is not None:                               # what a stopped-early result needs to rank its designs
        sink.ctx = dict(n_keep=n_keep, articulated=bool(info.articulated), base=base, diagnosis=diag,
                        original=original, failed=failed)
    span = 0.7 / max(1, len(chains))

    solid_why = ""                                     # v1.2 B2: why the bridged Solid body gave no candidate
    jointed_why = ""                                   # v1.3: why the jointed chain gave no candidate
    separate_why = ""                                  # why the Separate parts with every part whole gave no design

    def skip_rec(kind_: Optional[str], cname_: str, reason: str, text: str, bud_=None, height_um=None) -> None:
        skipped.append({"output": kind_, "chain": cname_, "reason": reason,
                        "seconds": round(float(bud_.elapsed()), 1) if bud_ is not None else 0.0,
                        "budget_s": (bud_.seconds if bud_ is not None else None), "text": text})
        if ledger and "_at" in ledger[-1]:
            ledger[-1].setdefault("reasons", []).append(reason)
        if by_work():                                  # its seconds are seconds of work (the same anywhere)
            skipped[-1]["budget"] = "work"
        if height_um is not None:                      # v1.1 fix round 2 (F4): the height computed for what still
            skipped[-1]["height_um"] = float(height_um)    # failed (`_pillar_size_um`, ours) — a way forward

    def defect(exc: Exception, cname_: str, chain_: str, kind_: Optional[str], bud_) -> None:
        """1.7a: a design whose making raised (GEOS's TopologyException in its slice, …) is not
        offered, and the run goes on: one note and one skipped record name it a defect, in plain words."""
        nonlocal solid_why, jointed_why, separate_why
        from shapely.errors import GEOSException
        said = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        why_d = (("the geometry library failed" if isinstance(exc, GEOSException) else exc.__class__.__name__)
                 + f" while it was made ({said}); a defect, not a reason about the design")
        if isinstance(exc, CheckError):                # v1.8 (E5): a check of the design raised
            why_d = said
        if getattr(exc, "ajslice_elements_unchecked", False):   # v1.8 (E5b): the elements were not found — said
            why_d = ELEMENTS_UNCHECKED_DESIGN          # once for the run (its one failed route, its first note), this
            txt = f"{cname_}: not offered — {why_d}"   # design named in its list
            log.warning("optimize: %s", txt)
            if cname_ not in unchecked:
                unchecked.append(cname_)
        elif isinstance(exc, CheckError):              # v1.8 (E5c): a check that could not be completed — a fact of
            check_ = getattr(exc, "ajslice_check", None) or "a check of the design"   # the run, said once for it
            why_d = f"its {check_} could not be completed (a defect of the program)" if not check_.startswith("a ") \
                else "a check of it could not be completed (a defect of the program)"
            txt = f"{cname_}: not offered — {why_d}"
            log.warning("optimize: %s (%s)", txt, said)
            err_ = getattr(exc, "ajslice_error", None) or said
            if not any(d["check"] == check_ for d in defects):   # one failed route per check, when it first fails,
                failed.append({"route": check_, "why": err_})     # with the error itself (the sentence is the run's)
            defects.append({"chain": cname_, "check": check_, "error": err_})
        else:
            txt = f"{cname_}: not offered — {why_d}"
            log.warning("optimize: %s", txt, exc_info=True)
            failed_route(cname_, exc)
            run_notes.append(txt)
        skip_rec(kind_, cname_, "defect", txt, bud_)
        if info.articulated and chain_ == SOLID_BRIDGE_CHAIN:
            solid_why = why_d
        if info.articulated and kind_ == "jointed" and chain_ == JOINTED_PINS_CHAIN:
            jointed_why = why_d
        if chain_ in (JOINTED_PINS_CHAIN, JOINTED_INPLACE_CHAIN):
            pin_runs.setdefault(chain_, {"links": []})["why"] = why_d
        if info.separate and chain_ == SEPARATE_CHAIN:
            separate_why = why_d
    # Chains held back (docs/explanation/optimizer.md).  In this pass a room is held open on columns and, when it offers
    # nothing, the 1.5 route runs instead (`fallback`) and this pass's answer is not shown.  A chain whose design
    # already closes an element the gate keeps (`elements.lost_in_design`) is never offered, so its slice, repair and
    # gate are held back while the pass has no design.  When the 1.5 route answers, they are never done.  When this
    # pass's answer is shown after all (a later chain gives a design, or the 1.5 route offers nothing either), the
    # pass is run again with nothing held (`_Restart`), from the state it started in: its answer is the one it gave
    # before, word for word.
    can_hold = bool(fallback is not None and keep_rooms and elems and not probe and not info.articulated
                    and not info.separate and any(getattr(r, "op", "") == "support_spaces" for r in keep_reps))
    held: list = []
    alt_box: list = [None]                              # the 1.5 route's answer, when it ran from here
    import copy
    metas0 = [(s_, copy.deepcopy(s_.meta)) for s_ in (start, alt_start) if s_ is not None] if can_hold else []

    def restart():
        for s_, m_ in metas0:                          # (a chain's steps write into the redesign's meta)
            s_.meta.clear()
            s_.meta.update(m_)
        raise _Restart()

    def queue():
        for i_, cc_ in enumerate(chains):
            if held and out:
                restart()
            yield i_, cc_
        if held and out:
            restart()
        if held:                                       # nothing offered here: the 1.5 route
            settle_alone()
            mark(None)
            cache.clear()
            _release_memory()
            alt = fallback()
            if not len(alt) or _lost_offered(alt):     # (1.9, D1a: designs that lose elements — this pass is run
                restart()                              #  again too, and the one that loses fewer is shown)
            alt_box[0] = alt
    for i, (cname, chain) in queue():
        settle_alone()
        mark(f"chain {i + 1}/{len(chains)}: {cname}")
        chain_name = cname
        lo = 0.22 + i * span
        if i:
            _prune_cache(cache, [c for _, c in chains[i:]])
        if (chain and chain[0][0] in FALLBACK_OPS and nb < 2     # (v1.6.0: as when the element redesign's own
                and any(c.metrics is not None and c.metrics.fail_layers == 0     # design did not print, as in 1.5)
                        for c in out if id(c) not in alone_ids)):
            log.info("optimize: %s skipped — a support candidate already prints (fallback only for one body)", cname)
            continue
        if cname == LAST_RESORT and out:
            continue
        if info.separate and i and any(_prints(c) and not jointed_fused_links(c) for c in out):
            continue                                   # (the parts print whole: no cut is tried)
            #                                            v1.7: a design
            #                                            whose parts print as one piece where they are is no answer
        if info.articulated and cname == SOLID_FALLBACK_CHAIN and any(_kind_of(c) == "solid_body" for c in out):
            continue                                   # v1.2 B2: the bridged Solid body is in hand — no remake
        if cname == JOINTED_INPLACE_CHAIN and not pins_apart:
            continue                                   # (nothing was laid apart: the same design as the pin chain's)
        if info.articulated and cname in (JOINTED_FALLBACK_CHAIN, JOINTED_INPLACE_CHAIN) and any(
                _kind_of(c) == "jointed" and _prints(c) and not jointed_fused_links(c)
                # v1.7 (chain3: three separate rings, or three slotted rings, are the
                # options offered): beside a design with slotted loops the loose parts are offered as their own design
                and not (cname == JOINTED_FALLBACK_CHAIN and slotted_links(c)) for c in out):
            continue                                   # v1.3: the joints gave a Jointed design — no loose fallback
            #                                            (v1.6: only one that will be offered — a Jointed
            #                                            design dropped later for a FAIL or a fused link leaves Loose
            #                                            parts to be attempted)
        if cname == NW.SOLID_CHAIN and any(NW.network_op(c.ops) == "network_thicken" for c in out):
            txt = f"{cname}: not tried — the thickened bars keep the pattern"     # 1.9 (row D1b): only instead of them
            run_notes.append(txt)
            skip_rec(None, cname, "network", txt)
            continue
        # the run's aim leaves out the time the repairs took (v1.1): every candidate now pays for its own 0-FAIL
        # repair, and without this the second chain hardly ever started on Benchy (the chain budget still counts it)
        key_chain = info.articulated and bool(chain) and chain[0][0] in KEY_OPS
        okind = _output_kind(chain, info.articulated)
        if (any(id(c) not in alone_ids for c in out) and not key_chain and not no_limit and cname not in NW.CHAINS
                and clk() - t_start - min(t_repair[0], REPAIR_TIME_CREDIT_S) - t_redesign - t_gate[0]
                - min(t_score[0], SCORE_TIME_CREDIT_S) - t_new[0] - t_alone[0] - t_hand[0] - t_lossy[0]
                > TIME_BUDGET_S):
            txt = (f"{cname}: not tried — the run is past its work budget ({TIME_BUDGET_S:.0f} s of work at the "
                   "reference speed)" if by_work() else
                   f"{cname}: not tried — the run is past its {TIME_BUDGET_S:.0f} s budget")
            run_notes.append(txt)
            skip_rec(okind, cname, "run_time", txt)
            log.info("optimize: %s not tried (time budget)", cname)
            continue
        alone_chain = chain_name in (REDESIGN_CHAIN, SOCKET_COLUMN_CHAIN) and not key_chain
        if alone_chain:                                # (its time is left out when the next chain starts)
            alone_snap[0] = (clk(), t_repair[0], t_gate[0], t_score[0], t_new[0], t_hand[0], t_lossy[0])
        pr.emit("operators", f"candidate {i + 1}/{len(chains)} ({cname}): redesigning", lo)
        # (the element redesign alone gets the articulated chains' budget: its repair works on the whole design)
        bud = _Budget(can, budget_of(key_chain or cname == REDESIGN_CHAIN), MEM_BUDGET_MB)
        skip = None
        skip_reason = None
        lossy_now = False                              # 1.9 (D1a): it prints but closes an element (scored aside)
        inside_used = False                            # 1.9 (D1e): its repair closed a gap inside one body
        chain_h = None
        gate: dict = {}
        st = reps = res = None
        try:
            col = chain_name == SOCKET_COLUMN_CHAIN
            g_0 = gusset_seconds()
            try:
                chain_run = chain
                if chain_name in NW.CHAINS:            # 1.9: a network design's verdict before its support is built
                    _s0, r0, n0 = _run_chain(start, profile, intent, chain[:1], ops, bud, cache, env, guarded,
                                             exempt=GUARD_EXEMPT)
                    if NW.chain_verdict(chain_name, r0, n0, dict(net_reps), None):
                        chain_run = chain[:1]          # (not offered: no support for it — the reason is said below)
                    _s0 = None
                st, reps, notes = _run_chain(alt_start if col else start, profile, intent, chain_run, ops, bud, cache,
                                             env, guarded, exempt=KEY_OPS if info.articulated else GUARD_EXEMPT)
            finally:                                   # v1.6.0: the walls under ledges, left out of the run's aim
                t_new[0] += gusset_seconds() - g_0
            if chain_name in (JOINTED_PINS_CHAIN, JOINTED_INPLACE_CHAIN):
                pin_runs[chain_name] = {"links": [dict(e) for r_ in (reps or []) if getattr(r_, "op", "") ==
                                                  "articulate_chevron" for e in ((getattr(r_, "params", None) or {})
                                                                                 .get("links") or [])
                                                  if isinstance(e, dict)]}
            if chain_name == JOINTED_PINS_CHAIN:
                pins_apart = any(isinstance(e, dict) and e.get("apart") for r_ in (reps or [])
                                 if getattr(r_, "op", "") == "articulate_chevron"
                                 for e in ((getattr(r_, "params", None) or {}).get("links") or []))
            if info.articulated and pins_small is None:  # v1.6.0: kept even when this chain's design is dropped
                pins_small = next(((getattr(r_, "params", None) or {}).get("pins_too_small") for r_ in (reps or [])
                                   if (getattr(r_, "params", None) or {}).get("pins_too_small")), None)
            if col and st is not None:
                st.meta["socket_column"] = True
            lost_key = [o for o, _ in chain if o in KEY_OPS and o not in {r.op for r in (reps or [])}]
            net_skip = NW.chain_verdict(chain_name, reps, notes, net_reps, st) if chain_name in NW.CHAINS else None
            # v1.1 fix round 3 (E1): a chain that changes nothing on the element redesign gives the redesign itself
            # (it is a change: a hole widened, a room held open) — once, the next ones are the same design
            base_only = not reps and bool(keep_reps)
            fp = _fingerprint(st) if (reps or base_only) else None
            if not reps and not base_only:
                skip = f"no operator changed the design ({'; '.join(notes)})"
            elif lost_key:                             # the chain's point did not apply: no support-only stand-in
                skip = f"{', '.join(lost_key)} did not apply ({'; '.join(notes)})"
                skip_reason = "not_applied"
            elif net_skip:                             # 1.9 (rows D1b, D1g): too much merges / no more of the look
                skip = net_skip
                skip_reason = "network"
            elif any(_same_stack(st, c.stack) for c in out) or (fp in seen and not any(_fingerprint(c.stack) == fp
                                                                                        for c in out)):
                skip = "same design as an earlier candidate"
            else:
                seen.add(fp)
                if keep_reps:
                    reps = list(alt_reps if col else keep_reps) + list(reps)
                reps = _with_warnings(reps, [n for n in notes if "nothing to change" not in n])
                cname = candidate_name(reps, profile)
                st.meta["intent"] = intent
                st.meta["candidate"] = cname
                cand_name = safe_command_name(f"{base}_opt{len(out) + 1}")   # renamed by rank below
                if can_hold and not out and not key_chain and not col and not NW.losses_said(reps) \
                        and EL.lost_in_design(elems, st, profile, skip_kinds=_retiled_kinds(reps)):
                    held.append(cname)                 # never offered: no slice, repair or gate while held
                    raise _HeldBack()
                res = slice_sections(st, profile, name=cand_name, progress=pr.sub(lo + 0.3 * span, lo + 0.5 * span,
                                                                                 f"candidate {i + 1}: "), cancel=bud)
                _raise_check_error(res)                # v1.8 (E5): a check that raised — a defect, never repaired
                t_r = clk()
                n_hints = len(size_hints)
                if chain_name in (REDESIGN_CHAIN, SOCKET_COLUMN_CHAIN) and not key_chain:
                    # the redesign alone keeps the original's own FAIL layers; when they are more than a local repair
                    # works on, only a chain with a support can print it — said so, and not counted as a design that
                    # still failed (Benchy at 300-LFP: 105 of 250 layers, the original's 106 less one)
                    from .repair import fail_layers as _fl
                    bad0 = _fl(res)
                    if (len(bad0) > REPAIR_MAX_FAIL_SHARE * max(1, st.n_layers)
                            and len(bad0) > REPAIR_MAX_FAIL_LAYERS):
                        nf0 = int(original.get("fail_layers") or 0) if isinstance(original, dict) else 0
                        skip = (f"on its own it fails on {len(bad0)} of {st.n_layers} layers"
                                + (f" (the original on {nf0})" if nf0 else "")
                                + ", more than a repair works on; the chains below start from it with a support")
                        skip_reason = "base_only"
                        raise _BaseOnly()
                st_pre, reps_pre = st, list(reps or [])   # (1.7a row I: the design before its repair, for the note)
                # 1.9 (D1e): a support may close a gap inside one body — for a design of one piece (not a linked or
                # separate design, not a key chain), and only while no design that prints is in hand (else such a
                # design could not be offered: the repair is then as before)
                inside_ok = bool(allow_loss and not probe and not key_chain and not info.articulated
                                 and not info.separate and not any(
                                     _prints(c) and not (_kind_of(c) == "jointed" and jointed_fused_links(c))
                                     for c in out))
                rinfo: dict = {}
                try:
                    st, reps, res, skip = _repaired(st, reps, res, profile, intent, allow_removal, bud, cand_name, pr,
                                                    lo + 0.5 * span, f"candidate {i + 1}/{len(chains)} ({cname})",
                                                    always=key_chain, hints=size_hints, inside_body=inside_ok,
                                                    info=rinfo)
                finally:                               # (the rounds that may close a gap: left out of the aim, as
                    t_in = float(rinfo.get("inside_body_s", 0.0))   # the designs they make are scored aside)
                    t_repair[0] += clk() - t_r - t_in
                    t_lossy[0] += t_in
                inside_used = bool(rinfo.get("inside_body")) and skip is None
                chain_h = size_hints[-1] if len(size_hints) > n_hints else None
                if skip is None:                       # v1.1 G: THE OFFER GATE — only a design its STL can carry
                    t_g = clk()          # (the run's cancel only: its slice never stops a chain)
                    try:
                        with bud.paused():
                            st, reps, res, skip = stl_gate(st, reps, res, profile, intent=intent,
                                                           allow_removal=allow_removal, cancel=can, name=cand_name,
                                                           info=gate)
                    finally:
                        t_gate[0] += clk() - t_g
                    if skip is None:
                        st.meta["stl_gate"] = dict(gate)
                if skip is None and okind == "jointed":
                    # v1.1.1 FIX11 THE HOLD GATE: a Jointed design whose links do not hold as it says (its own
                    # sections, and its plain sections — the STL as it reopens) is never offered
                    t_g = clk()
                    try:
                        with bud.paused():
                            from .hold import hold_gate
                            why_h, h_own = hold_gate(st, reps, profile, cancel=can)
                            h_plain = {}
                            if why_h is None:
                                why_h, h_plain = hold_gate(st, reps, profile, plain=True, cancel=can)
                    finally:
                        t_gate[0] += clk() - t_g
                    st.meta["hold_gate"] = {"design": h_own, "stl": h_plain}
                    if why_h is not None:
                        try:                           # 1.7a row I: when the repair is what broke the hold, say so
                            with bud.paused():
                                why_h += repair_broke_hold(st_pre, reps_pre, reps, profile, can)
                        except Exception:              # a note never stops the run
                            log.warning("optimize: the hold before the repair was not checked", exc_info=True)
                        skip, skip_reason = why_h, "hold"
                if skip is not None and skip_reason == "hold":
                    pass                               # (not a design that still FAILs: said in notes / skipped)
                elif skip is not None:
                    dropped.append((cname, skip))
                    skip_reason = STL_GATE if gate else "fails"
                    if probe:                          # v1.3: the closest attempt (fewest FAIL layers)
                        _keep_closest(closest, st, reps, res, cname, gate, skip)
                elif elems:
                    # v1.1 F1: every element of the original, judged in this candidate's own slice (the .lsp's paths)
                    try:
                        dv = EL.design_views(st)
                        pv = EL.printed_views(res, profile)
                        retiled = any(r.op == "lattice_coarsen" and (r.params or {}).get("kind") != "art" for r in reps)
                        # (1.9: a thin-bar network's design leaves its pattern's holes to its own report)
                        judged = EL.judge(elems, st, res, profile, height_um=height_um,
                                          skip_kinds=NW.skip_kinds(reps) or (("hole",) if retiled else ()),
                                          views=(dv, pv), socket_column=col)
                        st.meta["elements_judged"] = judged
                        st.meta["art_openings_kept"] = _art_openings_kept(chain, cache, start, pv, profile)
                        lost = [j for j in judged if j["status"] == "lost"]
                        # (1.9: the solid shape and the coarser pattern replace a network's pattern: an element they
                        #  close is said with the design, by name, and ranks it down — never a veto)
                        if lost and not key_chain and not NW.losses_said(reps):     # THE GATE: never shown silently
                            skip = "it closes " + "; ".join(j["text"].replace("closes ", "", 1) for j in lost[:3])
                            skip_reason = "elements"
                            closed.append((cname, skip))
                            # 1.9 (D1a): it prints — kept aside, scored, and offered when no design keeps them all
                            lossy_now = bool(allow_loss and not probe)
                    except Exception as exc:           # v1.8 (E5): the element gate that could not judge never lets
                        if isinstance(exc, Cancelled):  # the design through: a defect of this design, not offered
                            raise
                        log.warning("optimize: element judging failed on %s", cname, exc_info=True)
                        raise _check_error_of(_check_error_text("element check (holes, bores, rooms kept)", exc),
                                              "element check (holes, bores, rooms kept)", _error_said(exc)) from exc
                if skip is None and inside_used:       # 1.9 (D1e): it prints only with a support in a gap of its
                    skip = ("it prints only with a support that closes a gap inside one body ("   # body — offered
                            + inside_words(reps) + ")")                       # only when no other design prints
                    skip_reason = "inside_body"
                    lossy_now = True
                if skip is None:
                    _raise_check_error(res)            # v1.8 (E5): the slice it would be offered with
                    if elem_err is not None:           # (the element check could not run on the original)
                        exc_u = CheckError(elem_err)
                        exc_u.ajslice_elements_unchecked = True     # (E5b: said once for the run, `defect`)
                        raise exc_u
            bud.close()                                # a stop that fired but did not land is raised here
        except _HeldBack:
            bud.close(settle=False)
            st = reps = res = None
            continue
        except _BaseOnly:                              # (the element redesign alone: see above)
            bud.close(settle=False)
        except Cancelled:
            bud.close(settle=False)
            if can.cancelled or bud.why is None:
                raise                                  # the user's cancel
            txt = f"{cname}: stopped — {bud.why}"
            run_notes.append(txt)
            skip_rec(okind, cname, bud.kind or "budget", txt, bud)
            if info.articulated and chain_name == SOLID_BRIDGE_CHAIN:
                solid_why = f"it stopped — {bud.why}"
            if info.articulated and okind == "jointed" and chain_name == JOINTED_PINS_CHAIN:
                jointed_why = f"it stopped — {bud.why}"
            if chain_name in (JOINTED_PINS_CHAIN, JOINTED_INPLACE_CHAIN):
                pin_runs.setdefault(chain_name, {"links": []})["why"] = f"it stopped — {bud.why}"
            if info.separate and chain_name == SEPARATE_CHAIN:
                separate_why = f"it stopped — {bud.why}"
            log.info("optimize: %s stopped: %s", cname, bud.why)
            st = reps = res = None
            _release_memory()
            continue
        except Exception as exc:                       # 1.7a: one design's error (GEOS's
            bud.close(settle=False)                    # TopologyException in its slice) never ends the run — a defect
            defect(exc, cname, chain_name, okind, bud)     # of this design, said; the designs already made are kept
            st = reps = res = None
            _release_memory()
            continue
        except BaseException:
            bud.close(settle=False)                    # any other error ends the watch too: a watchdog left running
            raise                                      # would raise Cancelled into this thread long after the chain
        if skip is not None:
            log.info("optimize: %s — %s", cname, skip)
            if skip_reason is None:
                # v1.2 B2 ("both options every time"): an articulated half is never dropped without a record — "same
                # design as an earlier candidate" / "no operator changed the design" were silent before.  v1.6
                # every chain tried and not offered leaves one note, articulated or not
                skip_reason = "not_offered"
            if info.articulated and chain_name == SOLID_BRIDGE_CHAIN:
                solid_why = str(skip)
            if info.articulated and okind == "jointed" and chain_name == JOINTED_PINS_CHAIN:
                jointed_why = str(skip)
            if chain_name in (JOINTED_PINS_CHAIN, JOINTED_INPLACE_CHAIN):
                pin_runs.setdefault(chain_name, {"links": []})["why"] = str(skip)
            if info.separate and chain_name == SEPARATE_CHAIN:
                separate_why = str(skip)
            if skip_reason is not None:
                txt = f"{cname}: not offered — {skip}"
                run_notes.append(txt)
                skip_rec(okind, cname, skip_reason, txt, bud, height_um=chain_h if skip_reason == "fails" else None)
                if skip_reason == STL_GATE:            # v1.1 G: the layers its STL would fail on, and what it cost
                    skipped[-1].update(layers=list(gate.get("layers") or []),
                                       gate_seconds=gate.get("seconds"))
                elif gate.get("stl_refused"):          # v1.6 (D4): dropped for itself — its STL verdict kept too
                    skipped[-1].update(layers=list(gate.get("layers") or []), stl_refused=gate["stl_refused"],
                                       gate_seconds=gate.get("seconds"))
            if lossy_now and (any(_prints(c) and not (_kind_of(c) == "jointed" and jointed_fused_links(c))
                                  for c in out)
                              or any(lost_set(r["cand"]) < frozenset(
                                  _loss_key(j) for j in (st.meta.get("elements_judged") or [])
                                  if j.get("status") == "lost") for r in lossy)):
                lossy_now = False                      # (it could not be offered: a design that prints is in hand, or
                #                                        one that loses less — not scored, as before)
            if not lossy_now or check_errors(res):     # (a check that raised: a defect — never offered, as before)
                st = reps = res = None
                _release_memory()
                continue
            # 1.9 (D1a): said as not offered (as before); taken back if it is offered after all (`lossy`)
            lossy_said = (txt, skipped[-1], (cname, skip))
            lossy_notes: list = []
            t_l0, ts_0 = clk(), t_score[0]
        st.meta.pop("keep_open_elements", None)       # (the repair's keep-out: not carried with a shown candidate)
        st.meta.pop("keep_open", None)                # (v1.2 B1: G5's room for the assembled parts, the same)
        if info.separate:                              # "Separate, not articulated"
            import dataclasses
            cname = SEPARATE_CHAIN                     # (G5's own label too: the card and the summary say the same)
            reps = [dataclasses.replace(r, params={**(r.params or {}), "jointed_label": SEPARATE_CHAIN,
                                                   "separate_parts": True}, summary=separate_summary(r))
                    if getattr(r, "op", "") == "articulate_chevron" else r for r in reps]
            if chain_name != SEPARATE_CHAIN:           # (a cut: each link says how much of its part it removes)
                cut_shares(reps, start)
        elif info.articulated:                         # Exactly two outputs, named for what they are
            cname = articulated_name(reps, cname)
        else:
            cname = candidate_name(reps, profile, kept_openings=st.meta.get("art_openings_kept"))
        if info.separate or info.articulated:          # 1.7a row F: support under a part laid apart is named
            try:
                apart_support(reps, orig, st)
            except Exception:                          # a record line never stops the run
                log.warning("optimize: the support under a part laid apart was not measured", exc_info=True)
        st.meta["candidate"] = cname
        settle_flags(st, res, profile)                # v1.5 (B1): touching by design; a widened bore's GAP in its line
        st.meta["chain_seconds"] = round(float(bud.elapsed()), 1)     # v1.1 F1: what each output took (ours)
        res.plan.extra_header.append(optimized_line(st, intent, reps))
        pr.emit("score", f"candidate {i + 1}/{len(chains)} ({cname}): scoring against the original", lo + 0.8 * span)
        # v1.3: a Jointed design whose parts print laid apart is scored AS ASSEMBLED (each
        # moved part back by its offset) — the laid-apart plate against the original read as a worse match than it is
        # — but a design of loose parts only is scored and counted AS IT PRINTS (laid apart): nothing assembles it
        st_score = None
        # (a Separate parts design laid apart is scored with each part back in its place: moving a whole part is no
        #  change to the part; what prints, and its slice, stay the laid-apart one)
        if okind == "jointed" and (assembles(reps) or info.separate):
            try:
                st_score = assembled_stack(st, reps)
            except Exception:                          # never fatal: scored as printed
                log.warning("optimize: the assembled pose of %s could not be built", cname, exc_info=True)
        t_s = clk()
        try:
            m = compare(orig, st_score if st_score is not None else st, profile=profile, result=res)
        except Exception as exc:                       # (row D: its scoring too — a defect of this design, not the
            if isinstance(exc, Cancelled):             #  run's end)
                raise
            if lossy_now:                              # (1.9, D1a: already said as not offered — left so)
                log.warning("optimize: %s (it closes an element) could not be scored", cname, exc_info=True)
                t_lossy[0] += clk() - t_l0
                t_score[0] = ts_0
            else:
                defect(exc, cname, chain_name, okind, bud)
            st_score = st = reps = res = None
            _release_memory()
            continue
        finally:
            t_score[0] += clk() - t_s
        tp = turned_in_assembly(reps) if okind == "jointed" else []
        if tp:                                         # (v1.7 round 2: said, never hidden)
            st.meta["scored_turned_as_printed"] = tp
            (lossy_notes if lossy_now else run_notes).append(f"{cname}: part{'s' if len(tp) != 1 else ''} {', '.join(map(str, tp))} print"
                             f"{'' if len(tp) != 1 else 's'} turned; its scores leave "
                             f"{'them' if len(tp) != 1 else 'it'} where and as {'they print' if len(tp) != 1 else 'it prints'}"
                             " (the other parts as assembled)")
        if st_score is not None:
            st.meta["scored_as"] = "assembled"
        elif okind == "jointed":
            st.meta["scored_as"] = "as printed"
        if okind is not None:                          # one count of parts: the joint code's (G5 / G4 report)
            joint_bodies(m, reps, st)
        st_score = None
        cand = Candidate(name=cname, intent=intent, ops=reps, stack=st, metrics=m, result=res)
        if has_detail:                                 # does the candidate still lose a detail in print?
            try:
                st.meta["detail_lost"] = bool(detail_reasons(st, profile))
            except Exception as exc:                   # v1.8 (E5): said with the design, never a silent "kept"
                if isinstance(exc, Cancelled):
                    raise
                log.debug("detail check failed", exc_info=True)
                st.meta["detail_check_error"] = _check_error_text("edge-detail check", exc)
        extra = [f"this candidate {t}" for _, t in element_losses(cand)]
        judged = st.meta.get("elements_judged") or []
        extra += [f"this candidate {t}" if t.startswith(("keeps", "fills", "closes")) else t
                  for t in EL.summary_lines([j for j in judged if j["status"] != "lost"])]
        if st.meta.get("detail_lost"):
            extra.append("this candidate still has an edge detail finer than one printed line (it prints smooth)")
        if st.meta.get("detail_check_error"):         # v1.8 (E5)
            extra.append(st.meta["detail_check_error"])
        extra += [f"this candidate: {t}" for t in (st.meta.get("posts_left") or [])]       # v1.5 (B1)
        if inside_used:                                # 1.9 (D1e)
            extra.append(f"this candidate: a support closes a gap inside one body ({inside_words(reps)})")
        if st.meta.get("network_why"):                # 1.9 (rows D1d, D1b, D1g): why this network design
            extra.append(str(st.meta["network_why"]))
        if info.articulated and is_solid_name(cname) and solid_why:      # v1.2 B2: why the low-poly remake
            extra.append(f"the links bridged (the Solid body's first choice) did not give a design: {solid_why}")
        if st.meta.get("scored_as") == "assembled" and getattr(m, "deviation", None) is None:
            extra.append("how close what prints stays to your model is not measured here: the parts print apart, "
                         "and the scores are taken with them assembled")
        if info.articulated and chain_name == JOINTED_INPLACE_CHAIN and jointed_why:
            extra.append(f"laid apart on the plate, the loose parts did not give a printable design ({jointed_why}); "
                         "here they are cut apart in place instead")
        if info.separate and chain_name != SEPARATE_CHAIN:
            extra.append("laid apart on the plate, whole, the parts did not give a printable design"
                         + (f" ({separate_why})" if separate_why else "") + "; here they are cut apart in place instead"
                         + (f": {cut_words(reps)}" if cut_words(reps) else ""))
        if info.articulated and chain_name == JOINTED_FALLBACK_CHAIN and jointed_why:   # v1.3: why loose parts
            extra.append(f"the joints (the Jointed design's first choice) did not give a printable design: {jointed_why}")
        if info.articulated and is_solid_name(cname) and _is_lfp(profile):
            extra.append("LFP may fracture even after drying or sintering: here the links are fused "
                         "into one body, so nothing has to move")
        # (1.9: a network design that replaces the pattern says a change of its symmetry in its own report, as the
        #  lattice operator does — the loss above is still named and ranked)
        cand.ops = _with_warnings(NW.symmetry_said(reps, (m.elements or {}).get("symmetry")), extra)
        if lossy_now:                                  # 1.9 (D1a): aside — offered at the end only when no design
            keep_lossy(lossy, {"cand": cand, "said": lossy_said, "chain": chain_name, "notes": lossy_notes},
                       n_keep + 1)                     # that keeps every element prints
            t_lossy[0] += clk() - t_l0
            t_score[0] = ts_0                          # (its scoring is in `t_lossy`, left out of the aim once)
            cand = res = st = None
            _release_memory()
            continue
        dup = next((c for c in out if _near_same(c, cand)
                    and not (info.articulated and _key_op(c) != _key_op(cand))), None)
        if dup is not None:                            # One design, two names — the better-ranked one stays
            if _rank_key(cand) < _rank_key(dup) and not is_strut_design(cand):   # (v1.6: never in place of one)
                out.remove(dup)
            else:
                log.info("optimize: %s — the same design as %s", cname, dup.name)
                cand = None
        if cand is not None and held:                  # held chains, and this pass has a design: run it again (no
            restart()                                  # design is handed over before)
        if cand is not None:
            stop_point(can)                            # a design whose scoring a stop came into is not handed over
            out.append(cand)
            chain_of[id(cand)] = chain_name
            if chain_name in pin_runs:
                pin_runs[chain_name]["name"] = cname
            if alone_chain:                            # v1.6.0: the element redesign's own design starts no budget
                alone_ids.add(id(cand))
            else:
                alone_ids.discard(id(cand))
            if sink is not None:                       # handed over as it is scored (its time left out)
                t_h = clk()
                sink.scored(cand, out)
                t_hand[0] += clk() - t_h
        cand = res = st = None
        if len(out) > n_keep:                          # one that can no longer be picked goes now, with its slice
            out.sort(key=_rank_key)                    # (a later candidate only pushes it further down)
            out = _pick_keeping_socket(out, n_keep, articulated=info.articulated)
        if sink is not None:
            sink.keep(out)
        _release_memory()
        if probe and any(_prints(c) and not (_kind_of(c) == "jointed" and jointed_fused_links(c)) for c in out):
            log.info("optimize: size probe — a printable design is in hand (%s); no further chain", out[0].name)
            break                                      # v1.3: one printable design answers the probe
    if alt_box[0] is not None:                         # the 1.5 route answered: this pass's answer is not shown
        first = Candidates([], diagnosis=diag, original=original, notes=[], why="", suggestions=[], skipped=[])
        first.rooms_supported = True
        first.alt = alt_box[0]
        first.failed_routes = list(failed)
        first.work = {"budget": _wbudget(), "units": round(_wunits(), 3), "parts": _wparts(), "steps": ledger}
        return first
    mark("final checks, ranking, 3D views")
    cache.clear()
    # 1.9 (D1a): no design that prints keeps every element — the designs that print and lose the fewest are offered
    # (`least_lost`: no other printable design loses only a part of what one of them loses), each naming every element
    # it loses; their "not offered" notes are taken back.  Ranked below any design that keeps them all (there is none)
    # (merge of D1a with D1b / D1g: a network design that replaces the pattern — the solid shape, the coarser
    # pattern — closes elements on purpose and says so; it is not a design that keeps them all, so it never hides
    # the designs that lose fewer)
    lost_offered = False
    if lossy and not any(_prints(c) and not (_kind_of(c) == "jointed" and jointed_fused_links(c))
                         and (c.stack.meta.get("network_op") not in NW.LOSSES_SAID) for c in out):
        lost_offered = offer_lossy(lossy, out, run_notes, skipped, closed, chain_of)
    # THE GUARANTEE (no optimized geometry may FAIL): a candidate with any FAIL layer in its
    # own slice is never returned (repair ran on every chain; what still failed was dropped above)
    for c in [c for c in out if not _prints(c)]:
        out.remove(c)
        try:                                           # v1.6: the note names the layer that fails
            from .repair import fail_layers as _fl
            _bad = _fl(c.result) if c.result is not None else []
        except Exception:
            _bad = []
        txt = (f"{c.name}: not offered — {c.metrics.fail_layers if c.metrics else '?'} layer(s) FAIL"
               + (f" (first at layer {_bad[0]})" if _bad else ""))
        run_notes.append(txt)
        skip_rec(None, c.name, "fails", txt)
    assert all(_prints(c) for c in out), "optimize must never return a candidate with FAIL layers"
    # v1.3 (COMMON): THE JOINTED DESIGN NEVER FUSES A LINK — only the Solid body does.  A Jointed candidate
    # with a fused link, or with fewer parts than the original (two printing as one piece), is never offered
    for c in [c for c in out if _kind_of(c) == "jointed" and jointed_fused_links(c)]:
        out.remove(c)
        # v1.6.0: when a second Jointed try with the same title is offered, the note says which
        twin = any(o.name == c.name and _kind_of(o) == "jointed" and not jointed_fused_links(o) for o in out)
        txt = (f"{c.name}" + (" (a first try)" if twin else "") + f": not offered — {jointed_fused_links(c)} link(s) "
               f"print as one piece (only the Solid body fuses)"
               + ("; the Jointed design offered is another try that keeps every part apart" if twin else ""))
        run_notes.append(txt)
        fused_notes.append(txt)                        # (v1.8 E5c: the empty run's reason reads this list)
        skip_rec("jointed", c.name, "fused", txt)
    assert not any(_kind_of(c) == "jointed" and jointed_fused_links(c) for c in out), \
        "optimize must never return a Jointed design with a fused link"
    out.sort(key=_rank_key)
    out = _pick_keeping_socket(out, n_keep, articulated=info.articulated)
    if infill and not info.articulated:                # v1.2 (A2): one EXTRA candidate, Fill with lattice
        from .infill import infill_candidate               # on the best printable design (or the original if it
        out_i = [c for c in out if not is_strut_design(c)]  # (v1.6: on the design it was built on in 1.5)
        base_i = out_i[0].stack if out_i else (orig if not original.get("fail_layers") else None)   # prints as it is)
        if base_i is not None:
            try:
                ci, why_i = infill_candidate(base_i, profile, spec=infill, intent=intent, name=base, cancel=can,
                                             base_reports=list(out_i[0].ops) if out_i else [])
            except Exception as exc:                   # never fatal: said in the notes
                from ..progress import Cancelled
                if isinstance(exc, Cancelled):
                    raise
                log.warning("optimize: lattice infill failed", exc_info=True)
                failed_route("Lattice infill", exc)
                ci, why_i = None, f"Lattice infill: not offered — {exc.__class__.__name__}: {exc}"[:100]   # one line
            errs_i = check_errors(ci.result) if ci is not None and ci.result is not None else []
            if errs_i:                                 # v1.8 (E5): a check raised — a defect, listed (E5c: once)
                defect(_check_error_from_flag(errs_i[0]), "Lattice infill", "Lattice infill", None, None)
                ci, why_i = None, ""
            elif ci is not None and elem_err is not None:   # v1.8 (E5b): the elements were not found — in the run's
                if "Lattice infill" not in unchecked:   # one sentence's list
                    unchecked.append("Lattice infill")
                skip_rec(None, "Lattice infill", "defect", f"Lattice infill: not offered — {ELEMENTS_UNCHECKED_DESIGN}")
                ci, why_i = None, ""
            if ci is not None and _prints(ci):
                out.append(ci)
            elif why_i:
                run_notes.append(why_i)
                skip_rec(None, "Lattice infill", "infill", why_i)
    if not probe:
        # v1.6 (D4): THE TEST OF A DESIGN — its own plan, written, read back and checked again, shows the same
        # build with 0 FAIL (`plan_reopen_check`, after `settle_flags`: the build as offered); else it is not offered
        for j, c in enumerate(list(out)):
            pr.emit("score", f"candidate {j + 1}/{len(out)} ({c.name}): its plan read back and checked again", 0.91)
            settle_flags(c.stack, c.result, profile)  # (idempotent; the lattice infill's slice was never settled)
            why_p, rec_p = plan_reopen_check(c.stack, c.result, profile, cancel=can)
            c.stack.meta["plan_reopen"] = rec_p
            if why_p:
                out.remove(c)
                txt = f"{c.name}: not offered — {why_p}"
                run_notes.append(txt)
                skip_rec(_kind_of(c), c.name, "plan", txt)
                log.warning("optimize: %s", txt)
    _name_apart(out)                                    # v1.1 F1: what differs, never "(2)"
    if info.articulated and not info.separate:          # 1.7a: what each loose link's line says
        quote_pin_design(out, pin_runs, chain_of, skipped)
        say_no_joint(out)
    from .pins import pin_size_note                     # v1.6: loops too small for a pin
    carry_pin_size(out, pins_small)
    run_notes += [t for t in (pin_size_note(c) for c in out) if t]
    for i, c in enumerate(out, 1):                      # plan names follow the final rank (_opt1 = the best)
        c.result.plan.name = safe_command_name(f"{base}_opt{i}")
        c.stack.meta["original_result_summary"] = original
        if probe:                                      # v1.3: a size probe's design is never shown
            continue
        pr.emit("score", f"candidate {i}/{len(out)} ({c.name}): 3D view and heat map", 0.92 + 0.07 * (i - 1) / len(out))
        try:                                           # only for the candidates shown (the 3D view, STL, heat map)
            # A7: every body its own shell (joints stay open); the profile's noise limits (F2: what the slicer never
            # prints), so Export reuses this mesh as it is
            c.mesh = stack_to_mesh(c.stack, per_body=True, profile=profile)
            c.heat = heatmap(orig, c.stack, c.mesh)
        except Exception as exc:                       # the 3D view only; never fatal
            log.warning("optimize: mesh / heat map failed for %s: %s", c.name, exc)
        _release_memory()
    if net_find is not None and net_find.found:       # 1.9 (row D1d): what was found, and how much of it merges
        run_notes.insert(0, NW.run_note(net_find, net_reps))
    for n in run_notes:
        log.info("optimize: %s", n)
    why, suggest = ("", [])
    rkey = _reason_key(dropped or closed, run_notes, stopped=skipped)
    # v1.8 (E5c): designs lost to a check that could not be completed (a defect), and whether anything else lost one
    other_lost = bool(dropped or closed) or any(str(s_.get("reason")) not in ("defect", "not_offered", "not_applied",
                                                                              "base_only") for s_ in skipped)
    defects_only = bool(defects) and not out and not other_lost and not unchecked
    if defects_only:
        rkey = "no design could be checked (a defect of the program)"
    unchecked_txt = ""                                 # v1.8 (E5b): one plain sentence for the run, then the designs
    if elem_err is not None:
        unchecked_txt = elem_err + (f" Not offered for that reason: {', '.join(unchecked)}." if unchecked else "")
        if unchecked:
            rkey = "no design could be checked for the model's holes, bores and rooms (a defect of the program)"
    _OUTCOMES.setdefault(dkey, {})[intent] = (len(out), rkey)
    other_i = "solid" if intent == "preserve" else "preserve"
    if isinstance(other_outcome, dict) and other_outcome.get("intent") == other_i \
            and other_outcome.get("design") in (None, repr(dkey[0][:2])):
        _OUTCOMES[dkey][other_i] = (int(other_outcome.get("candidates", 1)), str(other_outcome.get("reason", "")))
    if not out and unchecked:                          # v1.8 (E5b): the reason is the defect, never a budget or a size
        why = unchecked_txt + (" " + check_defect_sentence(defects, all_lost=False) if defects else "")
        run_notes.insert(0, why)
    elif defects_only:                                 # v1.8 (E5c): the same for a check that could not be completed
        why = check_defect_sentence(defects, all_lost=True)
        run_notes.insert(0, why)
    elif not out:
        other = "solid" if intent == "preserve" else "preserve"
        other_chains = _chains(other, diag, ops, crit, allow_removal, info, truss=truss)
        other_helps = (not info.articulated) and bool({o for o in _chain_ops(other_chains) - _chain_ops(chains)
                                                       if o[0] in ops})
        prev = _OUTCOMES.get(dkey, {}).get(other)
        both = rkey if (prev is not None and prev[0] == 0 and prev[1] == rkey and rkey) else None
        # the other intent already ran and gave nothing: it is never named back (no circle), whatever its reason
        other_failed = (prev[1] or "") if (prev is not None and prev[0] == 0) else None
        three_d = bool({r.code for r in diag.reasons} & set(THREE_D_CODES))
        size = None
        if any("close the gap" in w for _, w in dropped) and nb >= 2:
            size = _body_gap_size_um(orig, profile, height_um)
        if size is None and size_hints:
            size = min(size_hints)
        # v1.1 fix round 2 (F4): every design made is counted (failed AND closed), the budget stops named
        why, suggest = no_candidate_reason(diag, original, dropped, run_notes, intent, allow_removal,
                                           other_helps=other_helps, both_failed=both, size_um=size,
                                           removal_helps=(not info.articulated and three_d),
                                           profile=profile, wording="app", other_failed=other_failed,
                                           closed=closed, stopped=skipped, fused=fused_notes,
                                           pattern_joined=pattern_note if pattern_joined else "")
        if defects:                                    # v1.8 (E5c): some designs lost to a defect, the rest to the
            why = check_defect_sentence(defects, all_lost=False) + " " + why   # reason above: both, each once
        if rd_stop:                                    # one plain line: the elements were judged without it
            why += " " + rd_stop[:1].upper() + rd_stop[1:] + "."
        if info.separate and not SEPARATE_CUT_LAST:    # (separate bodies are spread, not cut)
            why = ("The parts are separate bodies: laid apart on the plate, whole, they did not give a printable "
                   "design" + (f" ({separate_why})" if separate_why else "") + ", and a separate part is never cut "
                   "apart in place. " + why)
        run_notes.insert(0, why)
    elif rd_stop:
        run_notes.insert(0, rd_stop[:1].upper() + rd_stop[1:] + ".")
    lost_offered = bool(lost_offered and any(c.stack.meta.get("offered_lossy") for c in out))
    if lost_offered:                                   # 1.9 (D1a): the run's one sentence about them, first
        run_notes.insert(0, LOST_OFFERED_NOTE if any(element_losses(c) for c in out) else INSIDE_BODY_NOTE)
    if unchecked_txt and unchecked_txt not in run_notes:   # (E5b: a design offered after all, or none was made)
        run_notes.insert(0, unchecked_txt)
    if defects and out:                                # v1.8 (E5c): designs offered, others lost to a defect: said once
        run_notes.insert(0, check_defect_sentence(defects, all_lost=False))
    not_offered = not_offered_entries(out, skipped) if info.articulated and not info.separate else []
    for e in not_offered:                              # (the app's missing pane reads `skipped`: one record each)
        if not any(s.get("output") == e["output"] for s in skipped):
            skipped.append({"output": e["output"], "chain": e["name"], "reason": e["reason"], "seconds": 0.0,
                            "budget_s": None, "text": f"{e['name']}: not offered — {e['why']}"})
    pr.emit("done", f"{len(out)} candidate(s); best: " + (out[0].name if out else "none"), 1.0)
    res_ = Candidates(out, diagnosis=diag, original=original, notes=run_notes, why=why, suggestions=suggest,
                      skipped=skipped)
    res_.outcome = {"intent": intent, "candidates": len(out), "reason": rkey, "design": repr(dkey[0][:2])}
    res_.articulated = bool(info.articulated and not info.separate)
    res_.separate = bool(info.separate)
    if net_find is not None and net_find.found:
        res_.network = dict(net_find.as_dict(), merge=NW.merge_record(net_reps))
    res_.not_offered = not_offered
    # v1.6: the element redesign held a room under a roof open on columns — every chain started from it (`optimize`
    # tries the 1.5 route when this run offers nothing)
    res_.rooms_supported = bool(keep_rooms and any(getattr(r, "op", "") == "support_spaces" for r in keep_reps))
    res_.lost_offered = lost_offered                   # 1.9 (D1a): its designs lose elements no printable one kept
    if probe and not out and closest:                  # v1.3: the closest attempt — read-only, never offered
        try:
            res_.closest = _closest_candidate(closest, orig, profile, intent)
        except Exception:
            log.warning("optimize: the closest attempt could not be scored", exc_info=True)
    closest.clear()
    mark(None)
    res_.failed_routes = list(failed)
    res_.elements_unchecked = unchecked_txt            # v1.8 (E5b): the run's sentence ("" when the elements were found)
    res_.check_defects = list(defects)                 # v1.8 (E5c): {"chain", "check", "error"} per design lost to one
    res_.defects_only = bool(defects_only or (not out and unchecked))   # no design: a defect of the program alone
    res_.work = {"budget": _wbudget(), "units": round(_wunits(), 3), "parts": _wparts(), "steps": ledger}
    return res_


class _Handover:
    """the designs of a run as they are scored — the caller's `on_design`, and what a run the user stops
    returns (`stopped_early_result`)."""

    def __init__(self, cb: Optional[Callable]) -> None:
        self.cb = cb
        self.n_scored = 0                              # designs scored in this pass
        self.kept: list = []                           # the run's designs in hand (after its own pruning)
        self.serial: dict = {}                         # id(design) → its number in the scoring order (from 1)
        self.pass_no = 1
        self.ctx: dict = {}
        self.ledgers: list = []                        # each pass's steps (`_optimize`'s ledger, live)

    def begin_pass(self, n: int) -> None:
        self.pass_no, self.n_scored, self.kept, self.serial = n, 0, [], {}

    def scored(self, cand: Candidate, out: list) -> None:
        from ..progress import Cancelled
        from ..workmeter import paused
        self.n_scored += 1
        self.serial[id(cand)] = self.n_scored
        self.kept = list(out)
        if self.cb is None:
            return
        info = {"scored": self.n_scored, "pass": self.pass_no,
                "kept": [self.serial[id(c)] for c in out if id(c) in self.serial],
                **{k: self.ctx.get(k) for k in ("n_keep", "articulated", "base", "original")}}
        try:
            with paused():                             # the caller's work (writing files) never counts as the run's
                self.cb(cand, info)
        except Cancelled:
            raise
        except Exception:                              # a hand-over never stops the run
            log.warning("optimize: the hand-over of a scored design failed", exc_info=True)

    def keep(self, out: list) -> None:
        self.kept = list(out)

    def unchecked(self, text: str) -> None:
        """The run's sentence when the model's holes, bores and rooms could not be found (no design can then be
        scored): kept for a stop (`optimize` puts it on the `Cancelled`), and told to the caller at once when its
        `on_design` has an ``elements_unchecked(text)`` method — a caller that cannot wait for the stop (the app's
        worker process, ended at once on a cancel) has it before."""
        self.elements_unchecked = text
        tell = getattr(self.cb, "elements_unchecked", None)
        if callable(tell):
            try:
                tell(text)
            except Exception:                          # telling it never stops the run
                log.warning("optimize: telling the caller the elements' sentence failed", exc_info=True)


def stopped_early_result(sink: _Handover) -> "Candidates":
    """what a run the user stopped returns (`_stopped_early`)."""
    res = _stopped_early(sink.kept, sink.n_scored, sink.ctx)
    res.failed_routes = list(sink.ctx.get("failed") or [])
    res.work = _work_so_far(sink)
    return res


def _work_so_far(sink: _Handover) -> dict:
    """The run's work counts when it was stopped: every pass's steps, the open one closed now (a report, ours)."""
    import time
    from ..workmeter import budget, parts, units
    now = (time.process_time(), units(), parts())
    steps = []
    many = len(sink.ledgers) > 1
    for n, led in enumerate(sink.ledgers, 1):
        for e in led:
            e = dict(e)
            if "_at" in e:
                c0, u0, p0 = e.pop("_at")
                e.update(cpu_s=round(now[0] - c0, 3), units=round(now[1] - u0, 3), open=True,
                         parts={k: v - p0.get(k, 0) for k, v in now[2].items() if v - p0.get(k, 0)})
            if many:
                e["step"] = f"pass {n} · {e['step']}"
            steps.append(e)
    return {"budget": budget(), "units": round(now[1], 3), "parts": now[2], "steps": steps}


def stopped_early_from(scored: Sequence[Candidate], info: dict) -> "Candidates":
    """the same from the designs an `on_design` caller received (in their order) and the last ``info`` it
    got — the app's worker sends each design as it is scored, and a cancelled run is ended at once."""
    kept_n = set(info.get("kept") or range(1, len(scored) + 1))
    kept = [c for i, c in enumerate(scored, 1) if i in kept_n]
    return _stopped_early(kept, int(info.get("scored") or len(scored)), info)


def _stopped_early(kept: Sequence[Candidate], n: int, ctx: dict) -> "Candidates":
    """the designs scored by then that print (0 FAIL) and keep every link of a Jointed design apart, ranked
    as the run ranks them, named ``<model>_opt1 …``; the note "stopped early: N designs scored, the ranking is not
    final".  Not done for them: the plan read back (`save_candidate` does it before writing), the 3D view and the heat
    map."""
    from ..pipeline import safe_command_name
    note = (f"stopped early: {n} design{'s' if n != 1 else ''} scored, the ranking is not final")
    keep = [c for c in kept if _prints(c) and not (_kind_of(c) == "jointed" and jointed_fused_links(c))]
    keep.sort(key=_rank_key)
    keep = _pick_keeping_socket(keep, int(ctx.get("n_keep", 3)), articulated=bool(ctx.get("articulated")))
    base = ctx.get("base") or "Optimized"
    original = ctx.get("original") or {}
    for i, c in enumerate(keep, 1):
        c.result.plan.name = safe_command_name(f"{base}_opt{i}")
        c.stack.meta["original_result_summary"] = original
    res = Candidates(keep, diagnosis=ctx.get("diagnosis"), original=original, notes=[note],
                     why="" if keep else note + " (none of them prints as it is)")
    res.stopped_early = True
    res.n_scored = int(n)                              # (the command line says it as it writes them)
    return res


def _carry_run_records(first: "Candidates", second: "Candidates") -> None:
    """the 1.5 route ran after the first pass — each result carries both passes' failed routes and work."""
    fr = list(getattr(first, "failed_routes", []) or []) + [
        f for f in (getattr(second, "failed_routes", []) or []) if f not in (getattr(first, "failed_routes", []) or [])]
    w1, w2 = getattr(first, "work", {}) or {}, getattr(second, "work", {}) or {}
    steps = [dict(e, step="pass 1 · " + e["step"]) for e in w1.get("steps", [])] + \
        [dict(e, step="pass 2 · " + e["step"]) for e in w2.get("steps", [])]
    for r in (first, second):
        r.failed_routes = list(fr)
        r.work = dict(w2 or w1, steps=steps)


def failed_routes_text(routes: Sequence[dict]) -> str:
    """one plain line — "2 design routes failed: … (ValueError: …); …" ("" when none)."""
    if not routes:
        return ""
    n = len(routes)
    bits = [f"{r.get('route')} ({str(r.get('why') or '')[:120]})" for r in routes[:4]]
    return (f"{n} design route{'s' if n != 1 else ''} failed: " + "; ".join(bits)
            + (f"; and {n - 4} more" if n > 4 else "") + " — a defect of the program, not a reason about the design")


def settle_flags(st: SectionStack, res, profile) -> dict:
    """v1.5 (B1: as close to the 3D body as possible): an offered design's own slice, its
    warnings that need no action said once — the CLEARANCE WARNs other checks made (the thin-wall traces') for two
    features that touch or join by design become INFO (`rules.constraints.settle_clearance`; the rule's own CLEARANCE
    lines are judged as it finds them), and the GAP flags of a bore or hole the redesign widened fold into that
    element's own line (`elements.fold_gaps`).  Never fatal.  Returns {"clearance": n, "gap": n}."""
    out = {"clearance": 0, "gap": 0}
    if res is None:
        return out
    try:
        from ..rules.constraints import settle_clearance
        from . import elements as EL
        out["clearance"] = settle_clearance(res.plan)
        judged = (st.meta or {}).get("elements_judged") or []
        if judged:
            out["gap"] = EL.fold_gaps(judged, res.plan, profile)
    except Exception:                                  # a warning list as it was, never a crash
        log.warning("optimize: settling the warnings failed", exc_info=True)
    return out


def _keep_closest(holder: dict, st, reps, res, cname: str, gate: dict, why: str) -> None:
    """v1.3: a probe keeps the failing redesign with the fewest FAIL layers — in its own slice, or, for one the
    STL gate refused, the layers its STL fails on — with what fails there (`find_size.fail_features`)."""
    from .repair import fail_layers
    if st is None or res is None:
        return
    layers = sorted(int(k) for k in (gate.get("layers") or [])) if gate else []
    if not layers:
        try:
            layers = list(fail_layers(res))
        except Exception:
            return
    if not layers or (holder and len(holder["layers"]) <= len(layers)):
        return
    from .find_size import fail_features
    prof = getattr(getattr(res, "plan", None), "profile", None)
    holder.clear()
    holder.update(st=st, reps=list(reps or []), res=res, chain=str(cname), layers=layers, why=str(why or ""),
                  features=fail_features(res, prof) if prof is not None else [])


def _closest_candidate(holder: dict, orig: SectionStack, profile, intent: str) -> Candidate:
    """The closest attempt as a `Candidate` (scored against the original like any candidate) that says it does not
    print: ``stack.meta["not_printable"]`` and ``["closest_attempt"]`` {"fail_layers", "features", "chain", "why",
    "height_um"}.  Never in the result's list; the app shows it read-only, with no Use and no Export."""
    from .metrics import compare
    st, res = holder["st"], holder["res"]
    st.meta.pop("keep_open_elements", None)
    st.meta.pop("keep_open", None)
    m = compare(orig, st, profile=profile, result=res)
    m.fail_layers = max(int(m.fail_layers or 0), len(holder["layers"]))
    st.meta["not_printable"] = True
    st.meta["closest_attempt"] = {"fail_layers": list(holder["layers"]), "features": list(holder["features"]),
                                  "chain": holder["chain"], "why": holder["why"],
                                  "height_um": round(float(st.n_layers) * float(profile.layer_height_um), 3)}
    return Candidate(name=holder["chain"], intent=intent, ops=list(holder["reps"]), stack=st, metrics=m, result=res)


def _kind_of(c: Candidate) -> Optional[str]:
    """"jointed" / "solid_body" for an articulated design's two outputs (by the operator that made it), else None."""
    return {"articulate_chevron": "jointed", "lowpoly_rigid": "solid_body"}.get(_key_op(c) or "")


def carry_pin_size(out: list, rec: Optional[dict]) -> int:
    """v1.6.0 (2026-11-12; the manta at 220 µm): when the pin chain's design was
    dropped and the Loose parts fallback is offered, that design carries the pin chain's "too small for pins" record
    (`pins.pins_too_small`), so its card and the run say how tall the model must be for pins — the fallback never
    fits a pin, so it never measures one.  Only a Jointed design whose links are all loose, without a record of its
    own.  Returns how many designs got it."""
    from .pins import pin_size_of
    if not rec:
        return 0
    n = 0
    for c in out:
        if _kind_of(c) != "jointed" or pin_size_of(c) is not None:
            continue
        rep = next((r for r in (getattr(c, "ops", None) or []) if getattr(r, "op", "") == "articulate_chevron"), None)
        pa = (getattr(rep, "params", None) or {}) if rep is not None else {}
        links = [e for e in (pa.get("links") or []) if isinstance(e, dict)]
        if rep is not None and (pa.get("loose_only") or (links and all(e.get("state") == "loose" for e in links))):
            rep.params = dict(pa, pins_too_small=dict(rec))
            n += 1
    return n


def _g5(c):
    """A candidate's G5 report (`articulate_chevron`), or None."""
    return next((r for r in (getattr(c, "ops", None) or []) if getattr(r, "op", "") == "articulate_chevron"), None)


def no_joint(c) -> bool:
    """1.7a: a Jointed design that sets no joint — every link loose or
    separate, at least one loose (a link the original holds, now with nothing holding it).  A Separate parts design
    (every link separate, as in the original) is not one."""
    if _kind_of(c) != "jointed":
        return False
    from .joints import link_kind
    rep = _g5(c)
    links = [e for e in (((rep.params or {}).get("links") or []) if rep is not None else []) if isinstance(e, dict)]
    kinds = {link_kind(e) for e in links}
    return bool(links) and kinds <= {"loose", "separate"} and "loose" in kinds


#: 1.7a: the name of a Jointed design that sets no joint (plain words for lab-mates,
#: for example "Loose parts · 6, no joint")
NO_JOINT_NAME = "Loose parts · {n}, no joint"
_LOOSE_TITLE = re.compile(r"^Jointed · (\d+) loose parts?$")


def _captive(e: dict) -> bool:
    """A link the model holds with no straight way out (the hold check's "locked"): its parts, printed apart, cannot be
    put together again."""
    return e.get("original_hold") == "locked"


def say_no_joint(out: Sequence[Candidate]) -> int:
    """1.7a: in a design that sets no joint, each loose link the model holds captive says that its
    parts cannot be put together after printing (``no_assembly``; `joints.link_line` leads with it), and so does the
    design's own summary.  The reports are replaced, never changed in place (they are shared).  Returns how many
    designs said so."""
    import dataclasses
    n = 0
    for c in out:
        if not no_joint(c):
            continue
        rep = _g5(c)
        links = [dict(e) if isinstance(e, dict) else e for e in ((rep.params or {}).get("links") or [])]
        cap = [e for e in links if isinstance(e, dict) and e.get("state") == "loose" and _captive(e)]
        m_ = _LOOSE_TITLE.match(str((rep.params or {}).get("jointed_label") or ""))
        lab = {"jointed_label": NO_JOINT_NAME.format(n=m_.group(1)), "jointed_long": NO_JOINT_NAME.format(
            n=m_.group(1))} if m_ else {}              # (the app's card reads G5's own label: the same name)
        if not cap:
            if lab:
                c.ops = [dataclasses.replace(r, params={**(r.params or {}), **lab}) if r is rep else r for r in c.ops]
            continue
        swap: dict = {}
        for e in cap:
            e["no_assembly"] = True
            old = str(e.get("text") or "")
            e["text"] = (f"link {e.get('link')}: loose, no joint — the parts print apart and cannot be put together "
                         "after printing (in the model this link has no straight way out); "
                         + re.sub(r"^link \d+: (?:loose — )?", "", old))
            swap[old] = e["text"]
        line = (f"no joint: {len(cap)} of {len(links)} link{'s' if len(links) != 1 else ''} hold their parts linked in "
                "the model with no straight way out, so the parts printed apart cannot be put together after printing")
        new = dataclasses.replace(rep, params={**(rep.params or {}), **lab, "links": links, "no_joint": line},
                                  warnings=list(rep.warnings or []) + [line],
                                  details=[swap.get(d, d) for d in (rep.details or [])])
        c.ops = [new if r is rep else r for r in c.ops]
        n += 1
    return n


def _pin_link_words(e: dict) -> str:
    """What the design with pins did with one link, in plain words."""
    from .joints import link_kind
    k = link_kind(e)
    if k == "pin":
        return "sets its pin"
    why = str(e.get("pin_why") or "").strip()
    if k in ("slotted loop", "flat slotted ring"):
        return f"gives it a {k} instead" + (f" (no pin there: {why})" if why else "")
    if k == "loose":
        return "leaves it loose too" + (f" ({why})" if why else "")
    return f"makes it {k}" + (f" ({why})" if why else "")


def quote_pin_design(out: Sequence[Candidate], pin_runs: dict, chain_of: dict, skipped: Sequence[dict]) -> int:
    """1.7a: a loose link whose hole takes a pin as designed (``pin_takes``, `joints._pin_why`) says
    what the design with pins did with that link — offered beside it and how (its pin, a slotted form instead and why,
    or loose and why), or not offered and why (its own "not offered" reason) — never a pointer to a design that is not
    there.  The pin chain's own links are matched by the parts they join.  Reports are replaced, never changed in
    place.  Returns how many links were given the words."""
    import dataclasses
    from .joints import link_kind
    offered = {chain_of.get(id(c)): c for c in out if chain_of.get(id(c)) in (JOINTED_PINS_CHAIN,
                                                                              JOINTED_INPLACE_CHAIN)}
    chain = next((x for x in (JOINTED_PINS_CHAIN, JOINTED_INPLACE_CHAIN) if x in offered),
                 JOINTED_PINS_CHAIN if JOINTED_PINS_CHAIN in pin_runs else next(iter(pin_runs), None))
    run = pin_runs.get(chain) if chain else None
    pc = offered.get(chain) if chain else None
    if pc is not None:                                 # (its links as offered, after the repair)
        rep_p = _g5(pc)
        plinks = [e for e in ((rep_p.params or {}).get("links") or []) if isinstance(e, dict)] if rep_p else []
    else:
        plinks = list((run or {}).get("links") or [])
    by_pair = {frozenset(int(x) for x in (e.get("body_index") or [])): e for e in plinks if e.get("body_index")}
    why_not = None
    if pc is None:
        why_not = (run or {}).get("why")
        if not why_not:
            names = {chain, (run or {}).get("name")} - {None}
            t = next((str(s.get("text") or "") for s in reversed(list(skipped)) if isinstance(s, dict)
                      and s.get("chain") in names), "")
            m = re.match(r"^[^:—]{1,80}:\s*(?:not offered|stopped|not tried)\s*—\s*(?P<body>.+)$", t)
            why_not = m.group("body") if m else (t or None)
    n = 0
    for c in out:
        if c is pc:
            continue
        rep = _g5(c)
        if rep is None:
            continue
        links = (rep.params or {}).get("links") or []
        if not any(isinstance(e, dict) and e.get("pin_takes") and e.get("state") == "loose" for e in links):
            continue
        new_links = []
        swap: dict = {}
        for e in links:
            if not (isinstance(e, dict) and e.get("pin_takes") and e.get("state") == "loose"):
                new_links.append(e)
                continue
            e = dict(e)
            old = str(e.get("pin_why") or "")
            pe = by_pair.get(frozenset(int(x) for x in (e.get("body_index") or [])))
            if pc is not None:
                tail = (f"the design with pins ({pc.name}, offered beside this one) "
                        + (_pin_link_words(pe) if pe is not None else "has no such link"))
            elif run is not None or why_not:
                tail = ("the design with pins is not offered" + (f": {why_not}" if why_not else "")
                        + (f"; in it this link {_pin_link_words(pe)}" if pe is not None and
                           _pin_link_words(pe) != "sets its pin" else ""))
            else:
                tail = "the design with pins was not made in this run"
            e["pin_why"] = f"{old}; {tail}" if old else tail
            e["pin_design"] = {"offered": pc is not None, "name": pc.name if pc is not None else None,
                               "link": (pe or {}).get("link"), "kind": None if pe is None else link_kind(pe),
                               "why_not": why_not}
            if old and old in str(e.get("text") or ""):
                t0 = str(e["text"])
                e["text"] = t0.replace(old, e["pin_why"], 1)
                swap[t0] = e["text"]
            new_links.append(e)
            n += 1
        new = dataclasses.replace(rep, params={**(rep.params or {}), "links": new_links},
                                  details=[swap.get(d, d) for d in (rep.details or [])])
        c.ops = [new if r is rep else r for r in c.ops]
    return n


def jointed_fused_links(c) -> int:
    """v1.3: how many links of a Jointed design print fused — its G5 report's links said "fused", or parts
    of the original that print as one piece in the candidate's own stack (fewer parts than G5 started from).  0 for
    any other candidate.  The invariant: an offered Jointed design has 0."""
    rep = next((r for r in (getattr(c, "ops", None) or []) if getattr(r, "op", "") == "articulate_chevron"), None)
    if rep is None:
        return 0
    pa = rep.params or {}
    ea, eb = rep.elements_after or {}, rep.elements_before or {}
    n = sum(1 for e in (pa.get("links") or []) if isinstance(e, dict) and e.get("state") == "fused")
    n = max(n, int(ea.get("fused_links") or 0))
    n0, n1 = int(eb.get("bodies") or 0), int(ea.get("bodies") or 0)
    if n0 > 1 and n1:
        n = max(n, n0 - n1)                            # (G5's own count: every connected piece)
    st = getattr(c, "stack", None)
    if n1 > 1 and st is not None:                      # … and the candidate as offered (after its repair)
        try:
            from .skeleton import section_bodies
            n = max(n, n1 - len(section_bodies(st.sections)))
        except Exception:                              # pragma: no cover - never breaks a run
            log.debug("jointed_fused_links: body count failed", exc_info=True)
    return int(n)


#: v1.2 B2: the two halves of an articulated result and their names in a "not offered" entry
ARTICULATED_KINDS = (("jointed", JOINTED_PREFIX), ("solid_body", SOLID_PREFIX))


def not_offered_entries(out: Sequence[Candidate], skipped: Sequence[dict]) -> list[dict]:
    """v1.2 B2 (only Jointed appeared for the manta; the rule: exactly two outputs, Jointed and Solid body, every
    time — if one cannot be made, its pane still appears and says why): one entry per half of an
    articulated result that `out` does not hold — {"output": "jointed" | "solid_body", "name": "Jointed" | "Solid
    body", "reason": the last chain's reason key ("time", "memory", "fails", "stl", "hold", "not_applied",
    "not_offered", "not_made"), "why": one plain sentence (each chain's own reason, the bridged Solid body's and the
    low-poly remake's both), "time": True when a chain stopped on its time budget (the pane's *Run it without the time
    limit*), "height_um": a height computed for what still failed, when one was}."""
    have = {_kind_of(c) for c in out}
    res = []
    for kind, name in ARTICULATED_KINDS:
        if kind in have:
            continue
        recs = [s for s in skipped if isinstance(s, dict) and s.get("output") == kind]
        bits = []
        for s in recs:
            t = str(s.get("text") or "").strip()
            m = re.match(r"^(?P<chain>[^:—]{1,80}):\s*(?:not offered|stopped)\s*—\s*(?P<body>.+)$", t)
            body = m.group("body") if m else t
            lead = ("the links bridged: " if s.get("chain") == SOLID_BRIDGE_CHAIN and len(recs) > 1 else
                    "the low-poly remake: " if s.get("chain") == SOLID_FALLBACK_CHAIN and len(recs) > 1 else "")
            if body and lead + body not in bits:
                bits.append(lead + body)
        why = "; ".join(bits) if bits else ("the optimizer made no " + ("jointed version" if kind == "jointed" else
                                                                        "solid body") + " in this run")
        e = {"output": kind, "name": name, "reason": str(recs[-1].get("reason")) if recs else "not_made", "why": why,
             "time": any(s.get("reason") == "time" for s in recs)}
        hs = [float(s["height_um"]) for s in recs if s.get("height_um")]
        if hs:
            e["height_um"] = min(hs)
        res.append(e)
    return res


def named_height_um(text: str) -> Optional[float]:
    """The height an empty result's sentence names ("a larger size (about 590 µm tall)"), else None (v1.1 fix round 2,
    F4: the sheet's *Try N µm tall* leads to exactly that height)."""
    m = re.search(r"larger size \(about ([\d,]+(?:\.\d+)?) µm tall\)", str(text or ""))
    return float(m.group(1).replace(",", "")) if m else None


# --------------------------------------------------------------------------- #
# saving
# --------------------------------------------------------------------------- #
def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:40] or "candidate"


def candidate_record(c: Candidate) -> dict:
    """JSON-able description of a candidate (what changed, scores, provenance)."""
    from ..services.plain import honest_text
    from .metrics import metrics_dict

    def said(lines) -> list:                           # v1.1 F9 (13 / 10): the pane's rule — no "a → a",
        return [t for t in (honest_text(str(x)) for x in lines or ()) if t]   # no "—" placeholder, no "-0"
    rec = _candidate_record(c, said, honest_text, metrics_dict)
    lost = (c.stack.meta or {}).get("elements_lost") if c.stack is not None else None
    if lost:                                           # 1.9 (D1a): only on a design offered with lost elements
        rec["elements_lost"] = [dict(e) for e in lost]
        rec["lost_lines"] = lost_lines(c)
    return rec


def _candidate_record(c: Candidate, said, honest_text, metrics_dict) -> dict:
    return {"name": c.name, "intent": c.intent, "intent_label": intent_label(c)[0] or c.intent,
            "optimized": optimized_line(c.stack, c.intent, c.ops),
            "ops": [{"op": r.op, "params": r.params, "summary": honest_text(str(r.summary or "")),
                     "details": said(r.details), "added_mm3": r.added_mm3, "removed_mm3": r.removed_mm3,
                     "elements_before": r.elements_before, "elements_after": r.elements_after,
                     "warnings": said(r.warnings)} for r in c.ops],
            "metrics": metrics_dict(c.metrics) if c.metrics is not None else None,
            # plain labels: the IoU is a MATCH, not the share of the volume kept — added material lowers it
            "labels": score_labels(c.metrics),
            "element_losses": [t for _, t in element_losses(c)],
            "detail_lost": bool((c.stack.meta or {}).get("detail_lost")),
            "source": (c.stack.meta or {}).get("source"), "scale": (c.stack.meta or {}).get("scale"),
            "provenance_ops": (c.stack.meta or {}).get("ops", [])}


def score_labels(m) -> dict:
    """{"volume_match": "Volume match 56 % (IoU)", "material": "material ×1.78"} — the volume IoU and the volume ratio
    as separate plain labels ("Volume kept 56 %" read as a loss when material was only added)."""
    if m is None:
        return {}
    return {"volume_match": f"Volume match {100 * float(m.volume_iou):.0f} % (IoU)",
            "material": f"material ×{float(m.volume_ratio):.2f}"}


# --------------------------------------------------------------------------- #
# v1.6 (D4: a design that cannot be opened or evaluated is no answer — the point of the software is to show the
# print users how their prgs will build): a written design always reopens — the test is the
# design's own plan, written, read back and checked again, not its STL
# --------------------------------------------------------------------------- #
#: the "design" block of <name>_plan.json: the design itself (its layer sections and drop columns, what its slice reads
#: from the stack's meta), the profile it was checked with, and the build it slices to (`plan_counts`) — so the plan
#: reopens and is re-checked without its STL (`reopen_design_plan`)
DESIGN_PLAN_SCHEMA = "ajslice.design-plan/1"
#: the JSON-safe meta keys `pipeline.slice_sections` and `settle_flags` read from a stack (besides "keep_open")
_PLAN_META_KEYS = ("traced", "scale_note", "source", "z_tol_layers", "elements_judged")


class PlanReopenRefused(ValueError):
    """D4: the design's plan, read back and sliced again, does not show the same build with 0 FAIL — the design is
    neither offered nor written.  ``reason`` is one plain sentence."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = str(reason)


def _grid_tree(g):
    """The precision grid GEOS keeps on a geometry (`shapely.get_precision`) and, in a collection, on each of its parts
    — a part keeps its own: a MultiPolygon of a section put on `pins.SNAP_MM`'s grid and a plain one is a floating
    collection whose first part is gridded, and every overlay the slicer makes on that part snaps to its grid.  WKB
    holds none of them.  None: no grid anywhere; a number: the geometry's; [its own, [each part's tree]]."""
    import shapely
    p = float(shapely.get_precision(g))
    if g.geom_type.startswith("Multi") or g.geom_type == "GeometryCollection":
        parts = [_grid_tree(x) for x in shapely.get_parts(g)]
        if any(t is not None for t in parts) and any(t != p for t in parts):
            return [p, parts]
    return p or None


def _with_grid(g, tree):
    """`g` (read from WKB) with the grids of `tree` (`_grid_tree`) put back, coordinates untouched: set pointwise
    (`shapely.set_precision(..., mode="pointwise")` rounds each coordinate to the grid — those of a geometry that
    carried the grid are on it already — and neither re-nodes nor reorders)."""
    import shapely
    if tree is None or g is None:
        return g
    if not isinstance(tree, list):
        return shapely.set_precision(g, float(tree), mode="pointwise")
    own, parts = float(tree[0]), tree[1]
    ps = [_with_grid(x, t) for x, t in zip(shapely.get_parts(g), parts)]
    out = type(g)(ps)                                  # a collection keeps each part as it is, grid and all
    return shapely.set_precision(out, own, mode="pointwise") if own else out


def _wkb_table(geoms) -> dict:
    """{"wkb": [base64 WKB of each distinct geometry, once], "layer": [its index per layer, −1 = None]} — WKB holds
    every coordinate as the same 64-bit float, so the geometry reads back bit for bit. : and "grid" (only when
    a geometry carries one: `_grid_tree` per entry of "wkb", null = none) — the precision grids the design's slice
    used, which WKB drops; read back by `_wkb_untable` (held_and_hooked 300-NMC / 225: without them its Jointed plan
    reopened as another build, paths 1352 → 1384, ours)."""
    import base64

    import shapely
    blobs, index, seen, grids = [], [], {}, []
    for g in geoms:
        if g is None:
            index.append(-1)
            continue
        b = bytes(shapely.to_wkb(g))
        t = _grid_tree(g)
        key = (b, json.dumps(t))
        i = seen.get(key)
        if i is None:
            i = seen[key] = len(blobs)
            blobs.append(base64.b64encode(b).decode("ascii"))
            grids.append(t)
        index.append(i)
    out = {"wkb": blobs, "layer": index}
    if any(t is not None for t in grids):
        out["grid"] = grids
    return out


def _wkb_untable(t: dict) -> list:
    import base64

    import shapely
    geo = [shapely.from_wkb(base64.b64decode(s)) for s in t.get("wkb") or []]
    grids = t.get("grid")
    if grids:
        geo = [_with_grid(g, x) for g, x in zip(geo, grids)]
    return [None if int(i) < 0 else geo[int(i)] for i in t.get("layer") or []]


def _profile_doc(profile) -> dict:
    """Every field of the profile; a dict field as [key, value] pairs, so a key keeps its type (JSON makes every key a
    string: a width table {10: 58.0} would read back as {"10": 58.0} and look up nothing).  A field of
    `model.QUIET_DEFAULTS` holding its default is left out (it reads back as that default)."""
    import dataclasses

    from ..model import QUIET_DEFAULTS
    out = {}
    for f in dataclasses.fields(profile):
        v = getattr(profile, f.name)
        if f.name in QUIET_DEFAULTS and v == QUIET_DEFAULTS[f.name]:
            continue
        if isinstance(v, dict):
            v = {"__pairs__": [[k, x] for k, x in v.items()]}
        elif isinstance(v, tuple):
            v = list(v)
        out[f.name] = v
    return out


def _profile_record(profile) -> dict:
    """`_profile_doc` as a written plan carries it: the record's keys (`model.record_dict`), the notes' pairs too."""
    from ..model import record_dict, record_key
    doc = record_dict(_profile_doc(profile))
    notes = doc.get("preset_notes")
    if isinstance(notes, dict) and isinstance(notes.get("__pairs__"), list):
        doc["preset_notes"] = {"__pairs__": [[record_key(k), x] for k, x in notes["__pairs__"]]}
    return doc


def _profile_from_doc(d: dict):
    import dataclasses

    from ..model import ProcessProfile, read_old_names
    names = {f.name: f for f in dataclasses.fields(ProcessProfile)}
    kw = {}
    for k, v in read_old_names(d or {}, "The design's plan").items():   # a written plan's key: its field
        if k not in names:
            continue
        if isinstance(v, dict) and "__pairs__" in v:
            v = {(tuple(a) if isinstance(a, list) else a): b for a, b in v["__pairs__"]}
        elif k == "user_supplied":
            v = tuple(v or ())
        kw[k] = v
    return ProcessProfile(**kw)


def plan_counts(res) -> dict:
    """The build a slice shows, as numbers (ours): layers, drop columns, paths, predicted PRG features, FAIL / WARN
    layers, and the flags per severity and code."""
    from ..services import helpers as H
    plan = res.plan
    c = H.status_counts(H.layer_status_for(res)["statuses"])
    flags: dict = {}
    for f in plan.flags:
        key = f"{H._sev_str(f.severity)}:{f.code}"
        flags[key] = flags.get(key, 0) + 1
    return {"layers": int(plan.n_layers), "columns": len(plan.columns), "paths": len(plan.paths),
            "features": int(plan.predicted_features()), "fail_layers": int(c.get("fail", 0)),
            "warn_layers": int(c.get("warn", 0)), "flags": dict(sorted(flags.items()))}


def design_plan_doc(stack: SectionStack, profile, result=None) -> dict:
    """The "design" block of <name>_plan.json (DESIGN_PLAN_SCHEMA): the stack (sections and the kept-open spaces as
    WKB, the drop columns, the z grid), the meta its slice reads (`_PLAN_META_KEYS`), every field of the profile, and
    — with ``result`` (the design's own slice) — the build it must reopen to (`plan_counts`)."""
    from .stack import _jsonable
    meta = stack.meta or {}
    doc = {"schema": DESIGN_PLAN_SCHEMA, "name": stack.name, "layer_height_mm": float(stack.layer_height_mm),
           "z_mm": [float(z) for z in stack.z_mm], "sections": _wkb_table(stack.sections),
           "pillars": [{"id": str(p.id), "k0": int(p.k0), "radius_mm": float(p.radius_mm),
                        "centers": [None if c is None else [float(c[0]), float(c[1])] for c in p.centers]}
                       for p in stack.pillars or []],
           "meta": {k: _jsonable(meta[k]) for k in _PLAN_META_KEYS if k in meta},
           "profile": _profile_record(profile)}
    ko = meta.get("keep_open")
    if ko is not None:                                 # classify takes a list by layer or {k: geometry}
        if isinstance(ko, dict):
            ko = [ko.get(k) for k in range(stack.n_layers)]
        doc["keep_open"] = _wkb_table(list(ko))
    elif meta.get("plan_keep_open") is not None:      # (an offered design: kept by the gate, `_keep_open_for_plan`)
        doc["keep_open"] = meta["plan_keep_open"]
    if meta.get("no_strut") is not None:              # v1.6: the support's parts print as walls / fills
        from .envelope import no_strut_list
        doc["no_strut"] = _wkb_table(no_strut_list(meta, stack.n_layers))
    if result is not None:
        doc["build"] = plan_counts(result)
    return doc


def design_plan_stack(doc: dict) -> tuple:
    """(SectionStack, ProcessProfile) of a "design" block read back (`design_plan_doc`)."""
    from .contracts import PillarSpec
    if not isinstance(doc, dict) or doc.get("schema") != DESIGN_PLAN_SCHEMA:
        raise ValueError(f"not a design plan (schema {doc.get('schema') if isinstance(doc, dict) else None!r})")
    meta = dict(doc.get("meta") or {})
    if doc.get("keep_open") is not None:
        meta["keep_open"] = _wkb_untable(doc["keep_open"])
    if doc.get("no_strut") is not None:               # v1.6
        meta["no_strut"] = _wkb_untable(doc["no_strut"])
    pillars = [PillarSpec(id=str(p["id"]), k0=int(p["k0"]), radius_mm=float(p["radius_mm"]),
                          centers=[None if c is None else (float(c[0]), float(c[1])) for c in p.get("centers") or []])
               for p in doc.get("pillars") or []]
    st = SectionStack(sections=_wkb_untable(doc["sections"]), z_mm=[float(z) for z in doc["z_mm"]],
                      layer_height_mm=float(doc["layer_height_mm"]), name=str(doc.get("name") or ""),
                      pillars=pillars, meta=meta)
    return st, _profile_from_doc(doc.get("profile") or {})


def reopen_design_plan(doc, *, name: Optional[str] = None, cancel=None) -> tuple:
    """(SliceResult, `plan_counts`) of a design plan read back — a "design" block, a whole <name>_plan.json (dict) or
    its path: its stack sliced with its own profile (`pipeline.slice_sections`) and its warnings settled as the
    optimizer settles an offered design (`settle_flags`)."""
    from ..pipeline import slice_sections
    if isinstance(doc, (str, Path)):
        doc = json.loads(Path(doc).read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "design" in doc and doc.get("schema") != DESIGN_PLAN_SCHEMA:
        doc = doc["design"]
    st, prof = design_plan_stack(doc)
    res = slice_sections(st, prof, name=name or st.name or None, cancel=cancel)
    settle_flags(st, res, prof)
    return res, plan_counts(res)


def _counts_text(c: dict) -> str:
    return (f"{c['layers']} layers, {c['columns']} drop columns, {c['paths']} paths, {c['features']} features, "
            f"{c['fail_layers']} FAIL / {c['warn_layers']} WARN layers")


def plan_reopen_check(stack: SectionStack, res, profile, *, cancel=None) -> tuple:
    """D4 — THE TEST OF A DESIGN: its plan written (`design_plan_doc` → JSON text, as `save_candidate` writes it), read
    back, sliced and checked again (`reopen_design_plan`).  (None, record) when it shows the same build (`plan_counts`:
    layers, columns, paths, features, FAIL / WARN layers, every flag count) with 0 FAIL layers; else (why, record) in
    plain words.  ``record`` = {"sha256": of the JSON text, "build": the counts, "seconds": CPU time (ours)}."""
    import hashlib
    import time
    t0 = time.process_time()
    text = json.dumps(design_plan_doc(stack, profile, res), default=str)
    want = json.loads(text)["build"]
    rec = {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "build": want}
    try:
        _res2, got = reopen_design_plan(json.loads(text), name=getattr(getattr(res, "plan", None), "name", None),
                                        cancel=cancel)
    except Exception as exc:
        from ..progress import Cancelled
        if isinstance(exc, Cancelled):
            raise
        log.warning("optimize: the design's plan did not reopen", exc_info=True)
        rec["seconds"] = round(time.process_time() - t0, 1)
        return f"its plan could not be opened again ({exc.__class__.__name__}: {exc})", rec
    rec["seconds"] = round(time.process_time() - t0, 1)
    if got["fail_layers"]:
        return (f"its plan, opened again, fails on {got['fail_layers']} layer(s) ({_counts_text(got)}; the design "
                f"showed {_counts_text(want)})"), rec
    if got != want:
        diff = [k for k in ("layers", "columns", "paths", "features", "fail_layers", "warn_layers") if got[k] != want[k]]
        what = ", ".join(f"{k.replace('_', ' ')} {want[k]} → {got[k]}" for k in diff) or "its flags differ"
        return f"its plan, opened again, shows a different build ({what})", rec
    return None, rec


def candidate_stl_bytes(candidate: Candidate) -> bytes:
    """The candidate's STL as the app's Export writes it (v1.1, after F2): the real bodies only, each its own closed
    shell (A7: joints stay open); checked to reopen without a FAIL the design does not have (`stack.verified_mesh`);
    the header "ajslice <version> optimized design <name>", so a reopened file is known as a design (no new
    optimize offer, no re-centring shift)."""
    from . import stack as S
    st = candidate.stack
    res = candidate.result
    profile = getattr(getattr(res, "plan", None), "profile", None)
    mesh = candidate.mesh
    md = getattr(mesh, "metadata", None) or {}
    if mesh is None or not len(getattr(mesh, "faces", ())) or md.get("ajslice_mesh") != S.MESH_FORMAT \
            or not md.get("per_body"):
        mesh = S.stack_to_mesh(st, per_body=True, profile=profile)
    if profile is not None and res is not None:
        mesh = verified_candidate_mesh(candidate, mesh)
    name = getattr(getattr(res, "plan", None), "name", None) or candidate.name
    return S.stl_bytes(mesh, S.design_header(name))


def stl_check_key(st: SectionStack, profile, mesh, design_fails) -> str:
    """sha256 of everything the STL check (`stack.verified_mesh`) of `mesh` reads, taken before the check runs (it
    writes into the mesh's metadata): the mesh as its STL is written (the binary STL after its 80-byte header — the
    triangle count and every triangle; the header holds only the design's name, which the check never reads), its
    vertex and face arrays as held and its metadata (the mesh report the check reads, the "design" header mark); the
    design and its profile (`_design_key`); the FAIL layers the design is allowed (``design_fails``); the check's
    options (the mesh module's constants) and every registered assumption's value; the program's version.  Two equal
    keys are the same input to the same computation."""
    import hashlib

    import numpy as np

    from .. import __version__
    from ..assumptions import all_assumptions
    from . import stack as S
    h = hashlib.sha256()

    def part(tag: str, b: bytes) -> None:
        h.update(tag.encode("utf-8") + b"\x00" + hashlib.sha256(b).digest())
    part("version", str(__version__).encode("utf-8"))
    part("design", _design_key(st, profile).encode("ascii"))
    part("design_fails", json.dumps(sorted(int(k) for k in (design_fails or ()))).encode("utf-8"))
    part("stl_body", S.stl_bytes(mesh, "")[80:])
    for nm in ("vertices", "faces"):
        a = np.ascontiguousarray(getattr(mesh, nm))
        part(nm, f"{a.dtype.str}{a.shape}".encode("ascii") + a.tobytes())
    def whole(x):                                      # an array in full (its repr elides the middle)
        if isinstance(x, np.ndarray):
            x = np.ascontiguousarray(x)
            return f"ndarray {x.dtype.str}{x.shape} " + hashlib.sha256(x.tobytes()).hexdigest()
        return repr(x)
    part("metadata", json.dumps(dict(getattr(mesh, "metadata", None) or {}), default=whole, sort_keys=True)
         .encode("utf-8"))
    part("options", json.dumps(sorted((k, repr(v)) for k, v in vars(S).items()
                                      if k.isupper() and isinstance(v, (int, float, str, tuple)))).encode("utf-8"))
    vals = []
    for a in all_assumptions():
        try:
            v = repr(a.value())
        except Exception as exc:                       # (a constant renamed: its absence is part of the key)
            v = f"<{exc.__class__.__name__}>"
        vals.append((a.module, a.name, v))
    part("assumptions", json.dumps(vals).encode("utf-8"))
    return h.hexdigest()


def keep_stl_verdict(candidate: Candidate) -> None:
    """Ask `verified_candidate_mesh` to keep this candidate's STL check verdict with its content key
    (`stl_check_key`), so a later check of the very same content (`pass_stl_verdict`) reuses it instead of running
    again.  Used by the command line's --write-as-scored (the copy written as scored and the run's own design)."""
    try:
        if not hasattr(candidate, "_stl_verdict"):
            candidate._stl_verdict = None
    except Exception:                                  # a frozen stand-in: nothing kept
        pass


def pass_stl_verdict(src: Candidate, dst: Candidate) -> bool:
    """Hand the STL check verdict `src` kept (`keep_stl_verdict`) to `dst` (the same design): `dst`'s own check
    uses it only when its content key is equal — else it checks as always.  True when one was handed over."""
    v = getattr(src, "_stl_verdict", None)
    if v is None:
        return False
    try:
        dst._stl_verdict = v
    except Exception:                                  # a frozen stand-in: nothing kept
        return False
    return True


def verified_candidate_mesh(candidate: Candidate, mesh, *, log_cb=None):
    """`stack.verified_mesh` of the candidate's design (its own profile, its own FAIL layers allowed) — THE export
    check, once per design: the verdict (the mesh, or `stack.ExportRefused`) is kept on the candidate, so the CLI's
    `save_candidate` and the app's Export (`gui.design._verified`) never check it twice nor disagree (v1.6, F3).
    A check that cannot run is a refusal with its reason: nothing is written on a guess.

    The verdict is also kept in the design's meta (``meta["stl_check"]`` {"key": `_design_key`, "ok", "reason"}; the
    offer gate's own refusal is one too, `stl_gate`), so it travels with the design through the app's worker process
    and its project file: a mesh the check passed (its ``mesh_report["verified"]``) is used as it is, a refusal is
    said again without a second run.  A stack derived from this one is another design (another key)."""
    from . import stack as S
    from ..services import helpers as H
    st = candidate.stack
    hit = getattr(candidate, "_f2_export_mesh", None)
    if hit is not None and hit[0] == id(st):
        if isinstance(hit[1], S.ExportRefused):
            raise hit[1]
        return hit[1]
    res = candidate.result
    profile = res.plan.profile
    key = _design_key(st, profile)
    rec = (st.meta or {}).get("stl_check") or {}
    out = None
    if rec.get("key") == key:                          # this design's verdict: the offer gate's, or an earlier check
        if not rec.get("ok"):
            out = S.ExportRefused(str(rec.get("reason") or "the design STL is not written"))
        elif ((getattr(mesh, "metadata", None) or {}).get("mesh_report") or {}).get("verified"):
            out = mesh
    if out is None:
        # a check of exactly this content already ran for this design (`keep_stl_verdict`): its verdict, not a second
        # run — only when the content key (`stl_check_key`, taken before the check touches the mesh) is equal
        ck = None
        reused = False
        if hasattr(candidate, "_stl_verdict"):
            try:
                ck = stl_check_key(st, profile, mesh,
                                   S.fail_layers_of_statuses(H.layer_status_for(res)["statuses"]))
            except Exception:                          # no key: checked as always
                log.warning("verified_candidate_mesh: no content key", exc_info=True)
                ck = None
            held = getattr(candidate, "_stl_verdict", None)
            if ck is not None and held is not None and held[0] == ck:
                out, reused = held[1], True
        if not reused:
            try:
                fails = S.fail_layers_of_statuses(H.layer_status_for(res)["statuses"])
                out = S.verified_mesh(st, profile, mesh, design_fails=fails, log_cb=log_cb,
                                      known=getattr(st, "_gate_slice", None))     # 1.9 (W22): same input only
            except S.ExportRefused as exc:
                out = exc
            except Exception as exc:
                from ..progress import Cancelled
                if isinstance(exc, Cancelled):
                    raise
                log.exception("verified_mesh")
                out = S.ExportRefused(f"the design STL is not written: its reopen check could not run "
                                      f"({exc.__class__.__name__}: {exc})")
            if ck is not None:
                try:
                    candidate._stl_verdict = (ck, out)
                except Exception:                      # a frozen stand-in: not kept
                    pass
        if st.meta is not None:
            st.meta["stl_check"] = {"key": key, "ok": not isinstance(out, S.ExportRefused),
                                    "reason": out.reason if isinstance(out, S.ExportRefused) else ""}
    try:
        candidate._f2_export_mesh = (id(st), out)
    except Exception:                                  # a frozen stand-in: no cache
        pass
    if isinstance(out, S.ExportRefused):
        if st.meta is not None:
            st.meta["stl_refused"] = out.reason
        raise out
    return out


def save_candidate(candidate: Candidate, folder, *, overwrite: bool = False) -> dict:
    """Write the candidate as a new design: <name>.stl, <name>_plan.json, <name>.lsp, <name>_summary.json (contract
    keys "stl", "plan_json", "lsp", "summary_json").  Refuses to write the source file or (without `overwrite`) any
    existing file.

    v1.6 (D4): the plan is checked first (`plan_reopen_check`: written, read back, sliced again — the same build,
    0 FAIL; else `PlanReopenRefused` and nothing is written) and holds the design itself (its "design" block,
    `reopen_design_plan`).  The .lsp, the plan and the summary are written first and the STL last: when its check
    refuses it (`stack.ExportRefused`), the three files stay, the plan and the summary say why ("stl_refused", also in
    ``stack.meta``) and the returned dict has no "stl"."""
    from ..cli import build_summary, plan_summary
    from ..lisp.emit import emit_lisp
    folder = Path(folder)
    res = candidate.result
    if res is None:
        raise ValueError("the candidate has no slice result (pipeline.slice_sections of its stack) to save")
    plan = res.plan
    line = optimized_line(candidate.stack, candidate.intent, candidate.ops)
    if line not in plan.extra_header:
        plan.extra_header.append(line)
    name = plan.name
    paths = {"stl": folder / f"{name}.stl", "plan_json": folder / f"{name}_plan.json",
             "lsp": folder / f"{name}.lsp", "summary_json": folder / f"{name}_summary.json"}
    src = (candidate.stack.meta or {}).get("source_path")
    for p in paths.values():
        if src and p.resolve() == Path(src).resolve():
            raise ValueError(f"refusing to overwrite the source file {src}")
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists (pass overwrite=True to replace it)")
    # v1.6 (D4): the design is its plan — checked to reopen to the same build with 0 FAIL BEFORE anything is
    # written (the optimizer already checked this very text: its hash is in the stack's meta)
    st = candidate.stack
    doc = design_plan_doc(st, plan.profile, res)
    seen = (st.meta or {}).get("plan_reopen") or {}
    import hashlib
    if seen.get("sha256") != hashlib.sha256(json.dumps(doc, default=str).encode("utf-8")).hexdigest():
        why, seen = plan_reopen_check(st, res, plan.profile)
        if why:
            raise PlanReopenRefused(f"the design is not written: {why}")
        st.meta["plan_reopen"] = seen
    folder.mkdir(parents=True, exist_ok=True)
    report = res.summary()
    emit_lisp(plan, folder, slice_report=report)
    rec = candidate_record(candidate)

    def write_json(files, refused: Optional[str] = None) -> None:
        pj = plan_summary(plan, None, files)
        pj["optimized"] = rec
        pj["design"] = doc                             # D4: what reopens (`reopen_design_plan`)
        sj = build_summary(plan, res, None, None, files, base=report)
        sj["optimized"] = rec
        if refused is not None:
            pj["stl_refused"] = sj["stl_refused"] = refused
        paths["plan_json"].write_text(json.dumps(pj, indent=2, default=str), encoding="utf-8")
        paths["summary_json"].write_text(json.dumps(sj, indent=2, default=str, ensure_ascii=False),
                                         encoding="utf-8")
    write_json(list(paths.values()))
    # the STL last (F3): a refused STL leaves the .lsp, the plan and the summary, and says why there
    try:
        data = candidate_stl_bytes(candidate)
    except Exception as exc:
        from .stack import ExportRefused
        if not isinstance(exc, ExportRefused):        # the check could not run: nothing is written on a guess
            log.exception("save_candidate: the design STL")
            exc = ExportRefused(f"the design STL is not written: its reopen check could not run "
                                f"({exc.__class__.__name__}: {exc})")
        st.meta["stl_refused"] = exc.reason
        stl = paths.pop("stl")
        if overwrite and stl.exists():                 # a same-name STL of an earlier save is not this design
            stl.unlink()
        write_json(list(paths.values()), exc.reason)
        return paths
    paths["stl"].write_bytes(data)
    return paths


__all__ = ["CODE_OPS", "PLAIN", "SOLID_BODY_NAME", "SOLID_PREFIX", "articulated_name", "available_ops",
           "jointed_fused_links",
           "candidate_record", "is_solid_name", "not_offered_entries",
           "candidate_stl_bytes", "diagnose",
           "no_candidate_reason", "optimize", "optimized_line", "save_candidate",
           "DESIGN_PLAN_SCHEMA", "PlanReopenRefused", "design_plan_doc", "design_plan_stack", "plan_counts",
           "plan_reopen_check", "reopen_design_plan"]
