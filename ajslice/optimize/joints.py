"""
ajslice.optimize.joints — G5 `articulate_chevron`: print-in-place articulation with chevron joints (design specification; module).

process rule (articulated manta, option b): "making an articulated manta, but doing so with our geometric
constraints. (IE angled struts, maybe "chevron" style of linking bodies around eachother, so the supports have a hollow
space below to link through, but are still printable?)"; on materials: LFP "may fracture even after drying or
sintering", metal is "more forgiving"; the smallest gap between two parts comes from the calibration coupon (NMC data
may be borrowed).

Method (ours):
1. **bodies** — the connected 3D bodies of the stack (parts that overlap layer to layer), or the user's segmentation
   (``bodies=[[section per layer], …]``).  Every body first gets the slopes it needs to stand (`support_below`), so
   the joints are made around the bodies as they will print.
2. **gap** — g = the preset's measured ``joint_min_gap_um`` (joint coupon) when it has one, else the clearance for
   features as tall as the part (``clearance_at(n)``) + an overspray margin; ``material`` adds its own margin
   (MATERIALS, [ASSUMED]); ``gap_um`` overrides.
3. **links** — two bodies are linked where one passes over the other (their top projections overlap: an interlock) or
   where they come closer than g on a layer.  The ARCH body is the one whose material lies higher over the overlap;
   the other carries the TONGUE.  Side by side only: the larger body gives way.
4. **open space** — O(k) = (tongue body(k) ⊕ g) ∪ (O(k−1) ⊖ δa), bottom-up, δa = h / tan θa, θa = the arch angle
   (≥ θc + ANGLE_MARGIN_DEG): the gap around the other body on every layer, and above its top a ceiling that closes
   at θa — the inverted V ("chevron") the arch's struts follow.  The arch body loses only what lies inside O.
5. **captured or fused** — a dry run of every joint: its arch must roof ≥ CAPTURE_SHARE of the tongue's footprint
   (else the tongue lifts straight out).  A link whose arch cannot (too small for a captured joint at this size) is
   FUSED rigidly instead: the two bodies become one (the gap between them filled inside the link zone), reported per
   link — nothing is deleted, the other bodies stay apart.  When the preset has a measured ``joint_max_span_um``
   (joint coupon, `gen joint-coupon --fit`), a joint whose arch would span more (its tongue across + g on both sides,
   as the coupon's span) is fused too, with that reason (QA m4).  Repeated until every remaining link captures.
6. **chevron arch** — inside the link zone (the overlap grown by g + the strut thickness, within the arch body's own
   footprint) the arch body gets struts of at least t = MATERIALS[material] traces around O — kept within VIEW_TOL_L
   line of the design's front / side views (`view_envelope`), except up to the lowest layer that completes the
   capture (a roof at θa over a gap g stands g · tan θa above the tongue's edge; the rise is reported per link);
   then `support_below`
   with O and every other body ⊕ g excluded turns any flat underside left (the bridge of a beam) into a slope that
   follows O's ceiling — every part of the joint stands on the layer below at ≥ θc; the tongue bodies get the same,
   so a later G1 pass has nothing to add between the bodies.
7. **checks** — on every layer the bodies stay ≥ g apart (per-layer distance), the body count is the original minus
   the fused links, and every layer stands on the one below (`count_fail_layers`; `pipeline.slice_sections` is the
   full check — the tests run it).

v1.1 A7 (process rule note 7: "The chevron optimized mantas prints as a solid manta instead of making the
brackets"; 2026-11-02: "a version where joints are POSSIBLE (using chevron style, or some other functional style of
printed joining since spheres are difficult"):
* **every link that a printed style can joint is jointed.**  Per link, least change first (`_decide`): the chevron as
  found (struts only inside the arch body's own material), the chevron the other way round, then a **strut bracket**
  (`_bracket`: a hood of the arch body over the part of the tongue it passes over, g open all round, on every layer
  from the tongue's bottom up — it may rise above the arch body's own height — built bottom-up within the step limit,
  closing at θa, up to one printed line of roof past the capture) either way round, the one that adds less.  No
  spheres: every overhang leans at θa ≥ θc + 2° of the ACTIVE profile.  Only a link none captures is fused;
* **per link** (`params["links"]`, one plain line each in the details): the style, the gap, the slot left at the top,
  the roof height, the material added — or "fused — <reason>" and the smallest part size at which the link would
  joint (`joint_size`: the two bodies near the link scaled up the SIZE_LADDER, the same styles; an estimate, ours);
  `params["jointed_label"]` = "Jointed (N of M links move)" for the candidate's name;
* the final pass re-stands only the bodies a carve or hood changed; the open space is simplified into a superset;
  the view envelope the chevron's struts are clipped to shrinks at most δa per layer (`taper_envelope`: a jump left
  a lurching strut — an ANGLE FAIL — on the manta at 300 / 40°); crumbs a carve leaves apart are dropped;
* the joint's own check uses the slicer's noise rule (`count_fail_layers(slicer_noise=True)`).
The solid-bodied version is G4 (`lowpoly_rigid`), unchanged.

v1.1.1 FIX11 (process rule: "the mantas articulation is not attached"; 16:44: "could we theoretically make a
solid hook from below? like hooking up into a gap?") — the links must HOLD, not only be roofed:
* step 0: the ORIGINAL's bodies are checked first (`hold.hold_check`: every straight way out of each part against the
  others): per link locked / hooked / loose.  A link the original leaves loose keeps its parts apart as above (its
  style, else the plain carve), is never fused and never called moving ("separate parts, as in the original");
* a link the original holds gets, in this order (`_decide_link`): 1. the least-change style above when the hold check
  says it holds as the original does; 2. a HOOK FROM BELOW turned over a lip (`_hook`, locked); 3. a plain hook from
  below (a partial hold: one vertical way off, said so); 4. fused, with why and the size at which a hook would fit
  (`hold_size`, an estimate);
* step 8: the joints as they print (after every body stands) are checked again; a link that no longer holds — or whose
  parts now sit on one another — goes to the next tier and the design is made again (≤ HOLD_ROUNDS);
* the name (`jointed_label`) counts only the links that hold and move: "Jointed (2 of 5 links locked, 3 hooked)".

v1.3 (item 1; process rule: the manta at 250 µm printed "Jointed (0 of 5 links move: 5 fused)" — "What
happened to spacing the bodies into distinct parts to make an eligible articulation?"; 02:15: "Try print in place,
but … due to the implicit overhang it would require elsewhere on the bodies, you can print apart") — THE JOINTED DESIGN
NEVER FUSES A LINK.  After the 1.2 tiers (`_pin_or_loose`): 5. a PIN HINGE printed in place (`pin_hinge`: a round knob
on a neck in a C-shaped socket, every wall vertical, `pin_gap_mm` open; valid only when the bodies separate in place
with no new overhang — `separate_in_place` / `rests_on`); 6. a PIN printed apart (`_assemble` shape "pin": a drop
column on an arm, a hole through the other part, which is laid apart and set on it after); 7. / 8. LOOSE PARTS, in
place or laid apart.  A link the original leaves loose that no style keeps apart (1.2: fused) is separate parts, laid
apart where needed.  The text: `jointed_title` (≤ 6 words, the candidate's name), `link_lines` (one line ≤ 90
characters per link, the reasoning behind *Why*); 1.2's long name in ``params["jointed_long"]``.

Material (maintainer): "ceramic" (LFP — "may fracture even after drying or sintering"): wider margin, thicker struts;
"metal" ("more forgiving"): "movable (metal)".  v1.1 F1: a jointed design is never called "rigid-fused" (its links
move: `material_text`), and LFP is named only on an LFP profile.
Units: mm in geometry, µm in text.  Our numbers are module constants marked [ASSUMED] (ours).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import shapely
import shapely.errors

import logging

from .contracts import OpReport, SectionStack
from .registry import register
from .skeleton import (ANGLE_MARGIN_DEG, QUAD, WIDEN_FRACTION, _cancelled, count_fail_layers, numbers, sanitize_section,
                       sanitize_stack, section_bodies, stand,
                       support_below, volume_iou)
from .stack import EMPTY, as_section, derive, section_parts, volume_mm3
from ..progress import poll

_log = logging.getLogger(__name__)

#: per material: overspray margin added to the clearance (line widths), arch strut thickness (traces), the label
#: shown to the user — [ASSUMED] (ours) until the joint coupon is printed with LFP / metal inks
MATERIALS = {
    "ceramic": {"margin_L": 0.5, "strut_traces": 3, "label": "rigid-fused (LFP, may fracture)",
                "note": "LFP may fracture even after drying or sintering (process rule): wider gap, thicker struts"},
    "metal": {"margin_L": 0.25, "strut_traces": 2, "label": "movable (metal)",
              "note": "metal is more forgiving (process rule)"},
}


def material_text(material: str, profile: Any) -> str:
    """What a JOINTED design says about its material (v1.1 F1, blind QA): never "rigid-fused" (its links move — the
    fused wording, MATERIALS' label, is the Solid body's), and "LFP" only on an LFP profile."""
    lfp = "LFP" in str(getattr(profile, "preset_label", "") or "").upper()
    if material == "ceramic":
        return "ceramic: wider gap, thicker struts" + (" (LFP)" if lfp else "")
    return MATERIALS[material]["label"]


def material_note(material: str, profile: Any) -> str:
    """The material line of a JOINTED design's details (v1.1 fix round 2, F4 — QA2 defect 6): "LFP" and user/process LFP
    fracture note only on an LFP profile (there the warnings say it too); elsewhere the ceramic margins alone."""
    lfp = "LFP" in str(getattr(profile, "preset_label", "") or "").upper()
    if material == "ceramic" and not lfp:
        return "ceramic ink: a wider gap and thicker struts [ASSUMED until the joint coupon is printed]"
    return MATERIALS[material]["note"]


#: with a measured joint_min_gap_um the material still adds this many line widths (ceramic only) [ASSUMED]
MEASURED_EXTRA_L = {"ceramic": 0.25, "metal": 0.0}
#: an arch's struts stay within this many line widths of the design's front / side views (the optimizer's silhouette
#: guard allows one; a little margin) [ASSUMED]
VIEW_TOL_L = 0.9
#: the arch captures the tongue when at least this share of the tongue's footprint in the zone is roofed [ASSUMED]
CAPTURE_SHARE = 0.15


#: the printed joint styles G5 tries, least change first (v1.1 A7): `styles=` narrows them (a trial, a picture)
STYLES = ("chevron", "bracket")
#: a fused link's size search stops after this many seconds in all (G5 runs inside the optimizer's chain budget) (ours)
SIZE_SEARCH_S = 40.0
#: … at these part sizes (× the size now), smallest first (ours)
SIZE_LADDER = (1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def joint_gap_mm(profile: Any, material: str = "ceramic", *, n_layers: int = 1, gap_um: Optional[float] = None
                 ) -> tuple[float, str]:
    """(gap mm, how it was chosen) — module doc step 2."""
    if material not in MATERIALS:
        raise ValueError(f"material must be one of {tuple(MATERIALS)} (got {material!r})")
    nb = numbers(profile, n_layers)
    L = nb["L"]
    if gap_um is not None:
        return float(gap_um) / 1000.0, f"{float(gap_um):g} µm (given)"
    measured = getattr(profile, "joint_min_gap_um", None)
    if measured:
        g = float(measured) / 1000.0 + MEASURED_EXTRA_L[material] * L
        return g, (f"{float(measured):g} µm measured on the joint coupon (preset)"
                   + (f" + {MEASURED_EXTRA_L[material] * L * 1000:.0f} µm ({material})" if MEASURED_EXTRA_L[material] else ""))
    m = MATERIALS[material]["margin_L"] * L
    return nb["clr_n"] + m, (f"{nb['clr_n'] * 1000:.0f} µm clearance at {n_layers} layers + {m * 1000:.0f} µm overspray "
                             f"margin ({material}) [ASSUMED: NMC coupon data borrowed until a joint coupon is measured]")


# --------------------------------------------------------------------------- #
# v1.3 (item 1): the PIN HINGE — a round knob on a neck in a C-shaped socket, every wall vertical (process rule
# 01:50: "yes, if nothing else fits"; 02:15: "Try print in place, but … due to the implicit overhang it would require
# elsewhere on the bodies, you can print apart").  Sizes in printed lines L [ASSUMED] (ours).
# --------------------------------------------------------------------------- #
PIN_KNOB_MIN_L = 3.0          # the knob's diameter, at least
PIN_NECK_L = 1.5              # the neck's width
PIN_WALL_L = 1.0              # the socket's wall
PIN_LIP_L = 0.5               # the knob reaches this far past each side of the socket's slot (its hold in the plane)
PIN_MIN_HEIGHT_L = 1.0        # the knob and the socket share at least this much height (one line)


def pin_gap_mm(profile: Any, material: str = "ceramic", *, n_layers: int = 1, gap_um: Optional[float] = None
               ) -> tuple[float, str]:
    """(gap mm, how) of a pin hinge printed in place: the preset's measured ``joint_fit_um`` (the joint coupon's
    pin-hinge row: the smallest gap that turns freely) when it has one, else the joint gap (`joint_gap_mm`)."""
    v = getattr(profile, "joint_fit_um", None)
    if gap_um is None and v:
        return float(v) / 1000.0, f"{float(v):g} µm measured on the joint coupon's pin-hinge row (preset)"
    return joint_gap_mm(profile, material, n_layers=n_layers, gap_um=gap_um)


def pin_sizes(g: float, L: float) -> dict:
    """The pin hinge's plan sizes (mm) for the gap g and the line width L (ours): knob radius r_k, neck width w_n, the
    socket's slot (neck + 2 g), its inner radius r_in = r_k + g and outer r_out = r_in + wall, and the plan room the
    socket needs (2 r_out).  The knob is wider than the slot by PIN_LIP_L line on each side — narrower, it would slide
    out through the slot (3 L alone is narrower than the slot at every gap the presets use)."""
    w_n = PIN_NECK_L * L
    slot = w_n + 2.0 * g
    r_k = max(0.5 * PIN_KNOB_MIN_L * L, 0.5 * slot + PIN_LIP_L * L)
    r_in = r_k + g
    wall = PIN_WALL_L * L
    r_out = r_in + wall
    return {"r_k": r_k, "w_n": w_n, "slot": slot, "r_in": r_in, "r_out": r_out, "wall": wall, "room": 2.0 * r_out,
            "g": g, "L": L}


def _body_sections(stack: SectionStack, groups: list) -> list[list]:
    """Per body, its geometry on every layer (EMPTY where it has none)."""
    parts = [section_parts(s) for s in stack.sections]
    out = []
    for g in groups:
        poll()  # a stop point per body: the user's stop only
        per = [[] for _ in range(stack.n_layers)]
        for k, i in g:
            per[k].append(parts[k][i])
        out.append([as_section(shapely.union_all(p)) if p else EMPTY for p in per])
    return out


#: top projections already computed in this G5 run, keyed by the identity of the layer objects (the value holds the
#: objects, so their ids stay theirs); cleared at the start and end of every run (v1.1: 171 unions were 27 s on the manta)
_PROJ_CACHE: dict = {}
_PROJ_CACHE_MAX = 256


def _union_safe(gs: list):
    """v1.6.0: the union of sections, robust to a GEOS TopologyException ("Ring edge missing", the NP developer's pin
    chain with Ø100 loops at exactly 190 µm, preset 300 — also in 1.5.0): on the exception the parts are made valid
    and snapped to a 1 nm grid first, then unioned again (the Jointed design is then still made)."""
    try:
        return shapely.union_all(gs)
    except shapely.errors.GEOSException:
        fixed = [shapely.set_precision(shapely.make_valid(g), 1e-6) for g in gs]
        try:
            return shapely.union_all(fixed)
        except shapely.errors.GEOSException:
            return shapely.union_all([g.buffer(0) for g in fixed])


def _proj(secs: list):
    key = tuple(id(s) for s in secs)
    hit = _PROJ_CACHE.get(key)
    if hit is not None:
        return hit[1]
    gs = [s for s in secs if s is not None and not s.is_empty]
    out = as_section(_union_safe(gs)) if gs else EMPTY
    if len(_PROJ_CACHE) >= _PROJ_CACHE_MAX:
        _PROJ_CACHE.clear()
    _PROJ_CACHE[key] = (list(secs), out)
    return out


def _min_gap(a: list, b: list) -> tuple[float, Optional[int]]:
    """Smallest same-layer distance between two bodies (mm) and the layer, (inf, None) when they never share one."""
    best, kb = math.inf, None
    for k, (x, y) in enumerate(zip(a, b)):
        if x is None or y is None or x.is_empty or y.is_empty:
            continue
        d = float(x.distance(y))
        if d < best:
            best, kb = d, k
    return best, kb


def _mean_z_in(secs: list, z: list, region) -> Optional[float]:
    """Area-weighted mean slice height of a body's material inside a footprint."""
    num = den = 0.0
    for s, zk in zip(secs, z):
        if s is None or s.is_empty:
            continue
        a = float(s.intersection(region).area)
        if a > 0:
            num += a * float(zk)
            den += a
    return num / den if den > 0 else None


#: GEOS simplifies a ring by this share of the buffer distance before it offsets it (BufferInputLineSimplifier): a
#: buffer can fall short of r by up to that much at a small bump (0.33 µm of 161 µm on user/process manta)
GEOS_BUFFER_SIMPLIFY = 0.01


def _outer(r: float) -> float:
    """Buffer distance whose polygon (QUAD segments per quarter circle) stays ≥ r away everywhere: the chord error and
    GEOS's input simplification (GEOS_BUFFER_SIMPLIFY) added."""
    return r / math.cos(math.pi / (4.0 * QUAD)) * (1.0 + GEOS_BUFFER_SIMPLIFY) + 1e-9


def view_envelope(stack: SectionStack, profile: Any, tol_l: float = VIEW_TOL_L) -> Optional[list]:
    """Per layer, where added material stays inside the design's front and side views: the strips of x (front) and y
    (side) that any part covers on this layer or above (the views filled downward — where a slope goes), reaching
    tol_l lines up and to the sides; their intersection.  An arch clipped to it roofs its tongue no higher than the
    design itself (the optimizer's silhouette guard: one line, `candidates.silhouette_envelope`)."""
    from .stack import bounds_xy
    from .skeleton import _intervals_union
    bb = bounds_xy(stack)
    n = stack.n_layers
    if bb is None or n == 0:
        return None
    L = float(profile.line_width_mm)
    tol = float(tol_l) * L
    up = int(math.floor(tol / max(float(stack.layer_height_mm), 1e-9)))
    x0, y0, x1, y1 = bb
    pad = 2.0 * tol
    fr = [[] for _ in range(n)]
    sd = [[] for _ in range(n)]
    for k in range(n):
        for q in section_parts(stack.sections[k]):
            a, b, c, d = q.bounds
            fr[k].append((a, c))
            sd[k].append((b, d))
    acc_f, acc_s = [], []
    out = [EMPTY] * n
    cum_f: list = [[] for _ in range(n)]
    cum_s: list = [[] for _ in range(n)]
    for k in range(n - 1, -1, -1):                     # filled downward: anything at or above k
        acc_f = _intervals_union(acc_f + fr[k])
        acc_s = _intervals_union(acc_s + sd[k])
        cum_f[k], cum_s[k] = acc_f, acc_s
    for k in range(n):
        j = max(0, k - up)                             # tol up: what is allowed tol below
        f = _intervals_union([(a - tol, b + tol) for a, b in cum_f[j]])
        sv = _intervals_union([(a - tol, b + tol) for a, b in cum_s[j]])
        if not f or not sv:
            continue
        fx = shapely.union_all([shapely.box(a, y0 - pad, b, y1 + pad) for a, b in f])
        sy = shapely.union_all([shapely.box(x0 - pad, a, x1 + pad, b) for a, b in sv])
        out[k] = as_section(fx.intersection(sy))
        shapely.prepare(out[k])                        # many contains / intersection tests per layer
    return out


#: open_space simplifies each layer's TONGUE by this much and buffers it by g + this, so the open space stays a superset
#: of tongue ⊕ g (the gap only grows, by ≤ 2 × this) with far fewer vertices — the taper recurrence itself is never
#: simplified (simplify-and-regrow there drifts by up to this much per layer: 8.7 % more O by layer 150) (v1.1, ours)
O_SIMPLIFY_MM = 2.5e-4
#: … and simplifies the taper recurrence by this share of δa, eroding that much less (O stays a superset; its ceiling
#: is at most this share steeper — 57.0° → 57.3° on 300-LFP) — repeated erosions of reflex corners piled up 21,000
#: vertices per layer on the manta (v1.1, ours)
O_RECUR_SIMPLIFY_FRAC = 0.015


def taper_envelope(env: list, delta_a: float) -> list:
    """E'(k) = E(k) ∪ (E'(k−1) ⊖ δa): the view envelope shrinking at most δa per layer (v1.1).  The plain envelope
    shrinks in jumps where a part of the design ends (its views filled downward), and an arch strut clipped by such a
    jump loses a chunk in one layer — the slicer reads the strut as a drop column that lurches (ANGLE FAIL at 300 /
    40°, manta k = 190: 5.7°).  Tapered, a clipped strut shrinks at θa ≥ θc + 2°."""
    out, prev = [], None
    for e in env:
        if prev is not None and not prev.is_empty:
            t = prev.buffer(-delta_a, quad_segs=2, join_style="mitre")
            cur = as_section(shapely.union(e, t)) if not t.is_empty else e
        else:
            cur = e
        shapely.prepare(cur)
        out.append(cur)
        prev = cur
    return out


def open_space(tongue: list, g: float, delta_a: float, n_extra: int = 0, *, simplify_mm: float = O_SIMPLIFY_MM
               ) -> list:
    """O(k) = (tongue(k) ⊕ g) ∪ (O(k−1) ⊖ δa), bottom-up (+ n_extra layers above the stack: the ceiling only).  The
    dilation is widened by the buffer's chord error so the gap is ≥ g everywhere.  The tongue is simplified by
    `simplify_mm` before its buffer (by g + simplify_mm): a superset of the exact O."""
    out, prev = [], EMPTY
    tol = max(0.0, float(simplify_mm))
    tol_r = min(O_RECUR_SIMPLIFY_FRAC * float(delta_a), tol)          # the recurrence: a tiny share of δa
    ge = _outer(g + tol)
    for k in range(len(tongue) + n_extra):
        t = tongue[k] if k < len(tongue) else EMPTY
        if t is not None and not t.is_empty:
            ts = shapely.simplify(t, tol, preserve_topology=True) if tol > 0 else t
            base = ts.buffer(ge, quad_segs=QUAD)       # simplified by ≤ tol inward, grown by g + tol: ⊇ t ⊕ g
        else:
            base = EMPTY
        taper = prev.buffer(-(delta_a - tol_r), quad_segs=QUAD) if not prev.is_empty else EMPTY
        cur = as_section(shapely.union_all([x for x in (base, taper) if not x.is_empty])) \
            if (not base.is_empty or not taper.is_empty) else EMPTY
        if tol_r > 0 and not cur.is_empty:              # ≤ tol_r inward; the erosion above is tol_r short of δa
            cur = as_section(shapely.simplify(cur, tol_r, preserve_topology=True))
        out.append(cur)
        prev = cur
    return out


def articulate_chevron(stack: SectionStack, profile: Any, **kw) -> tuple[SectionStack, OpReport]:
    """G5 (contract `Operator`) — see the module doc and `_articulate`.  v1.3.1 (process rule): ``joints="pins"``
    — the Jointed design's pin-and-hole joints on every link (`pins.articulate_pins`); the default ("tiers") is the
    1.0–1.3 ladder above."""
    joints = kw.pop("joints", "tiers")
    if joints not in ("tiers", "pins"):
        raise ValueError(f"joints must be 'tiers' or 'pins' (got {joints!r})")
    _PROJ_CACHE.clear()
    from . import pins as _pins
    _pins.STEP["now"] = ""
    try:
        if joints == "pins":
            return _pins.articulate_pins(stack, profile, **kw)
        return _articulate(stack, profile, **kw)
    except _STEP_ERRORS as exc:
        # v1.7 work-package (blind QA wave 3, L-4a): a crash inside the joint chain is a defect to report — the optimizer's
        # note names the step it stopped in, in plain words, and what the geometry library said
        if isinstance(exc, JointStepError) or (isinstance(exc, (ValueError, TypeError)) and not _pins.STEP["now"]):
            raise                                      # (an option checked before any step: as before)
        step = _pins.STEP["now"] or ("making the pin joints" if joints == "pins" else "making the joints")
        raise JointStepError(f"the joint chain stopped while {step}: "
                             f"{'the geometry library failed' if _is_geos(exc) else exc.__class__.__name__} ({exc}); "
                             "a defect, not a reason about the design") from exc
    finally:
        _PROJ_CACHE.clear()


class JointStepError(RuntimeError):
    """v1.7 work-package: the joint chain stopped on an exception; the message names its step in plain words."""


def _is_geos(exc: BaseException) -> bool:
    import shapely.errors
    return isinstance(exc, shapely.errors.GEOSException)


#: the exceptions the joint chain reports with its step (a cancel or the budget's stop is never one of them)
_STEP_ERRORS = (shapely.errors.ShapelyError, ArithmeticError, AssertionError, AttributeError, IndexError, KeyError,
                RuntimeError, ValueError, TypeError)


def _joins(hold0: Optional[dict], join_hooked: bool) -> bool:
    """Whether a link the original holds as ``hold0`` is a link to join (v1.7 work-package): locked always; hooked only with
    ``join_hooked`` (the operator's default, as 1.6); the optimizer passes False (`hold.original_holds`)."""
    from .hold import original_holds
    lvl = (hold0 or {}).get("level") or "loose"
    return lvl != "loose" if join_hooked else original_holds(lvl)


def _articulate(stack: SectionStack, profile: Any, *, intent: str = "preserve", material: str = "ceramic",
                       gap_um: Optional[float] = None, arch_angle_deg: Optional[float] = None,
                       bodies: Optional[list] = None, keep_views: bool = True, cancel=None, progress=None,
                       size_search_s: Optional[float] = SIZE_SEARCH_S, styles: tuple = STYLES,
                       loose_only: bool = False, join_hooked: bool = True, separate_apart: Optional[bool] = None,
                       **_ignored) -> tuple[SectionStack, OpReport]:
    """G5 (contract `Operator`) — see the module doc.  Options: ``material`` ("ceramic" | "metal"), ``gap_um``
    (override), ``arch_angle_deg`` (≥ θc + ANGLE_MARGIN_DEG), ``bodies`` (the user's segmentation: per body a list of
    per-layer geometries), ``keep_views`` (default True: the arch struts stay within VIEW_TOL_L lines of the design's
    front / side views, `view_envelope`).  v1.3: ``loose_only`` — every link loose parts (in place when that leaves no
    overhang, else laid apart): the articulated chain's fallback when the joints give no printable design.
    ``join_hooked`` (v1.7 work-package): False — a link the original only hooks is separate parts, as the optimizer reads
    the original since user/process answer of recorded date (`hold.original_holds`); True (default, as 1.6): loose.
    ``separate_apart`` (with ``loose_only``): a link the original does not hold is never cut — its parts stay where
    they are, whole, when they already print apart there, else one of them is laid apart on the plate, whole
    (`_separate_decision`; process rule, answer 2: "correct."; recorded date: "for loose parts and
    designs, (such as the manta) yes, you can just split and spread a bit more").  None (default): on when
    ``join_hooked`` is False (the optimizer's reading of the original), off as 1.6 otherwise; False: the cut in place
    of `_loose_decision` (the optimizer's last fallback, behind `candidates.SEPARATE_CUT_LAST`)."""
    if separate_apart is None:
        separate_apart = not join_hooked
    if material not in MATERIALS:
        raise ValueError(f"material must be one of {tuple(MATERIALS)} (got {material!r})")
    src = stack
    stack = sanitize_stack(stack)              # degenerate input (a 3-point ring, a bow-tie) never reaches GEOS as is
    n = stack.n_layers
    nb = numbers(profile, n)
    L, h, th = nb["L"], nb["h"], nb["theta"]
    mat = MATERIALS[material]
    g, gap_how = joint_gap_mm(profile, material, n_layers=n, gap_um=gap_um)
    theta_a = max(th + ANGLE_MARGIN_DEG, float(arch_angle_deg) if arch_angle_deg is not None else th + ANGLE_MARGIN_DEG)
    theta_a = min(theta_a, 89.0)
    delta_a = h / math.tan(math.radians(theta_a))
    t_s = mat["strut_traces"] * L
    bad_styles = [x for x in styles if x not in STYLES]
    if bad_styles or not styles:
        raise ValueError(f"styles must be a non-empty subset of {STYLES} (got {styles!r})")
    fit, fit_how = joint_fit_mm(profile)               # v1.2 B1: the assembled joints' fit clearance
    plate_mm = float(getattr(profile, "plate_mm", None) or PLATE_MM)
    params = {"material": material, "gap_um": round(g * 1000, 2), "arch_angle_deg": round(theta_a, 2),
              "strut_um": round(t_s * 1000, 2), "intent": intent, "fit_um": round(fit * 1000, 2)}
    if loose_only:
        params["loose_only"] = True
    if separate_apart:
        params["separate_apart"] = True
    max_span = getattr(profile, "joint_max_span_um", None)
    if max_span:
        params["max_span_um"] = float(max_span)
    rep = OpReport(op="articulate_chevron", params=params)
    if bodies is not None:
        body_secs = [[sanitize_section(s) for s in b] for b in bodies]
        if any(len(b) != n for b in body_secs):
            raise ValueError("bodies: every body needs one geometry per layer of the stack")
    else:
        body_secs = _body_sections(stack, section_bodies(stack.sections))
    nbod = len(body_secs)
    rep.elements_before = {"bodies": nbod}
    if nbod < 2:
        rep.summary = "Nothing to articulate: the design is one body."
        rep.elements_after = {"bodies": nbod, "joints": 0}
        return derive(src, op="articulate_chevron", params=params), rep
    z = list(stack.z_mm)
    env = view_envelope(stack, profile) if keep_views else None
    if env is not None:                                # v1.1: the views shrink at most δa per layer (no jumps)
        env = taper_envelope(env, delta_a)
    # 0. v1.1.1 (FIX11, process rule: "the mantas articulation is not attached"): how the ORIGINAL's bodies hold
    #    together, before anything is changed — per pair that G5 links, locked / hooked / loose (`hold.hold_check`).
    #    A link the original holds must still hold in the jointed design; a link it leaves loose is left as designed.
    body_secs = list(body_secs)
    import time as _time
    from .hold import LEVEL_RANK, body_points, free_words, hold_check, in_plane_held, keeps_hold
    T = {"start": _time.perf_counter()}
    # (every pair that blocks one another somewhere — a pair it does not report never held; `_find_links` on the
    #  original bodies was 100 s of FlyinProp's G5 at 300-LFP, the check itself a few seconds)
    hold0 = hold_check(body_secs, h, cancel=cancel)
    pts0 = body_points(body_secs)                     # (how the hold gate finds each body again)
    orig_secs = list(body_secs)                        # v1.3: the bodies as designed (where one rests on another)
    T["hold_original"] = _time.perf_counter()
    # 1. every body first stands on its own (its overhangs carried by slopes): the joints are made around the bodies
    #    as they will print — an arch gives way around a tongue's supports too
    for b in range(nbod):
        # (v1.6 work-package: the bodies as designed — the hole printed-over view changed which supports the hinge's socket got
        #  here, and the joints cut afterwards left a 40 µm ledge at 300-LFP; the final stands and the slice judge it)
        body_secs[b], _ = support_below(body_secs[b], profile, cancel=cancel, printed_holes=False)
    T["supports"] = _time.perf_counter()
    base_secs = list(body_secs)
    L = nb["L"]
    d_step = WIDEN_FRACTION * nb["delta"]              # a hood layer stands within this of the one below
    from ..slicer.support import NOISE_AREA_DROPLETS2
    noise = NOISE_AREA_DROPLETS2 * float(profile.droplet_mm) ** 2
    g_pin, pin_how = pin_gap_mm(profile, material, n_layers=n, gap_um=gap_um)     # v1.3: the pin hinge's gap
    params.update(pin_gap_um=round(g_pin * 1000, 2), pin_room_um=round(pin_sizes(g_pin, L)["room"] * 1000, 1))
    asm_ctx = {"fit": fit, "mt": nb["mt"], "step": nb["delta"], "orig": orig_secs, "g_pin": g_pin, "noise": noise,
               "L": L}
    force_fuse: dict = {}                              # {frozenset(ids): why} — v1.3: laid apart, loose (never fused)
    skip_tiers: dict = {}                              # {frozenset(original ids): tiers that did not hold as printed}
    skip_why: dict = {}
    hold_rounds = 0
    t_dec = 0.0
    # v1.3: the bodies never fuse, so the links are found once; a link's decision is kept from round to round until
    # one of its tiers fails as printed (H1: the rounds after the first re-decide only those)
    links0 = _find_links(base_secs, z, g, cancel)
    dec_cache: dict = {}
    pose_cache: dict = {}                              # v1.7 work-package: part → its way up when it prints apart
    turned: dict = {}
    for _attempt in range(HOLD_ROUNDS + 1):
        hold_rounds += 1
        body_secs = list(base_secs)
        nbod = len(body_secs)
        # 2. links, 3. per link, the printed joint that holds as the original does (v1.1.1 tiers, process rule
        #    16:44): the least-change style (chevron / strut bracket, v1.1 A7) when it holds as the original; else a
        #    hook from below turned over a lip (locked); else a plain hook from below (a partial hold); 4. printed
        #    apart and assembled (v1.2 B1); v1.3: 5. a pin hinge in place, 6. a pin printed apart, 7. / 8. loose parts
        #    — never fused.  A link the original leaves loose keeps its parts apart, as designed.
        members = [[b] for b in range(nbod)]           # original body numbers in each current body (never merged)
        fused_report: list = []
        links = [{k: v for k, v in ln.items() if k not in ("decision", "tried")} for ln in links0]
        orig_m = len(links)
        _cancelled(cancel, "articulate_chevron")
        t0 = _time.perf_counter()
        for ln in links:
            key = frozenset((ln["arch"], ln["tongue"]))
            sk = (frozenset(skip_tiers.get(key, set())), key in force_fuse)
            hit = dec_cache.get(key)
            if hit is not None and hit[0] == sk:
                ln.update(hit[2])
                ln["decision"], ln["tried"] = dict(hit[1][0]), list(hit[1][1])
                continue
            if loose_only:                             # v1.3: the fallback — loose parts, no joint tried
                ln["hold0"] = _orig_hold(hold0, members[ln["arch"]], members[ln["tongue"]])
                nt = set(skip_tiers.get(key, set())) | ({TIER_LOOSE} if key in force_fuse else set())
                if separate_apart and not _joins(ln["hold0"], join_hooked):
                    d, tr = _separate_decision(body_secs, ln, ln["arch"], ln["tongue"], g, h, asm_ctx, cancel)
                else:
                    d, tr = _loose_decision(body_secs, ln, ln["arch"], ln["tongue"], g, h, asm_ctx, nt, cancel)
                d.update(need_um=None, loose_only=True)   # (no joint is tried here: no room or size is named)
                if not _joins(ln["hold0"], join_hooked):   # (v1.7 work-package: with join_hooked False, hooked too)
                    d["state"] = "separate"
                else:                                  # v1.7 work-package (L-4d): why this link has no pin, in its own words
                    d["pin_why"] = _pin_why(orig_secs, ln["arch"], ln["tongue"], profile, rec=d)
                ln["decision"], ln["tried"] = d, tr
                dec_cache[key] = (sk, (dict(d), list(tr)), {"hold0": ln["hold0"]})
                continue
            ln["decision"], ln["tried"] = _decide_link(body_secs, ln, members, hold0, force_fuse, g, delta_a, t_s,
                                                       L, h, env, max_span, cancel, d_step, styles,
                                                       skip=(skip_tiers, skip_why), vent_mm=nb["d"], asm=asm_ctx)
            dec_cache[key] = (sk, (dict(ln["decision"]), list(ln["tried"])),
                              {k: ln[k] for k in ("hold0", "loose_fused", "fuse_why", "max_span") if k in ln})
        t_dec += _time.perf_counter() - t0
        for ln in links:                               # (never None in 1.3; the v1.0 chevron, flagged, if it were)
            if ln["decision"] is None:
                ln["decision"] = {"style": "chevron", "arch": ln["arch"], "tongue": ln["tongue"],
                                  "state": "unheld", "tier": None}
        T["links"] = _time.perf_counter()
        # 4b. v1.7 work-package (process rule, each part in its own pose): in the Loose parts design, a part with a
        #     loose link (one the original holds) is assembled by hand — it prints laid apart, in the way up that adds
        #     the least support and leaves its linked parts' room open (`part_pose`)
        turned = {}
        if loose_only:
            for b in range(nbod):
                if not any(ln["decision"].get("style") == "loose" and ln["decision"].get("state") != "separate"
                           and b in (ln["arch"], ln["tongue"]) for ln in links):
                    continue
                if b not in pose_cache:
                    linked = sorted({x for ln in links if b in (ln["arch"], ln["tongue"])
                                     for x in (ln["arch"], ln["tongue"]) if x != b})
                    pose_cache[b] = part_pose(b, orig_secs, linked, stack, profile, g, noise, cancel=cancel)
                if pose_cache[b]["pose"] is not None:
                    turned[b] = pose_cache[b]
                    body_secs[b] = list(pose_cache[b]["secs"])
        # 5. carve every arch body with the open space of the body it links to (bottom-up), struts / hood / hook
        new_bodies = [list(b) for b in body_secs]
        excl = [[EMPTY] * n for _ in range(nbod)]
        joint_info = []
        changed = set()                                # bodies a carve, a hood or a hook changed
        for li, ln in enumerate(links):
            dec = ln["decision"] or {"style": "chevron", "arch": ln["arch"], "tongue": ln["tongue"]}
            A, B = dec["arch"], dec["tongue"]
            extra = {}
            rise = None
            if dec["style"] == "hook":
                P, S = dec["post"], dec["slot"]
                avoid = _avoid(new_bodies, (P, S), g, n, near_of=ln["overlap"], reach=HOOK_REACH_L * L + 4.0 * g)
                r = _hook(new_bodies[P], new_bodies[S], ln["overlap"], g, delta_a, h, L, lip=bool(dec["lip"]),
                          avoid=avoid, cancel=cancel, vent_mm=nb["d"])
                if r["ok"]:
                    new_bodies[P], new_bodies[S] = r["post"], r["slot"]
                    for X, OX in ((S, r["O_post"]), (P, r["O_slot"])):
                        for k in range(n):
                            if not OX[k].is_empty:
                                excl[X][k] = as_section(shapely.union(excl[X][k], OX[k])) if not excl[X][k].is_empty \
                                    else OX[k]
                    changed.update((P, S))
                O, zone, cap, slot, tz = r["O_post"] or [EMPTY] * n, r["zone"], bool(r["ok"]), None, EMPTY
                extra = {"post": P, "slot": S, "lip": bool(dec["lip"]), "k_end": r["k_end"], "c": r["c"],
                         "added_mm3": r["added_mm2"] * h, "hook_ok": bool(r["ok"]), "hook_why": r["why"]}
            elif dec["style"] == "assemble":          # v1.2 B1: printed apart, assembled after (v1.3: or a pin)
                P, S = dec["post"], dec["slot"]
                sz_ = asm_sizes(fit, L, h, delta_a, "pin" if dec.get("shape") == "pin" else "bayonet")
                avoid = _avoid(new_bodies, (P, S), g, n, near_of=ln["overlap"],
                               reach=4.0 * sz_["R"] + sz_["slide"] + 8.0 * L)
                r = _assemble(new_bodies[P], new_bodies[S], ln["overlap"], fit, delta_a, h, L, dec["shape"],
                              avoid=avoid, cancel=cancel, min_trace=nb["mt"], step_mm=nb["delta"])
                if r["ok"]:
                    new_bodies[P], new_bodies[S] = r["A"], r["B"]
                    for X, EX in ((P, r["excl_A"]), (S, r["excl_B"])):
                        for k in range(n):
                            if not EX[k].is_empty:
                                excl[X][k] = as_section(shapely.union(excl[X][k], EX[k])) \
                                    if not excl[X][k].is_empty else EX[k]
                    changed.update((P, S))
                O, zone, cap, slot, tz = r["O"] or [EMPTY] * n, EMPTY, bool(r["ok"]), None, EMPTY
                extra = {"post": P, "slot": S, "shape": dec["shape"], "asm_ok": bool(r["ok"]), "asm_why": r["why"],
                         "c": r["c"], "v": r["v"], "slide_mm": r["slide_mm"], "added_mm3": r["added_mm3"],
                         "removed_mm3": r["removed_mm3"], "cavity_mm3": r.get("cavity_mm3", 0.0),
                         "k_end": r["k_end"], "fit_mm": fit}
            elif dec["style"] == "pin":               # v1.3 tier 5: a pin hinge printed in place
                kn, so = dec["knob"], dec["socket"]
                sep = separate_in_place(new_bodies[A], new_bodies[B], orig_secs[A], orig_secs[B], g, h, nb["delta"],
                                        noise, cancel=cancel)
                r = {"ok": False, "why": sep["why"], "c": None, "u": None, "k_h": None, "added_mm3": 0.0}
                if sep["ok"]:
                    bodies2 = list(new_bodies)
                    bodies2[B] = sep["Y"]
                    pt = _link_point(bodies2, ln)
                    szp = pin_sizes(g_pin, L)
                    avoid = _avoid(bodies2, (kn, so), g, n, near_of=shapely.Point(*pt).buffer(1e-3),
                                   reach=2.0 * szp["r_out"] + 8.0 * L)
                    r = pin_hinge(bodies2[kn], bodies2[so], g_pin, L, h, near_pt=pt, avoid=avoid, noise_mm2=noise,
                                  cancel=cancel)
                    if r["ok"]:
                        new_bodies[B] = sep["Y"]
                        new_bodies[kn], new_bodies[so] = r["K"], r["S"]
                        own = [x for x in (r.get("knob") if kn == B else None, r.get("ring") if so == B else None)
                               if x is not None and not x.is_empty]
                        _excl_region(excl[B], sep["region"], g, keep=shapely.union_all(own) if own else None,
                                     k_keep=int(r["k_h"]))
                        changed.update((A, B))
                O, zone, cap, slot, tz = [EMPTY] * n, EMPTY, bool(r["ok"]), None, EMPTY
                szp = pin_sizes(g_pin, L)
                extra = {"knob": kn, "socket": so, "pin_ok": bool(r["ok"]), "pin_why": r["why"], "c": r.get("c"),
                         "u": r.get("u"), "k_h": r.get("k_h"), "added_mm3": float(r.get("added_mm3") or 0.0),
                         "need_um": dec.get("need_um"), "cut_mm3": float(sep.get("cut_mm3") or 0.0), "g_pin": g_pin,
                         "pin_sizes": {k: round(v * 1000.0, 1) for k, v in szp.items() if k not in ("g", "L")}}
            elif dec["style"] == "loose":             # v1.3 tiers 7 / 8: loose parts, in place or laid apart
                apart, why_l = bool(dec.get("apart")), dec.get("loose_why") or ""
                if A in turned or B in turned:         # (v1.7 work-package: a turned part prints laid apart)
                    apart = True
                cut, cut_share = 0.0, None
                if not apart:                          # (v1.7: on the 0.1 µm grid, as `_separation`)
                    sep = separate_in_place(snapped_secs(new_bodies[A], asm_ctx), snapped_secs(new_bodies[B], asm_ctx),
                                            snapped_secs(orig_secs[A], asm_ctx), snapped_secs(orig_secs[B], asm_ctx),
                                            g, h, nb["delta"], noise, cancel=cancel)
                    if sep["ok"]:
                        v_b = _vol(new_bodies[B]) * h
                        new_bodies[B] = sep["Y"]
                        _excl_region(excl[B], sep["region"], g)
                        changed.add(B)
                        cut = float(sep.get("cut_mm3") or 0.0)
                        cut_share = cut / v_b if v_b > 0 else None
                    else:                              # (another link changed the bodies since: laid apart)
                        apart, why_l = True, sep["why"]
                O, zone, cap, slot, tz = [EMPTY] * n, EMPTY, False, None, EMPTY
                extra = {"apart": apart, "loose_ok": True, "loose_why": why_l, "need_um": dec.get("need_um"),
                         "loose_only": bool(dec.get("loose_only")), "cut_mm3": cut, "cut_share": cut_share,
                         "pin_why": dec.get("pin_why"), "pin_takes": dec.get("pin_takes"),
                         "separate_apart": bool(dec.get("separate_apart")),
                         "c": _link_point(new_bodies, ln),
                         "tier": TIER_LOOSE_APART if apart else TIER_LOOSE}
            elif dec["style"] == "bracket":
                avoid = _avoid(new_bodies, (A, B), g, n, near_of=ln["overlap"], reach=4.0 * (g + t_s))
                r = _bracket(new_bodies[A], new_bodies[B], ln["overlap"], g, delta_a, t_s, avoid=avoid, lip_mm=L,
                             step_mm=d_step, cancel=cancel)
                new_bodies[A] = r["sections"]
                O, zone, cap, slot, tz = r["O"], r["zone"], r["captured"] and r["joined"], r["slot_um"], r["tz"]
                extra = {"k_top": r["k_top"], "k_cap": r["k_cap"], "k_end": r["k_end"], "closed": r["closed"],
                         "added_mm3": r["added_mm2"] * h}
            else:
                carved, O, zone, cap, slot, tz, rise = _carve(new_bodies[A], body_secs[B], ln["overlap"], g, delta_a,
                                                              t_s, cancel, allowed=env)
                new_bodies[A] = carved
            if dec["style"] not in ("hook", "assemble", "pin", "loose"):
                changed.add(A)
                for k in range(n):
                    if not O[k].is_empty:
                        excl[A][k] = as_section(shapely.union(excl[A][k], O[k])) if not excl[A][k].is_empty else O[k]
            joint_info.append({"link": li, "arch": A, "tongue": B, "O": O, "zone": zone, "kind": ln["kind"],
                               "style": dec["style"], "captured": cap, "slot_um": slot, "tz": tz,
                               "span_um": _span_um(tz, g), "rise": rise, "arch_ids": members[A],
                               "tongue_ids": members[B], "hold0": ln.get("hold0"), "tier": dec.get("tier"),
                               "state": dec.get("state"), "tried": ln.get("tried") or [],
                               "fuse_why": ln.get("fuse_why"), **extra})
        # 5b. v1.2 B1: PRINTED APART — the part each assembled joint lowers on (with whatever prints together with it)
        #    moves to the nearest free spot on the plate, ≥ g from every other part on every layer (maintainer 02:54)
        offsets: dict = {}                             # body → (dx, dy) of the printed layout
        units: list = [[b] for b in range(nbod)]
        # (v1.3: and every loose link laid apart — the smaller part moves)
        if any((j["style"] == "assemble" and j.get("asm_ok")) or (j["style"] == "loose" and j.get("apart"))
               for j in joint_info):
            vols = [_vol(b) for b in new_bodies]
            units, _mv = _unit_offsets(nbod, joint_info, vols)
            unit_of = {b: i for i, u in enumerate(units) for b in u}
            for j in joint_info:
                if j["style"] == "assemble" and j.get("asm_ok") and unit_of[j["post"]] == unit_of[j["slot"]]:
                    j["asm_ok"] = False                # (another joint prints the two parts together: no way apart)
                    j["asm_why"] = "the two parts print together through another joint, so they cannot print apart"
                if j["style"] == "loose" and j.get("apart") and unit_of[j["arch"]] == unit_of[j["tongue"]]:
                    j["loose_ok"] = False
                    j["loose_why"] = "the two parts print together through another joint, so they cannot print apart"
            units, move = _unit_offsets(nbod, joint_info, vols)
            for ui, u in enumerate(units):             # (v1.7 work-package: a turned part is laid out where it prints)
                if any(b in turned for b in u):
                    move[ui] = True
            lay = printed_layout(new_bodies, units, move, g, L, plate_mm, cancel=cancel)
            for ui, off in lay.items():
                if off is None:
                    for j in joint_info:
                        if j["style"] == "assemble" and j["slot"] in units[ui]:
                            j["asm_ok"] = False
                            j["asm_why"] = f"no free spot on the {plate_mm:g} mm plate to print it apart"
                        if j["style"] == "loose" and j.get("apart") and (j["arch"] in units[ui] or
                                                                          j["tongue"] in units[ui]):
                            j["loose_ok"] = False
                            j["loose_why"] = f"no free spot on the {plate_mm:g} mm plate to print it apart"
                    continue
                for b in units[ui]:
                    offsets[b] = off
                    new_bodies[b] = _translate_secs(new_bodies[b], *off)
                    excl[b] = _translate_secs(excl[b], *off)
        T["layout"] = _time.perf_counter()
        # 6./7. every body in turn stands on its own (every layer on the one below), never entering its open space or
        #    the gap g around the other bodies AS THEY ARE THEN — the bodies already stood with their supports, the
        #    others as designed (their own supports keep g from this one in turn).  What a pass adds stays out of the
        #    exclusion, so every pair keeps ≥ g; a later G1 pass knows nothing about the joints — it must find nothing
        #    left to add.
        T["carve"] = _time.perf_counter()
        projs = [_proj(b) for b in new_bodies]         # (after the brackets: a hood reaches past its body's footprint)
        near = [[Y for Y in range(nbod) if Y != X and projs[Y].distance(projs[X]) < 2.0 * g] for X in range(nbod)]
        for A in range(nbod):
            ex_a = []
            for k in range(n):
                poll()  # a stop point per unit: the user's stop only
                if k % 16 == 0:
                    _cancelled(cancel, "articulate_chevron")
                gs = [new_bodies[Y][k].buffer(_outer(g), quad_segs=QUAD) for Y in near[A]
                      if not new_bodies[Y][k].is_empty]
                if not excl[A][k].is_empty:
                    gs.append(excl[A][k])
                ex_a.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
            if A not in changed:
                # v1.1: a body no carve / hood changed already stands (step 1) and keeps g from its arches (they were
                # carved around it with O ⊇ it ⊕ g): it is not trimmed again; only small parts that print as drop
                # columns are checked (`steady_compact`) — the full pass on it was half of G5's time on the manta
                from .skeleton import steady_compact
                secs, n_fix = steady_compact(list(new_bodies[A]), profile, exclude=ex_a)
                if n_fix:
                    secs, _, _ = stand([as_section(x) for x in secs], profile, exclude=ex_a, cancel=cancel)
                new_bodies[A] = secs
                continue
            secs = [new_bodies[A][k].difference(ex_a[k]) if not ex_a[k].is_empty and
                    new_bodies[A][k].intersects(ex_a[k]) else new_bodies[A][k] for k in range(n)]
            secs, _, _ = stand([as_section(x) for x in secs], profile, exclude=ex_a, cancel=cancel)
            new_bodies[A] = secs
        n_crumbs = 0
        for A in range(nbod):                          # a carve may leave sub-noise crumbs apart from its body
            new_bodies[A], c = _drop_crumbs(new_bodies[A], profile, h)
            n_crumbs += c
        T["stand"] = _time.perf_counter()
        # 8. v1.1.1: the joints AS THEY PRINT (after every body stands): does each link still hold as decided?  One
        #    that the original holds and that no longer does is fused, and the design is made again (≤ HOLD_ROUNDS)
        #    v1.2 B1: judged on the ASSEMBLED pose (every moved part back in its place; the parts that print together
        #    move together, so the print-in-place joints are the same in both)
        asm_bodies = [_translate_secs(new_bodies[b], -offsets[b][0], -offsets[b][1]) if b in offsets else new_bodies[b]
                      for b in range(nbod)]
        for b in turned:                               # (as assembled, a turned part is back as modelled)
            asm_bodies[b] = list(base_secs[b])
        hfin = hold_check(asm_bodies, h, pairs=sorted({(min(j["arch"], j["tongue"]), max(j["arch"], j["tongue"]))
                                                       for j in joint_info}), cancel=cancel)
        lost = []
        for j in joint_info:
            now = hfin.pair(j["arch"], j["tongue"]) or {"level": "loose", "free": [], "lifts": None}
            j["hold"] = now
            o0 = j.get("hold0") or {"level": "loose"}
            touch = _touch_layer(asm_bodies[j["arch"]], asm_bodies[j["tongue"]])
            if j["style"] == "assemble":               # v1.2 B1: locked (bayonet) / lifts off upward (dovetail),
                fit_d, _k = _min_gap(asm_bodies[j["arch"]], asm_bodies[j["tongue"]])       # the fit kept, and
                apart, _k2 = _min_gap(new_bodies[j["arch"]], new_bodies[j["tongue"]])     # apart in print
                lvl_ok = now["level"] == "locked" if j["shape"] == "bayonet" else (
                    now["level"] == "locked" or (now["level"] == "hooked" and now.get("lifts") == "up"))
                ok = bool(j.get("asm_ok")) and lvl_ok and touch is None and fit_d >= fit * (1 - 0.02) \
                    and apart >= g * (1 - 1e-6)
                j["state"] = "assemble" if ok else "unheld"
                j["captured"] = ok
                _log.debug("assembled link %s: asm_ok %s level %s lifts %s touch %s fit %.4f apart %.4f g %.4f offsets %s",
                           j["link"], j.get("asm_ok"), now["level"], now.get("lifts"), touch, fit_d, apart, g, offsets)
                j["offset"] = offsets.get(j["slot"], (0.0, 0.0))
                j["fit_seen_um"] = None if not math.isfinite(fit_d) else round(fit_d * 1000, 1)
                if touch is not None:
                    j["touch_k"] = touch
                if not ok:
                    j["asm_fail"] = (j.get("asm_why") or (f"assembled, the part that goes on top "
                                                          f"{free_words(now['free'])}" if not lvl_ok else
                                                          "the parts come closer than the fit" if fit_d < fit * 0.98
                                                          else "the parts do not print apart"))
                    lost.append(j)
                continue
            touch = _touch_layer(new_bodies[j["arch"]], new_bodies[j["tongue"]])
            if touch is not None:                      # one part sits right on the other: they print as one piece
                j["touch_k"] = touch
            if j["style"] == "pin":                    # v1.3 tier 5: held in the plane, g_pin open, apart
                gap_d, _k = _min_gap(new_bodies[j["arch"]], new_bodies[j["tongue"]])
                ok = bool(j.get("pin_ok")) and in_plane_held(now) and touch is None and \
                    gap_d >= min(g, g_pin) * (1 - 0.01)
                j["state"] = "pinned" if ok else "unheld"
                j["captured"] = bool(ok)
                j["gap_seen_um"] = None if not math.isfinite(gap_d) else round(gap_d * 1000, 1)
                if not ok:
                    j["pin_fail"] = (j.get("pin_why") if not j.get("pin_ok") else
                                     f"it lets the parts touch at layer {touch}" if touch is not None else
                                     "it does not hold in the plane" if not in_plane_held(now) else
                                     "the parts come closer than the gap")
                    lost.append(j)
                continue
            if j["style"] == "loose":                  # v1.3 tiers 7 / 8: apart as printed, g open on every layer
                gap_d, _k = _min_gap(new_bodies[j["arch"]], new_bodies[j["tongue"]])
                ok = bool(j.get("loose_ok", True)) and touch is None and gap_d >= g * (1 - 1e-6)
                j["state"] = "separate" if not _joins(o0, join_hooked) else "loose"     # (v1.7 work-package)
                j["captured"] = False
                j["gap_seen_um"] = None if not math.isfinite(gap_d) else round(gap_d * 1000, 1)
                mv = [b for b in (j["tongue"], j["arch"]) if b in offsets]
                if j.get("apart") and mv:
                    j["moved"] = mv[0]
                    j["offset"] = offsets[mv[0]]
                if not ok:
                    j["loose_fail"] = (j.get("loose_why") if not j.get("loose_ok", True) else
                                       f"the parts touch at layer {touch}" if touch is not None else
                                       "the parts come closer than the gap")
                    lost.append(j)
                continue
            if o0.get("level") == "loose":
                j["state"] = "separate"
                j["captured"] = False
                if touch is not None:                  # v1.3: never one piece — next round, loose
                    j["loose_fail"] = f"its {_STYLE_WORDS.get(j['style'], j['style'])} lets them touch at layer {touch}"
                    lost.append(j)
                continue
            want = j.get("state") or "locked"
            ok = keeps_hold(o0, now) if want == "locked" else LEVEL_RANK.get(now["level"], 0) >= 1
            if want == "locked" and not ok and now["level"] == "hooked":
                want, ok = "hooked", True              # (a lock that prints as a hook: said as a hook)
            ok = ok and touch is None
            j["state"] = now["level"] if ok else "unheld"
            j["captured"] = bool(ok)
            if not ok:
                lost.append(j)
        T["hold"] = _time.perf_counter()
        if not lost or _attempt == HOLD_ROUNDS:
            break
        for j in lost:                                 # the next round tries the next tier — v1.3: never fused
            key = frozenset(j["arch_ids"] + j["tongue_ids"])
            back = hfin.pair(j["tongue"], j["arch"])
            fail = j.get("asm_fail") or j.get("pin_fail") or j.get("loose_fail")
            why = (f"as printed (every part standing on its own), its {_STYLE_WORDS.get(j['style'], j['style'])} "
                   + (f"does not work: {fail}" if fail else
                      f"lets the parts touch at layer {j['touch_k']}" if j.get("touch_k") is not None else
                      f"no longer holds: body {_ids(j['tongue_ids'])} {free_words(back['free'] if back else [])}"))
            tier = j.get("tier")
            if j["style"] == "loose":
                tier = j.get("tier") or TIER_LOOSE
            skip_tiers.setdefault(key, set()).add(int(tier) if tier is not None else 0)
            skip_why.setdefault(key, []).append(why)
            if _attempt >= HOLD_ROUNDS - 1 or tier == TIER_LOOSE_APART:
                force_fuse[key] = why                  # (v1.3: the last round lays it apart, loose — never fused)
    sections = []
    for k in range(n):
        gs = [new_bodies[b][k] for b in range(nbod) if not new_bodies[b][k].is_empty]
        sections.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
    out = derive(stack, sections=sections, op="articulate_chevron", params=params)
    # checks
    _cancelled(cancel, "articulate_chevron")
    gaps = []
    projs2 = [_proj(b) for b in new_bodies]
    for a in range(nbod):
        for b in range(a + 1, nbod):
            if projs2[a].distance(projs2[b]) >= 1.5 * g:
                continue
            d, kk = _min_gap(new_bodies[a], new_bodies[b])
            if math.isfinite(d):
                gaps.append((d, a, b, kk))
    min_gap = min((d for d, *_ in gaps), default=math.inf)
    n_after = len(section_bodies(out.sections))
    # (a sliver a few nm wide along an outline at the step limit is not a step the slicer sees: reach_check; nor a
    #  piece its SUPPORT check calls noise — the open space's 0.25 µm simplification leaves sub-µm² slivers)
    bad = count_fail_layers(out.sections, profile, reach_check=True, slicer_noise=True)
    n_fused = len(fused_report)
    nj = len(joint_info)
    n_lock = sum(1 for j in joint_info if j.get("state") == "locked")
    n_hook = sum(1 for j in joint_info if j.get("state") == "hooked")
    n_sep = sum(1 for j in joint_info if j.get("state") == "separate")
    n_unheld = sum(1 for j in joint_info if j.get("state") == "unheld")
    n_asm = sum(1 for j in joint_info if j.get("state") == "assemble")             # v1.2 B1 (v1.3: + pins apart)
    n_pin = sum(1 for j in joint_info if j.get("state") == "pinned")               # v1.3 tier 5
    n_pin_apart = sum(1 for j in joint_info if j.get("state") == "assemble" and j.get("shape") == "pin")
    n_loose = sum(1 for j in joint_info if j.get("state") == "loose")              # v1.3 tiers 7 / 8
    n_apart = sum(1 for j in joint_info if j.get("style") == "loose" and j.get("apart"))
    n_move = n_lock + n_hook + n_asm + n_pin
    moving = [j for j in joint_info if j.get("state") in ("locked", "hooked", "assemble", "pinned")]
    n_br = sum(1 for j in moving if j["style"] == "bracket")
    n_hk = sum(1 for j in moving if j["style"] == "hook")
    n_as = sum(1 for j in moving if j["style"] == "assemble")
    n_pn = sum(1 for j in moving if j["style"] == "pin")
    n_ch = len(moving) - n_br - n_hk - n_as - n_pn
    m_links = orig_m if orig_m is not None else nj + n_fused
    # (the long label, 1.2's words, for the details; the candidate's title is `jointed_title`, below)
    extra_bits = ([f"{n_pin} pin hinge{'s' if n_pin != 1 else ''} in place"] if n_pin else []) + \
        ([f"{n_loose} loose"] if n_loose else [])
    if n_lock + n_hook + n_fused + n_unheld + n_sep + n_asm == 0 and extra_bits:
        label = f"Jointed ({nj} link{'s' if nj != 1 else ''}: {', '.join(extra_bits)})"
    else:
        label = jointed_label(n_lock, n_hook, n_fused + n_unheld, n_sep, n_asm)
        if extra_bits:
            label = label[:-1] + "; " + ", ".join(extra_bits) + ")"
    rep.elements_after = {"bodies": int(n_after), "joints": nj, "fused_links": n_fused, "links": int(m_links),
                          "moving_links": int(n_move), "locked_links": int(n_lock), "hooked_links": int(n_hook),
                          "separate_links": int(n_sep), "unheld_links": int(n_unheld), "chevron_joints": n_ch,
                          "bracket_joints": n_br, "hook_joints": n_hk, "assembled_links": int(n_asm),
                          "pinned_links": int(n_pin), "pin_apart_links": int(n_pin_apart),
                          "loose_links": int(n_loose), "apart_links": int(n_apart)}
    v0, v1 = volume_mm3(stack), volume_mm3(out)
    rep.added_mm3, rep.removed_mm3 = max(0.0, v1 - v0), max(0.0, v0 - v1)
    rep.params.update({"min_gap_um": None if not math.isfinite(min_gap) else round(min_gap * 1000, 2),
                       "gap_basis": gap_how, "material_label": material_text(material, profile), "steps_over_limit": len(bad),
                       "fused_links": n_fused, "links_total": int(m_links), "links_jointed": int(n_move),
                       "links_locked": int(n_lock), "links_hooked": int(n_hook), "links_separate": int(n_sep),
                       "links_assembled": int(n_asm), "links_pinned": int(n_pin), "links_loose": int(n_loose),
                       "styles": {"chevron": n_ch, "bracket": n_br, "hook": n_hk, "assembled": n_as, "pin": n_pn},
                       "jointed_label": label, "jointed_long": label})
    if offsets:                                        # v1.2 B1: how the parts print apart (the hold gate reads it)
        moved = []
        for ui, u in enumerate(units):
            off = offsets.get(u[0])
            if off is not None:
                moved.append({"ids": sorted(x for b in u for x in members[b]), "offset_mm": [round(off[0], 6),
                                                                                             round(off[1], 6)]})
        # every part's point well inside it AS ASSEMBLED, and where it prints (the hold gate finds the parts by these:
        # the original's points can fall in a socket the joint carved)
        apts = body_points(asm_bodies)
        rep.params["assembly"] = {"fit_um": round(fit * 1000, 2), "fit_basis": fit_how, "plate_mm": plate_mm,
                                  "print_gap_um": round(g * 1000, 2), "moved": moved,
                                  "bodies": [{"ids": list(members[b]), "point": apts[b],
                                              "offset_mm": [round(offsets[b][0], 6), round(offsets[b][1], 6)]
                                              if b in offsets else [0.0, 0.0],
                                              **({"pose": turned[b]["pose"].text()} if b in turned else {})}
                                             for b in range(nbod)]}
        # the repair of the printed layout never grows into the room an assembled part needs (`repair.KeepOut`)
        ko = []
        for k in range(n):
            gs = [excl[b][k] for b in {x for j in joint_info if j["style"] == "assemble" and j.get("state") ==
                                       "assemble" for x in (j["arch"], j["tongue"])} if not excl[b][k].is_empty]
            ko.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
        out.meta["keep_open"] = ko
    # v1.1.1: the hold check (`hold.hold_check`) — the original's bodies and the jointed design's, every body against
    # the rest; per link, its state in `links`
    rep.params["hold"] = {"original": {"bodies": len(hold0.bodies), "held": hold0.n_held,
                                       "links": {f"{a + 1}-{b + 1}": r["level"] for (a, b), r in hold0.pairs.items()}},
                          "design": {"bodies": len(hfin.bodies), "held": hfin.n_held},
                          "pitch_um": round(hfin.pitch_mm * 1000, 2), "rounds": hold_rounds, "body_points": pts0,
                          "seconds": round(hold0.seconds + hfin.seconds, 1),
                          "pose": "assembled" if offsets else "as printed"}
    iou = volume_iou(stack, out)
    rep.params["volume_iou"] = None if iou is None else round(iou, 4)
    T["checks"] = _time.perf_counter()
    width_mm = max(float(stack.meta.get("extents_mm", [0, 0])[0] or 0), float(stack.meta.get("extents_mm", [0, 0])[1] or 0)) \
        if stack.meta.get("extents_mm") else None
    height_mm = float(stack.meta.get("extents_mm", [0, 0, 0])[2] or 0) if stack.meta.get("extents_mm") and \
        len(stack.meta.get("extents_mm")) > 2 else n * h
    # the size at which each fused link would hold (v1.1.1; v1.1 A7: "the smallest part size at which this link would
    # joint"): the height a hook from below needs, along SIZE_LADDER — an estimate (ours)
    t_left = float(size_search_s) if size_search_s else 0.0
    from ..workmeter import clock                      # seconds of work under optimize(budget="work")
    clk_s = clock(_time.perf_counter)
    for fr in fused_report:
        fr["joint_at"] = None
        if not fr["ln"].get("loose_fused"):
            fr["joint_at"] = hold_size(profile, material=material, gap_um=gap_um, n_layers=n, theta_a=theta_a,
                                       width_mm=width_mm, height_mm=height_mm)
            try:                                       # v1.2 B1: and the size at which an assembled joint would fit
                fr["joint_at_asm"] = assemble_size(fr["snap"], h, profile, f=fit, delta_a=delta_a, width_mm=width_mm,
                                                   height_mm=height_mm)
            except Exception:                          # pragma: no cover - an estimate never breaks G5
                fr["joint_at_asm"] = None
        elif t_left > 0:                               # (parts apart in the original: where a style keeps them
            t0 = clk_s()                               #  apart — v1.1's search, an estimate)
            fr["joint_at"] = joint_size(fr["snap"], z, h, profile, material=material, gap_um=gap_um,
                                        theta_a=theta_a, width_mm=width_mm, height_mm=height_mm, cancel=cancel,
                                        time_cap_s=t_left, max_span=max_span)
            t_left -= clk_s() - t0
    for j in joint_info:                               # v1.3: the size at which a hook would hold a loose link
        if j.get("state") == "loose" and not j.get("loose_only"):    # (the Loose parts design builds no hook)
            j["joint_at"] = hold_size(profile, material=material, gap_um=gap_um, n_layers=n, theta_a=theta_a,
                                      width_mm=width_mm, height_mm=height_mm)
    T["size_search"] = _time.perf_counter()
    marks = list(T.items())
    rep.params["timing_s"] = {k: round(t - marks[i - 1][1], 1) for i, (k, t) in enumerate(marks) if i > 0}
    links_rep = []
    for j in joint_info:
        links_rep.append(_link_entry(j, g, theta_a, z, h, stack))
    for i, fr in enumerate(fused_report):
        e = _fused_entry(fr, g, width_mm, fit)
        e["link"] = len(joint_info) + i + 1
        links_rep.append(e)
    add_pose_words(links_rep, turned)                  # v1.7 work-package: a turned part says so in its links (B-13)
    rep.params["links"] = links_rep
    rep.params["poses"] = [pose_record(b, turned[b]) for b in sorted(turned)]
    title = jointed_title(links_rep, n_parts=nbod)     # v1.3 (items 1, 3): ≤ 6 words — the candidate's name
    rep.params["jointed_label"] = title
    rep.elements_after["title"] = title
    if n_move == 0 and n_loose:                        # v1.3: never fused — the parts print loose, said so
        rep.summary = (f"{title}: " + ("no joint is set in this design" if loose_only else "no joint fits at this size")
                       + f", so the parts print loose, {g * 1000:.0f} µm open"
                       + (f" ({n_apart} laid apart on the plate)" if n_apart else "") + "; each link says why.")
    elif n_move == 0 and n_fused and not n_sep:
        rep.summary = (f"{label}: no printed joint holds at this size — {n_fused} link{'s' if n_fused != 1 else ''} "
                       f"fused rigidly (see the details for why and the size at which each would hold), the other "
                       f"bodies {g * 1000:.0f} µm apart.")
    elif n_move == 0 and not n_fused:
        rep.summary = (f"{title}: the parts stay apart ({material_text(material, profile)}), {g * 1000:.0f} µm open "
                       f"all round, as the original's parts come apart there too — nothing added to hold them.")
    else:
        n_as_ = n_as - n_pin_apart
        sty = " + ".join(x for x in ((f"{n_hk} hook{'s' if n_hk != 1 else ''} from below" if n_hk else ""),
                                     (f"{n_ch} chevron" if n_ch else ""), (f"{n_br} bracket" if n_br else ""),
                                     (f"{n_pn} pin hinge{'s' if n_pn != 1 else ''} printed in place" if n_pn else ""),
                                     (f"{n_pin_apart} pin{'s' if n_pin_apart != 1 else ''} printed apart"
                                      if n_pin_apart else ""),
                                     (f"{n_as_} printed apart and assembled after ({fit * 1000:.0f} µm fit)"
                                      if n_as_ else "")) if x)
        # v1.1 fix round 2 (F4, QA2 defect 6): material_text, never MATERIALS' "rigid-fused (LFP, may fracture)"
        rep.summary = (f"{title}: {sty} ({material_text(material, profile)}), {g * 1000:.0f} µm open all round, "
                       f"every new underside at {theta_a:g}°"
                       + (f"; {n_fused} link{'s' if n_fused != 1 else ''} fused rigidly" if n_fused else "")
                       + (f"; {n_loose} loose" if n_loose else "")
                       + (f"; {n_sep} separate, as in the original" if n_sep else "") + ".")
    if turned:                                         # v1.7 work-package: stated, never silent (B-13)
        rep.summary += (f" {len(turned)} part{'s' if len(turned) != 1 else ''} print"
                        f"{'' if len(turned) != 1 else 's'} turned, {turned_reason(turned)} (each link says how); the "
                        "model as a whole is not turned.")
    det = [f"gap: {gap_how}", f"arch struts: {mat['strut_traces']} traces ({t_s * 1000:.0f} µm), at {theta_a:g}° "
           f"(≥ the {th:g}° critical angle + {ANGLE_MARGIN_DEG:g}°)", f"material: {material_note(material, profile)}"]
    for j, e in zip(joint_info, links_rep):
        det.append(e["text"])
    for fr, e in zip(fused_report, links_rep[len(joint_info):]):
        det.append(e["text"])
    det.append(f"hold check (ours): every straight way out — up, down, 16 sideways, 48 at an angle — of each part "
               f"against the others, on a {hfin.pitch_mm * 1000:.1f} µm grid: the original holds "
               f"{hold0.n_held} of {len(hold0.bodies)} parts, this design {hfin.n_held} of {len(hfin.bodies)} "
               f"({hold0.seconds + hfin.seconds:.1f} s)")
    if n_crumbs:
        det.append(f"{n_crumbs} crumb(s) the carve left apart from their body (each under the slicer's noise: "
                   "(droplet/2)² on ≤ 3 layers) dropped")
    det.append(f"closest the bodies come on any layer: {min_gap * 1000:.0f} µm (target ≥ {g * 1000:.0f} µm)"
               if math.isfinite(min_gap) else "the bodies never share a layer")
    det.append(f"joints tried per link the original holds, in this order: the least change (a chevron, the same the "
               f"other way round, a strut bracket) when it holds as the original does; a hook from below turned over "
               f"a lip (locked); a plain hook from below (a partial hold); printed apart and assembled after (a "
               f"bayonet, locked; else a dovetail from below, which lifts off upward); a pin hinge printed in place "
               f"({g_pin * 1000:.0f} µm open, {pin_how}); a pin printed apart; else loose parts — never fused "
               f"(ours, {t_dec:.0f} s)")
    if turned:
        det.append("printed turned (ours): " + "; ".join(
            f"part {b + 1} {turned[b]['pose'].text()}, +{turned[b]['added_mm3'] * 1e9:,.0f} µm³ of support (as "
            f"modelled +{turned[b]['kept_mm3'] * 1e9:,.0f})" for b in sorted(turned)) + "; the model as a whole is "
            "not turned")
    det.append(f"names: {label} (the title: {title})")
    if n_asm:
        det.append(f"printed apart: {n_asm} part{'s' if n_asm != 1 else ''} print{'s' if n_asm == 1 else ''} away from "
                   f"the part{'s' if n_asm != 1 else ''} {'they go' if n_asm != 1 else 'it goes'} onto, ≥ "
                   f"{g * 1000:.0f} µm from every other part on every layer (the joints' gap), and "
                   f"{'are' if n_asm != 1 else 'is'} assembled after with a {fit_how} fit all round; the hold check "
                   "is on the assembled design")
    rep.details = det
    warns = []
    # v1.1 F1 (blind QA): a jointed design whose links move is never called "rigid-fused" (preset 300 said so on
    # "5 of 5 links move"), and LFP is named only on an LFP profile
    if material == "ceramic" and "LFP" in str(getattr(profile, "preset_label", "") or "").upper():
        warns.append("may fracture: LFP may fracture even after drying or sintering (process rule) — the joints "
                     "are printed open; whether they still move after sintering is for the joint coupon to show "
                     "[VERIFY]")
    if n_after != nbod:
        warns.append(f"body count {nbod} expected, {n_after} found: some parts print as one piece")
    if math.isfinite(min_gap) and min_gap < g * (1 - 1e-6):
        warns.append(f"bodies come within {min_gap * 1000:.0f} µm (< {g * 1000:.0f} µm)")
    if bad:
        warns.append(f"{len(bad)} layer(s) still step out past the critical angle (first k={bad[0]})")
    for j, e in zip(joint_info, links_rep):
        if j.get("state") == "unheld":
            warns.append(f"link {e['link']}: does not hold as the original does ({e.get('free_text', '')})")
        if j.get("style") == "loose" and (j.get("loose_fail") or not j.get("loose_ok", True)):
            warns.append(f"link {e['link']}: its parts could not be kept apart ({j.get('loose_fail') or j.get('loose_why')})")
    if n_hook:
        warns.append(f"{n_hook} link{'s' if n_hook != 1 else ''} only hooked: "
                     + "; ".join(f"link {e['link']} {e['hold_text']}" for e in links_rep if e.get("state") == "hooked"))
    rep.warnings = warns
    return out, rep


def _excl_region(ex: list, region, g: float, keep=None, k_keep: int = 0) -> None:
    """Add `region` ⊕ g to every layer of an exclusion list (in place): where a stand pass may not grow that body back
    (v1.3: the room it gave way to, separating in place) — less `keep` on layers below `k_keep` (the body's own pin
    hinge parts there)."""
    if region is None or region.is_empty:
        return
    reg = region.buffer(_outer(g), quad_segs=QUAD)
    reg_k = as_section(reg.difference(keep.buffer(1e-4, quad_segs=QUAD))) if keep is not None and not keep.is_empty \
        else reg
    for k in range(len(ex)):
        r_ = reg_k if k < k_keep else reg
        if r_.is_empty:
            continue
        ex[k] = as_section(shapely.union(ex[k], r_)) if not ex[k].is_empty else as_section(r_)


def _drop_crumbs(secs: list, profile: Any, h: float) -> tuple[list, int]:
    """A body's pieces that are not connected to its main piece and smaller than the slicer's noise (a spot under
    (droplet/2)² on each layer, a few layers at most): numerical crumbs of a carve, dropped (v1.1: three of them made the
    manta's 6 bodies 9 at 300 / 40°).  Returns (sections, crumbs dropped)."""
    from ..slicer.support import NOISE_AREA_DROPLETS2
    groups = section_bodies(secs)
    if len(groups) < 2:
        return secs, 0
    parts = [section_parts(x) if x is not None else [] for x in secs]
    vol = [sum(parts[k][i].area for k, i in g_) * h for g_ in groups]
    main = int(np.argmax(vol))
    a_noise = NOISE_AREA_DROPLETS2 * float(profile.droplet_mm) ** 2
    drop = set()
    n = 0
    for gi, g_ in enumerate(groups):
        if gi == main:
            continue
        if all(parts[k][i].area < a_noise for k, i in g_) and len({k for k, _ in g_}) <= 3:
            drop.update(g_)
            n += 1
    if not drop:
        return secs, 0
    out = []
    for k, ps in enumerate(parts):
        keep = [p for i, p in enumerate(ps) if (k, i) not in drop]
        out.append(secs[k] if len(keep) == len(ps) else (as_section(shapely.union_all(keep)) if keep else EMPTY))
    return out, n


def _ids(ids: list) -> str:
    return "+".join(str(i + 1) for i in ids)


def jointed_label(n_lock: int, n_hook: int, n_fused: int, n_sep: int, n_asm: int = 0) -> str:
    """The Jointed candidate's name (v1.1.1 FIX11): it counts only the links that hold and move, says which are only
    hooked (process rule: never a full lock that is not there), and names the links the original leaves loose
    as separate parts.  "Jointed (5 of 5 links locked)", "Jointed (2 of 5 links locked, 3 hooked)", "Jointed (0 of 5
    links move: 5 fused)", "Jointed (0 of 1 link move: separate parts, as in the original)" (FlyinProp's, which was
    "Jointed (1 of 1 link move)").  v1.2 B1: links printed apart and assembled after are counted as such — "Jointed (5
    of 5 links: 5 to assemble)", "Jointed (5 links: 2 locked, 3 to assemble)", "Jointed (5 links: 4 to assemble, 1
    fused)"; without them the names are as before."""
    if n_asm:
        held = n_lock + n_hook + n_fused + n_asm
        s = "s" if held != 1 else ""
        bits = ([f"{n_lock} locked"] if n_lock else []) + ([f"{n_hook} hooked"] if n_hook else []) + \
            [f"{n_asm} to assemble"] + ([f"{n_fused} fused"] if n_fused else [])
        core = (f"{n_asm} of {held} link{s}: " if not (n_lock or n_hook or n_fused) else f"{held} link{s}: ") + \
            ", ".join(bits)
        if n_sep:
            core += f"; {n_sep} separate, as in the original"
        return f"Jointed ({core})"
    held = n_lock + n_hook + n_fused                   # the links the original holds
    if held == 0:
        return f"Jointed (0 of {n_sep} link{'s' if n_sep != 1 else ''} move: separate parts, as in the original)"
    s = "s" if held != 1 else ""
    if n_lock and n_hook:
        core = f"{n_lock} of {held} links locked, {n_hook} hooked"
    elif n_lock:
        core = f"{n_lock} of {held} link{s} locked"
    elif n_hook:
        core = f"{n_hook} of {held} link{s} hooked, none locked"
    else:
        core = f"0 of {held} link{s} move"
    if n_fused:
        core += (f", {n_fused} fused" if (n_lock or n_hook) else f": {n_fused} fused")
    if n_sep:
        core += f"; {n_sep} separate, as in the original"
    return f"Jointed ({core})"


def _link_entry(j: dict, g: float, theta_a: float, z: list, h: float, stack) -> dict:
    """The per-link report of a joint (v1.1 A7; v1.1.1 FIX11): style, tier, how it holds, gap, slot, rise — and one
    plain line.  ``moves`` / ``captured``: the link holds and moves (locked or hooked)."""
    from .hold import free_words
    a, b = _ids(j["arch_ids"]), _ids(j["tongue_ids"])
    state = j.get("state") or ("locked" if j.get("captured") else "unheld")
    hold = j.get("hold") or {}
    hold0 = j.get("hold0") or {}
    moves = state in ("locked", "hooked", "assemble", "pinned")
    if j["style"] == "assemble":                       # v1.2 B1: printed apart, assembled after
        return _assembled_entry(j, g, theta_a, h, state, hold, hold0)
    if j["style"] == "pin":                            # v1.3 tier 5: a pin hinge printed in place
        return _pin_entry(j, g, h, state, hold, hold0)
    if j["style"] == "loose":                          # v1.3 tiers 7 / 8: loose parts
        return _loose_entry(j, g, h, state, hold, hold0)
    e = {"link": j["link"] + 1, "bodies": [a, b], "body_index": [int(j["arch"]), int(j["tongue"])],
         "style": j["style"], "arch": a, "tongue": b,
         "gap_um": round(g * 1000, 1), "struts_deg": round(theta_a, 2), "captured": bool(moves), "moves": bool(moves),
         "state": state, "tier": j.get("tier"), "hold": hold.get("level"), "lifts": hold.get("lifts"),
         "free": list(hold.get("free") or []), "original_hold": hold0.get("level"),
         "slot_um": None if j.get("slot_um") is None else round(float(j["slot_um"]), 1),
         "span_um": None if j.get("span_um") is None else round(float(j["span_um"]), 1)}
    if state == "locked":
        ht = "locked: no straight way out" + (", as in the original" if hold0.get("level") == "locked" else "")
    elif state == "hooked":
        # the arch's ways off relative to the tongue all lead up (it lifts off) or all down (the tongue lifts off)
        who = a if hold.get("lifts") == "up" else b
        ht = f"hooked: body {who} lifts straight off upward" + (
            " (the original held it every way)" if hold0.get("level") == "locked" else "")
    elif state == "separate":
        ht = ("separate parts, as in the original" + (f" (there body {b} {free_words(_flip(hold0.get('free') or []))})"
                                                       if hold0.get("free") else "")
              + f": {g * 1000:.0f} µm open all round" + (", nothing added to hold them" if j["style"] == "chevron"
                                                         else ", the hood only keeps the gap printable"))
    else:
        ht = f"does NOT hold as the original does: body {a} {free_words(hold.get('free') or [])}"
    e["hold_text"] = ht
    if state == "hooked":                              # the app's link line says it is only hooked, and which way off
        e["style"] = f"{j['style'] if j['style'] != 'hook' else 'hook from below'} — {ht}"
    e["free_text"] = free_words(hold.get("free") or [])
    zone = j.get("zone")                               # v1.3: where the joint is (the link map's number)
    if zone is not None and not zone.is_empty:
        cz = zone.representative_point()
        e["xy_mm"] = [round(float(cz.x), 5), round(float(cz.y), 5)]
    elif j.get("c") is not None:
        e["xy_mm"] = [round(float(j["c"][0]), 5), round(float(j["c"][1]), 5)]
    if j["style"] == "hook":
        post, slot = _ids(j["tongue_ids"]), _ids(j["arch_ids"])
        top = (j["k_end"] + 1) * h * 1000.0 if j.get("k_end") is not None else None
        e.update(post=post, slot=slot, lip=bool(j.get("lip")), top_um=None if top is None else round(top, 1),
                 added_mm3=round(float(j.get("added_mm3", 0.0)), 5),
                 xy_mm=list(j["c"]) if j.get("c") is not None else None)
        kind = ("hook over a lip" if j.get("lip") else "hook from below")
        e["style_text"] = kind
        if state != "hooked":                          # (the app's link line: "joint (hook over a lip, 88 µm open)")
            e["style"] = kind
        text = (f"link {e['link']}: {kind} (tier {j.get('tier')}: body {post} sends a post up from the substrate into "
                + (f"a ring of body {slot}, the post's top turned over the ring as a corbel at {theta_a:g}°"
                   if j.get("lip") else f"a slot of body {slot} whose ceiling closes over it at {theta_a:g}°")
                + f", {g * 1000:.0f} µm open all round, up to {e['top_um']:,.0f} µm) — {ht}"
                + f", +{e['added_mm3'] * 1e9:,.0f} µm³")
    elif j["style"] == "bracket":
        top = z[j["k_end"]] * 1000.0 if j.get("k_end") is not None else None
        e.update(top_um=None if top is None else round(top + 0.5 * h * 1000, 1),
                 tongue_top_um=None if j.get("k_top") is None else round(z[j["k_top"]] * 1000 + 0.5 * h * 1000, 1),
                 added_mm3=round(float(j.get("added_mm3", 0.0)), 5), closed=bool(j.get("closed")))
        lead = (f"strut bracket (tier {j['tier']}: body {a} hoods over body {b}, {j['kind']})" if j.get("tier") else
                f"strut bracket (body {a} hoods over body {b}, {j['kind']})")
        text = (f"link {e['link']}: {lead} — {ht}: struts at {theta_a:g}°"
                + (f", roof up to {e['top_um']:.0f} µm (the tongue is {e['tongue_top_um']:.0f} µm tall there)"
                   if e.get("top_um") is not None and e.get("tongue_top_um") is not None else "")
                + (", closed over it" if e["closed"] else (f", slot at the top {e['slot_um']:.0f} µm"
                                                            if e.get("slot_um") else ""))
                + f", +{e['added_mm3'] * 1e9:,.0f} µm³")
    else:
        if j.get("rise"):
            e["rise_um"] = round(z[j["rise"][0]] * 1000.0, 1)
        lead = (f"chevron joint (tier {j['tier']}: body {a} arches over body {b}, {j['kind']})" if j.get("tier") else
                f"chevron joint (body {a} arches over body {b}, {j['kind']})" if state != "separate" else
                f"gap only (bodies {a} / {b}, {j['kind']}: the carve of a chevron, body {a} giving way)")
        text = (f"link {e['link']}: {lead} — {ht}"
                + (f", slot at the top {j['slot_um']:.0f} µm" if j.get("slot_um") else "")
                + (f", arch span {j['span_um']:.0f} µm" if j.get("span_um") else "")
                + (f"; to roof its tongue at {theta_a:g}° with the {g * 1000:.0f} µm gap the arch rises out of the "
                   f"design's front / side view up to {z[j['rise'][0]] * 1000:.0f} µm (everywhere else it stays "
                   f"within {VIEW_TOL_L:g} line of it)" if j.get("rise") else ""))
    e["text"] = text
    return e


def _tried_words(tried: list, a: str, g: float) -> list[str]:
    """Every joint tried before the one a link got, in plain words (v1.3: the reasoning behind a link's *Why*)."""
    from .hold import free_words
    out: list = []

    def add(t: str) -> None:
        t = str(t).strip()
        if t and t not in out:
            out.append(t)
    for t in tried or []:
        st, tier = t.get("style"), t.get("tier")
        if st == "as printed":
            add(t.get("why", ""))
        elif st in ("chevron", "bracket") and tier == 1 and t.get("level") not in (None, "locked"):
            add(f"with a {_STYLE_WORDS.get(st, st)} there, part {a} {free_words(t.get('free') or [])}")
        elif st in ("chevron", "bracket") and t.get("too_wide"):
            add(f"its arch would span {t.get('span_um', 0):.0f} µm, wider than the "
                + (f"{t['max_span']:g} µm " if t.get("max_span") else "") + "the joint coupon measured standing")
        elif st == "hook":
            what = "a hook over a lip" if t.get("lip") else "a plain hook from below"
            w = t.get("why")
            if w:
                add(w if w.startswith("a ") else f"{what}: {w}")
            elif t.get("level"):
                add(f"with {what}, part {a} {free_words(t.get('free') or [])}")
        elif st == "assemble":
            if t.get("why"):
                add(f"printed apart: {t['why']}")
        elif st == "in place" and not t.get("ok") and t.get("why"):
            add(t["why"])
        elif st == "pin" and not t.get("ok") and t.get("why"):
            add(t["why"])
    return out


def _pin_entry(j: dict, g: float, h: float, state: str, hold: dict, hold0: dict) -> dict:
    """v1.3 tier 5 — the per-link report of a PIN HINGE printed in place; its *Why* in `text`."""
    from .hold import free_words
    a, b = _ids(j["arch_ids"]), _ids(j["tongue_ids"])
    kn = _ids([j["knob"]]) if j.get("knob") is not None else b
    so = _ids([j["socket"]]) if j.get("socket") is not None else a
    sz = j.get("pin_sizes") or {}
    ok = state == "pinned"
    gp = float(j.get("g_pin") or g)
    height = None if j.get("k_h") is None else round(int(j["k_h"]) * h * 1000.0, 1)
    e = {"link": j["link"] + 1, "bodies": [a, b], "body_index": [int(j["arch"]), int(j["tongue"])],
         "style": "pin hinge", "style_text": "pin hinge, printed in place", "arch": a, "tongue": b,
         "gap_um": round(gp * 1000, 1), "print_gap_um": round(g * 1000, 1), "captured": bool(ok), "moves": bool(ok),
         "state": state, "tier": TIER_PIN, "hold": hold.get("level"), "lifts": hold.get("lifts"),
         "free": list(hold.get("free") or []), "original_hold": hold0.get("level"), "knob_part": kn,
         "socket_part": so, "xy_mm": list(j["c"]) if j.get("c") is not None else None, "height_um": height,
         "sizes_um": sz, "need_um": j.get("need_um"), "added_mm3": round(float(j.get("added_mm3") or 0.0), 6),
         "cut_mm3": round(float(j.get("cut_mm3") or 0.0), 6), "slot_um": None, "span_um": None,
         "free_text": free_words(hold.get("free") or [])}
    ht = ("held in the plane: it turns about the knob and comes apart only along it (on the plate, lifts off upward)"
          if ok else f"does NOT hold: {j.get('pin_fail') or free_words(hold.get('free') or [])}")
    e["hold_text"] = ht
    before = _tried_words(j.get("tried"), a, g)
    e["text"] = (f"link {e['link']}: pin hinge printed in place (tier 5: part {kn}'s round knob"
                 + (f" Ø {2 * sz['r_k']:,.0f} µm on a {sz['w_n']:,.0f} µm neck" if sz else "")
                 + f" in a C-shaped socket of part {so}, {gp * 1000:.0f} µm open all round, every wall vertical"
                 + (f", {height:,.0f} µm tall" if height else "") + ")"
                 + (f"; separating the parts in place cut {e['cut_mm3'] * 1e9:,.0f} µm³ of part {b} (the gap)"
                    if e["cut_mm3"] > 0 else "")
                 + f" — {ht}" + (f"; tried before it: {'; '.join(before)}" if before else ""))
    return e


def _pin_why(raw: list, a: int, b: int, profile: Any, rec: Optional[dict] = None) -> str:
    """v1.7 work-package (blind QA wave 3, L-4d): why a link the original locks has no pin in the Loose parts design, in plain
    words — the pin chain's own measure of the link's loop as modelled (`pins.loop_hole`, `pins.loop_pin_size`): no
    loop, a hole too narrow for a pin of one drop, or a hole that takes one as designed (the design with pins is then
    the one to look at: offered beside this one, or its note says why it is not).  FOLLOWUPS_v1.7a row C: the words
    say only what this measure knows; ``rec`` (the link's decision) gets ``pin_takes`` = {"hole_um", "need_um"} when
    the hole takes a pin as designed, and the optimizer adds what the design with pins did with the link
    (`candidates.quote_pin_design`)."""
    from .pins import loop_hole, loop_pin_size, pin_clearance_mm, pin_need_mm
    try:
        lp = loop_hole(raw, int(a), int(b))
    except Exception as exc:                           # (never fatal for the Loose parts design: said, not hidden)
        return f"its loop could not be measured ({exc.__class__.__name__})"
    if lp is None:
        return "neither part has a loop here to set a pin in"
    clear, _ = pin_clearance_mm(profile)
    need = pin_need_mm(profile, clear)                 # (design rule: the drop model's need, as `loop_pin_size` decides)
    hole = 2.0 * float(lp["r_in"])
    if loop_pin_size(profile, lp["r_in"], clear) is None:
        from .pins import hole_um_text
        return (f"the loop's hole is {hole_um_text(hole * 1000, need * 1000)} µm across at its narrowest; a pin of one "
                f"drop needs {need * 1000:.0f} µm")
    if rec is not None:
        rec["pin_takes"] = {"hole_um": round(hole * 1000, 1), "need_um": round(need * 1000, 1)}
    return (f"the loop's hole ({hole * 1000:.0f} µm across at its narrowest) takes a pin as designed ({need * 1000:.0f} "
            "µm needed)")


def _loose_entry(j: dict, g: float, h: float, state: str, hold: dict, hold0: dict) -> dict:
    """v1.3 tiers 7 / 8 — the per-link report of LOOSE PARTS (in place or laid apart); its *Why* in `text`."""
    from .hold import free_words
    a, b = _ids(j["arch_ids"]), _ids(j["tongue_ids"])
    apart = bool(j.get("apart"))
    off = tuple(j.get("offset") or (0.0, 0.0))
    moved = _ids([j["moved"]]) if j.get("moved") is not None else None
    sep = state == "separate"
    e = {"link": j["link"] + 1, "bodies": [a, b], "body_index": [int(j["arch"]), int(j["tongue"])],
         "style": "separate" if sep else "loose", "style_text": "loose parts", "arch": a, "tongue": b,
         "gap_um": round(g * 1000, 1), "captured": False, "moves": False, "state": state,
         "tier": TIER_LOOSE_APART if apart else TIER_LOOSE, "apart": apart, "hold": hold.get("level"),
         "lifts": hold.get("lifts"), "free": list(hold.get("free") or []), "original_hold": hold0.get("level"),
         "need_um": j.get("need_um"), "moved_part": moved, "offset_mm": [round(off[0], 4), round(off[1], 4)],
         "xy_mm": list(j["c"]) if j.get("c") is not None else None, "slot_um": None, "span_um": None,
         "cut_mm3": round(float(j.get("cut_mm3") or 0.0), 6), "free_text": free_words(hold.get("free") or [])}
    d = math.hypot(*off)
    cut = float(j.get("cut_mm3") or 0.0)
    share = j.get("cut_share")
    if apart and moved and d > 0:
        where = (f"part {moved} prints {d:.1f} mm toward {dir_words(*off)} of its place"
                 + (", whole" if j.get("separate_apart") else "")
                 + f", ≥ {g * 1000:.0f} µm + one line from every other part")
    elif cut > 0:
        # (blind QA of wave 3, L-2: a cut says plainly what it removes)
        where = (f"the parts print apart in place, {g * 1000:.0f} µm open on every layer (part {b} gives way: a "
                 f"vertical cut, {g * 1000:.0f} µm open, removes {cut * 1e9:,.0f} µm³"
                 + (f", {100.0 * float(share):.0f} % of part {b}" if share is not None else "") + ")")
    elif j.get("separate_apart"):
        where = (f"the parts print where they are, whole: they are already ≥ {g * 1000:.0f} µm apart on every layer")
    else:
        where = (f"the parts print apart in place, {g * 1000:.0f} µm open on every layer (part {b} gives way: a "
                 "vertical cut, every wall vertical)")
    ht = ("separate parts, as in the original" if sep else "loose: nothing holds them together")
    e["hold_text"] = ht
    before = _tried_words(j.get("tried"), a, g)
    if j.get("fuse_why"):
        before.insert(0, j["fuse_why"])
    if j.get("loose_why") and apart and j["loose_why"] not in before:
        before.append(j["loose_why"])
    ja = j.get("joint_at")
    e["joint_at"] = ja or None
    need = j.get("need_um")
    lo = "loose — no joint is set in this design" if j.get("loose_only") else "loose — no joint fits at this size"
    if j.get("pin_why") and not sep:                   # v1.7 work-package (L-4d): the pin chain's reason for this link
        lo = f"loose — no pin in this design: {j['pin_why']}"
        e["pin_why"] = j["pin_why"]
        if j.get("pin_takes"):                         # (FOLLOWUPS_v1.7a row C: the optimizer adds the pin design's)
            e["pin_takes"] = dict(j["pin_takes"])
    e["text"] = (f"link {e['link']}: {'separate parts, as in the original' if sep else lo}"
                 + (f" (a pin hinge needs ≈ {float(need):,.0f} µm of room)" if need and not sep else "")
                 + f"; {where}"
                 + (f"; tried: {'; '.join(before)}" if before else "")
                 + (f"; a hook from below would hold it at ≈ {ja['height_um']:,.0f} µm tall (×{ja['scale']:g}, est.)"
                    if ja and ja.get("height_um") else ""))
    return e


def _assembled_entry(j: dict, g: float, theta_a: float, h: float, state: str, hold: dict, hold0: dict) -> dict:
    """The per-link report of a joint printed apart and assembled after (v1.2 B1): state "assemble", tier 4, the
    shape, the fit, the moved part, the part it goes onto, the offset it prints at, the steps in plain words, and one
    plain line."""
    from .hold import free_words
    post, slot = _ids(j["tongue_ids"]), _ids(j["arch_ids"])
    fit = float(j.get("fit_mm") or 0.0)
    off = tuple(j.get("offset") or (0.0, 0.0))
    v = tuple(j.get("v") or (1.0, 0.0))
    steps = assemble_steps(j.get("shape") or "dovetail", slot, post, v, float(j.get("slide_mm") or 0.0), off)
    lvl = hold.get("level")
    ok = state == "assemble"
    if ok and lvl == "locked":
        ht = "locked once assembled: no straight way out" + (", as in the original" if hold0.get("level") == "locked"
                                                            else "")
    elif ok:
        ht = f"hooked once assembled: part {slot} lifts straight off upward"
    else:
        ht = f"does NOT hold as the original does: {j.get('asm_fail') or ('part ' + slot + ' ' + free_words(hold.get('free') or []))}"
    words = {"bayonet": "bayonet", "dovetail": "dovetail from below", "pin": "pin"}.get(j.get("shape"),
                                                                                       str(j.get("shape")))
    d = math.hypot(*off)
    e = {"link": j["link"] + 1, "bodies": [slot, post], "body_index": [int(j["arch"]), int(j["tongue"])],
         "style": f"{words}, printed apart and assembled",
         "arch": slot, "tongue": post, "gap_um": round(fit * 1000, 1), "print_gap_um": round(g * 1000, 1),
         "struts_deg": round(theta_a, 2),
         "captured": bool(ok), "moves": bool(ok), "state": state, "tier": 4, "hold": lvl,
         "lifts": hold.get("lifts"), "free": list(hold.get("free") or []), "original_hold": hold0.get("level"),
         "slot_um": None, "span_um": None, "shape": j.get("shape"), "fit_um": round(fit * 1000, 1),
         "moved_part": slot, "onto_part": post, "offset_mm": [round(off[0], 4), round(off[1], 4)], "steps": steps,
         "xy_mm": list(j["c"]) if j.get("c") is not None else None,
         "top_um": None if j.get("k_end") is None else round((int(j["k_end"]) + 1) * h * 1000.0, 1),
         "added_mm3": round(float(j.get("added_mm3", 0.0)), 6), "removed_mm3": round(float(j.get("removed_mm3", 0.0)), 6),
         "fit_seen_um": j.get("fit_seen_um"), "hold_text": ht, "free_text": free_words(hold.get("free") or []),
         "style_text": f"{words}, printed apart and assembled"}
    head = ("a post whose head flares out at the active angle, into a cavity open at the bottom: an entry, then a "
            "side slot under a lip" if j.get("shape") == "bayonet" else
            "a vertical pin (a drop column) on an arm along the substrate, into a hole through" if j.get("shape") == "pin"
            else "a block with a head wider than its neck, into a socket open at the bottom whose ceiling closes over "
                 "it at the active angle")
    tier_ = int(j.get("tier") or 4)
    e["tier"] = tier_
    e["text"] = (f"link {e['link']}: {words}, printed apart and assembled after (tier {tier_}: part {post} gets {head} "
                 f"{'' if j.get('shape') == 'pin' else 'of '}part {slot}, {fit * 1000:.0f} µm fit all round"
                 + (f", up to {e['top_um']:,.0f} µm" if e.get("top_um") else "") + ")"
                 + (f"; part {slot} prints {d:.1f} mm toward {dir_words(*off)} of its place, ≥ {g * 1000:.0f} µm from "
                    "every other part" if d > 0 else "")
                 + f" — {ht}; to assemble: " + "; then ".join(steps)
                 + (f"; part {post} gives way where part {slot} goes on (−{e['removed_mm3'] * 1e9:,.0f} µm³)"
                    if e["removed_mm3"] > 0 else "")
                 + f", +{e['added_mm3'] * 1e9:,.0f} µm³")
    before = _tried_words(j.get("tried"), slot, g) if tier_ > 4 else []
    if before:                                         # v1.3: what was tried before a pin printed apart
        e["text"] += f"; tried before it: {'; '.join(before)}"
    return e


def _flip(free: list) -> list:
    """The opposite directions (the other body's ways off)."""
    from .hold import _opposite
    return [_opposite(x) for x in free]


def _fused_entry(fr: dict, g: float, width_mm: Optional[float], fit: Optional[float] = None) -> dict:
    """The per-link report of a fused link: why — how the original holds it and what each joint tried would let
    happen — and the size at which it would hold (v1.1 A7; v1.1.1 FIX11); v1.2 B1: tier 5, the assembled joints tried
    and the size at which one would fit."""
    from .hold import free_words
    ln = fr["ln"]
    a, b = _ids(fr["arch_ids"]), _ids(fr["tongue_ids"])
    hold0 = ln.get("hold0") or {}
    e = {"link": None, "bodies": [a, b], "style": "fused", "captured": False, "moves": False, "fused": True,
         "state": "fused", "tier": 5, "original_hold": hold0.get("level"), "gap_um": round(g * 1000, 1)}
    tried = ln.get("tried") or []
    if ln.get("loose_fused"):                          # parts the original leaves apart, no style keeps them so here
        e.update(original_hold="loose", state="fused", tier=None)
        e["reason"] = ("the original's parts come apart here, but no chevron or strut bracket keeps them apart and "
                       "printable at this size" + (f" ({width_mm:.1f} mm wide)" if width_mm else ""))
        wide = [t for t in tried if t.get("too_wide")]
        if wide and ln.get("max_span"):                # v1.1.1 (parent): the measured arch span is said when it decided
            e["reason"] += (f"; its arch would span {wide[0]['span_um']:.0f} µm, wider than the {ln['max_span']:g} µm "
                            "the joint coupon measured standing (the preset's joint_max_span_um)")
        e["text"] = (f"link (bodies {a} / {b} before fusing): fused — {e['reason']}; the two parts print as one rigid "
                     "piece, as in 1.1.0")
        ja = fr.get("joint_at")
        e["joint_at"] = ja or None
        if ja:
            e["text"] += (f"; they would stay apart ({ja['style']}) at ≈ {ja['width_mm']:.2g} mm wide / "
                          f"{ja['height_um']:,.0f} µm tall (×{ja['scale']:g}, an estimate on the two bodies near the "
                          "link, ours)" if ja.get("width_mm") else "")
        return e
    bits = []
    if ln.get("fuse_why"):
        bits.append(ln["fuse_why"])
    bits += [t["why"] for t in tried if t.get("style") == "as printed" and t.get("why") != ln.get("fuse_why")]
    t1 = next((t for t in tried if t.get("tier") == 1), None)
    if t1 is not None and t1.get("level") != "locked":
        bits.append(f"with a {_STYLE_WORDS.get(t1['style'], t1['style'])} there, body {a} "
                    f"{free_words(t1.get('free') or [])}")
    wide = [t for t in tried if t.get("too_wide")]
    if wide and t1 is None:
        bits.append(f"its arch would span {wide[0]['span_um']:.0f} µm, wider than the {ln['max_span']:g} µm the "
                    "joint coupon measured standing (the preset's joint_max_span_um)")
    for lip in (True, False):
        hk = [t for t in tried if t.get("style") == "hook" and bool(t.get("lip")) == lip]
        if not hk:
            continue
        what = "a hook over a lip" if lip else "a plain hook from below"
        if any(t.get("why") for t in hk) and not any(t.get("level") for t in hk):
            w = hk[0]["why"]
            bits.append(w if w.startswith("a hook") else f"{what}: {w}")
        elif hk:
            t = next((t for t in hk if t.get("level")), hk[0])
            bits.append(f"with {what}, body {a} {free_words(t.get('free') or [])}" if t.get("level")
                        else f"{what}: {t.get('why', '')}")
    asm = [t for t in tried if t.get("style") == "assemble"]
    if asm:                                            # v1.2 B1: why no joint printed apart and assembled fits
        w = next((t["why"] for t in asm if t.get("why")), "")
        if w:
            bits.append(f"printed apart and assembled after: {w}")
    held = "every way" if hold0.get("level") == "locked" else "hooked"
    e["reason"] = (f"the original holds it {held} and no printed joint does at this size"
                   + (f" ({width_mm:.1f} mm wide)" if width_mm else "") + (f": {'; '.join(bits)}" if bits else ""))
    e["text"] = f"link (bodies {a} / {b} before fusing): fused — {e['reason']}; the two parts print as one rigid piece"
    ja = fr.get("joint_at")
    if ja:
        e["joint_at"] = ja
        e["text"] += (f"; it would {'lock (a hook over a lip)' if ja.get('locked') else 'hook (a hook from below)'} "
                      f"at ≈ {ja['width_mm']:.2g} mm wide / {ja['height_um']:,.0f} µm tall (×{ja['scale']:g}, "
                      "an estimate, ours)" if ja.get("width_mm") else
                      f"; it would hold at ≈ {ja['height_um']:,.0f} µm tall (×{ja['scale']:g}, an estimate, ours)")
    else:
        e["joint_at"] = None
    jaa = fr.get("joint_at_asm")
    e["joint_at_assembled"] = jaa or None
    if jaa:                                            # v1.2 B1: the size at which an assembled joint would fit
        e["text"] += (f"; printed apart and assembled after, a dovetail would fit at ≈ "
                      + (f"{jaa['width_mm']:.2g} mm wide / " if jaa.get("width_mm") else "")
                      + f"{jaa['height_um']:,.0f} µm tall (×{jaa['scale']:g}, an estimate, ours)")
    return e


def _roofs(arch: list, tongue: list, tz) -> bool:
    """True when the arch's material above the tongue's top (in the link footprint tz) roofs ≥ CAPTURE_SHARE of it."""
    ks = [k for k, t in enumerate(tongue) if t is not None and not t.is_empty and t.intersects(tz)]
    if not ks:
        return True
    kt = ks[-1]
    above = [a.intersection(tz) for a in arch[kt + 1:] if a is not None and not a.is_empty and a.intersects(tz)]
    if not above:
        return False
    return float(shapely.union_all(above).area) >= CAPTURE_SHARE * float(tz.area) * (1 - 1e-6)


def _avoid(bodies: list, skip, g: float, n: int, *, near_of=None, reach: float = math.inf) -> list:
    """Per layer: every other body (not in `skip`, within `reach` of `near_of`) ⊕ g — where a bracket may not go
    (only the part within `reach` of `near_of`: the bracket lies there)."""
    others = [o for o in range(len(bodies)) if o not in skip]
    box = None
    if near_of is not None and not near_of.is_empty and math.isfinite(reach):
        others = [o for o in others if _proj(bodies[o]).distance(near_of) < reach]
        x0, y0, x1, y1 = near_of.bounds
        box = (x0 - reach - g, y0 - reach - g, x1 + reach + g, y1 + reach + g)
    out = []
    for k in range(n):
        gs = []
        for o in others:
            x = bodies[o][k]
            if x is None or x.is_empty:
                continue
            if box is not None:
                x = shapely.clip_by_rect(x, *box)
                if x.is_empty:
                    continue
            gs.append(x.buffer(_outer(g), quad_segs=QUAD))
        out.append(as_section(shapely.union_all(gs)) if gs else EMPTY)
    return out


def _decide(body_secs: list, ln: dict, g: float, delta_a: float, t_s: float, L: float, env, max_span, cancel=None,
            step_mm: Optional[float] = None, styles: tuple = STYLES) -> tuple[Optional[dict], list]:
    """The joint style for one link, least change first (v1.1 A7): the chevron as found (the arch body = the one higher
    over the overlap), the chevron the other way round, then the strut bracket either way round (the one that adds
    less).  A joint whose arch would span more than the preset's measured `joint_max_span_um` does not count.
    Returns (decision or None = fuse, every try)."""
    A, B = ln["arch"], ln["tongue"]
    tried = []
    ln["max_span"] = float(max_span) if max_span else None
    orients = ((A, B), (B, A)) if ln["kind"] == "interlock" else ((A, B),)
    for a, b in (orients if "chevron" in styles else ()):
        _, _, zone, cap, slot, tz, rise = _carve(body_secs[a], body_secs[b], ln["overlap"], g, delta_a, t_s, cancel,
                                                 allowed=env, dry=True)
        span = _span_um(tz, g)
        too_wide = bool(max_span and span is not None and span > float(max_span))
        d = {"style": "chevron", "arch": a, "tongue": b, "captured": bool(cap and not too_wide), "slot_um": slot,
             "span_um": span, "too_wide": too_wide, "max_span": float(max_span) if max_span else None}
        tried.append(d)
        if d["captured"]:
            return d, tried
    if ln["overlap"] is None or ln["overlap"].is_empty or "bracket" not in styles:
        return None, tried
    best = None
    for a, b in orients:
        avoid = _avoid(body_secs, (a, b), g, len(body_secs[a]), near_of=ln["overlap"], reach=4.0 * (g + t_s))
        r = _bracket(body_secs[a], body_secs[b], ln["overlap"], g, delta_a, t_s, avoid=avoid, lip_mm=L,
                     step_mm=step_mm, cancel=cancel, dry=True)
        span = _span_um(r["tz"], g) if r["tz"] is not None and not r["tz"].is_empty else None
        too_wide = bool(max_span and span is not None and span > float(max_span))
        d = {"style": "bracket", "arch": a, "tongue": b, "captured": bool(r["captured"] and r["joined"] and not too_wide),
             "slot_um": r["slot_um"], "span_um": span, "too_wide": too_wide, "added_mm2": r["added_mm2"],
             "joined": r["joined"], "max_span": float(max_span) if max_span else None}
        tried.append(d)
        if d["captured"] and (best is None or d["added_mm2"] < best["added_mm2"]):
            best = d
    return best, tried


#: the joints as printed are checked (`hold.hold_check`) and the design made again with the links that no longer hold
#: fused, at most this many times (ours)
HOLD_ROUNDS = 4
#: a hook's neighbours are looked for within this many lines (+ 4 g) of the link (ours)
HOOK_REACH_L = 14.0
_STYLE_WORDS = {"chevron": "chevron joint", "bracket": "strut bracket", "hook": "hook from below",
                "assemble": "joint printed apart", "pin": "pin hinge", "loose": "separation"}


def _orig_hold(hold0, ma: list, mb: list) -> dict:
    """How the ORIGINAL held the bodies now numbered ma / mb (lists of original body ids): the firmest of its pairs
    between them, as ma's ways off relative to mb ({"level": "loose"} when the original never linked them)."""
    from .hold import LEVEL_RANK
    best = None
    for a in ma:
        for b in mb:
            r = hold0.pair(a, b) if hold0 is not None else None
            if r is not None and (best is None or LEVEL_RANK[r["level"]] > LEVEL_RANK[best["level"]]):
                best = r
    return best or {"level": "loose", "free": [], "lifts": None}


def _touch_layer(a: list, b: list) -> Optional[int]:
    """The first layer k where one body's section overlaps the other's on the next layer (they print as one piece:
    `skeleton.section_bodies` joins them), else None."""
    n = min(len(a), len(b))
    for k in range(n - 1):
        for x, y in ((a[k], b[k + 1]), (b[k], a[k + 1])):
            if x is None or y is None or x.is_empty or y.is_empty:
                continue
            bx, by = x.bounds, y.bounds
            if bx[0] > by[2] or by[0] > bx[2] or bx[1] > by[3] or by[1] > bx[3]:
                continue
            if x.intersects(y) and x.intersection(y).area > 0:
                return k
    return None


def _force_why(force_fuse: dict, ma: list, mb: list) -> Optional[str]:
    sa, sb = set(ma), set(mb)
    for key, why in force_fuse.items():
        if key <= (sa | sb) and key & sa and key & sb:
            return why
    return None


def _build_pair(body_secs: list, dec: dict, ln: dict, g: float, delta_a: float, t_s: float, L: float, env, cancel,
                d_step) -> list:
    """The arch body with the chevron / bracket of `dec` built (not a dry run) — for the hold check of the pair."""
    A, B = dec["arch"], dec["tongue"]
    n = len(body_secs[A])
    if dec["style"] == "bracket":
        avoid = _avoid(body_secs, (A, B), g, n, near_of=ln["overlap"], reach=4.0 * (g + t_s))
        r = _bracket(body_secs[A], body_secs[B], ln["overlap"], g, delta_a, t_s, avoid=avoid, lip_mm=L, step_mm=d_step,
                     cancel=cancel)
        return r["sections"]
    carved, *_ = _carve(body_secs[A], body_secs[B], ln["overlap"], g, delta_a, t_s, cancel, allowed=env)
    return carved


def _decide_link(body_secs: list, ln: dict, members: list, hold0, force_fuse: dict, g: float, delta_a: float,
                 t_s: float, L: float, h: float, env, max_span, cancel, d_step, styles, skip=None,
                 vent_mm: float = 0.0, asm: Optional[dict] = None) -> tuple[Optional[dict], list]:
    """The joint for one link (v1.1.1 FIX11 + process rule), by how the ORIGINAL holds it:
    * the original leaves it loose (its parts come apart, as FlyinProp's): separate parts, as designed — the gap is
      opened as before (`_decide`'s style, else the plain chevron carve), never fused, never called a moving joint;
    * else, in this order (`hold.hold_check` on the two bodies decides):
      1. the least-change style (`_decide`: chevron, strut bracket) when it holds as the original does;
      2. a hook from below turned over a lip (`_hook(lip=True)`) — the ring on the body that has the loop in the
         original (the arch), the post on the other; the other way round only when that does not hold — locked;
      3. a plain hook from below (`_hook(lip=False)`), or the least-change style when it already hooks — a partial
         hold, one vertical way off;
      4. v1.2 B1 (``asm`` = {"fit": mm}): PRINTED APART, ASSEMBLED AFTER (`_assemble`): the part that goes on top (the
         arch) gets the socket first, the other way round only when that does not fit; a bayonet (locked) first, else
         a dovetail from below (hooked: lifts off upward);
      v1.3 (item 1, `_pin_or_loose`): 5. a PIN HINGE printed in place (`pin_hinge`, when the bodies separate in place
      with no new overhang: `separate_in_place`); 6. a PIN printed apart (`_assemble` shape "pin"); 7. / 8. LOOSE
      PARTS, in place or laid apart (`_loose_decision`) — never None (never fused), every try in `tried`.
    A link the original leaves loose that no style keeps apart and printable (1.2: fused) is separate parts, as
    designed (`_loose_decision`).  ``skip`` = ({key: tiers that did not hold as printed}, {key: why}) — tier 0 is a
    loose link's style.  Returns (decision, tried)."""
    from .hold import LEVEL_RANK, hold_check, keeps_hold
    A, B = ln["arch"], ln["tongue"]
    n = len(body_secs[A])
    o0 = _orig_hold(hold0, members[A], members[B])
    ln["hold0"] = o0
    tried: list = []
    no_tier: set = set()                               # tiers that did not hold as printed (an earlier round)
    if skip is not None:
        for key, ts in skip[0].items():
            if _force_why({key: ""}, members[A], members[B]) is not None:
                no_tier |= ts
                for w in skip[1].get(key, []):
                    tried.append({"style": "as printed", "why": w})
    forced = _force_why(force_fuse, members[A], members[B])
    if forced and o0["level"] == "loose":              # (v1.3: did not stay apart as printed — laid apart)
        no_tier |= {0, TIER_LOOSE}
    dec, tried0 = _decide(body_secs, ln, g, delta_a, t_s, L, env, max_span, cancel, d_step, styles=styles) \
        if not (o0["level"] == "loose" and 0 in no_tier) else (None, [])
    tried = tried + tried0
    if o0["level"] == "loose":                         # (the gap as v1.1 opened it: never a hook)
        if dec is None:
            # v1.3 (item 1): no printed style keeps these parts apart AND printable at this size (the plain carve
            # left a SUPPORT FAIL no repair cleared on the synthetic link pair at 100 µm) — 1.2 fused them; 1.3
            # keeps them separate parts, as designed: apart in place when that leaves no overhang, else laid apart
            ln["loose_fused"] = True
            d, tr = _loose_decision(body_secs, ln, A, B, g, h, asm, no_tier, cancel)
            d["state"] = "separate"
            return d, tried + tr
        d = dict(dec)
        d.update(tier=None, state="separate")
        return d, tried
    why = _force_why(force_fuse, members[A], members[B])
    if why:                                            # v1.3: never fused — laid apart, loose, with why
        ln["fuse_why"] = why
        d, tr = _loose_decision(body_secs, ln, A, B, g, h, asm, no_tier | {TIER_LOOSE}, cancel)
        return d, tried + tr

    def rec_of(xa, xb) -> dict:                        # A's ways off relative to B
        return hold_check([xa, xb], h, pairs=[(0, 1)], cancel=cancel).pairs[(0, 1)]
    partial = None
    if dec is not None and 1 not in no_tier:           # 1. the least-change style, as it prints
        arch = _build_pair(body_secs, dec, ln, g, delta_a, t_s, L, env, cancel, d_step)
        rec = rec_of(arch, body_secs[B]) if dec["arch"] == A else rec_of(body_secs[A], arch)
        tried.append({"style": dec["style"], "tier": 1, "level": rec["level"], "free": rec["free"],
                      "lifts": rec.get("lifts")})
        if keeps_hold(o0, rec) and (rec["level"] == "locked" or o0["level"] == "hooked"):
            return dict(dec, tier=1, state=rec["level"]), tried
        if rec["level"] == "hooked":
            partial = dict(dec, tier=3, state="hooked")
    for lip in (True, False):                          # 2. / 3. a hook from below
        if (2 if lip else 3) in no_tier:
            continue
        if not lip and partial is not None:
            break                                      # (the least-change style already hooks: less change)
        best = None
        for post, slot in ((B, A), (A, B)):
            avoid = _avoid(body_secs, (post, slot), g, n, near_of=ln["overlap"], reach=HOOK_REACH_L * L + 4.0 * g)
            r = _hook(body_secs[post], body_secs[slot], ln["overlap"], g, delta_a, h, L, lip=lip, avoid=avoid,
                      cancel=cancel, vent_mm=vent_mm)
            tr = {"style": "hook", "lip": lip, "post": post, "slot": slot, "tier": 2 if lip else 3}
            if not r["ok"]:
                tr["why"] = r["why"]
                tried.append(tr)
                if r.get("need_layers"):
                    tr["need_layers"] = r["need_layers"]
                    break                              # (the other way round needs the same height)
                continue
            xa, xb = (r["post"], r["slot"]) if post == A else (r["slot"], r["post"])
            rec = rec_of(xa, xb)
            tr.update(level=rec["level"], free=rec["free"], lifts=rec.get("lifts"), added_mm2=r["added_mm2"])
            tried.append(tr)
            good = rec["level"] == "locked" if lip else (
                keeps_hold(o0, rec) if o0["level"] == "hooked" else LEVEL_RANK[rec["level"]] >= 1)
            if good:
                # the original's own roles first (the body whose material lies over the link — the loop — gets the
                # ring, the other the post): taken when it holds; the other way round only when it does not (on the
                # manta's tail the other way cut the thin tail into a leaning pillar, ours)
                best = {"style": "hook", "lip": lip, "post": post, "slot": slot, "arch": slot, "tongue": post,
                        "tier": 2 if lip else 3, "state": rec["level"], "added_mm2": r["added_mm2"], "captured": True}
                break
        if best is not None:
            return best, tried
    if partial is not None and 3 in no_tier:
        partial = None                                 # (the least-change hook did not hold as printed either)
    if partial is None and asm is not None and 4 not in no_tier:
        # 4. v1.2 B1: printed apart, assembled after — the socket in the part that goes on top (the arch) first
        sz = asm_sizes(asm["fit"], L, h, delta_a, "bayonet")
        reach = 4.0 * sz["R"] + sz["slide"] + 8.0 * L
        for post, slot in ((B, A), (A, B)):
            avoid = _avoid(body_secs, (post, slot), g, n, near_of=ln["overlap"], reach=reach)
            for shape in ASM_SHAPES:
                r = _assemble(body_secs[post], body_secs[slot], ln["overlap"], asm["fit"], delta_a, h, L, shape,
                              avoid=avoid, cancel=cancel, dry=True, min_trace=asm.get("mt"), step_mm=asm.get("step"))
                tr = {"style": "assemble", "shape": shape, "post": post, "slot": slot, "tier": 4}
                if not r["ok"]:
                    tr["why"] = r["why"]
                    tried.append(tr)
                    continue
                tr.update(level=r["level"], free=r["free"], lifts=r["lifts"])
                tried.append(tr)
                return {"style": "assemble", "shape": shape, "post": post, "slot": slot, "arch": slot,
                        "tongue": post, "tier": 4, "state": r["level"], "captured": True}, tried
    if partial is not None:
        return partial, tried
    # v1.3 (item 1): the Jointed design never fuses a link — a pin hinge in place, else one printed apart, else loose
    d, tr = _pin_or_loose(body_secs, ln, A, B, g, delta_a, L, h, asm, no_tier, cancel)
    return d, tried + tr


def _link_point(body_secs: list, ln: dict) -> tuple:
    """A point at the link: the overlap's centre (inside it), else midway between the two bodies' nearest points."""
    from shapely.ops import nearest_points
    ov = ln.get("overlap")
    if ov is not None and not ov.is_empty:
        c = ov.centroid if ov.contains(ov.centroid) else ov.representative_point()
        return float(c.x), float(c.y)
    qa, qb = nearest_points(_proj(body_secs[ln["arch"]]), _proj(body_secs[ln["tongue"]]))
    return 0.5 * (qa.x + qb.x), 0.5 * (qa.y + qb.y)


def snapped_secs(secs: list, cache: Optional[dict] = None) -> list:
    """``secs`` on the 0.1 µm grid of `pins.SNAP_MM` (sliced layers differ by a few nm; the union of many
    near-coincident outlines in `close_parts` grows to gigabytes), cached in ``cache`` by the list's identity."""
    from .pins import SNAP_MM
    key = ("_snap", id(secs))
    if cache is not None and key in cache and cache[key][0] is secs:
        return cache[key][1]
    out = [as_section(shapely.set_precision(x, SNAP_MM)) if x is not None and not x.is_empty else EMPTY for x in secs]
    if cache is not None:
        cache[key] = (secs, out)
    return out


def _separation(body_secs: list, ln: dict, A: int, B: int, g: float, h: float, asm: dict, cancel=None) -> dict:
    """`separate_in_place` of a link's two bodies (A keeps its material, B gives way), cached on the link while the
    bodies are the same objects."""
    key = (id(body_secs[A]), id(body_secs[B]))
    hit = ln.get("_sep")
    if hit is not None and hit[0] == key:
        return hit[1]
    orig = asm.get("orig") or body_secs
    # v1.7 (work-package): on the 0.1 µm grid (`snapped_secs`), as the pin chain's same test (work-package round 5b) — unsnapped, the
    # Loose parts design of assumptions coverage check's chain at 160 µm grew past 3.7 GB in 12 min (ours) in `close_parts`' union
    r = separate_in_place(snapped_secs(body_secs[A], asm), snapped_secs(body_secs[B], asm),
                          snapped_secs(orig[A], asm), snapped_secs(orig[B], asm), g, h, float(asm.get("step") or 0.0),
                          float(asm.get("noise") or 0.0), cancel=cancel)
    ln["_sep"] = (key, r)
    return r


def _pin_or_loose(body_secs: list, ln: dict, A: int, B: int, g: float, delta_a: float, L: float, h: float,
                  asm: Optional[dict], no_tier: set, cancel=None) -> tuple[dict, list]:
    """v1.3 tiers 5 / 6, else `_loose_decision` (7 / 8).  A = the arch (it keeps its material), B = the tongue."""
    tried: list = []
    asm = asm or {}
    n = len(body_secs[A])
    g_pin = float(asm.get("g_pin") or g)
    noise = float(asm.get("noise") or 0.0)
    need = pin_sizes(g_pin, L)["room"] * 1000.0
    sep = _separation(body_secs, ln, A, B, g, h, asm, cancel)
    tried.append({"style": "in place", "ok": bool(sep["ok"]), "why": sep["why"]})
    if TIER_PIN not in no_tier and sep["ok"]:          # 5. a pin hinge printed in place
        bodies2 = list(body_secs)
        bodies2[B] = sep["Y"]
        pt = _link_point(bodies2, ln)
        sz = pin_sizes(g_pin, L)
        for knob, sock in ((B, A), (A, B)):
            _cancelled(cancel, "articulate_chevron")
            avoid = _avoid(bodies2, (knob, sock), g, n, near_of=shapely.Point(*pt).buffer(1e-3),
                           reach=2.0 * sz["r_out"] + 8.0 * L)
            r = pin_hinge(bodies2[knob], bodies2[sock], g_pin, L, h, near_pt=pt, avoid=avoid, noise_mm2=noise,
                          cancel=cancel)
            tried.append({"style": "pin", "tier": TIER_PIN, "knob": knob, "socket": sock, "ok": bool(r["ok"]),
                          "why": r["why"], "need_um": r["need_um"], "free": r.get("free")})
            if r["ok"]:
                return {"style": "pin", "tier": TIER_PIN, "state": "pinned", "arch": A, "tongue": B, "knob": knob,
                        "socket": sock, "captured": True, "need_um": need}, tried
    if TIER_PIN_APART not in no_tier and asm.get("fit") is not None:   # 6. a pin printed apart
        sz = asm_sizes(asm["fit"], L, h, delta_a, "pin")
        reach = 4.0 * sz["R"] + 8.0 * L
        for post, slot in ((B, A), (A, B)):
            _cancelled(cancel, "articulate_chevron")
            avoid = _avoid(body_secs, (post, slot), g, n, near_of=ln["overlap"], reach=reach) \
                if ln.get("overlap") is not None and not ln["overlap"].is_empty else \
                _avoid(body_secs, (post, slot), g, n, near_of=shapely.Point(*_link_point(body_secs, ln)).buffer(1e-3),
                       reach=reach)
            r = _assemble(body_secs[post], body_secs[slot], ln["overlap"], asm["fit"], delta_a, h, L, "pin",
                          avoid=avoid, cancel=cancel, dry=True, min_trace=asm.get("mt"), step_mm=asm.get("step"))
            tr = {"style": "assemble", "shape": "pin", "post": post, "slot": slot, "tier": TIER_PIN_APART}
            if not r["ok"]:
                tr["why"] = r["why"]
                tried.append(tr)
                continue
            tr.update(level=r["level"], free=r["free"], lifts=r["lifts"])
            tried.append(tr)
            return {"style": "assemble", "shape": "pin", "post": post, "slot": slot, "arch": slot, "tongue": post,
                    "tier": TIER_PIN_APART, "state": r["level"], "captured": True}, tried
    d, tr = _loose_decision(body_secs, ln, A, B, g, h, asm, no_tier, cancel)
    d["need_um"] = need
    return d, tried + tr


def _loose_decision(body_secs: list, ln: dict, A: int, B: int, g: float, h: float, asm: Optional[dict], no_tier: set,
                    cancel=None) -> tuple[dict, list]:
    """v1.3 tier 7 / 8 — LOOSE PARTS: the two bodies separate at the link, in place (B gives way: a vertical cut, g
    open on every layer) when that leaves no overhang (`separate_in_place`), else laid apart on the plate.  Always a
    decision: the Jointed design never fuses a link."""
    asm = asm or {}
    sep = _separation(body_secs, ln, A, B, g, h, asm, cancel) if TIER_LOOSE not in no_tier else \
        {"ok": False, "why": "separated in place, they did not stay apart as printed"}
    apart = not sep["ok"]
    L = float(asm.get("L") or 0.0)
    need = pin_sizes(float(asm.get("g_pin") or g), L)["room"] * 1000.0 if L else None
    return ({"style": "loose", "tier": TIER_LOOSE_APART if apart else TIER_LOOSE, "state": "loose", "apart": apart,
             "arch": A, "tongue": B, "captured": False, "need_um": need, "loose_why": sep.get("why") or ""},
            [{"style": "loose", "tier": TIER_LOOSE_APART if apart else TIER_LOOSE, "apart": apart,
              "why": sep.get("why") or ""}])


def _separate_decision(body_secs: list, ln: dict, A: int, B: int, g: float, h: float, asm: Optional[dict],
                       cancel=None) -> tuple[dict, list]:
    """A link the original does not hold, kept apart WHOLE (process rule, answer 2, "correct."; blind QA of
    wave 3, L-2): (i) where they are, when no part of either comes within the print gap of the other (`close_parts` finds
    nothing: nothing is cut); (ii) else the smaller part laid apart on the plate, both keeping their full shape.  Never
    the vertical cut of `_loose_decision` — that stays only in the chains the optimizer tries after this one."""
    asm = asm or {}
    sep = _separation(body_secs, ln, A, B, g, h, asm, cancel)
    whole = bool(sep["ok"]) and (sep.get("region") is None or sep["region"].is_empty)
    why = "" if whole else (f"where they are they come within the {g * 1000:.0f} µm print gap of each other, so one "
                            "prints laid apart, whole")
    tier = TIER_LOOSE if whole else TIER_LOOSE_APART
    return ({"style": "loose", "tier": tier, "state": "separate", "apart": not whole, "arch": A, "tongue": B,
             "captured": False, "need_um": None, "loose_why": why, "separate_apart": True},
            [{"style": "loose", "tier": tier, "apart": not whole, "why": why}])


def hold_size(profile: Any, *, material: str = "ceramic", gap_um: Optional[float] = None, n_layers: int,
              theta_a: float, width_mm: Optional[float], height_mm: float) -> Optional[dict]:
    """The smallest part size (× the size now, SIZE_LADDER) at which a hook from below fits the part's height —
    turned over a lip (locked) first, else plain (hooked): `hook_layers` with the gap for that height (v1.1.1; an
    estimate, ours — the real G5 at that size decides).  None when none of the ladder's sizes does."""
    h = float(profile.layer_height_mm)
    delta_a = h / math.tan(math.radians(theta_a))
    for s in SIZE_LADDER:
        n2 = max(1, int(round(n_layers * s)))
        g2, _ = joint_gap_mm(profile, material, n_layers=n2, gap_um=gap_um)
        L = float(profile.line_width_mm)
        for lip in (True, False):
            if hook_layers(g2, L, delta_a, h, lip=lip)["end"] <= n2:
                return {"scale": float(s), "style": "hook over a lip" if lip else "hook", "locked": lip,
                        "width_mm": float(width_mm) * s if width_mm else None,
                        "height_um": float(height_mm) * s * 1000.0, "gap_um": round(g2 * 1000, 1),
                        "basis": "the height a hook from below needs with the gap for that height (ours, an estimate)"}
    return None


def _scaled(secs: list, s: float, n_new: int, box) -> list:
    """Sections clipped to `box`, scaled by s about the origin (XY) and resampled to n_new layers (Z) — the part at
    s × its size, sliced at the same layer height (nearest layer; an estimate)."""
    import shapely.affinity as aff
    n = len(secs)
    clip = [as_section(shapely.clip_by_rect(x, *box)) if x is not None and not x.is_empty else EMPTY for x in secs]
    big = [as_section(aff.scale(x, s, s, origin=(0, 0))) if not x.is_empty else EMPTY for x in clip]
    return [big[min(n - 1, int((k + 0.5) / s))] for k in range(n_new)]


def joint_size(snap: tuple, z: list, h: float, profile: Any, *, material: str = "ceramic",
               gap_um: Optional[float] = None, theta_a: float, width_mm: Optional[float], height_mm: float,
               cancel=None, time_cap_s: float = SIZE_SEARCH_S, max_span=None) -> Optional[dict]:
    """The smallest part size (× the size now, SIZE_LADDER) at which a fused link would joint (v1.1 A7): the two bodies
    near the link (and the others there, which the bracket must keep g from) scaled up, re-sampled at the same layer
    height, each standing on itself, then the same styles tried as `_decide` with the gap for that height.  None when
    none of the sizes does within `time_cap_s`.  An estimate (ours): the real G5 at that size decides."""
    import time as _time
    arch, tongue, overlap, others = snap
    if overlap is None or overlap.is_empty:
        return None
    from ..workmeter import clock                      # seconds of work under optimize(budget="work")
    clk = clock(_time.perf_counter)
    t_end = clk() + float(time_cap_s)
    n = len(z)
    delta_a = h / math.tan(math.radians(theta_a))
    for s in SIZE_LADDER:
        if clk() > t_end:
            break
        _cancelled(cancel, "articulate_chevron")
        n2 = max(1, int(round(n * s)))
        g2, _ = joint_gap_mm(profile, material, n_layers=n2, gap_um=gap_um)
        nb = numbers(profile, n2)
        t_s = MATERIALS[material]["strut_traces"] * nb["L"]
        r0 = (3.0 * (g2 + t_s) + n2 * delta_a) / s + 1e-3           # the region the joint can reach, before scaling
        x0, y0, x1, y1 = overlap.bounds
        box = (x0 - r0, y0 - r0, x1 + r0, y1 + r0)
        try:
            a2 = support_below(_scaled(arch, s, n2, box), profile, cancel=cancel)[0]
            b2 = support_below(_scaled(tongue, s, n2, box), profile, cancel=cancel)[0]
            o2 = [_scaled(o, s, n2, box) for o in others]
            o2 = [o for o in o2 if any(not x.is_empty for x in o)]
        except Exception:                                  # pragma: no cover - an estimate never breaks G5
            continue
        import shapely.affinity as aff
        ov2 = as_section(aff.scale(overlap, s, s, origin=(0, 0)))
        bodies = [a2, b2] + o2
        ln = {"arch": 0, "tongue": 1, "overlap": ov2, "kind": "interlock"}
        dec, _ = _decide(bodies, ln, g2, delta_a, t_s, nb["L"], None, max_span, cancel,
                         WIDEN_FRACTION * nb["delta"])
        if dec is not None:
            return {"scale": float(s), "style": dec["style"],
                    "width_mm": float(width_mm) * s if width_mm else None,
                    "height_um": float(height_mm) * s * 1000.0, "gap_um": round(g2 * 1000, 1),
                    "basis": "the two bodies near the link scaled, re-sampled at the layer height, the same styles "
                             "(ours, an estimate)"}
    return None


def _find_links(body_secs: list, z: list, g: float, cancel=None) -> list:
    """Pairs of bodies that pass over one another (their top projections overlap) or come closer than g on a layer;
    the ARCH is the body whose material lies higher over the overlap (side by side: the larger gives way)."""
    nbod = len(body_secs)
    projs = [_proj(b) for b in body_secs]
    vols = [sum(float(s.area) for s in b) for b in body_secs]
    links = []
    for a in range(nbod):
        _cancelled(cancel, "articulate_chevron")
        for b in range(a + 1, nbod):
            if projs[a].distance(projs[b]) >= g:
                continue                                   # never within the gap, never over one another
            ov = projs[a].intersection(projs[b])
            ov = as_section(ov) if not ov.is_empty else EMPTY
            dmin, kmin = _min_gap(body_secs[a], body_secs[b])
            if ov.area <= 1e-12 and dmin >= g:
                continue
            if ov.area > 1e-12:
                za, zb = _mean_z_in(body_secs[a], z, ov), _mean_z_in(body_secs[b], z, ov)
                arch, tongue = (a, b) if (za or 0.0) >= (zb or 0.0) else (b, a)
                kind = "interlock"
            else:
                arch, tongue = (a, b) if vols[a] >= vols[b] else (b, a)
                kind = "close"
            links.append({"arch": arch, "tongue": tongue, "overlap": ov, "kind": kind,
                          "gap_before_um": None if not math.isfinite(dmin) else dmin * 1000.0, "k_min": kmin})
    return links


def _carve(arch: list, tongue: list, overlap, g: float, delta_a: float, t_s: float, cancel=None, allowed=None,
           dry: bool = False):
    """(carved arch sections, O, zone, captured, slot µm, tongue footprint in the zone, rise): the arch loses what
    lies in the open space O of the tongue and gets struts of t_s around O inside the zone (the overlap grown by g +
    t_s, in the arch's own footprint); it captures the tongue when its roof covers ≥ CAPTURE_SHARE of the tongue's
    footprint there.  `allowed` (per layer, `view_envelope`): the struts stay inside it, except up to the lowest layer
    whose struts complete the capture (a roof over the tongue at θa with the gap g needs g · tan θa of height over the
    tongue's edge — where the design's own views are lower, the arch rises out of them by just that much; `rise` =
    (that layer, the area outside the views) or None).  ``dry``: the capture dry run only (no carved sections: the
    arch is cut only inside the zone — the whole body's difference with O is the expensive part)."""
    n = len(arch)
    pa = _proj(arch)
    if not pa.is_empty:
        # O matters only where the arch body is: the tongue clipped to the arch's box, with room for the taper (an
        # eroded clip edge walks in by δa per layer) — the wing's whole open space was most of G5's time
        m = g + t_s + n * delta_a + 1e-3
        bx0, by0, bx1, by1 = pa.bounds
        tongue = [shapely.clip_by_rect(t, bx0 - m, by0 - m, bx1 + m, by1 + m) if t is not None and not t.is_empty
                  else EMPTY for t in tongue]
        tongue = [as_section(t) if not t.is_empty else EMPTY for t in tongue]
    O = open_space(tongue, g, delta_a)
    zone = EMPTY
    if overlap is not None and not overlap.is_empty:
        zone = overlap.buffer(g + t_s, quad_segs=QUAD).intersection(pa)
        zone = as_section(zone) if not zone.is_empty else EMPTY
    base, rings, zb = [], [EMPTY] * n, [EMPTY] * n
    zx0, zy0, zx1, zy1 = zone.bounds if not zone.is_empty else (0.0, 0.0, 0.0, 0.0)
    for k in range(n):
        poll()  # a stop point per unit: the user's stop only
        if k % 32 == 0:
            _cancelled(cancel, "articulate_chevron")
        a = arch[k]
        # the zone is small, the bodies are not: clip to the zone's box first (GEOS overlays scale with both inputs)
        za = as_section(shapely.clip_by_rect(a, zx0, zy0, zx1, zy1).intersection(zone)) \
            if not zone.is_empty and not a.is_empty else EMPTY
        if not O[k].is_empty:
            if not dry and not a.is_empty:
                ob = shapely.clip_by_rect(O[k], *a.bounds)          # the part of O that can touch the arch
                if not ob.is_empty:
                    a = as_section(a.difference(ob))
            if not za.is_empty:
                # only O near the zone shapes the arch and the struts in it
                ol = shapely.clip_by_rect(O[k], zx0 - 2 * t_s, zy0 - 2 * t_s, zx1 + 2 * t_s, zy1 + 2 * t_s)
                zb[k] = as_section(za.difference(ol)) if not ol.is_empty else za
                ring = ol.buffer(t_s, quad_segs=QUAD).difference(ol).intersection(zone) if not ol.is_empty else EMPTY
                if not ring.is_empty:                  # struts where the arch has material at this height in the zone
                    rings[k] = as_section(ring)
        else:
            zb[k] = za
        base.append(None if dry else a)
    if zone.is_empty:
        return (None if dry else base), O, zone, True, None, EMPTY, None
    tz = _proj(tongue).intersection(zone)
    need = CAPTURE_SHARE * float(tz.area) if not tz.is_empty else 0.0
    inside = rings
    k_cap, rise_area = -1, 0.0
    if allowed is not None:
        def _in(k, r):
            if r.is_empty or k >= len(allowed):
                return r
            if allowed[k].contains(shapely.box(*r.bounds)):
                return r                               # the usual case: the ring lies inside the views (same object)
            return as_section(r.intersection(allowed[k]))
        inside = [_in(k, r) for k, r in enumerate(rings)]
        roof0 = _proj(zb + [r for r in inside if not r.is_empty])
        cov = tz.intersection(roof0) if not tz.is_empty else EMPTY
        if not tz.is_empty and cov.area < need:
            # the lowest layer whose struts outside the views complete the capture — a binary search over the layers
            # (the coverage only grows with the layer); none when even all of them do not (the link is fused)
            pieces = []
            for k in range(n):
                piece = EMPTY
                if not rings[k].is_empty and inside[k] is not rings[k]:
                    extra = rings[k].difference(inside[k])
                    if not extra.is_empty:
                        piece = extra.intersection(tz)
                pieces.append(piece)
            ks = [k for k in range(n) if not pieces[k].is_empty]

            def covered_up_to(i: int) -> float:
                return float(shapely.union_all([cov] + [pieces[k] for k in ks[:i + 1]]).area)
            if ks and covered_up_to(len(ks) - 1) >= need:
                lo, hi = 0, len(ks) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if covered_up_to(mid) >= need:
                        hi = mid
                    else:
                        lo = mid + 1
                k_cap = ks[lo]
    out, used, in_zone = [], [], []
    for k in range(n):
        r = rings[k] if k <= k_cap else inside[k]
        if k <= k_cap and not rings[k].is_empty and inside[k] is not rings[k]:
            rise_area += float(rings[k].area - inside[k].area)
        if not dry:
            out.append(as_section(shapely.union(base[k], r)) if not r.is_empty else base[k])
        if not r.is_empty:
            used.append(r)
        in_zone.append(not zb[k].is_empty or not r.is_empty)
    roof = _proj(zb + used)                            # the rings lie in the zone already
    covered = float(tz.intersection(roof).area) if not tz.is_empty else 0.0
    captured = tz.is_empty or covered >= CAPTURE_SHARE * float(tz.area)
    slot = None
    k_top = max((k for k in range(n) if in_zone[k]), default=None)
    if k_top is not None and not O[k_top].is_empty:
        sl = O[k_top].intersection(zone)
        if not sl.is_empty:
            xy = np.asarray(sl.minimum_rotated_rectangle.exterior.coords)[:4]
            e = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
            slot = float(min(e)) * 1000.0
    rise = (k_cap, rise_area) if k_cap >= 0 and rise_area > 0 else None
    return (None if dry else out), O, zone, captured, slot, tz, rise


def _bracket(arch: list, tongue: list, overlap, g: float, delta_a: float, t_s: float, *, avoid: Optional[list] = None,
             lip_mm: float = 0.0, step_mm: Optional[float] = None, cancel=None, dry: bool = False) -> dict:
    """The BRACKET joint (v1.1 A7, process rule: "a version where joints are POSSIBLE (using chevron style, or some
    other functional style of printed joining since spheres are difficult"): a strut hood of the arch body over the
    part of the tongue that reaches it, with the gap g all round — a staple over the tongue's bar.

    * footprint: the tongue's footprint where the arch passes over it (`overlap` ⊕ g) grown by g + t_s — not limited
      to the arch's own footprint (the chevron's zone), so the hood has a leg on every side of the tongue;
    * open space O = (tongue ⊕ g) closing above the tongue at θa (`open_space`), the same as the chevron's;
    * the hood on layer k = the band of t_s around O(k) inside the footprint, on EVERY layer from the tongue's bottom
      up (the chevron draws struts only where the arch body already has material), never within g of another body
      (`avoid`, per layer), up to `lip_mm` of roof past the capture (one printed line: the least change that
      holds), or until O closes over the tongue (a closed staple) or the stack ends;
    * captured = the hood roofs ≥ CAPTURE_SHARE of the tongue's footprint there (the chevron's rule), joined = the hood
      overlaps the arch body on some layer (else it would be a loose piece, not a joint).
    Every hood layer stands on the one below: O shrinks by δa = h / tan θa per layer above the tongue (θa ≥ θc + 2°),
    the band with it; and the hood is built bottom-up, each layer only where it lies within `step_mm` (the step limit)
    of the hood or the arch body below it — where O covered the footprint's edge low down, a band appearing there
    later would float (the synthetic lip over a bar: a 342 µm flat jut, SUPPORT FAIL).  Returns {"sections" (arch ∪ hood, minus O; None when dry), "hood", "O", "zone", "captured",
    "joined", "slot_um", "tz", "k_top" (the tongue's top layer there), "k_cap", "k_end" (the hood's last layer),
    "closed", "added_mm2" (hood area summed over the layers)} (ours)."""
    n = len(arch)
    res = {"sections": None, "hood": [EMPTY] * n, "O": [EMPTY] * n, "zone": EMPTY, "captured": False, "joined": False,
           "slot_um": None, "tz": EMPTY, "k_top": None, "k_cap": None, "k_end": None, "closed": False,
           "added_mm2": 0.0}
    if overlap is None or overlap.is_empty:
        return res
    pt = _proj(tongue)
    tz0 = pt.intersection(overlap.buffer(g, quad_segs=QUAD))          # the tongue's part the arch passes over
    if tz0.is_empty:
        return res
    zone = as_section(tz0.buffer(g + t_s, quad_segs=QUAD))
    zx0, zy0, zx1, zy1 = zone.bounds
    m = g + t_s + n * delta_a + 1e-3
    tc = [as_section(shapely.clip_by_rect(t, zx0 - m, zy0 - m, zx1 + m, zy1 + m)) if t is not None and not t.is_empty
          else EMPTY for t in tongue]
    O = open_space(tc, g, delta_a)
    tz = as_section(pt.intersection(zone))
    ks = [k for k in range(n) if not tc[k].is_empty and tc[k].intersects(zone)]
    if not ks:
        return res
    k_bot, k_top = ks[0], ks[-1]
    hood = [EMPTY] * n
    need = CAPTURE_SHARE * float(tz.area)
    roof = EMPTY
    k_cap = k_end = None
    closed = False
    added = 0.0
    n_lip = max(1, int(math.ceil(lip_mm / max(delta_a, 1e-12))))      # one more line of roof past the capture
    shapely.prepare(zone)
    for k in range(k_bot, n):
        if k_cap is not None and k > k_cap + n_lip:
            break
        poll()  # a stop point per unit: the user's stop only
        if k % 32 == 0:
            _cancelled(cancel, "articulate_chevron")
        ok = O[k]
        ol = shapely.clip_by_rect(ok, zx0 - 2 * t_s, zy0 - 2 * t_s, zx1 + 2 * t_s, zy1 + 2 * t_s) if not ok.is_empty \
            else EMPTY
        if k > k_top and (ol.is_empty or not ol.intersects(zone)):
            closed = True                              # O has closed over the tongue: the staple is shut
            break
        if ol.is_empty:
            continue
        ring = ol.buffer(t_s, quad_segs=QUAD).difference(ol).intersection(zone)
        if avoid is not None and k < len(avoid) and avoid[k] is not None and not avoid[k].is_empty:
            ring = ring.difference(avoid[k])
        if step_mm is not None and k > 0 and not ring.is_empty:
            sup = [hood[k - 1]] if not hood[k - 1].is_empty else []
            a_prev = arch[k - 1] if k - 1 < len(arch) else None
            if a_prev is not None and not a_prev.is_empty:
                a_prev = shapely.clip_by_rect(a_prev, zx0 - 2 * t_s, zy0 - 2 * t_s, zx1 + 2 * t_s, zy1 + 2 * t_s)
                if not a_prev.is_empty and not O[k - 1].is_empty:
                    a_prev = a_prev.difference(O[k - 1])
                if not a_prev.is_empty:
                    sup.append(a_prev)
            ring = ring.intersection(shapely.union_all(sup).buffer(float(step_mm), quad_segs=4)) if sup else EMPTY
        ring = as_section(ring) if not ring.is_empty else EMPTY
        if ring.is_empty:
            continue
        hood[k] = ring
        added += float(ring.area)
        k_end = k
        if k > k_top and k_cap is None:
            roof = shapely.union(roof, ring.intersection(tz)) if not roof.is_empty else ring.intersection(tz)
            if float(roof.area) >= need:
                k_cap = k
    if closed and k_cap is None and k_end is not None and k_end > k_top:
        k_cap = k_end                                  # (a tongue narrower than the coverage step: closed = roofed)
    res.update(hood=hood, O=O, zone=zone, tz=tz, k_top=k_top, k_cap=k_cap, k_end=k_end, closed=closed,
               added_mm2=added)
    res["captured"] = k_cap is not None
    if k_end is not None and not closed and not O[k_end].is_empty:
        sl = O[k_end].intersection(zone)
        if not sl.is_empty:
            xy = np.asarray(sl.minimum_rotated_rectangle.exterior.coords)[:4]
            e = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
            res["slot_um"] = float(min(e)) * 1000.0
    elif closed:
        res["slot_um"] = 0.0
    # joined to the arch: the hood overlaps the arch body's material outside O on some layer
    for k in range(n):
        if hood[k].is_empty or arch[k] is None or arch[k].is_empty:
            continue
        a = arch[k].difference(O[k]) if not O[k].is_empty else arch[k]
        if not a.is_empty and a.intersection(hood[k]).area > 1e-12:
            res["joined"] = True
            break
    if not dry:
        out = []
        for k in range(n):
            a = arch[k]
            if not O[k].is_empty and a is not None and not a.is_empty:
                ob = shapely.clip_by_rect(O[k], *a.bounds)
                if not ob.is_empty:
                    a = as_section(a.difference(ob))
            if not hood[k].is_empty:
                a = as_section(shapely.union(a, hood[k])) if a is not None and not a.is_empty else hood[k]
            out.append(a if a is not None else EMPTY)
        res["sections"] = out
    return res


#: the HOOK FROM BELOW (v1.1.1, process rule: "could we theoretically make a solid hook from below? like
#: hooking up into a gap?") — sizes in printed lines (L) [ASSUMED] (ours): the post's radius, the arm that ties the post
#: to its body along the substrate (width, height), the slot's wall, and the material over every closure
HOOK_POST_R_L = 1.0
HOOK_ARM_W_L = 1.0
HOOK_ARM_H_L = 1.0
HOOK_WALL_L = 2.0
HOOK_TOP_L = 1.0


def hook_layers(g: float, L: float, delta_a: float, h: float, *, lip: bool) -> dict:
    """The layer counts a hook from below needs (ours): the arm on the substrate, the slot's wall closing over it at θa
    (the tunnel), the post one line past that closure, then either the slot's ceiling closing over the post at θa
    (``lip`` False: the plain hook) or the post's top turned over the slot's wall top as a corbel at θa reaching g + one
    line past the gap (``lip`` True: locked).  {"arm", "post", "end", ...} (exclusive layer indices from the
    substrate)."""
    gi = _outer(g + O_SIMPLIFY_MM) + 1e-3             # (no open space below trims the other's new part)
    r_p, a_w = HOOK_POST_R_L * L, 0.5 * HOOK_ARM_W_L * L
    top = max(1, int(math.ceil(HOOK_TOP_L * L / h)))
    k_arm = max(1, int(math.ceil(HOOK_ARM_H_L * L / h)))
    k_apex = k_arm + int(math.ceil((a_w + gi) / delta_a))
    k_post = k_apex + top
    if lip:
        o = g + L
        n_flare = int(math.ceil((gi + o) / delta_a))
        return {"arm": k_arm, "apex": k_apex, "post": k_post, "ring": k_post, "flare": n_flare, "top": top,
                "end": k_post + n_flare + top, "overlap_mm": o}
    n_dome = int(math.ceil((r_p + gi) / delta_a))
    return {"arm": k_arm, "apex": k_apex, "post": k_post, "ring": k_post + n_dome + top, "dome": n_dome, "top": top,
            "end": k_post + n_dome + top}


def _hook(post_body: list, slot_body: list, overlap, g: float, delta_a: float, h: float, L: float, *, lip: bool,
          avoid: Optional[list] = None, cancel=None, vent_mm: float = 0.0) -> dict:
    """The HOOK FROM BELOW (v1.1.1; process rule).  At the link (the centre of the overlap of the two top
    views — where the original's interlock is) the POST body sends a solid post up from the substrate, tied to its body
    by an arm along the substrate; the SLOT body gets a ring around the post with g open all round (its wall stands on
    the substrate and closes over the arm at θa — a tunnel), tied to its body by a neck.  Then either
    * plain (``lip`` False): the ring's ceiling closes over the post at θa, as the chevron's does — sideways and upward
      the post is caught, downward it comes away: a partial hold ("hooked").  The ceiling keeps a vent of radius
      ``vent_mm`` (G5: one droplet) at its apex: a hole closing to a point is filled by the slicer once it is
      narrower than a drop, and that last layer reads as a flat span (SUPPORT FAIL on the synthetic hinge); or
    * over a lip (``lip`` True): the ring stops one line above the tunnel and the post's top grows out over the ring's
      top as a corbel at θa, reaching g + one printed line past the gap — caught every way ("locked").
    Every new underside grows out of its own body at θa ≥ θc + 2° (the tunnel's and the ceiling's roofs, the post's
    head); nothing bridges the gap.  The post body gives way to the ring (its gap g, closing at θa above it) and keeps
    the rest; the slot body gives way to the post body as it then is near the hook (the open space, closing at θa).
    Returns {"ok", "why", "post", "slot" (new sections), "O_post" (open space of the post body near the zone),
    "O_slot" (open space of the slot body's new ring), "zone", "k_end", "added_mm2", "c"} (ours)."""
    n = len(post_body)
    res = {"ok": False, "why": "", "post": None, "slot": None, "O_post": None, "O_slot": None, "zone": EMPTY,
           "k_end": None, "added_mm2": 0.0, "c": None}
    if overlap is None or overlap.is_empty:
        res["why"] = "the two parts do not pass over one another"
        return res
    lay = hook_layers(g, L, delta_a, h, lip=lip)
    if lay["end"] > n:
        res["why"] = (f"{'a hook over a lip' if lip else 'a plain hook from below'} needs {lay['end'] * h * 1000:,.0f} "
                      f"µm of height, the part is {n * h * 1000:,.0f} µm tall")
        res["need_layers"] = lay["end"]
        return res
    gi = _outer(g + O_SIMPLIFY_MM) + 1e-3             # (no open space below trims the other's new part)
    r_p, a_w, t_w = HOOK_POST_R_L * L, 0.5 * HOOK_ARM_W_L * L, HOOK_WALL_L * L
    r_in, r_out = r_p + gi, r_p + gi + t_w
    c = overlap.centroid if overlap.contains(overlap.centroid) else overlap.representative_point()
    cx, cy = float(c.x), float(c.y)
    res["c"] = (cx, cy)
    zone = as_section(shapely.Point(cx, cy).buffer(r_out + gi, quad_segs=QUAD))
    reach = 2.0 * (r_out + gi) + 6.0 * L
    disk = shapely.Point(cx, cy).buffer(reach, quad_segs=QUAD)
    pp, ps = _proj(post_body), _proj(slot_body)
    a_side = ps.intersection(disk).difference(overlap)
    b_side = pp.intersection(disk).difference(overlap)
    if a_side.is_empty or b_side.is_empty:
        a_side, b_side = ps, pp
    u = np.array([b_side.centroid.x - a_side.centroid.x, b_side.centroid.y - a_side.centroid.y])
    if not np.isfinite(u).all() or np.linalg.norm(u) < 1e-9:
        res["why"] = "no side to tie the post to"
        return res
    u = u / np.linalg.norm(u)
    k_arm = lay["arm"]
    # the arm: from the post along +u until it lies one line inside the post body's own material on the substrate
    low = [post_body[k] for k in range(min(k_arm, n)) if post_body[k] is not None and not post_body[k].is_empty]
    if not low:
        res["why"] = "the post's part has no material on the substrate near the link"
        return res
    b_low = shapely.intersection_all([as_section(x) for x in low]) if len(low) > 1 else low[0]
    b_low = b_low.difference(zone)
    arm = None
    s = r_out + gi
    while s <= reach:
        tip = (cx + s * u[0], cy + s * u[1])
        if b_low.contains(shapely.Point(tip).buffer(a_w, quad_segs=4)):
            arm = shapely.LineString([(cx, cy), (cx + (s + L) * u[0], cy + (s + L) * u[1])]).buffer(
                a_w, cap_style="flat", quad_segs=QUAD)
            break
        s += 0.25 * L
    if arm is None:
        res["why"] = "the post's part has no material on the substrate within reach of the link to tie the post to"
        return res
    post = shapely.Point(cx, cy).buffer(r_p, quad_segs=QUAD)
    parts = []                                         # the post body's new parts, per layer
    for k in range(n):
        g_ = []
        if k < k_arm:
            g_.append(arm)
        if k < lay["post"]:
            g_.append(post)
        elif lip and k < lay["end"]:
            j = k - lay["ring"] + 1
            r = r_p + min(j * delta_a * WIDEN_FRACTION, gi + lay["overlap_mm"])
            g_.append(shapely.Point(cx, cy).buffer(r, quad_segs=QUAD))
        parts.append(as_section(shapely.union_all(g_)) if g_ else EMPTY)
    ring = shapely.Point(cx, cy).buffer(r_out, quad_segs=QUAD).difference(
        shapely.Point(cx, cy).buffer(r_in, quad_segs=QUAD))
    neck = shapely.LineString([(cx, cy), (cx - (r_out + gi + 3.0 * L) * u[0], cy - (r_out + gi + 3.0 * L) * u[1])]
                              ).buffer(r_out, cap_style="flat", quad_segs=QUAD).difference(
        shapely.Point(cx, cy).buffer(r_in, quad_segs=QUAD))
    full = shapely.Point(cx, cy).buffer(r_out, quad_segs=QUAD).union(neck)
    # the slot body's new ring / neck / ceiling gives way only to the post body's NEW parts (post, arm, head) …
    O_parts = open_space(parts, g, delta_a)
    if not lip and vent_mm > 0:                        # (the ceiling's vent over the post: never closes to a point)
        vent = shapely.Point(cx, cy).buffer(min(float(vent_mm), 0.8 * r_p), quad_segs=QUAD)
        O_parts = [as_section(shapely.union(o, vent)) if k >= lay["post"] else o for k, o in enumerate(O_parts)]
    add = []
    for k in range(n):
        poll()  # a stop point per unit: the user's stop only
        if k % 32 == 0:
            _cancelled(cancel, "articulate_chevron")
        if k < lay["ring"]:
            a_ = ring.union(neck) if (lip or k < lay["post"]) else full
        else:
            a_ = EMPTY
        if not a_.is_empty and not O_parts[k].is_empty:
            a_ = a_.difference(O_parts[k])
        if not a_.is_empty and avoid is not None and k < len(avoid) and not avoid[k].is_empty:
            a_ = a_.difference(avoid[k])
        add.append(as_section(a_) if not a_.is_empty else EMPTY)
    O_slot = open_space(add, g, delta_a)
    # … the post body's own material gives way to the ring (its gap, closing at θa above it) and keeps the rest …
    new_post, joined_post, added = [], 0, 0.0
    for k in range(n):
        b = post_body[k] if post_body[k] is not None else EMPTY
        if not b.is_empty and not O_slot[k].is_empty:
            ob = shapely.clip_by_rect(O_slot[k], *b.bounds)
            if not ob.is_empty:
                b = as_section(b.difference(ob))
        if not parts[k].is_empty:
            if not b.is_empty and b.intersection(parts[k]).area > 1e-12:
                joined_post += 1
            added += float(parts[k].area) - (float(b.intersection(parts[k]).area) if not b.is_empty else 0.0)
            b = as_section(shapely.union(b, parts[k])) if not b.is_empty else parts[k]
        new_post.append(b)
    # … and the slot body's own material gives way to the post body as it now is near the hook (g, closing at θa)
    bx = shapely.union_all([zone, arm, neck]).bounds
    m = g + 2.0 * L + n * delta_a
    box = (bx[0] - m, bx[1] - m, bx[2] + m, bx[3] + m)
    near = [as_section(shapely.clip_by_rect(x, *box)) if not x.is_empty else EMPTY for x in new_post]
    O_post = open_space([x if not x.is_empty else EMPTY for x in near], g, delta_a)
    if not lip and vent_mm > 0:                        # (the vent goes on up through the slot body's own material)
        O_post = [as_section(shapely.union(o, vent)) if k >= lay["post"] else o for k, o in enumerate(O_post)]
    new_slot = []
    joined_slot = 0
    for k in range(n):
        a = slot_body[k]
        if a is not None and not a.is_empty and not O_post[k].is_empty:
            ob = shapely.clip_by_rect(O_post[k], *a.bounds)
            if not ob.is_empty:
                a = as_section(a.difference(ob))
        if not add[k].is_empty:
            if a is not None and not a.is_empty and a.intersection(add[k]).area > 1e-12:
                joined_slot += 1
            added += float(add[k].area) - (float(a.intersection(add[k]).area) if a is not None and not a.is_empty
                                           else 0.0)
            a = as_section(shapely.union(a, add[k])) if a is not None and not a.is_empty else add[k]
        new_slot.append(a if a is not None else EMPTY)
    if not joined_slot:
        res["why"] = "the ring cannot be tied to its body there"
        return res
    if not joined_post:
        res["why"] = "the post cannot be tied to its body there"
        return res
    res.update(ok=True, post=new_post, slot=new_slot, O_post=O_post, O_slot=O_slot, zone=zone,
               k_end=lay["end"] - 1, added_mm2=added, layers=lay)
    return res


# --------------------------------------------------------------------------- #
# v1.2 B1 — PRINTED APART, ASSEMBLED AFTER (tier 4)
# --------------------------------------------------------------------------- #
#: process rule: "a hook from below, similar to a dovetail, where you might have a hollow cavity, with a block
#: printing up through the gap … the bodies are printed on the same plate, but do need to be assembled onto each other
#: using that hook geometry"; 02:54: "If printed separately, just space it further in clearance, such that the body of
#: the part with the hook, is entirely separate from the body which it will hook into."
#: The shapes, tried in this order (`ASM_SHAPES`): a BAYONET (a post whose head flares out at θa ≥ θc, a corbel; the
#: other part's cavity open at the bottom — an entry over the head, then a side slot under a lip; assembled: lower it
#: over the head, slide it sideways until it stops: locked) and a DOVETAIL from below (a block with a wider head on a
#: neck; the other part's matching socket open at the bottom, its ceiling corbelled over the block; assembled: lower it
#: on: holds every way but lifts straight off upward — "hooked").  Sizes in printed lines (L) [ASSUMED] (ours).
ASM_SHAPES = ("bayonet", "dovetail")
ASM_POST_R_L = 1.0            # bayonet: the post's radius
ASM_ARM_W_L = 1.0             # bayonet: the arm that ties the post to its part on the substrate (width, height)
ASM_ARM_H_L = 1.0
ASM_HEAD_OVER_L = 1.0         # bayonet: the head reaches this far past the side slot's edge (the lip's hold)
ASM_TOP_L = 1.0               # bayonet: the head's top
ASM_WALL_L = 1.0              # the socket part's wall around its cavity
ASM_NECK_W_L = 1.0            # dovetail: the neck's width
ASM_DOVE_OVER_L = 0.5         # dovetail: the head's radius past the neck's slot
ASM_DOVE_MIN_H_L = 2.0        # dovetail: the block at least this tall
ASM_CEIL_OVER_L = 0.5         # dovetail: the socket's ceiling reaches this far over the block's top edge
ASM_PIN_R_L = 0.5             # v1.3 pin printed apart (tier 6): the pin's radius — Ø one line, ≥ one strut drop
#: the plate the parts are laid out on: a square of this side (mm) centred on the design [ASSUMED]: a glass slide is
#: 25 × 75 mm (`getattr(profile, "plate_mm", None)` overrides)
PLATE_MM = 25.0
#: the slide sweep is sampled every this share of the fit (the samples ⊕ the fit cover it) (ours)
ASM_SWEEP_STEP = 0.5
#: the layout search: this many directions, distance steps of max(g / 2, L), refined to L / 4 (ours)
LAYOUT_DIRECTIONS = 36

_AZ8 = ((0, "+x"), (45, "+x+y"), (90, "+y"), (135, "−x+y"), (180, "−x"), (225, "−x−y"), (270, "−y"), (315, "+x−y"))


def dir_words(vx: float, vy: float) -> str:
    """The nearest of 8 plain directions: "+x", "−x+y", …"""
    a = math.degrees(math.atan2(vy, vx)) % 360.0
    return min(_AZ8, key=lambda t: min(abs(a - t[0]), 360.0 - abs(a - t[0])))[1]


def joint_fit_mm(profile: Any) -> tuple[float, str]:
    """(fit clearance mm, how it was chosen): the preset's `joint_fit_um` (the joint coupon's fit row) when it has one,
    else one line width [ASSUMED] (process rule: the coupon's new fit row sets it)."""
    v = getattr(profile, "joint_fit_um", None)
    if v:
        return float(v) / 1000.0, f"{float(v):g} µm (the preset's joint fit)"
    L = float(profile.line_width_mm)
    return L, f"{L * 1000:.0f} µm = one line width [ASSUMED until the joint coupon's fit row is printed]"


def asm_sizes(f: float, L: float, h: float, delta_a: float, shape: str) -> dict:
    """The sizes (mm) and layer counts of an assembled joint (ours): post / neck radius, head radius, the slide, the
    radius the socket part needs around the joint centre, and the layers."""
    step = delta_a * WIDEN_FRACTION
    wall = ASM_WALL_L * L
    if shape == "bayonet":
        r_p = ASM_POST_R_L * L
        r_h = r_p + f + ASM_HEAD_OVER_L * L
        k_arm = max(1, int(math.ceil(ASM_ARM_H_L * L / h)))
        n_flare = int(math.ceil((r_h - r_p) / step))
        top = max(1, int(math.ceil(ASM_TOP_L * L / h)))
        return {"r_p": r_p, "r_h": r_h, "slide": r_h + f, "R": r_h + f + wall, "k_arm": k_arm, "n_flare": n_flare,
                "top": top, "k_end": k_arm + n_flare + top, "a_w": ASM_ARM_W_L * L}
    if shape == "pin":
        # v1.3 (tier 6): a vertical pin (a drop column) on an arm along the substrate; the other part's hole (the pin
        # ⊕ f) goes through it, its tunnel over the arm closes at θa — so the part needs this many layers around it
        r_p = ASM_PIN_R_L * L
        a_w = ASM_ARM_W_L * L
        k_arm = max(1, int(math.ceil(ASM_ARM_H_L * L / h)))
        n_tun = int(math.ceil((0.5 * a_w + f) / delta_a))
        return {"r_p": r_p, "r_h": r_p, "slide": 0.0, "R": r_p + f + wall, "k_arm": k_arm, "n_tun": n_tun,
                "k_end": k_arm + n_tun, "a_w": a_w}
    r_n = 0.5 * ASM_NECK_W_L * L
    r_h = r_n + f + ASM_DOVE_OVER_L * L
    n_ceil = int(math.ceil((f + ASM_CEIL_OVER_L * L) / delta_a))
    k_min = max(1, int(math.ceil(ASM_DOVE_MIN_H_L * L / h)))
    return {"r_n": r_n, "r_h": r_h, "slide": 0.0, "R": r_h + f + wall, "n_ceil": n_ceil, "k_min": k_min,
            "k_end": k_min + n_ceil}


def _link_dir(A: list, B: list, overlap) -> tuple[Optional[tuple], Optional[np.ndarray]]:
    """(a point at the link, the unit vector from B's side toward A's) — as `_hook` ties its post (ours)."""
    from shapely.ops import nearest_points
    pa, pb = _proj(A), _proj(B)
    if pa.is_empty or pb.is_empty:
        return None, None
    if overlap is not None and not overlap.is_empty:
        c = overlap.centroid if overlap.contains(overlap.centroid) else overlap.representative_point()
        cx, cy = float(c.x), float(c.y)
    else:
        qa, qb = nearest_points(pa, pb)
        cx, cy = 0.5 * (qa.x + qb.x), 0.5 * (qa.y + qb.y)
    v = None
    for reach in (0.25, 0.5, 1.0, 2.0):
        disk = shapely.Point(cx, cy).buffer(reach, quad_segs=QUAD)
        a_side, b_side = pa.intersection(disk), pb.intersection(disk)
        if overlap is not None and not overlap.is_empty:
            a_side, b_side = a_side.difference(overlap), b_side.difference(overlap)
        if a_side.is_empty or b_side.is_empty:
            continue
        u = np.array([a_side.centroid.x - b_side.centroid.x, a_side.centroid.y - b_side.centroid.y])
        if np.isfinite(u).all() and np.linalg.norm(u) > 1e-9:
            v = u / np.linalg.norm(u)
            break
    return (cx, cy), v


def _sweep(g, v: np.ndarray, length: float, step: float):
    """g ∪ g translated along v by every multiple of `step` up to `length` (the slide's swept area, sampled)."""
    import shapely.affinity as aff
    if g is None or g.is_empty or length <= 0:
        return g if g is not None else EMPTY
    m = max(1, int(math.ceil(length / max(step, 1e-9))))
    return shapely.union_all([g] + [aff.translate(g, v[0] * length * i / m, v[1] * length * i / m)
                                    for i in range(1, m + 1)])


def _translate_secs(secs: list, dx: float, dy: float) -> list:
    import shapely.affinity as aff
    if abs(dx) < 1e-15 and abs(dy) < 1e-15:
        return list(secs)
    return [aff.translate(s, dx, dy) if s is not None and not s.is_empty else EMPTY for s in secs]


def keel_cores(secs: list, mt: float, delta: float, noise_mm2: float = 0.0) -> tuple[list, int]:
    """(sections, cores added): under every edge narrower than the min trace `mt` that floats (nothing the slicer
    prints — the layer below opened by mt / 2 — within the step `delta` under it), a core one trace wide straight
    down to the material below or the substrate (v1.2 B1, ours).  A part printed apart prints on its own: a support
    that thins to a sliver at its bottom (`support_below`'s erosion under a bridge between two posts — the plate's
    keel under the pin of the synthetic hinge, 2.7 µm wide at its bottom) is widened by the slicer into a flat."""
    n = len(secs)
    out = list(secs)
    added = 0
    for k in range(1, n):
        s = out[k]
        if s is None or s.is_empty:
            continue
        op = s.buffer(-0.5 * mt, quad_segs=4).buffer(0.5 * mt, quad_segs=4)
        thin = s.difference(op) if not op.is_empty else s
        if thin.is_empty or thin.area <= noise_mm2:
            continue
        b = out[k - 1]
        bo = b.buffer(-0.5 * mt, quad_segs=4).buffer(0.5 * mt, quad_segs=4) if b is not None and not b.is_empty \
            else EMPTY
        fl = thin.difference(bo.buffer(delta, quad_segs=4)) if not bo.is_empty else thin
        for q in section_parts(as_section(fl)):
            if q.area <= noise_mm2 or q.length < 2.0 * mt:
                continue
            core = q.buffer(0.5 * mt, quad_segs=4)
            for j in range(k, -1, -1):
                below = out[j]
                if j < k and below is not None and not below.is_empty:
                    bj = below.buffer(-0.5 * mt, quad_segs=4).buffer(0.5 * mt, quad_segs=4)
                    if not bj.is_empty and core.difference(bj.buffer(delta, quad_segs=4)).area <= noise_mm2:
                        break                          # it stands on what is printed there
                out[j] = as_section(shapely.union(below, core)) if below is not None and not below.is_empty \
                    else as_section(core)
            added += 1
    return out, added


def way_on_cut(post_body: list, slot_body: list, f: float, h: float, *, v=None, s_len: float = 0.0,
               stp: Optional[float] = None, cancel=None) -> tuple[list, list]:
    """"A gives way to B's way on" (v1.2 B1, lifted out of `_assemble` for the slotted loop of v1.7 work-package): B lowered
    from above — at −``s_len``·v, then slid to its place, when ``s_len`` > 0 — and A loses everything within the fit
    ``f`` of B at or below each height, anywhere along the slide (cumulative upward: what A keeps narrows upward, so no
    new underside), and ``f`` below B's undersides too (B's layers up to ⌈f / h⌉ above count).  Returns (A's layers
    after the cut, the region cut on each layer — B's way on ⊕ f)."""
    n = len(post_body)
    stp = float(stp) if stp else ASM_SWEEP_STEP * f
    fo = _outer(f)
    m_v = int(math.ceil(f / h))
    accs, acc = [], EMPTY
    for k in range(n):
        poll()  # a stop point per unit: the user's stop only
        if k % 32 == 0:
            _cancelled(cancel, "articulate_chevron")
        b = slot_body[k]
        if b is not None and not b.is_empty:
            sw = _sweep(b, -np.asarray(v), s_len, stp) if s_len > 0 else b
            acc = as_section(shapely.union(acc, sw)) if not acc.is_empty else as_section(sw)
            acc = as_section(shapely.simplify(acc, 0.05 * f, preserve_topology=True))
        accs.append(acc)
    # (the slide is sampled every ASM_SWEEP_STEP·f: + half a step keeps the fit exact between the samples)
    trim = [accs[min(n - 1, k + m_v)].buffer(fo + 0.5 * stp + 0.05 * f, quad_segs=QUAD)
            if not accs[min(n - 1, k + m_v)].is_empty else EMPTY for k in range(n)]
    A1 = []
    for k in range(n):
        x = post_body[k]
        if x is not None and not x.is_empty and not trim[k].is_empty and x.intersects(trim[k]):
            x = as_section(x.difference(trim[k]))
        A1.append(x if x is not None and not x.is_empty else EMPTY)
    return A1, trim


def _assemble(post_body: list, slot_body: list, overlap, f: float, delta_a: float, h: float, L: float, shape: str,
              *, avoid: Optional[list] = None, cancel=None, check_hold: bool = True, dry: bool = False,
              min_trace: Optional[float] = None, step_mm: Optional[float] = None) -> dict:
    """v1.2 B1 — one PRINTED-APART, ASSEMBLED joint, designed in the assembled pose (module section above).  The POST
    part (A) stays; the SLOT part (B, the one that goes on top) is lowered onto it — the bayonet first lowered `slide`
    away from A's side, then slid toward it until it stops — and printed elsewhere on the plate (the caller's layout).
    * A's own material that B would meet on its way (everything of A within the fit f of B lowered from above and
      along the slide) gives way — B's way on is clear; what A loses is reported;
    * A gets the joint's parts at the centre c (a point of B with room for the joint and its wall, nearest A's side):
      bayonet: a post on an arm along the substrate, its head flaring out at θa (a corbel); dovetail: a block with a
      head wider than its neck, the neck reaching A;
    * B gets the cavity: every place A's parts pass through on the way on, ⊕ f, closing above at θa (`open_space`: a
      ceiling corbelled at θa ≥ θc + 2°, so B prints on its own);
    * the hold check on the assembled pose: the bayonet must be locked, the dovetail hooked with B lifting off upward.
    Returns {"ok", "why", "A", "B" (the two parts' sections, assembled pose), "parts" (A's joint parts), "O" (B's
    cavity), "excl_A" / "excl_B" (where the stand pass may not grow either part: the other's way on ⊕ f; not with
    ``dry``), "c", "v", "slide_mm", "sizes", "level", "lifts", "free", "added_mm3", "removed_mm3" (A's own material
    that gave way), "cavity_mm3"} (ours)."""
    import shapely.affinity as aff
    from shapely.ops import nearest_points
    n = len(post_body)
    res = {"ok": False, "why": "", "A": None, "B": None, "parts": None, "O": None, "excl_A": None, "excl_B": None,
           "c": None, "v": None, "slide_mm": 0.0, "shape": shape, "sizes": None, "level": None, "lifts": None,
           "free": [], "added_mm3": 0.0, "removed_mm3": 0.0, "k_end": None}
    sz = asm_sizes(f, L, h, delta_a, shape)
    res["sizes"] = sz
    words = {"bayonet": "a bayonet", "pin": "a pin"}.get(shape, "a dovetail")
    c0, v = _link_dir(post_body, slot_body, overlap)
    if v is None:
        res["why"] = f"{words}: no side to tie the joint to"
        return res
    res["v"] = (float(v[0]), float(v[1]))
    s_len = float(sz["slide"])
    stp = ASM_SWEEP_STEP * f
    E = lambda x: x is None or x.is_empty                                    # noqa: E731
    pa, pb = _proj(post_body), _proj(slot_body)

    def near(secs, proj_other, m):                     # a body's layers near the other's top view (bounds ⊕ m)
        x0, y0, x1, y1 = proj_other.bounds
        return [as_section(shapely.clip_by_rect(x, x0 - m, y0 - m, x1 + m, y1 + m)) if not E(x) else EMPTY
                for x in secs]
    # 2. the joint centre: inside B with room for the joint and its wall on every layer it needs, nearest A
    K = int(sz["k_end"])
    if K > n:
        res["why"] = f"{words} needs {K * h * 1000:,.0f} µm of height, the part is {n * h * 1000:,.0f} µm tall"
        res["need_layers"] = K
        return res
    reach = 4.0 * sz["R"] + s_len + 8.0 * L
    bx = (c0[0] - reach, c0[1] - reach, c0[0] + reach, c0[1] + reach)
    pref, cur = [], None                               # B's material near the link on EVERY layer 0 … k
    for k in range(K if shape in ("bayonet", "pin") else n):
        x = as_section(shapely.clip_by_rect(slot_body[k], *bx)) if not E(slot_body[k]) else EMPTY
        cur = x if cur is None else (as_section(cur.intersection(x)) if not cur.is_empty and not x.is_empty
                                     else EMPTY)
        pref.append(cur)
        if cur.is_empty:
            break
    pref += [EMPTY] * (n - len(pref))
    R = float(sz["R"])
    region, k_end = None, None                         # where the centre may go (B's room), before anything of A
    if shape in ("bayonet", "pin"):
        core = pref[K - 1]
        er = core.buffer(-R, quad_segs=QUAD) if not core.is_empty else EMPTY
        if not er.is_empty:
            cand = er.intersection(aff.translate(er, -v[0] * s_len, -v[1] * s_len)).intersection(
                aff.translate(er, -0.5 * v[0] * s_len, -0.5 * v[1] * s_len)) if s_len > 0 else er
            if not cand.is_empty:
                region = cand
        if region is None:
            res["why"] = (f"{words} does not fit: it needs room {(2 * R + s_len) * 1000:,.0f} × {2 * R * 1000:,.0f} µm "
                          f"wide and {K * h * 1000:,.0f} µm tall in the part that goes on top"
                          if s_len > 0 else
                          f"{words} does not fit: it needs room {2 * R * 1000:,.0f} µm wide and {K * h * 1000:,.0f} µm "
                          "tall in the part that goes on top")
            res["need_um"] = (2 * R + s_len) * 1000.0
            return res
        k_end = K
    else:
        # the tallest block whose socket still closes over it inside B (its ceiling reaches ASM_CEIL_OVER_L line over
        # the block's top edge): K_need = k_t + n_ceil layers of B around the centre
        k_top = len([x for x in pref if not x.is_empty])
        kk = k_top
        while kk >= K:
            core = pref[kk - 1]
            er = core.buffer(-R, quad_segs=QUAD) if not core.is_empty else EMPTY
            if not er.is_empty:
                region, k_end = er, kk - int(sz["n_ceil"])
                break
            kk -= max(1, k_top // 12)
        if region is None or k_end is None or k_end < int(sz["k_min"]):
            res["why"] = (f"{words} does not fit: it needs room {2 * R * 1000:,.0f} µm wide and {K * h * 1000:,.0f} µm "
                          "tall in the part that goes on top")
            res["need_layers"] = K
            return res
    if min_trace and step_mm and not dry:
        # the part printed apart stands as the slicer sees it: a one-trace core under every sub-trace edge of its
        # supports near A (where A gives way to it; elsewhere the optimizer's repair may still add one)
        # (a box around the link, not the whole of A: on the manta the whole wing's box cost 211 s of G5)
        m = 2.0 * R + s_len + 4.0 * L
        x0, y0, x1, y1 = c0[0], c0[1], c0[0], c0[1]
        near_b = [as_section(shapely.clip_by_rect(x, x0 - m, y0 - m, x1 + m, y1 + m)) if not E(x) else EMPTY
                  for x in slot_body]
        cored, nk = keel_cores(near_b, float(min_trace), float(step_mm), (0.25 * float(min_trace)) ** 2)
        if nk:
            slot_body = [as_section(shapely.union(x, cr)) if not cr.is_empty and not E(x) else
                         (cr if not cr.is_empty else (x if not E(x) else EMPTY)) for x, cr in zip(slot_body, cored)]
            res["keel_cores"] = nk
    # 3. (only once the joint fits B) A gives way to B's way on: B lowered from above at −slide·v, then slid to its
    #    place — everything of A within f
    #    of B at or below that height, anywhere along the slide (cumulative upward: what A keeps narrows upward, so no
    #    new underside)
    #    — and f below B's undersides too (the fit on every side: B's layers up to ⌈f / h⌉ above count)
    m_v = int(math.ceil(f / h))
    A1, _trim = way_on_cut(post_body, near(slot_body, pa, s_len + 3.0 * f + 1e-3), f, h, v=v, s_len=s_len, stp=stp,
                           cancel=cancel)
    k_arm = int(sz.get("k_arm", 1))
    a_low = None
    for k in range(min(n, max(1, k_arm))):
        x = as_section(shapely.clip_by_rect(A1[k], *bx)) if not A1[k].is_empty else EMPTY
        a_low = x if a_low is None else (as_section(a_low.intersection(x)) if not a_low.is_empty and not x.is_empty
                                         else EMPTY)
    if a_low is None or a_low.is_empty:
        res["why"] = f"{words}: the post's part keeps no material on the substrate near the link"
        return res
    c = nearest_points(region, a_low)[0]
    cx, cy = float(c.x), float(c.y)
    res["c"] = (cx, cy)
    if shape == "pin":
        # v1.3: the pin stands as tall as the part that goes on top is there, + one layer (user/process brief: "as tall as
        # the other body's thickness at the joint + one layer")
        disc_r = shapely.Point(cx, cy).buffer(R, quad_segs=QUAD)
        k_top = max((k for k in range(n) if not E(slot_body[k]) and slot_body[k].intersects(disc_r)), default=K - 1)
        k_end = min(n, max(K, k_top + 2))
    res["k_end"] = k_end - 1
    # 3. A's joint parts, tied to what A keeps on the substrate along +v
    tie_w = sz["a_w"] if shape in ("bayonet", "pin") else 2.0 * sz["r_n"]
    s, tie = 0.0, None
    while s <= reach:
        tip = (cx + s * v[0], cy + s * v[1])
        if a_low.contains(shapely.Point(tip).buffer(0.5 * tie_w, quad_segs=4)):
            tie = shapely.LineString([(cx, cy), (cx + (s + L) * v[0], cy + (s + L) * v[1])]).buffer(
                0.5 * tie_w, cap_style="flat", quad_segs=QUAD)
            break
        s += 0.25 * L
    if tie is None:
        res["why"] = f"{words}: the post's part has no material on the substrate within reach to tie the joint to"
        return res
    parts = []
    step = delta_a * WIDEN_FRACTION
    for k in range(n):
        gg = []
        if shape == "bayonet":
            if k < k_arm:
                gg += [tie, shapely.Point(cx, cy).buffer(sz["r_p"], quad_segs=QUAD)]
            elif k < k_end:
                r = min(sz["r_h"], sz["r_p"] + (k - k_arm + 1) * step)
                gg.append(shapely.Point(cx, cy).buffer(r, quad_segs=QUAD))
        elif shape == "pin":                           # v1.3: a vertical drop column on its arm
            if k < k_arm:
                gg += [tie, shapely.Point(cx, cy).buffer(sz["r_p"], quad_segs=QUAD)]
            elif k < k_end:
                gg.append(shapely.Point(cx, cy).buffer(sz["r_p"], quad_segs=QUAD))
        elif k < k_end:
            gg += [tie, shapely.Point(cx, cy).buffer(sz["r_h"], quad_segs=QUAD)]
        parts.append(as_section(shapely.union_all(gg)) if gg else EMPTY)
    if avoid is not None:
        for k in range(n):
            if not parts[k].is_empty and k < len(avoid) and not avoid[k].is_empty and parts[k].intersects(avoid[k]) \
                    and parts[k].intersection(avoid[k]).area > 1e-12:
                res["why"] = f"{words} would come within the print gap of another part (layer {k})"
                return res
    # 4. B's cavity: where A's parts pass on the way on (B's frame: from +slide·v to 0 at their own height; lowered from
    #    above at +slide·v: every part at or above the layer), ⊕ f, closing above at θa
    suffix, acc = [EMPTY] * n, EMPTY
    for k in range(n - 1, -1, -1):
        if not parts[k].is_empty:
            acc = as_section(shapely.union(acc, parts[k])) if not acc.is_empty else parts[k]
        suffix[k] = acc
    base = []
    for k in range(n):
        gg = []
        if not parts[k].is_empty:
            gg.append(_sweep(parts[k], v, s_len, stp) if s_len > 0 else parts[k])
        if not suffix[k].is_empty:
            gg.append(aff.translate(suffix[k], v[0] * s_len, v[1] * s_len) if s_len > 0 else suffix[k])
        base.append(as_section(shapely.union_all(gg)) if gg else EMPTY)
    O = open_space(base, f, delta_a)
    B1 = []
    for k in range(n):
        x = slot_body[k]
        if not E(x) and not O[k].is_empty and x.intersects(O[k]):
            x = as_section(x.difference(shapely.clip_by_rect(O[k], *x.bounds)))
        B1.append(x if not E(x) else EMPTY)
    A2 = [as_section(shapely.union(A1[k], parts[k])) if not parts[k].is_empty else A1[k] for k in range(n)]
    from .skeleton import section_bodies as _sb
    if len(_sb(B1)) > len(_sb([x if not E(x) else EMPTY for x in slot_body])):
        res["why"] = f"{words}: its cavity would cut the other part in two near the link"
        return res
    vol = lambda ss: sum(float(x.area) for x in ss if not E(x)) * h          # noqa: E731
    res.update(A=A2, B=B1, parts=parts, O=O, slide_mm=s_len, added_mm3=max(0.0, vol(A2) - vol(A1)),
               removed_mm3=max(0.0, vol(post_body) - vol(A1)), cavity_mm3=max(0.0, vol(slot_body) - vol(B1)))
    if check_hold:
        from .hold import default_pitch_mm, free_words, hold_check
        m = 3.0 * sz["R"] + s_len + 4.0 * L
        jb = (cx - m, cy - m, cx + m, cy + m)
        k_hi = min(n, k_end + int(math.ceil(2.0 * sz["R"] / delta_a)) + 1)      # the joint and its ceiling
        if shape == "pin":                             # (the pin goes through: the part's whole height there)
            k_hi = n
        ca = [as_section(shapely.clip_by_rect(x, *jb)) if not x.is_empty else EMPTY for x in A2[:k_hi]]
        cb = [as_section(shapely.clip_by_rect(x, *jb)) if not x.is_empty else EMPTY for x in B1[:k_hi]]
        pitch = max(default_pitch_mm(jb), f / 6.0)
        rec = hold_check([ca, cb], h, pairs=[(1, 0)], pitch_mm=pitch, cancel=cancel).pairs[(1, 0)]   # B's ways off A
        res.update(level=rec["level"], lifts=rec.get("lifts"), free=list(rec["free"]))
        good = rec["level"] == "locked" if shape == "bayonet" else (
            rec["level"] == "locked" or (rec["level"] == "hooked" and rec.get("lifts") == "up"))
        if not good:
            res["why"] = f"{words}: assembled, the part that goes on top {free_words(rec['free'])}"
            return res
    if dry:
        res["ok"] = True
        return res
    # 5. where the stand pass may not grow either part (the other's way on, ⊕ f; each in its own assembled frame)
    fe = f * (1.0 - 1e-3)
    Bn1 = near(B1, pa, s_len + 3.0 * f + 1e-3)
    An2 = near(A2, pb, s_len + 3.0 * f + 1e-3)
    exA, exB, accB, accBs = [], [], EMPTY, []
    for k in range(n):
        if not Bn1[k].is_empty:
            low = aff.translate(Bn1[k], -v[0] * s_len, -v[1] * s_len) if s_len > 0 else Bn1[k]
            accB = as_section(shapely.union(accB, low)) if not accB.is_empty else as_section(low)
            accB = as_section(shapely.simplify(accB, 0.02 * f, preserve_topology=True))
        accBs.append(accB)
    from .lowpoly import _WindowUnion
    swB = [(_sweep(x, -v, s_len, stp) if s_len > 0 else x) if not x.is_empty else EMPTY for x in Bn1]
    winB = _WindowUnion(swB, m_v + 1)
    for k in range(n):
        ku = min(n - 1, k + m_v)
        here = winB.union(k, ku)
        gg = [x for x in (accBs[ku], here) if x is not None and not x.is_empty]
        e = as_section(shapely.union_all(gg).buffer(fe, quad_segs=QUAD)) if gg else EMPTY
        exA.append(as_section(e.difference(parts[k])) if not e.is_empty and not parts[k].is_empty else e)
        gb = [O[k]] if not O[k].is_empty else []
        if not An2[k].is_empty:
            gb.append((_sweep(An2[k], v, s_len, stp) if s_len > 0 else An2[k]).buffer(fe, quad_segs=QUAD))
        exB.append(as_section(shapely.union_all(gb)) if gb else EMPTY)
    res.update(excl_A=exA, excl_B=exB)
    res["ok"] = True
    return res


def assemble_steps(shape: str, moved: str, onto: str, v: tuple, slide_mm: float, offset: tuple) -> list[str]:
    """The assembly in plain words (v1.2 B1): ["move part 4 back to part 3 (it prints 2.4 mm toward +x)", "lower part 4
    onto part 3, the round opening over its post", "slide part 4 toward +x about 220 µm, until it stops"]."""
    d = math.hypot(offset[0], offset[1])
    out = []
    if d > 0:
        out.append(f"take part {moved} from where it prints ({d:.1f} mm toward {dir_words(*offset)} of its place) to "
                   f"part {onto}")
    if shape == "bayonet":
        out.append(f"lower part {moved} onto part {onto}, its round opening over part {onto}'s post, "
                   f"{slide_mm * 1000:,.0f} µm short of its place toward {dir_words(-v[0], -v[1])}")
        out.append(f"slide part {moved} toward {dir_words(v[0], v[1])} until it stops (about "
                   f"{slide_mm * 1000:,.0f} µm)")
    elif shape == "pin":                               # v1.3 tier 6
        out.append(f"set part {moved} on part {onto}'s pin, straight down, until it rests on the pin's arm")
    else:
        out.append(f"lower part {moved} straight down onto part {onto}, its socket over part {onto}'s block, until it "
                   "stops")
    return out


def _unit_offsets(nbod: int, joint_info: list, vols: Optional[list] = None) -> tuple[list, dict]:
    """(units: body ids that print together — joined by a print-in-place joint (v1.3: a pin hinge in place too) —,
    {unit index: True} for the units that must move: the ones holding the slot part of an assembled link; v1.3: for
    every loose link laid apart whose two parts are not apart yet, the smaller unit (by `vols`))."""
    parent = list(range(nbod))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for j in joint_info:
        if j["style"] in ("assemble", "loose"):
            continue
        if j.get("tier") in (1, 2, 3) or (j["style"] == "pin" and j.get("pin_ok")):
            ra, rb = find(j["arch"]), find(j["tongue"])
            if ra != rb:
                parent[ra] = rb
    groups: dict = {}
    for b in range(nbod):
        groups.setdefault(find(b), []).append(b)
    units = sorted(groups.values(), key=min)
    of = {b: i for i, u in enumerate(units) for b in u}
    move = {}
    for j in joint_info:
        if j["style"] == "assemble" and j.get("asm_ok"):
            move[of[j["slot"]]] = True
    for j in joint_info:                               # v1.3: loose parts laid apart
        if j["style"] != "loose" or not j.get("apart") or not j.get("loose_ok", True):
            continue
        ua, ub = of[j["arch"]], of[j["tongue"]]
        if ua == ub or ua in move or ub in move:
            continue
        va = sum((vols or [0.0] * nbod)[b] for b in units[ua])
        vb = sum((vols or [0.0] * nbod)[b] for b in units[ub])
        move[ub if vb <= va else ua] = True
    return units, move


def printed_layout(bodies: list, units: list, move: dict, g: float, L: float, plate_mm: float = PLATE_MM,
                   cancel=None) -> dict:
    """v1.2 B1 (maintainer 02:54: "space it further in clearance, such that the body of the part with the hook, is entirely
    separate"): each unit that must move goes to the nearest free spot on the plate — its top view ≥ g from every other
    part's (so ≥ g on every layer), inside the plate (a square of `plate_mm` centred on the design) — orientation kept,
    no rotation.  The biggest unit is placed first.  Returns {unit index: (dx, dy)} (a unit that finds no spot: None)."""
    projs = [_proj(b) for b in bodies]
    up = [as_section(shapely.union_all([projs[b] for b in u if not projs[b].is_empty])) for u in units]
    up = [shapely.simplify(x, 0.25 * L, preserve_topology=True) if not x.is_empty else x for x in up]
    allb = shapely.union_all([x for x in up if not x.is_empty])
    x0, y0, x1, y1 = allb.bounds
    cxm, cym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half = 0.5 * float(plate_mm)
    plate = shapely.box(cxm - half, cym - half, cxm + half, cym + half)
    placed = [up[i] for i in range(len(units)) if i not in move]
    out: dict = {}
    import shapely.affinity as aff
    order = sorted(move, key=lambda i: -float(up[i].area))
    step = max(0.5 * g, L)
    for i in order:
        _cancelled(cancel, "articulate_chevron")
        U = up[i]
        others = shapely.union_all(placed) if placed else EMPTY
        bar = others.buffer(_outer(g) + L, quad_segs=QUAD) if not others.is_empty else EMPTY
        if not bar.is_empty:                           # (v1.3: ≥ g + one line width; simplified by ≤ L/4: ≥ g + 3L/4)
            bar = shapely.simplify(bar, 0.25 * L, preserve_topology=True)
            shapely.prepare(bar)
        shapely.prepare(plate)

        def clear(t: float, th: float) -> bool:
            V = aff.translate(U, t * math.cos(th), t * math.sin(th))
            return plate.contains(V) and (bar.is_empty or not V.intersects(bar))
        best = None
        tmax = 2.0 * half
        for di in range(LAYOUT_DIRECTIONS):
            th = 2.0 * math.pi * di / LAYOUT_DIRECTIONS
            t = step
            while t <= tmax and (best is None or t < best[0]):
                if clear(t, th):
                    lo, hi = t - step, t                       # refine: the nearest clear distance on this ray
                    for _ in range(6):
                        mid = 0.5 * (lo + hi)
                        if clear(mid, th):
                            hi = mid
                        else:
                            lo = mid
                    if best is None or hi < best[0]:
                        best = (hi, th)
                    break
                t += step
        if best is None:
            out[i] = None
            continue
        dx, dy = best[0] * math.cos(best[1]), best[0] * math.sin(best[1])
        out[i] = (dx, dy)
        placed.append(aff.translate(U, dx, dy))
    return out


# --------------------------------------------------------------------------------------------------------------------- #
# v1.7 work-package (process rule: each part in its own pose): a part that prints apart from the parts it links to,
# with no pin, is assembled by hand anyway — it may print in whichever of its stable ways up adds the least support,
# as long as that support never fills the room a linked part takes as assembled (its joint stays usable).  The model as
# a whole is never turned; a turned part says so in its link lines (B-13).  Every number here is ours.
# --------------------------------------------------------------------------------------------------------------------- #
#: a part is printed turned only when that adds at least this share less support than printing it as modelled — a
#: turn the user must undo by hand is not worth a saving within the meshing's own noise (ours; process rule: these
#: assumptions seem fine)
POSE_GAIN_MIN = 0.1
#: of a part's ways up (`orient.candidate_poses`), the best this many by the cheap score are supported for real — a cost
#: cap (each costs one `support_below` of the part, 1–4 s on a 150-layer ring), not a physical value (ours; maintainer
#: 2026-11-16: these assumptions seem fine).
#: v1.7 work-package: the poses in which the part lies flat are tried first, up to this many; the others, up to this many
#: again, only when none of those is usable
POSE_CONFIRM_MAX = 3
#: v1.7 work-package (process rule, a ring that can lie flat: "it should be flat"): a part LIES FLAT in a way up
#: when its height there is at most its least thickness (the smallest width of its convex hull, across any direction)
#: × (1 + this) + one layer — a share for the faceting of the part's mesh and its hull; a ring tilted 20° off flat is
#: ≈ 2.6× its least thickness (SYNTH_v160_chain3's end rings, ours) (ours; process rule: these assumptions seem fine)
FLAT_TOL_SHARE = 0.1


def least_thickness_mm(secs: list, h: float) -> Optional[float]:
    """The smallest width of a part's convex hull across any direction (mm) — its thickness lying flat — from its
    layer sections (each layer's convex hull at the layer's bottom and top).  None for an empty part."""
    from scipy.spatial import ConvexHull
    pts = []
    for k, s in enumerate(secs):
        if s is None or s.is_empty:
            continue
        hull = s.convex_hull
        xy = np.asarray(hull.exterior.coords if hull.geom_type == "Polygon" else hull.coords, dtype=float)[:, :2]
        for z in (k * h, (k + 1) * h):
            pts.append(np.column_stack([xy, np.full(len(xy), z)]))
    if not pts:
        return None
    P = np.unique(np.round(np.vstack(pts), 7), axis=0)
    try:
        ch = ConvexHull(P)
    except Exception:                                  # (a flat or degenerate part: its height is its thickness)
        return float(P[:, 2].max() - P[:, 2].min())
    N = ch.equations[:, :3]
    proj = P[ch.vertices] @ N.T
    return float((proj.max(axis=0) - proj.min(axis=0)).min())


def lies_flat(height_mm: float, thin_mm: Optional[float], h: float) -> bool:
    """A way up in which the part is at most its least thickness tall (`FLAT_TOL_SHARE`, one layer)."""
    return thin_mm is not None and float(height_mm) <= float(thin_mm) * (1.0 + FLAT_TOL_SHARE) + float(h) + 1e-9


def _part_mesh(secs: list, stack: SectionStack, profile: Any):
    """One part's sections as a closed mesh (`stack.stack_to_mesh`), in the design's own frame."""
    from .stack import stack_to_mesh
    sub = SectionStack(sections=list(secs), z_mm=list(stack.z_mm), layer_height_mm=float(stack.layer_height_mm),
                       name="part", pillars=[], meta=dict(stack.meta))
    return stack_to_mesh(sub, profile=profile)


def _cut_turned(mesh, lo: float, n: int, h: float, shift: tuple) -> list:
    """The turned mesh cut at the stack's planes counted from its lowest point (z = lo + (k + ½) h), moved by
    ``shift`` in XY."""
    from ..slicer.slice import section_polygons
    from .stack import _from_parts
    zs = lo + (np.arange(n) + 0.5) * h
    secs = section_polygons(mesh, zs, min_trace_mm=0.0)
    out = [as_section(_from_parts(kept)) for kept, _ in secs]
    return _translate_secs(out, *shift) if shift != (0.0, 0.0) else out


def part_pose(b: int, raw: list, linked: list, stack: SectionStack, profile: Any, g: float, noise_mm2: float,
              cancel=None) -> dict:
    """The way up part ``b`` prints in when it prints apart (module note above).  ``raw``: every part's sections as
    modelled; ``linked``: the parts it links to.  Returns {"pose": Pose or None (as modelled), "secs_raw", "secs" (the
    part turned and supported, on the plate, centred where it is modelled), "added_mm3", "kept_mm3" (the support as
    modelled), "layers", "height_um", "flat" (it lies flat as it prints), "thin_um" (its least thickness), "tried":
    [plain words per way up tried]}; "pose" None keeps the part as it is.

    v1.7 work-package (process rule, "it should be flat"): among the usable ways up, one in which the part lies flat
    (`lies_flat`) is taken ahead of least support; least support decides among the flat ones (as modelled among them,
    when it lies flat as modelled: then a turn must save `POSE_GAIN_MIN`), and among the others only when no flat way up
    is usable (as in work-package).  A way up is usable when it is no taller than the model and its support never takes a
    linked part's place."""
    from ..orient import candidate_poses, score_poses
    n = len(raw[b])
    h = float(stack.layer_height_mm)
    sup0, _ = support_below(raw[b], profile, cancel=cancel, printed_holes=False)
    kept = max(0.0, (_vol(sup0) - _vol(raw[b])) * h)
    ks = [k for k, s in enumerate(raw[b]) if s is not None and not s.is_empty]
    thin = least_thickness_mm(raw[b], h)
    flat0 = bool(ks) and lies_flat((ks[-1] + 1 - ks[0]) * h, thin, h)
    out = {"pose": None, "kept_mm3": kept, "added_mm3": kept, "tried": [], "secs": None, "secs_raw": None,
           "flat": flat0, "thin_um": None if thin is None else round(thin * 1000.0, 1)}
    if kept <= 0.0 and flat0:
        return out
    try:
        m = _part_mesh(raw[b], stack, profile)
    except Exception as exc:                           # pragma: no cover - a mesh that cannot be built keeps the pose
        out["tried"].append(f"its mesh could not be built ({exc.__class__.__name__})")
        return out
    if not len(m.faces):
        return out
    poses, _notes = candidate_poses(m)
    scores = [sc for sc in score_poses(m, profile, 1.0, poses) if not sc.pose.is_as_loaded()]
    scores.sort(key=lambda sc: sc.key())
    flat_sc = [sc for sc in scores if lies_flat(sc.height_um / 1000.0, thin, h)]
    other_sc = [sc for sc in scores if sc not in flat_sc]
    p0 = _proj(raw[b])
    c0 = (0.5 * (p0.bounds[0] + p0.bounds[2]), 0.5 * (p0.bounds[1] + p0.bounds[3]))
    others = {}

    def confirm(group: list, flat: bool) -> Optional[tuple]:
        """The usable way up of ``group`` (cheap order, at most POSE_CONFIRM_MAX supported) that adds least support."""
        best = None
        n_tried = 0
        for sc in group:
            if n_tried >= POSE_CONFIRM_MAX:
                break
            _cancelled(cancel, "articulate_chevron")
            pose = sc.pose
            mt = pose.apply(m)
            lo, hi = (float(v) for v in mt.bounds[:, 2])
            nl = int(math.ceil((hi - lo) / h - 0.5 - 1e-9))
            if nl > n:                                 # (the model's own height is never exceeded)
                out["tried"].append(f"{pose.short()}: {nl} layers, taller than the model")
                continue
            n_tried += 1
            bx = mt.bounds
            shift = (c0[0] - 0.5 * float(bx[0, 0] + bx[1, 0]), c0[1] - 0.5 * float(bx[0, 1] + bx[1, 1]))
            tr = _cut_turned(mt, lo, n, h, shift)
            sup, _ = support_below(tr, profile, cancel=cancel, printed_holes=False)
            add = max(0.0, (_vol(sup) - _vol(tr)) * h)
            # the joint stays usable: what the support adds never comes within the gap of a linked part, both turned
            # alike and laid where they are assembled
            clash = None
            for o in linked:
                if o not in others:
                    try:
                        others[o] = _part_mesh(raw[o], stack, profile)
                    except Exception:                  # pragma: no cover
                        others[o] = None
                if others[o] is None or not len(others[o].faces):
                    continue
                ot = _cut_turned(pose.apply(others[o]), lo, n, h, shift)
                # (the support never takes the linked part's own place as modelled — more than the slicer's noise — so
                #  the part still fits where the design puts it; a loose link's parts are free to move apart from
                #  there.  [ASSUMED] (ours): the design's own gap is not kept — chain3's rings are 13.5 µm apart as
                #  modelled, and a ring laid flat has support within 10 µm of the next ring on its first layers, none in
                #  its place)
                reach = 1e-4
                for k in range(n):
                    if sup[k].is_empty or ot[k].is_empty:
                        continue
                    extra = sup[k].difference(tr[k]) if not tr[k].is_empty else sup[k]
                    if extra.is_empty:
                        continue
                    hit = extra.intersection(ot[k].buffer(reach, quad_segs=QUAD))
                    if not hit.is_empty and hit.area > noise_mm2:
                        clash = (o, k)
                        break
                if clash is not None:
                    break
            flat_w = " (lies flat)" if flat else ""
            if clash is not None:
                out["tried"].append(f"{pose.short()}{flat_w}: its support would take the place of part {clash[0] + 1} "
                                    f"as modelled (layer {clash[1]})")
                continue
            out["tried"].append(f"{pose.short()}{flat_w}: +{add * 1e9:,.0f} µm³ of support (as modelled "
                                f"+{kept * 1e9:,.0f}); {nl} layers")
            if best is None or add < best[0]:
                best = (add, pose, tr, sup, nl, lo, shift)
        return best

    best = confirm(flat_sc, True)
    if best is not None and (not flat0 or best[0] < kept * (1.0 - POSE_GAIN_MIN)):
        take = True                                    # a flat way up: ahead of least support (as modelled not flat)
    elif best is None and not flat0 and kept > 0.0:
        best = confirm(other_sc, False)                # no flat way up is usable: least support, as in work-package
        take = best is not None and best[0] < kept * (1.0 - POSE_GAIN_MIN)
    else:
        take = False
    if take:
        add, pose, tr, sup, nl, lo, shift = best
        out.update(pose=pose, secs_raw=tr, secs=sup, added_mm3=add, layers=nl, height_um=round(nl * h * 1000.0, 1),
                   flat=lies_flat(nl * h, thin, h), lo_mm=lo, shift_mm=shift)   # (v1.7 work-package: the frame it was cut in)
    return out


def turned_back(secs: list, rec: dict, stack: SectionStack, profile: Any) -> list:
    """v1.7 work-package: sections of a part as it prints in `part_pose`'s way up (``rec``; e.g. its ``secs``, supports
    included) turned back as modelled — where the part sits once assembled, with what it printed with.  A part that
    is not turned comes back as it is."""
    if rec.get("pose") is None or rec.get("lo_mm") is None:
        return list(secs)
    from ..slicer.slice import section_polygons
    from .stack import _from_parts
    h = float(stack.layer_height_mm)
    z = np.asarray(stack.z_mm, dtype=float)
    m = _part_mesh(secs, stack, profile)
    if not len(m.faces):
        return [EMPTY] * len(secs)
    sx, sy = rec["shift_mm"]
    # (the mesh's layer k lies round stack.z_mm[k]; as it printed, layer k was cut at lo + (k + ½) h)
    m.apply_translation([-float(sx), -float(sy), float(rec["lo_mm"]) + 0.5 * h - float(z[0])])
    m.apply_transform(rec["pose"].matrix().T)          # (a turn about the origin: its inverse is its transpose)
    out = section_polygons(m, z, min_trace_mm=0.0)
    return [as_section(_from_parts(kept)) for kept, _ in out]


def pose_record(b: int, rec: dict) -> dict:
    """What the report keeps of a turned part (optimize_summary.json, the app)."""
    p = rec["pose"]
    d = p.as_dict()
    d.pop("matrix", None)
    return {"part": b + 1, "pose": d, "text": p.text(), "height_um": rec.get("height_um"),
            "added_mm3": round(float(rec["added_mm3"]), 9), "added_as_modelled_mm3": round(float(rec["kept_mm3"]), 9),
            "flat": bool(rec.get("flat")), "thin_um": rec.get("thin_um"),      # v1.7 work-package
            "tried": list(rec.get("tried") or [])}


def pose_words(b: int, rec: dict) -> str:
    """B-13, stated: "part 2 prints turned 90° about X (+Y side down), 54 µm tall; turn it back to put it on"."""
    if rec.get("flat"):                                # v1.7 work-package (process rule: "it should be flat")
        return (f"part {b + 1} prints {rec['pose'].text()}, lying flat, {float(rec.get('height_um') or 0.0):,.0f} µm "
                f"tall; turn it back as modelled to put it on")
    return (f"part {b + 1} prints {rec['pose'].text()}, {float(rec.get('height_um') or 0.0):,.0f} µm tall, to need "
            f"less support; turn it back as modelled to put it on")


def turned_reason(turned: dict) -> str:
    """Why the turned parts are turned, for the design's summary: "to lie flat" (v1.7 work-package, process rule),
    "to need less support" (work-package), or both."""
    fl = [bool(r.get("flat")) for r in turned.values()]
    return "to lie flat" if all(fl) else "to need less support" if not any(fl) else "to lie flat or need less support"


def add_pose_words(links_rep: list, turned: dict) -> None:
    """Each link line of a turned part says so (B-13); the link entry keeps the parts' poses."""
    for e in links_rep:
        idx = [int(x) for x in (e.get("body_index") or [])]
        tw = sorted(b for b in idx if b in turned)
        if not tw:
            continue
        e["turned"] = [{"part": b + 1, "pose": turned[b]["pose"].text(), "height_um": turned[b].get("height_um")}
                       for b in tw]
        e["text"] = e["text"] + "; " + "; ".join(pose_words(b, turned[b]) for b in tw)


def assemble_size(snap: tuple, h: float, profile: Any, *, f: float, delta_a: float, width_mm: Optional[float],
                  height_mm: float) -> Optional[dict]:
    """The smallest part size (× the size now, SIZE_LADDER) at which an assembled dovetail would fit a fused link: the
    room the bigger of the two parts has near the link (its largest inscribed circle over the dovetail's height) and
    its height, scaled; the fit, the line and the angle stay as printed (an estimate, ours)."""
    arch, tongue, overlap, _o = snap
    L = float(profile.line_width_mm)
    sz = asm_sizes(f, L, h, delta_a, "dovetail")
    need_h = (int(sz["k_min"]) + int(sz["n_ceil"])) * h
    best = None
    for body in (arch, tongue):
        ks = [x for x in body if x is not None and not x.is_empty]
        if not ks:
            continue
        top = max(k for k, x in enumerate(body) if x is not None and not x.is_empty) + 1
        c0, _v = _link_dir(arch, tongue, overlap)
        if c0 is None:
            continue
        near = shapely.Point(*c0).buffer(4.0 * sz["R"], quad_segs=QUAD)
        k_need = min(top, int(sz["k_min"]) + int(sz["n_ceil"]))
        core = None
        for x in body[:k_need]:
            x = x.intersection(near) if x is not None and not x.is_empty else EMPTY
            core = x if core is None else (core.intersection(x) if not core.is_empty and not x.is_empty else EMPTY)
        if core is None or core.is_empty:
            r_in = 0.0
        else:
            part = max(shapely.get_parts(core), key=lambda q: q.area)
            try:
                mic = shapely.maximum_inscribed_circle(part, tolerance=max(1e-6, 1e-3 * math.sqrt(part.area)))
                r_in = float(mic.length)
            except Exception:                              # pragma: no cover
                r_in = 0.5 * math.sqrt(part.area)
        for s in SIZE_LADDER:
            if r_in * s >= sz["R"] and top * h * s >= need_h:
                if best is None or s < best["scale"]:
                    best = {"scale": float(s), "style": "dovetail, printed apart and assembled",
                            "width_mm": float(width_mm) * s if width_mm else None,
                            "height_um": float(height_mm) * s * 1000.0,
                            "basis": "the room the part has around the link and its height, scaled; the fit, the "
                                     "line and the angle as printed (ours, an estimate)"}
                break
    return best


def _span_um(tz, g: float) -> Optional[float]:
    """The span an arch bridges over its tongue (µm): the tongue's footprint in the link zone across its narrow side
    (its minimum rotated rectangle) + the gap on both sides — the joint coupon's `span_um` (tongue + both gaps)."""
    if tz is None or tz.is_empty:
        return None
    try:
        xy = np.asarray(tz.minimum_rotated_rectangle.exterior.coords)[:4]
        e = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
        return (float(min(e)) + 2.0 * g) * 1000.0
    except Exception:
        return None


def _fuse_links(body_secs: list, links: list, g: float, h: float, profile: Any, cancel=None) -> tuple[list, list]:
    """Fuse the bodies of each link into one rigid body: their union, with the gap between them filled inside the
    link zone (in the layer: a closing by g; through the layers: material within m layers below and above,
    m = 2g / h), then made to stand on itself.  Returns (new body list, [[old body ids] per new body])."""
    from .lowpoly import _WindowUnion
    nbod = len(body_secs)
    parent = list(range(nbod))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    zones: dict = {}
    for ln in links:
        A, B = ln["arch"], ln["tongue"]
        if ln["overlap"] is not None and not ln["overlap"].is_empty:
            zf = ln["overlap"].buffer(2.0 * g, quad_segs=QUAD)
        else:
            zf = _proj(body_secs[A]).buffer(g, quad_segs=QUAD).intersection(_proj(body_secs[B]).buffer(g, quad_segs=QUAD))
        ra, rb = find(A), find(B)
        if ra != rb:
            parent[ra] = rb
        zones.setdefault((min(A, B), max(A, B)), zf)
    groups: dict = {}
    for b in range(nbod):
        groups.setdefault(find(b), []).append(b)
    n = len(body_secs[0]) if body_secs else 0
    m = max(1, int(math.ceil(2.0 * g / h)))
    new_bodies, members = [], []
    for root, mem in sorted(groups.items(), key=lambda t: min(t[1])):
        if len(mem) == 1:
            new_bodies.append(body_secs[mem[0]])
            members.append(mem)
            continue
        zs = [z_ for (a, b), z_ in zones.items() if a in mem and b in mem]
        zone = as_section(shapely.union_all(zs)) if zs else EMPTY
        uni = [as_section(shapely.union_all([body_secs[b][k] for b in mem if not body_secs[b][k].is_empty]))
               if any(not body_secs[b][k].is_empty for b in mem) else EMPTY for k in range(n)]
        win = _WindowUnion(uni, m)
        merged = []
        for k in range(n):
            poll()  # a stop point per unit: the user's stop only
            if k % 16 == 0:
                _cancelled(cancel, "articulate_chevron")
            s = uni[k]
            fills = []
            if not s.is_empty:
                c = s.buffer(g, quad_segs=QUAD).buffer(-g, quad_segs=QUAD).intersection(zone)
                if not c.is_empty:
                    fills.append(c)
            lo = win.union(max(0, k - m), k - 1) if k > 0 else EMPTY
            hi = win.union(k + 1, min(n - 1, k + m)) if k < n - 1 else EMPTY
            if not lo.is_empty and not hi.is_empty:
                f = lo.intersection(hi).intersection(zone)
                if not f.is_empty:
                    fills.append(f)
            merged.append(as_section(shapely.union_all([s] + fills)) if fills else s)
        merged, _ = support_below(merged, profile, cancel=cancel)
        new_bodies.append(merged)
        members.append(mem)
    return new_bodies, members


# --------------------------------------------------------------------------- #
# v1.3 (item 1) — the Jointed design never fuses a link: PIN HINGE in place (tier 5), PIN printed apart (tier 6, the
# `_assemble` shape "pin"), else LOOSE PARTS (tier 7 in place, 8 laid apart)
# --------------------------------------------------------------------------- #
TIER_PIN, TIER_PIN_APART, TIER_LOOSE, TIER_LOOSE_APART = 5, 6, 7, 8
#: a body that lies over the other within this many gaps of height RESTS on it: the print would join them there, so
#: separating them in place leaves that part over a gap — a new overhang (process rule: "the implicit
#: overhang it would require elsewhere on the bodies") [ASSUMED] (ours)
REST_CLEARANCE_G = 1.0
#: separating in place may cut at most this share of the giving body's volume (more is not a gap, it is the part
#: deleted) [ASSUMED] (ours)
CUT_MAX_SHARE = 0.25


def rest_layers(g: float, h: float) -> int:
    """The vertical clearance in layers: a part within this many layers above the other rests on it (REST_CLEARANCE_G)."""
    return max(1, int(math.ceil(REST_CLEARANCE_G * float(g) / max(float(h), 1e-12) - 1e-9)))


def _clip_list(secs: list, box) -> list:
    return [as_section(shapely.clip_by_rect(x, *box)) if x is not None and not x.is_empty else EMPTY for x in secs]


def close_parts(X: list, Y: list, g: float, m: int, cancel=None):
    """The plan region of X's material that comes within the clearance of Y: on its layer, within g of Y's material
    on any of the m layers below or above (g in plan, m layers in height).  EMPTY when they never come that close."""
    from .lowpoly import _WindowUnion
    px, py = _proj(X), _proj(Y)
    if px.is_empty or py.is_empty or px.distance(py) >= g:
        return EMPTY
    a, b = px.buffer(2.0 * g).bounds, py.buffer(2.0 * g).bounds
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    if box[0] >= box[2] or box[1] >= box[3]:
        return EMPTY
    Xc, Yc = _clip_list(X, box), _clip_list(Y, box)
    n = len(Xc)
    win = _WindowUnion(Yc, 2 * m + 1)
    go = _outer(g)
    out = []
    for k in range(n):
        poll()  # a stop point per unit: the user's stop only
        if k % 32 == 0:
            _cancelled(cancel, "articulate_chevron")
        x = Xc[k]
        if x.is_empty:
            continue
        w = win.union(max(0, k - m), min(n - 1, k + m))
        if w is None or w.is_empty or x.distance(w) >= g:
            continue
        hit = x.intersection(w.buffer(go, quad_segs=QUAD))
        if not hit.is_empty:
            out.append(hit)
    return as_section(shapely.union_all(out)) if out else EMPTY


def give_way(Y: list, region, g: float) -> list:
    """Y with everything within g of `region` (a plan region) removed on every layer: a vertical cut (no new underside
    — what Y keeps above stands on what it keeps below)."""
    if region is None or region.is_empty:
        return list(Y)
    cut = region.buffer(_outer(g) + 1e-4, quad_segs=QUAD)
    shapely.prepare(cut)
    out = []
    for y in Y:
        if y is None or y.is_empty or not y.intersects(cut):
            out.append(y if y is not None else EMPTY)
            continue
        out.append(as_section(y.difference(cut)))
    return out


def rests_on(X0: list, Y0: list, region, m: int, delta: float, noise_mm2: float) -> Optional[dict]:
    """Where X (as designed, `X0`) RESTS on Y (`Y0`) inside `region`: a part of X's layer k that does not stand on
    X's own layer below (within the step δ) but lies over Y's material within m layers below — the print joins them
    there, so separating them leaves it over a gap.  {"k", "area_mm2"} of the first such layer, None when X never
    rests on Y there."""
    from .lowpoly import _WindowUnion
    if region is None or region.is_empty:
        return None
    zone = region.buffer(delta + 1e-4, quad_segs=QUAD)
    box = zone.bounds
    Xc, Yc = _clip_list(X0, box), _clip_list(Y0, box)
    n = len(Xc)
    win = _WindowUnion(Yc, m)
    for k in range(1, n):
        x = Xc[k]
        if x.is_empty:
            continue
        x = x.intersection(zone)
        if x.is_empty or x.area <= noise_mm2:
            continue
        own = Xc[k - 1]
        free = x.difference(own.buffer(delta, quad_segs=QUAD)) if not own.is_empty else x
        if free.is_empty or free.area <= noise_mm2:
            continue
        below = win.union(max(0, k - m), k - 1)
        if below is None or below.is_empty:
            continue
        rest = free.intersection(below.buffer(delta, quad_segs=QUAD))
        if not rest.is_empty and rest.area > noise_mm2:
            return {"k": int(k), "area_mm2": float(rest.area)}
    return None


def _pieces(secs: list, noise_mm2: float) -> int:
    """How many pieces a body is (crumbs under the noise on every layer not counted)."""
    groups = section_bodies(secs)
    parts = [section_parts(x) if x is not None else [] for x in secs]
    return sum(1 for g_ in groups if any(parts[k][i].area > noise_mm2 for k, i in g_))


def _vol(secs: list) -> float:
    return sum(float(x.area) for x in secs if x is not None and not x.is_empty)


def separate_in_place(X: list, Y: list, X0: list, Y0: list, g: float, h: float, delta: float, noise_mm2: float,
                      cancel=None) -> dict:
    """v1.3: the two bodies of a link made SEPARATE IN PLACE — every wall vertical: Y gives way (a vertical cut) to
    every part of X that comes within the clearance of it (g in plan, `rest_layers` in height); X keeps its material
    (an arch keeps its roof).  Valid only when that leaves no new overhang: X does not rest on Y there (`rests_on`, on
    the bodies as designed), Y stays one piece and loses no more than CUT_MAX_SHARE of itself.  {"ok", "why", "Y",
    "region", "rest"}."""
    m = rest_layers(g, h)
    res = {"ok": False, "why": "", "Y": None, "region": EMPTY, "rest": None, "cut_mm3": 0.0}
    region = close_parts(X, Y, g, m, cancel=cancel)
    res["region"] = region
    if region.is_empty:
        res.update(ok=True, Y=list(Y))
        return res
    rest = rests_on(X0, Y0, region, m, delta, noise_mm2)
    res["rest"] = rest
    if rest is not None:
        res["why"] = (f"separating them in place leaves part of one over a gap (it rests on the other at layer "
                      f"{rest['k']}), so they print apart")
        return res
    Y1 = give_way(Y, region, g)
    v0, v1 = _vol(Y), _vol(Y1)
    res["cut_mm3"] = max(0.0, v0 - v1) * h
    if v0 > 0 and (v0 - v1) > CUT_MAX_SHARE * v0:
        res["why"] = (f"separating them in place would cut {100 * (v0 - v1) / v0:.0f} % of one part away, so they "
                      "print apart")
        return res
    if _pieces(Y1, noise_mm2) > _pieces(Y, noise_mm2):
        res["why"] = "separating them in place would cut one part in two, so they print apart"
        return res
    res.update(ok=True, Y=Y1)
    return res


def _low_core(X: list, k_h: int, box):
    """X's material near the link (clipped to `box`) on EVERY layer 0 … k_h − 1 (EMPTY when it misses one)."""
    cur = None
    for k in range(k_h):
        x = X[k]
        if x is None or x.is_empty:
            return EMPTY
        x = shapely.clip_by_rect(x, *box)
        cur = x if cur is None else cur.intersection(x)
        if cur.is_empty:
            return EMPTY
    return as_section(cur) if cur is not None else EMPTY


def _low_height(X: list, box) -> int:
    """How many layers from the substrate up X has material near the link (in `box`) on every one."""
    k = 0
    for x in X:
        if x is None or x.is_empty or shapely.clip_by_rect(x, *box).is_empty:
            break
        k += 1
    return k


def pin_hinge(knob_body: list, socket_body: list, g: float, L: float, h: float, *, near_pt: tuple,
              avoid: Optional[list] = None, noise_mm2: float = 0.0, cancel=None, check_hold: bool = True) -> dict:
    """v1.3 tier 5 — ONE PIN HINGE PRINTED IN PLACE between two bodies already apart (`separate_in_place`): a round
    knob on a neck grows from the knob body, a C-shaped socket holds it in the socket body; every wall vertical on
    every layer of the hinge (layers 0 … k_h − 1, both bodies on the substrate there), g open all round (`pin_sizes`).
    The knob's centre c lies inside the socket body (r_out from its edge where it can, so its own material is the
    socket's wall), nearest the knob body; the neck runs from c to the knob body; the socket body loses the knob ⊕ g
    through its whole height (a vertical cavity, the slot where the neck passes), and gains the ring where it lacks
    material; the knob body gives way to that ring.  Held in the plane, it turns about the knob and comes apart only
    along it (on the plate: lifts off upward).  {"ok", "why", "K" (knob body), "S" (socket body), "c", "u", "k_h",
    "sizes", "need_um", "free", "added_mm3"} (ours)."""
    from shapely.ops import nearest_points
    sz = pin_sizes(g, L)
    n = len(knob_body)
    r_k, w_n, slot, r_in, r_out, wall = sz["r_k"], sz["w_n"], sz["slot"], sz["r_in"], sz["r_out"], sz["wall"]
    res = {"ok": False, "why": "", "K": None, "S": None, "c": None, "u": None, "k_h": None, "sizes": sz,
           "need_um": round(sz["room"] * 1000.0, 0), "free": [], "added_mm3": 0.0}
    gi = _outer(g) + 1e-4
    cx0, cy0 = float(near_pt[0]), float(near_pt[1])
    reach = 2.0 * r_out + 8.0 * L
    box = (cx0 - reach, cy0 - reach, cx0 + reach, cy0 + reach)
    hk, hs = _low_height(knob_body, box), _low_height(socket_body, box)
    k_min = max(1, int(math.ceil(PIN_MIN_HEIGHT_L * L / h - 1e-9)))
    k_top = min(hk, hs)
    if k_top < k_min:
        res["why"] = ("a pin hinge needs both parts on the substrate at the link"
                      if k_top == 0 else f"a pin hinge needs {k_min * h * 1000:.0f} µm of shared height, the parts "
                      f"share {k_top * h * 1000:.0f} µm there")
        return res
    heights = sorted({k_top, max(k_min, int(0.75 * k_top)), max(k_min, int(0.5 * k_top)), k_min}, reverse=True)
    last_why = f"a pin hinge does not fit: it needs ≈ {sz['room'] * 1000:,.0f} µm of room"
    for k_h in heights:
        _cancelled(cancel, "articulate_chevron")
        coreS, coreK = _low_core(socket_body, k_h, box), _low_core(knob_body, k_h, box)
        if coreS.is_empty or coreK.is_empty:
            continue
        for erode in (r_out, r_in + 0.5 * wall):
            reg = coreS.buffer(-erode, quad_segs=QUAD)
            if reg.is_empty:
                continue
            c = nearest_points(reg, shapely.Point(cx0, cy0))[0]          # nearest the link …
            cx, cy = float(c.x), float(c.y)
            q = nearest_points(coreK, c)[0]                                # … the neck toward the knob's part
            u = np.array([q.x - cx, q.y - cy])
            dist = float(np.linalg.norm(u))
            if dist < 1e-9:
                continue
            u = u / dist
            # the neck: from c until a disc of the neck's width lies in the knob body's core, + one line
            tip, t = None, dist
            while t <= dist + reach:
                if coreK.contains(shapely.Point(cx + t * u[0], cy + t * u[1]).buffer(0.5 * w_n, quad_segs=4)):
                    tip = t
                    break
                t += 0.25 * L
            if tip is None:
                last_why = "a pin hinge's neck cannot reach the knob's part"
                continue
            knob = shapely.Point(cx, cy).buffer(r_k, quad_segs=QUAD)
            neck = shapely.LineString([(cx, cy), (cx + (tip + L) * u[0], cy + (tip + L) * u[1])]).buffer(
                0.5 * w_n, cap_style="flat", quad_segs=QUAD)
            K = as_section(knob.union(neck))
            band = shapely.LineString([(cx, cy), (cx + (r_out + gi + 2.0 * L) * u[0],
                                                  cy + (r_out + gi + 2.0 * L) * u[1])]).buffer(
                0.5 * w_n + gi, cap_style="flat", quad_segs=QUAD)
            ring = shapely.Point(cx, cy).buffer(r_out, quad_segs=QUAD).difference(
                shapely.Point(cx, cy).buffer(r_k + gi, quad_segs=QUAD)).difference(band)
            S_add = as_section(ring.difference(coreS)) if not ring.is_empty else EMPTY
            if not S_add.is_empty and S_add.area <= noise_mm2:
                S_add = EMPTY
            cav = K.buffer(gi, quad_segs=QUAD)
            bad = False
            if avoid is not None:
                for k in range(min(k_h, len(avoid))):
                    a_ = avoid[k]
                    if a_ is None or a_.is_empty:
                        continue
                    if (K.intersects(a_) and K.intersection(a_).area > 1e-12) or (
                            not S_add.is_empty and S_add.intersects(a_) and S_add.intersection(a_).area > 1e-12):
                        bad = True
                        break
            if bad:
                last_why = "a pin hinge would come within the gap of another part"
                continue
            give = S_add.buffer(gi, quad_segs=QUAD) if not S_add.is_empty else EMPTY
            newK, newS = [], []
            for k in range(n):
                kb = knob_body[k] if knob_body[k] is not None else EMPTY
                sb = socket_body[k] if socket_body[k] is not None else EMPTY
                if not give.is_empty and not kb.is_empty and kb.intersects(give):
                    kb = as_section(kb.difference(give))
                if not sb.is_empty and sb.intersects(cav):
                    sb = as_section(sb.difference(cav))
                if k < k_h:
                    kb = as_section(kb.union(K)) if not kb.is_empty else K
                    if not S_add.is_empty:
                        sb = as_section(sb.union(S_add)) if not sb.is_empty else S_add
                newK.append(kb)
                newS.append(sb)
            if _pieces(newS, noise_mm2) > _pieces(socket_body, noise_mm2) or \
                    _pieces(newK, noise_mm2) > _pieces(knob_body, noise_mm2):
                last_why = "a pin hinge's socket would cut a part in two"
                continue
            free = []
            if check_hold:
                from .hold import hold_check, in_plane_held
                m_ = r_out + 3.0 * L
                jb = (cx - m_, cy - m_, cx + m_, cy + m_)
                ca, cb = _clip_list(newK[:k_h + 2], jb), _clip_list(newS[:k_h + 2], jb)
                from .hold import default_pitch_mm
                pitch = max(default_pitch_mm(jb), min(g, w_n) / 6.0)
                rec = hold_check([ca, cb], h, pairs=[(0, 1)], pitch_mm=pitch, cancel=cancel).pairs[(0, 1)]
                free = list(rec["free"])
                if not in_plane_held(rec):
                    last_why = "a pin hinge there would not hold in the plane"
                    continue
            added = (_vol(newK) + _vol(newS) - _vol(knob_body) - _vol(socket_body)) * h
            res.update(ok=True, why="", K=newK, S=newS, c=(cx, cy), u=(float(u[0]), float(u[1])), k_h=int(k_h),
                       free=free, added_mm3=added, knob=K, ring=S_add, cavity=cav)
            return res
    res["why"] = last_why
    return res


# --------------------------------------------------------------------------- #
# v1.3 (item 1) — the short text: one line per link (≤ LINE_MAX characters), the reasoning behind *Why*; the title
# --------------------------------------------------------------------------- #
LINE_MAX = 90
TITLE_MAX_WORDS = 6


def _words(text: str) -> int:
    """Words as the text rules count them: tokens with a letter or a digit ("·" and dashes are not words)."""
    import re
    return sum(1 for t in str(text).split() if re.search(r"[0-9A-Za-zÀ-ÿ]", t))


def link_kind(e: dict) -> str:
    """What a link is, in one word group: "locked", "hooked", "pin hinge", "pin", "slotted loop", "to assemble",
    "loose", "separate"."""
    st = e.get("state")
    if st == "pinned":
        return "pin hinge"
    if st == "assemble" and e.get("shape") == "pin_hole":     # v1.3.1: the pin-and-hole joint
        return "pin"
    if st == "assemble" and e.get("shape") == "slot" and e.get("form") == "flat":     # v1.7 work-package
        return "flat slotted ring"
    if st == "assemble" and e.get("shape") == "slot":         # v1.7 work-package: user/process keyring joint
        return "slotted loop"
    if st == "assemble":
        return "pin hinge" if e.get("shape") == "pin" else "to assemble"
    if st in ("locked", "hooked"):
        return st
    if st == "separate":
        return "separate"
    if st == "fused":                                  # (never in 1.3; a 1.2 project reopened says so)
        return "fused"
    if st is None and (e.get("moves") or e.get("captured")):
        return "locked"                                # (a record from before states: it moves)
    return "loose"                                     # loose, unheld


#: the title's order and its words (singular, plural)
_KIND_WORDS = (("pin", "pin", "pins"), ("slotted loop", "slotted loop", "slotted loops"),
               ("flat slotted ring", "slotted ring", "slotted rings"),      # v1.7 work-package: the flat form (6 words)
               ("locked", "locked", "locked"), ("hooked", "hooked", "hooked"),
               ("pin hinge", "pin hinge", "pin hinges"), ("to assemble", "to assemble", "to assemble"),
               ("loose", "loose", "loose"), ("separate", "separate", "separate"), ("fused", "fused", "fused"))


#: the link kinds of the slotted forms (v1.7 work-package: a title that counts links together still names them)
_SLOTTED_KINDS = ("slotted loop", "flat slotted ring")


def jointed_title(links: list, n_parts: Optional[int] = None) -> str:
    """The Jointed candidate's title, ≤ TITLE_MAX_WORDS words (v1.3 item 3): "Jointed · 3 pin hinges, 2 loose",
    "Jointed · 5 locked", "Jointed · 6 loose parts".  Counts every link by `link_kind`; when they do not fit in six
    words, the ones that move are counted together ("Jointed · 3 move, 2 loose").  When no link moves (every one
    loose or separate) the title counts PARTS: `n_parts` (the design's parts), else the parts the links name
    (``body_index``); a record that names none is counted by its links, without the word "parts"."""
    counts: dict = {}
    for e in links:
        kk = link_kind(e)
        counts[kk] = counts.get(kk, 0) + 1
    if not counts:
        return "Jointed"
    if set(counts) <= {"loose", "separate"}:
        kk = "loose" if "loose" in counts else "separate"
        parts = {int(x) for e in links for x in (e.get("body_index") or [])}
        nn = int(n_parts) if n_parts else len(parts)
        if nn:
            return f"Jointed · {nn} {kk} part{'' if nn == 1 else 's'}"
        if len(counts) == 1:
            return f"Jointed · {counts[kk]} {kk}"
    if len(counts) == 1:
        (kk, nn), = counts.items()
        one, many = next((a, b) for x, a, b in _KIND_WORDS if x == kk)
        return f"Jointed · {nn} {one if nn == 1 else many}"
    bits = [f"{counts[x]} {a if counts[x] == 1 else b}" for x, a, b in _KIND_WORDS if counts.get(x)]
    t = "Jointed · " + ", ".join(bits)
    if _words(t) <= TITLE_MAX_WORDS:
        return t
    mv = sum(v for x, v in counts.items() if x not in ("loose", "separate", "fused"))
    lo = sum(v for x, v in counts.items() if x in ("loose", "separate"))
    fu = counts.get("fused", 0)
    rest = ([f"{lo} loose"] if lo else []) + ([f"{fu} fused"] if fu else [])
    slotted = [x for x in counts if x in _SLOTTED_KINDS]
    if mv and slotted:
        # v1.7 work-package (work-package's finding: chain3 at 160 µm, 300-LFP was titled "1 move, 2 loose"): a design with a
        # slotted link names it — the moving links by their one kind when there is one, else "slotted" (≤ six words
        # where it fits)
        movers = [x for x in counts if x not in ("loose", "separate", "fused")]
        tries = []
        if len(movers) == 1:
            one, many = next((a, b) for x, a, b in _KIND_WORDS if x == movers[0])
            tries.append(f"{mv} {one if mv == 1 else many}")
        tries.append(f"{mv} move (slotted)" if len(movers) > 1 else f"{mv} slotted")
        for w in tries:
            t = "Jointed · " + ", ".join([w] + rest)
            if _words(t) <= TITLE_MAX_WORDS:
                return t
        return "Jointed · " + ", ".join([tries[-1]] + rest)
    bits = ([f"{mv} move"] if mv else []) + rest
    return "Jointed · " + ", ".join(bits)


def _cut(text: str, n: int = LINE_MAX) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip(" ,;:—-") + "…"


def _split_line(text: str, n: int = LINE_MAX) -> tuple[str, str]:
    """(the line, the rest): one rule for every link line (blind QA of wave 3, L-5) — a line never ends cut off with
    "…": it keeps whole clauses (split at " — " or "; ") up to ``n`` characters and the rest follows on its own line;
    a single clause longer than ``n`` breaks at a word."""
    text = " ".join(str(text).split())
    if len(text) <= n:
        return text, ""
    best = -1
    for sep in (" — ", "; "):
        i = text.rfind(sep, 0, n + 1)
        while i > 0 and len(text[:i].rstrip(" ,;:")) > n:
            i = text.rfind(sep, 0, i)
        best = max(best, i)
    if best <= len("Link 00:"):
        best = text.rfind(" ", 0, n + 1)
        if best <= 0:
            return text[:n], text[n:].strip()
        return text[:best].rstrip(" ,;:"), text[best:].strip()
    sep_len = 3 if text[best:best + 3] == " — " else 2
    return text[:best].rstrip(" ,;:"), text[best + sep_len:].strip()


_GAVE_WAY_RE = None


def link_parts_words(e: dict) -> str:
    """v1.7 work-package (blind QA L-5): what a link's record says was done to its parts, in its own words — a part that gave
    way with a cut, a pin's strut and pad, the wall under a loop — cut from the record's ``text`` ('' when it says
    none of these).  Nothing is added that the record does not say."""
    import re
    global _GAVE_WAY_RE
    if _GAVE_WAY_RE is None:
        _GAVE_WAY_RE = [
            re.compile(r"part \d+ gives way: a vertical cut(?:, [\d,.]+ µm open)?(?:, removes [\d,.]+ µm³"
                       r"(?:, [\d,.]+ % of part \d+)?)?"),
            re.compile(r"part \d+ gets a [\d,.]+ µm wide strut \([\d,.]+ µm long\) and a pad under part \d+'s loop, "
                       r"[\d,.]+ µm thick"),
            re.compile(r"part \d+ gets a flat [\d,.]+ µm flange"),
            re.compile(r"under its loop one even wall from its base up to the loop's fullest slice \(\d+ layers\)")]
    text = str(e.get("text") or "")
    out = []
    for rx in _GAVE_WAY_RE:
        m = rx.search(text)
        if m:
            w = m.group(0)
            if w.startswith("under its loop"):          # (whose loop: the part that keeps its shape)
                who = re.search(r"part (\d+) keeps its shape", text)
                w = (f"part {who.group(1)}: " if who else "") + "one even wall under its loop" + w[w.rindex(" ("):]
            out.append(w)
    # (L-5: material a design removes or adds for a link is said in that link's lines — every clause of the record
    #  that names a volume, unless a clause above already says it)
    for cl in _top_split(re.sub(r"^link \d+: ", "", text), "; "):
        if "µm³" not in cl or any(w in cl for w in out):
            continue
        bits = _top_split(cl, ", ")
        who = bits[0] if re.match(r"part \d+ ", bits[0]) else ""
        for i, b in enumerate(bits):
            if "µm³" not in b:
                continue
            if len(b) > 100:                           # (a long piece: the volume phrase alone)
                for m in re.finditer(r"[+−-]?[\d,.]+ µm³[^;,()]*(?:, [\d,.]+ % of part \d+)?", b):
                    out.append(m.group(0).strip())
                continue
            if i + 1 < len(bits) and re.fullmatch(r"[\d,.]+ % of (?:part \d+|it)\)?", bits[i + 1]):
                b += ", " + bits[i + 1].rstrip(")")
            out.append(f"{who}, {b}" if who and b != who and not b.startswith("part ") else b)
    return "; ".join(dict.fromkeys(out))


def _top_split(text: str, sep: str) -> list[str]:
    """``text`` split at ``sep`` outside brackets, each piece stripped."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(text):
        c = text[i]
        depth += c == "("
        depth -= c == ")" and depth > 0
        if depth == 0 and text.startswith(sep, i):
            out.append("".join(cur).strip())
            cur, i = [], i + len(sep)
            continue
        cur.append(c)
        i += 1
    out.append("".join(cur).strip())
    return [x for x in out if x]


def link_line(e: dict) -> dict:
    """One link's short line (≤ LINE_MAX characters) and its *Why* (the full reasoning): {"link", "line", "why",
    "state", "kind"} (v1.3 item 1: "Link 1: pin hinge — turns, lifts off upward")."""
    n = e.get("link")
    head = f"Link {n}" if n is not None else "Link"
    st, kind = e.get("state"), link_kind(e)
    style = str(e.get("style_text") or e.get("style") or "")
    if st == "pinned":
        body = "pin hinge — turns, lifts off upward"
    elif st == "assemble" and e.get("shape") == "pin_hole" and isinstance(e.get("fit_warning"), dict):
        # v1.7 (process rule, "As designed, warn if tight"): the pin stays; its line says the preset calls it
        # tight (the numbers are in its *Why*)
        pr = e["fit_warning"].get("preset")
        body = (f"pin — may print tight{f' with {pr}' if pr else ''} (est.); set part {e.get('moved_part')} onto "
                f"part {e.get('onto_part')}'s pin")
    elif st == "assemble" and e.get("shape") == "pin_hole":   # v1.3.1
        body = f"pin — set part {e.get('moved_part')} onto part {e.get('onto_part')}'s pin; turns, lifts off"
    elif st == "assemble" and e.get("shape") == "pin":
        body = f"pin hinge, printed apart — set part {e.get('moved_part')} on part {e.get('onto_part')}'s pin"
    elif st == "assemble" and e.get("shape") == "slot" and e.get("form") == "flat":   # v1.7 work-package
        gp = e.get("gap_um")
        body = (f"flat slotted ring — part {e.get('onto_part')}'s ring has a"
                + (f" {float(gp):,.0f} µm" if gp is not None else "") + f" gap; part {e.get('moved_part')} passes "
                "through it, comes apart only back through its gap"
                + ("; may print tight (est.)" if isinstance(e.get("fit_warning"), dict) else ""))
    elif st == "assemble" and e.get("shape") == "slot":   # v1.7 work-package: user/process keyring joint
        ch = e.get("channel_um")
        tight = isinstance(e.get("fit_warning"), dict)
        body = (f"slotted loop — part {e.get('onto_part')}'s loop opened"
                + (f" {float(ch):,.0f} µm" if ch is not None else "")
                + f"; part {e.get('moved_part')} slides in from above" + ("; may print tight (est.)" if tight else ""))
    elif st == "assemble":
        words = {"bayonet": "bayonet", "dovetail": "dovetail"}.get(e.get("shape"), "joint")
        how = "slide it to lock" if e.get("shape") == "bayonet" else "lifts off upward"
        body = f"{words}, printed apart — set part {e.get('moved_part')} on, {how}"
    elif st == "locked":
        base = ("hook over a lip" if "hook over a lip" in style else "hook" if "hook" in style else
                "strut bracket" if "bracket" in style else "chevron joint")
        body = f"{base} — locked, turns in place"
    elif st == "hooked":
        base = "hook from below" if "hook" in style else "strut bracket" if "bracket" in style else "chevron joint"
        who = e.get("arch") if e.get("lifts") == "up" else e.get("tongue")          # (as `_link_entry` says it)
        body = f"{base} — turns, part {who} lifts off upward" if who else f"{base} — turns, lifts off one way"
    elif st == "separate":
        off = [float(x) for x in (e.get("offset_mm") or [0.0, 0.0])[:2]]
        cut = float(e.get("cut_mm3") or 0.0)
        if e.get("apart") and e.get("moved_part") and math.hypot(*off) > 0:
            # (process rule, answer 2: laid apart, whole — the line says where it prints)
            body = (f"separate parts — part {e['moved_part']} printed apart, whole, {math.hypot(*off):.1f} mm toward "
                    f"{dir_words(*off)}")
        elif cut > 0:                                  # (blind QA of wave 3, L-2: what a cut removes, said)
            import re
            m = re.search(r"part (\d+) gives way", str(e.get("text") or ""))
            who = e.get("cut_part") or (m.group(1) if m else None)
            sh = e.get("cut_share")
            body = (f"separate parts — {f'part {who}' if who else 'a part'} cut in place, −{cut * 1e9:,.0f} µm³"
                    + (f" ({100.0 * float(sh):.0f} % of it)" if sh is not None else ""))
        else:
            body = "separate parts, as designed" + (" — printed apart" if e.get("apart") else "")
    elif st == "fused":                                # (a 1.2 record)
        body = "fused — " + str(e.get("reason") or "no printed joint held at that size")
    elif st is None:                                   # (a record from before states)
        gap = e.get("gap_um")
        if e.get("moves") or e.get("captured"):
            body = f"joint ({style or 'chevron'}" + (f", {float(gap):,.0f} µm open" if gap is not None else "") + ")"
        else:
            body = "fused — " + str(e.get("reason") or "no printed joint captures it at this size")
    else:
        need = e.get("need_um")
        room = f" — needs ≈ {float(need):,.0f} µm of room" if need else ""
        what = "pin" if e.get("pins") else "joint"     # v1.3.1: the pin-and-hole design says "no pin fits"
        body = (f"loose, printed apart: no {what} fits" if e.get("apart") else f"loose: no {what} fits") + room
        if e.get("pin_why"):                           # v1.7 work-package (L-4d): the reason, in the link's own line
            body = ("loose, printed apart" if e.get("apart") else "loose") + f" — no pin: {e['pin_why']}"
        if e.get("no_assembly"):                       # FOLLOWUPS_v1.7a row P: a captive link with no joint says so
            body = ("no joint — printed apart, the parts cannot be put together after printing"
                    + (f"; no pin: {e['pin_why']}" if e.get("pin_why") else ""))
    tw = [t for t in (e.get("turned") or []) if isinstance(t, dict)]
    if tw:                                             # v1.7 work-package (B-13): a part printed turned says so in its line
        body = (" and ".join(f"part {t.get('part')}" for t in tw) + f" print{'s' if len(tw) == 1 else ''} turned"
                + f" — {body}")
    line, more = _split_line(f"{head}: {body}")
    why = str(e.get("text") or "").strip()
    out = {"link": n, "line": line, "why": why or line, "state": st, "kind": kind}
    if more:                                           # (L-5: never cut off — the rest of the line, on its own)
        out["more"] = more
    pw = link_parts_words(e)
    if pw:                                             # v1.7 work-package (L-5): what the record says was done to its parts
        out["parts"] = pw
    if isinstance(e.get("fit_warning"), dict):         # v1.7: the pin's fit warning, as data
        out["warning"] = dict(e["fit_warning"])
    return out


def link_lines(candidate) -> list[dict]:
    """The pane's per-link lines (v1.3 item 1): [{"link", "line" (≤ LINE_MAX characters), "why" (the full reasoning,
    behind a collapsed *Why*), "state", "kind"}] — from a candidate (its G5 report), an OpReport, a list of reports,
    or G5's `params["links"]` itself."""
    links = None
    if isinstance(candidate, (list, tuple)) and candidate and all(isinstance(x, dict) for x in candidate):
        links = list(candidate)
    else:
        reps = candidate if isinstance(candidate, (list, tuple)) else (getattr(candidate, "ops", None) or [candidate])
        rep = next((r for r in reps if getattr(r, "op", "") == "articulate_chevron"), None)
        if rep is not None:
            links = [x for x in ((getattr(rep, "params", None) or {}).get("links") or []) if isinstance(x, dict)]
    return [link_line(e) for e in (links or [])]


register("articulate_chevron", articulate_chevron)

__all__ = ["MATERIALS", "SIZE_LADDER", "articulate_chevron", "joint_gap_mm", "joint_size", "jointed_title", "link_kind",
           "link_line", "link_lines", "link_parts_words", "open_space", "pin_gap_mm", "pin_hinge", "pin_sizes", "rests_on",
           "separate_in_place", "taper_envelope"]
