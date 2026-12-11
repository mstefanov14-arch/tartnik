"""
ajslice.optimize.pins — v1.3.1: the Jointed design as PIN-AND-HOLE joints on every link (G5 `articulate_chevron`
with ``joints="pins"``; the 1.0–1.3 tiers stay in `joints` for the direct calls).

process rule (the manta in 1.3.0: a bayonet, "the inverted cone pin, which is NOT viable at all", and a loose
link that "needs 600 microns of clearance for some reason"): "It should be a simple pin hole, the main body (or central
part in this case) should remain solid, with two, flat flanges on its side, vertical pillars to act as the pin, and the
receiving body having the accompanying hole, or vice versa … if changing to the pins, we no longer need to keep the
circular loop geometry of the original joint, as nothing would be sliding through"; 09:08: "the original joints dont
NEED to have a chevron joint in them … we're doing the pin and hole attempt now, so we dont need to maintain that
geometry, and can even change the original models a bit"; 09:11 (the sketch): "YES that image is the pin in mind";
09:14: pins on every link — "dont overtrain on the manta sample. This should be an articulated design gets a similar
alteration when able" — and the part set on the pin rests on top of the flange.

v1.4, 18:15–18:30 — THE PIN STANDS IN THE LOOP THE PART ALREADY HAS (`_loop_pins`, whenever a held link has one):
maintainer 18:15 (on pins placed beside the joint): "Wouldn't the correct approach be to take the hole that already exists in
the body on the x-y plane, Make a vertical pillar that fits in that pre-existing geometry, and making a much smaller
straight flat strut on the main body? … For a good fit, the pin and hole dimensions should also be toleranced."  His
answers: 15 µm clearance; a round pin, the hole as it is; the knob part gets the pin; 18:30 "3. pad under the loop".
The loop (`loop_hole`: a hole through one part's top view that the other part reaches into) keeps its shape; the knob
part gives way to the loop part's outline ⊕ the clearance (its knob dropped), and gets a straight strut + a pad under
the loop on its lowest k_f layers and a pin (`loop_pin_size`: the hole's inscribed radius less the clearance,
`pin_clearance_mm`) standing in the hole; the loop part prints apart and is set over the pin, one pad up (levels by
the longest chain).  A design with no loops keeps the method below.

Method (ours) for a design with no loops:
1. **bodies** stand on their own (`support_below`); **links** as G5 finds them (`_find_links`); how the original holds
   each pair (`hold_check`): a pair the original leaves loose stays separate parts.
2. **roles** — the links the original holds form a graph whose parts alternate between PIN parts (level 0: they stay
   where they are on the plate and get the flanges and pins) and HOLE parts (level 1: printed apart, then set onto the
   pins, resting on the flanges one flange thickness up), starting from the largest part of each connected group: the
   main body keeps its material and only gains flanges.  A link between two parts of the same level (an odd loop of
   links) gets no pin: its parts print loose.  A chain alternates, so no part stacks more than one flange up.
3. **clear** — v1.4 (process rule: "shouldnt the manta body stay mostly unchanged aside from a flat
   partition with the pin coming out orthogonally?"): first each part drops its piece of the ORIGINAL joint (`_shed`:
   a piece of its outline narrower than the lug that reaches into the other part — a knob through the other's loop —
   or that holds the crossing — its own loop; ≤ SHED_MAX_SHARE of the part); then each hole part gives way to its pin
   parts: a vertical cut of the pin part's top view ⊕ the fit (every wall vertical, nothing new overhangs).  Pieces
   the cut leaves apart are dropped when together under CUT_MAX_SHARE of the part; more, and its links print loose.
4. **the joint** of a link (pin part P, hole part C), at a centre c with room for the hole, its wall and the fit to P
   (≥ R + fit from P, ≥ R + g from every other part as assembled — flanges below are no obstacle), the spot
   NEAREST THE ORIGINAL JOINT first (v1.4, 17:15; the first 1.4 build put the least added lug first and so the
   holes far inside the hole part, on long flanges), then the least added material; the widest pin that has room:
   * the PIN — the widest single drop column the slicer prints (ArcR = min(3·droplet/2, pillar max / 2), printed
     radius stroke / 2 + ArcR − droplet / 2), from the flange up to one line above C's lug as assembled;
   * the FLANGE — a flat plate on P's lowest k_f layers (one line thick, at most a quarter of the part's height), the
     hull of the lug's disc and P's nearest point (a line into P);
   * the HOLE through C — the printed pin + the fit all round (`joint_fit_mm`), its WALL one line: where C lacks the
     room, the LUG (the disc of radius R = hole + wall) is added to C on the layers C has there (at least one line);
   No overhang anywhere: the flange stands on the substrate, the pin is a drop column, the hole and the lug have
   vertical walls.  No room → loose, with the room a pin needs (2 R).
5. **layout** — every hole part with a pin prints away from its place (`printed_layout`): its top view is kept out of
   every other part's grown by g + one line, that bar's outline simplified by ≤ L/4 — so ≥ g + ¾ line apart; the
   rest stay.
6. **check** — the ASSEMBLED pose (each hole part back over its pins, k_f layers up): every pinned pair is held in the
   plane and comes off only upward (`hold_check`); a link that is not → loose, and the design is made again (≤
   PIN_ROUNDS).  The printed layout's layers must stand (`count_fail_layers`).
Units: mm in geometry, µm in text.  Our numbers are module constants marked [ASSUMED] (ours).
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Optional

import numpy as np
import shapely

from ..progress import poll
from .contracts import OpReport, SectionStack
from ..model import arc_radius_for_printed, printed_arc_radius_for     # v1.6 M1: the one drop model
from .skeleton import QUAD, _cancelled, count_fail_layers, numbers, sanitize_section, sanitize_stack, section_bodies, \
    stand, support_below, volume_iou
from .stack import EMPTY, as_section, derive, section_parts, volume_mm3

_log = logging.getLogger(__name__)

PIN_FLANGE_L = 1.0             # [ASSUMED] the flange's thickness, in printed lines …
PIN_FLANGE_MAX_SHARE = 0.25    # [ASSUMED] … at most this share of the part's height
PAD_LAYERS_MAX = 10            # v1.5 (process rule): "The pad in total to be up to 10 layers thick"
FIT_TOL_UM = 2.0               # [ASSUMED] v1.5 P4: the clearance as printed may fall this far under the target (the
                               # deposit's polygon steps); more, and the pin narrows by the shortfall
FIT_ROUNDS = 2                 # v1.5 P4: rounds of narrowing a pin to its fit as printed, then the link prints loose
PIN_CORE_MAX_D = 0.25          # [ASSUMED] v1.5: one Arc prints a pin solid while the core it leaves unsprayed (by the
                               # slicer's bead model, 2 · (ArcR − droplet/2) across) is at most this share of a droplet
PIN_WALL_L = 1.0               # [ASSUMED] the hole's wall, in lines
PIN_OVER_L = 1.0               # the pin reaches this far above the hole part's lug, as assembled — process rule
                               # 14:30: "Id say one line width above"
PIN_MIN_LUG_L = 1.0            # [ASSUMED] a lug at least one line tall
PIN_ROUNDS = 3                 # rounds of the assembled check (a link that does not hold → loose, made again)
PIN_SEARCH_STEP_L = 0.5        # the joint centre is searched on a grid of half a line
PIN_SEARCH_MAX_POINTS = 4000   # (coarser grid beyond)
PIN_DISC_SEGS = 16             # the pin's disc: a 64-gon (the classifier's drop disc is a 256-gon; area 0.2 % under)
SHED_MAX_SHARE = 0.1      # [ASSUMED] v1.4 (17:15): a pin part drops at most this share of itself — its joint knob
KNOB_INSIDE_SHARE = 0.5   # [ASSUMED] … a narrow piece of it counts as the knob when this share lies inside the hole part
LUG_NONE_SHARE = 0.002         # a lug that adds less than this share of its disc adds nothing (polygon slivers)
CUT_MAX_SHARE = 0.4            # [ASSUMED] a hole part may lose at most this share of itself to the cut — the
                               # original joint's loop or bar where it meets the pin part (maintainer 09:06: "we no longer
                               # need to keep the circular loop geometry"); 1.3's in-place separation allows 0.25


#: v1.7 work-package: the slotted forms a held link with no pin may take, in the optimizer (`articulate_pins`' ``slot_forms``):
#: work-package's standing loop with a channel and the flat slotted ring; the one that adds less support is taken (maintainer
#: recorded date, "whichever is easiest to print"; recorded date, "seperate links with geometry slots should be
#: an option")
SLOT_FORMS = ("standing", "flat")
#: v1.7 work-package: what a flat ring's cut took is opened by this (mm) before it is read — a numerical step, not a print
#: value: the cut's sections sit on the 0.1 µm grid of SNAP_MM and leave slivers along the part's whole outline (ours)
#: [ASSUMED]
LOST_OPEN_MM = 5e-4
#: [ASSUMED] v1.7 work-package (L-4c): under a turned loop's even wall, a slit narrower than twice this (in printed lines) is
#: filled by one support column — only where the part still fails a layer there (`_collar_gives_back`)
SLIT_CLOSE_L = 0.25


def pin_hole_sizes(profile: Any, n_layers: int, fit_mm: float, arc_mm: Optional[float] = None) -> dict:
    """The pin-and-hole sizes (mm; layers) for the profile, the part's layer count and the fit (ours): the pin's
    section radius ``arc`` (= the column's ArcR: the widest single drop column, min(3·droplet/2, pillar max / 2)),
    its printed radius ``r_print`` (stroke / 2 + ArcR − droplet / 2), the hole ``r_hole`` (printed pin + fit), the wall, the lug's
    radius ``R`` (hole + wall), the room a joint needs (2 R), the flange's layers ``k_f`` and the layers the pin
    reaches above the lug ``k_over``."""
    from ..slicer.classify import ARC_R_CAP_DROPLETS
    d = float(profile.droplet_mm)
    L = float(profile.line_width_mm)
    h = float(profile.layer_height_mm)
    pmax = float(getattr(profile, "pillar_max_diam_mm", 0.0) or 4.0 * d)
    arc = max(0.5 * d, min(ARC_R_CAP_DROPLETS * d, 0.5 * pmax)) if arc_mm is None else float(arc_mm)
    r_print = printed_arc_radius_for(profile, arc)                 # v1.6 M1 (was ArcR + droplet/2)
    r_hole = r_print + float(fit_mm)
    wall = PIN_WALL_L * L
    R = r_hole + wall
    k_f = max(1, min(int(math.ceil(PIN_FLANGE_L * L / h - 1e-9)), int(PIN_FLANGE_MAX_SHARE * max(1, int(n_layers))),
                     PAD_LAYERS_MAX))
    k_over = max(1, int(math.ceil(PIN_OVER_L * L / h - 1e-9)))
    k_lug = max(1, int(math.ceil(PIN_MIN_LUG_L * L / h - 1e-9)))
    # v1.5 (process rule, the pin "should be solid once printed"): one Arc only while it leaves no core
    # unsprayed; wider, the pin's own disc, traced (a circular print — the stack's ``meta["traced"]``)
    traced = 2.0 * (arc - 0.5 * d) > PIN_CORE_MAX_D * d + 1e-12
    return {"arc": arc, "sec": r_print if traced else arc, "traced": bool(traced),
            "r_print": r_print, "r_hole": r_hole, "wall": wall, "R": R, "room": 2.0 * R, "k_f": k_f,
            "k_over": k_over, "k_lug": k_lug, "fit": float(fit_mm), "L": L, "h": h, "d": d}


def pin_roles(nbod: int, links: list, vols: list) -> tuple[dict, list]:
    """(level per body — 0 the pin part, 1 the hole part — for the bodies in `links`, [indices of the links whose two
    parts got the same level]).  Breadth first from the largest part of each connected group (`vols`), alternating."""
    adj: dict = {}
    for i, ln in enumerate(links):
        a, b = int(ln["arch"]), int(ln["tongue"])
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    level: dict = {}
    for root in sorted(adj, key=lambda b: (-float(vols[b]), b)):
        if root in level:
            continue
        level[root] = 0
        todo = [root]
        while todo:
            cur = todo.pop(0)
            for nb in sorted(adj[cur]):
                if nb not in level:
                    level[nb] = 1 - level[cur]
                    todo.append(nb)
    clash = [i for i, ln in enumerate(links) if level.get(int(ln["arch"])) == level.get(int(ln["tongue"]))]
    return level, clash


def _union(gs):
    gs = [g for g in gs if g is not None and not g.is_empty]
    return as_section(shapely.union_all(gs)) if gs else EMPTY


#: v1.7 work-package (blind QA wave 3, L-4a): the step of the pin chain now running, in plain words — named in the design's
#: note when the chain stops on an exception (`joints.articulate_chevron` → `JointStepError`), never a silent skip
STEP = {"now": ""}


def _at(words: str) -> None:
    STEP["now"] = words


def robust_sections(sections: list) -> tuple[list, list, bool]:
    """v1.7 work-package (blind QA wave 3, L-4a; QA's hexagon chain at 300 / 346 µm): the finished design's sections and
    their 3D bodies (`section_bodies`).  Two near-identical outlines on neighbouring layers — the same hole, outers a
    fraction of a µm apart (ours: 0.3 µm, layers 54 / 55 of a part printed apart) — can make GEOS's overlay stop
    ("AssertionFailedException: found two shells in EdgeRing list") in `a ∩ b` while `b ∩ a` and the same outlines on
    a 0.1 µm grid go through.  Only then are the sections' coordinates put on that grid (`SNAP_MM`), the grid itself
    not kept: where the overlay works nothing changes.  Returns (sections, bodies, snapped)."""
    try:
        return sections, section_bodies(sections), False
    except shapely.errors.GEOSException:
        _log.info("pins: the finished design's outlines put on the %.1f µm grid (GEOS overlay failed)", SNAP_MM * 1000)
    # (the coordinates on the grid, the grid itself not kept: a geometry that carries GEOS's precision grid reopens
    #  from the plan's WKB without it and is built differently — work-package's finding, `plan_reopen_check`)
    snapped = [as_section(shapely.set_precision(shapely.set_precision(s, SNAP_MM), 0.0))
               if s is not None and not s.is_empty else EMPTY for s in sections]
    return snapped, section_bodies(snapped), True


def _lift(secs: list, dz: int, n_total: int) -> list:
    """A body's sections dz layers up, padded with EMPTY to n_total layers (the assembled pose)."""
    out = [EMPTY] * dz + list(secs)
    out = out[:n_total]
    return out + [EMPTY] * (n_total - len(out))


def _main_piece(secs: list, h: float) -> tuple[list, float, float]:
    """(the body's largest 3D piece, its volume, the volume of the rest) — the pieces a cut left apart."""
    groups = section_bodies(secs)
    if len(groups) < 2:
        return list(secs), sum(float(s.area) for s in secs if s is not None and not s.is_empty) * h, 0.0
    parts = [section_parts(x) if x is not None and not x.is_empty else [] for x in secs]
    vol = [sum(parts[k][i].area for k, i in g_) * h for g_ in groups]
    main = int(np.argmax(vol))
    keep = set(groups[main])
    out = []
    for k, ps in enumerate(parts):
        kp = [p for i, p in enumerate(ps) if (k, i) in keep]
        out.append(as_section(shapely.union_all(kp)) if kp else EMPTY)
    return out, float(vol[main]), float(sum(vol) - vol[main])


def _filled(g):
    """A top view with its own loops filled (its outline only)."""
    if g is None or g.is_empty:
        return EMPTY
    return as_section(shapely.union_all([shapely.Polygon(q.exterior) for q in shapely.get_parts(g)
                                         if q.geom_type == "Polygon"]))


def _shed(P: list, C: list, fit: float, R: float, h: float, overlap=None, min_mm3: float = 0.0) -> Optional[list]:
    """v1.4 (process rule): part P (the pin part, or the hole part with C its pin part) without its piece of
    the original joint — its KNOB into C, or its LOOP that C's knob passes through ("we no longer need to keep the
    circular loop geometry"): a piece
    of P's outline (its own loops filled) narrower than the lug (2 R; what an opening of radius R removes) that lies
    mostly (≥ KNOB_INSIDE_SHARE) inside C's outline ⊕ the fit, or that holds the link's `overlap` (where the two
    parts cross).  A vertical cut; the pieces it leaves apart dropped.  None when there is no such piece, it is under
    ``min_mm3``, or it is more than SHED_MAX_SHARE of P (a wide part of P under or inside C stays: C gives way to it,
    as before)."""
    from .joints import _outer, _proj, _vol
    pP, pC = _filled(_proj(P)), _filled(_proj(C))
    if pP.is_empty or pC.is_empty:
        return None
    zone = pC.buffer(_outer(fit) + 1e-4, quad_segs=QUAD)
    if not pP.intersects(zone):
        return None
    core = pP.buffer(-R, quad_segs=QUAD).buffer(R, quad_segs=QUAD)
    narrow = pP.difference(core.buffer(1e-4, quad_segs=QUAD)) if not core.is_empty else pP
    ov = overlap.buffer(_outer(fit) + 1e-4, quad_segs=QUAD) if overlap is not None and not overlap.is_empty else None
    knobs = [q for q in shapely.get_parts(narrow) if q.geom_type == "Polygon" and q.area > 1e-12
             and (q.intersection(zone).area >= KNOB_INSIDE_SHARE * q.area or (ov is not None and q.intersects(ov)))]
    if not knobs:
        return None
    reg = shapely.union_all(knobs).buffer(1e-4, quad_segs=QUAD)
    shapely.prepare(reg)
    cut = [as_section(s.difference(reg)) if s is not None and not s.is_empty and s.intersects(reg)
           else (s if s is not None else EMPTY) for s in P]
    main, v_main, _ = _main_piece(cut, h)
    v_p = _vol(P) * h
    lose_p = v_p - v_main
    if lose_p <= max(1e-15, float(min_mm3)) or lose_p > SHED_MAX_SHARE * v_p:
        return None
    return main


def _place(P: list, C: list, Pproj, avoid_flange, avoid_lug, taken: list, near_pt: tuple, sz: dict, g: float,
           cancel=None) -> dict:
    """Where the pin of one link goes (module doc, step 4): {"ok", "why", "c", "F" (the flange's plan), "lug", "add_mm2",
    "flange_mm", "n_lug"}.  ``avoid_flange``: the plan of the parts that stay in place (not P, not C) — the flange keeps
    g from them; ``avoid_lug``: every other part's plan as assembled (not C) — the lug keeps R + g from it; ``taken``:
    centres of holes C already has."""
    from shapely.ops import nearest_points
    R, f, L, r_hole = sz["R"], sz["fit"], sz["L"], sz["r_hole"]
    res = {"ok": False, "why": "", "c": None}
    if C[0] is None or C[0].is_empty or P[0] is None or P[0].is_empty:
        res["why"] = "both parts must stand on the substrate there"
        return res
    C0, P0 = C[0], P[0]
    omega = C0.buffer(R - L, quad_segs=QUAD)                         # the lug's disc reaches ≥ one line into C
    omega = omega.difference(Pproj.buffer(R + f, quad_segs=QUAD))     # ≥ the fit from P …
    if avoid_lug is not None and not avoid_lug.is_empty:
        omega = omega.difference(avoid_lug.buffer(R + g, quad_segs=QUAD))   # … and the gap from every other part
    for (tx, ty, tr) in taken:                                        # a wall between two holes of C
        omega = omega.difference(shapely.Point(tx, ty).buffer(r_hole + tr + sz["wall"], quad_segs=QUAD))
    if omega.is_empty or omega.area <= 1e-12:
        res["why"] = (f"no room for a pin: the hole and its wall need {2 * R * 1000:,.0f} µm across, "
                      f"{(R + f) * 1000:,.0f} µm clear of the other part")
        return res
    shapely.prepare(omega)
    x0, y0, x1, y1 = omega.bounds
    step = PIN_SEARCH_STEP_L * L
    while ((x1 - x0) / step + 1) * ((y1 - y0) / step + 1) > PIN_SEARCH_MAX_POINTS:
        step *= 1.5
    xs = np.arange(x0 + 0.5 * step, x1, step) if x1 - x0 > step else np.array([0.5 * (x0 + x1)])
    ys = np.arange(y0 + 0.5 * step, y1, step) if y1 - y0 > step else np.array([0.5 * (y0 + y1)])
    X, Y = np.meshgrid(xs, ys)
    pts = shapely.points(X.ravel(), Y.ravel())
    inside = shapely.contains(omega, pts)
    cand = [(float(p.x), float(p.y)) for p, ok in zip(pts, inside) if ok]
    rp = omega.representative_point()
    cand.append((float(rp.x), float(rp.y)))
    # v1.4 (maintainer 17:15): nearest the joint first (`near_pt`: the original link — the pin part keeps its outline plus a
    # short flat flange), then the least lug added among the spots as near to within half a line (1.4's first build
    # put the least added lug first: holes well inside the hole part, long flanges out to them)
    def d_joint(q) -> float:
        return math.hypot(q[0] - near_pt[0], q[1] - near_pt[1])
    inner = omega.buffer(-1e-4, quad_segs=QUAD)                        # the spot of omega nearest the joint, exactly
    if not inner.is_empty:                                            # (the grid alone made mirror links differ)
        q0 = nearest_points(inner, shapely.Point(near_pt))[0]
        cand.append((float(q0.x), float(q0.y)))
    cand.sort(key=d_joint)
    shapely.prepare(C0)
    if avoid_flange is not None and not avoid_flange.is_empty:
        from .joints import _outer
        av = avoid_flange.buffer(_outer(g), quad_segs=QUAD)
        shapely.prepare(av)
    else:
        av = None
    best, last_why = None, "no room for the flange: it would come within the gap of another part"
    for i, (cx, cy) in enumerate(cand[:400]):
        poll()  # a stop point per unit: the user's stop only
        if i % 50 == 0:
            _cancelled(cancel, "articulate_chevron")
        cpt = shapely.Point(cx, cy)
        disc = cpt.buffer(R, quad_segs=QUAD)
        add = float(disc.difference(C0).area)
        q = nearest_points(P0, cpt)[0]
        dist = float(q.distance(cpt))
        if dist < 1e-12:
            continue
        ux, uy = (q.x - cx) / dist, (q.y - cy) / dist
        qin = shapely.Point(q.x + L * ux, q.y + L * uy)               # a line into P
        F = shapely.union_all([disc, qin.buffer(R, quad_segs=QUAD)]).convex_hull
        Fout = F.difference(P0)
        if av is not None and Fout.intersects(av):
            continue
        share = add / max(math.pi * R * R, 1e-12)
        band = int(d_joint((cx, cy)) / (0.5 * L))
        if best is not None and band > best[0][0]:
            break                                                     # every spot further from the joint
        key = (band, 0.0 if share <= LUG_NONE_SHARE else round(share, 2), dist)
        if best is None or key < best[0]:
            best = (key, (cx, cy), F, disc, add, dist)
    if best is None:
        res["why"] = last_why
        return res
    _key, c, F, disc, add, dist = best
    n_c = 0
    for k, s in enumerate(C):
        if s is None or s.is_empty or not s.intersects(disc):
            break
        n_c = k + 1
    res.update(ok=True, c=c, F=as_section(F), lug=disc, add_mm2=add, flange_mm=dist + R, n_lug=max(n_c, sz["k_lug"]))
    return res


def _keep_open(info: list, offsets: dict, n: int, k_f: int) -> list:
    """Per layer of the printed layout, where nothing may grow: over each flange (its plan ⊕ the fit outside the pin
    part's own top view, from the flange's top up — the room of the part set on it — except the pin itself) and every
    hole through a hole part."""
    from .joints import _outer
    out = []
    for k in range(n):
        gs = []
        for e in info:
            if e.get("kind_") != "pin" or e.get("c") is None:
                continue
            cx, cy = e["c"]
            s_ = e["sz"]
            if k >= k_f:
                pin = shapely.Point(cx, cy).buffer(s_["sec"], quad_segs=PIN_DISC_SEGS)
                gs.append(e["F"].buffer(s_["fit"], quad_segs=QUAD).difference(e["P_proj"]).difference(pin))
            off = offsets.get(e["C"], (0.0, 0.0))
            gs.append(shapely.Point(cx + off[0], cy + off[1]).buffer(_outer(s_["r_hole"]), quad_segs=QUAD))
        out.append(_union(gs))
    return out


def articulate_pins(stack: SectionStack, profile: Any, *, intent: str = "preserve", material: str = "ceramic",
                    gap_um: Optional[float] = None, bodies: Optional[list] = None, cancel=None, progress=None,
                    loose_in_place: bool = False, join_hooked: bool = True, slot_forms: tuple = SLOT_FORMS,
                    **_ignored) -> tuple[SectionStack, OpReport]:
    """G5 with ``joints="pins"`` — the module doc.  Returns (the printed layout, its report); the report's op is
    "articulate_chevron" so the Jointed output, its hold gate and the app read it as before.  ``loose_in_place``:
    the loose links of a design with loops are cut apart in place, as 1.6.0 did (the optimizer's fallback when the
    design that lays them apart does not print).  ``join_hooked`` (v1.7 work-package): False reads the original as the
    optimizer does since user/process answer of recorded date ("separate parts") — only a link the original locks gets a
    joint, one it only hooks is separate parts (`hold.original_holds`); True (the operator's default, as 1.6) joins a
    hooked link too.  ``slot_forms`` (v1.7 work-package): the slotted forms a held link with no pin may take — "standing"
    (work-package's loop with a channel) and "flat" (the flat slotted ring); the easier to print of those allowed is taken."""
    from .hold import LEVEL_RANK, body_points, free_words, hold_check, in_plane_held, original_holds
    from .joints import (MATERIALS, PLATE_MM, _find_links, _ids, _min_gap, _outer, _proj, _translate_secs, _vol, dir_words,
                         joint_fit_mm, joint_gap_mm, jointed_title, material_text, printed_layout)
    if material not in MATERIALS:
        raise ValueError(f"material must be one of {tuple(MATERIALS)} (got {material!r})")
    t_start = time.perf_counter()
    src = stack
    stack = sanitize_stack(stack)
    n = stack.n_layers
    nb = numbers(profile, n)
    L, h = nb["L"], nb["h"]
    g, gap_how = joint_gap_mm(profile, material, n_layers=n, gap_um=gap_um)
    fit, fit_how = joint_fit_mm(profile)
    sz = pin_hole_sizes(profile, n, fit)
    k_f = int(sz["k_f"])
    d_ = float(profile.droplet_mm)
    sizes = [sz] + [pin_hole_sizes(profile, n, fit, arc_mm=a) for a in
                    np.arange(sz["arc"] - 0.5 * d_, 0.5 * d_ - 1e-9, -0.5 * d_)]   # narrower pins, half a droplet less
    plate_mm = float(getattr(profile, "plate_mm", None) or PLATE_MM)
    params = {"joints": "pins", "material": material, "gap_um": round(g * 1000, 2), "fit_um": round(fit * 1000, 2),
              "intent": intent, "pin_um": round(2 * sz["r_print"] * 1000, 1), "hole_um": round(2 * sz["r_hole"] * 1000, 1),
              "lug_um": round(2 * sz["R"] * 1000, 1), "flange_um": round(k_f * h * 1000, 1)}
    rep = OpReport(op="articulate_chevron", params=params)
    if bodies is not None:
        body_secs = [[sanitize_section(s) for s in b] for b in bodies]
        if any(len(b) != n for b in body_secs):
            raise ValueError("bodies: every body needs one geometry per layer of the stack")
    else:
        from .joints import _body_sections
        body_secs = _body_sections(stack, section_bodies(stack.sections))
    nbod = len(body_secs)
    rep.elements_before = {"bodies": nbod}
    if nbod < 2:
        rep.summary = "Nothing to articulate: the design is one body."
        rep.elements_after = {"bodies": nbod, "joints": 0}
        return derive(src, op="articulate_chevron", params=params), rep
    z = list(stack.z_mm)
    _at("reading how the original's parts hold together")
    hold0 = hold_check(body_secs, h, cancel=cancel)
    pts0 = body_points(body_secs)
    raw = [list(b) for b in body_secs]                 # v1.5: the bodies as modelled, before any support
    for b in range(nbod):                              # (v1.6 work-package: as designed, as G5's own first stand)
        body_secs[b], _ = support_below(body_secs[b], profile, cancel=cancel, printed_holes=False)
    base = list(body_secs)
    _at("finding the links between the parts")
    links = _find_links(base, z, g, cancel)
    vols = [_vol(b) for b in base]

    def held0(a, b) -> str:
        r = hold0.pair(a, b) if hasattr(hold0, "pair") else None
        return (r or {}).get("level") or "loose"

    def joins(level: str) -> bool:
        # v1.7 work-package (process rule, "separate parts"): with ``join_hooked`` False only a link the original
        # locks gets a joint; one it only hooks (one way off) is separate parts, as a loose one (`hold.original_holds`)
        return level != "loose" if join_hooked else original_holds(level)
    joined = [i for i, ln in enumerate(links) if joins(held0(ln["arch"], ln["tongue"]))]
    # v1.4 (process rule–18:30): when the original's links have loops, each pin stands in the loop's own hole
    # (`_loop_pins`); a design with none keeps the pin and new hole below
    if any(loop_hole(raw, int(links[i]["arch"]), int(links[i]["tongue"])) is not None for i in joined):
        return _loop_pins({"stack": stack, "profile": profile, "base": base, "raw": raw, "links": links, "rep": rep,
                           "hold0": hold0,
                           "held0": held0, "joins": joins, "pts0": pts0, "cancel": cancel, "n": n, "nbod": nbod, "g": g,
                           "gap_how": gap_how, "L": L, "h": h, "plate_mm": plate_mm, "material": material,
                           "t_start": t_start, "loose_in_place": bool(loose_in_place),
                           "slot_forms": tuple(slot_forms or ())})
    level, clash = pin_roles(nbod, [links[i] for i in joined], vols)
    clash = {joined[i] for i in clash}
    forced_loose: dict = {}                            # link index → why (from an earlier round)
    rounds = 0
    while True:
        rounds += 1
        bodies_ = [list(b) for b in base]
        info: list = []                                # per link: {...}
        for i, ln in enumerate(links):
            a, b = int(ln["arch"]), int(ln["tongue"])
            e = {"i": i, "a": a, "b": b, "orig": held0(a, b), "kind": ln["kind"]}
            if not joins(e["orig"]):                   # (v1.7 work-package: with join_hooked False, a hooked one too)
                e.update(kind_="separate")
            elif i in clash:
                e.update(kind_="loose", why="a pin there would need one of the parts at two heights (an odd loop of "
                                            "linked parts)")
            elif i in forced_loose:
                e.update(kind_="loose", why=forced_loose[i])
            else:
                P, C = (a, b) if level.get(a) == 0 else (b, a)
                e.update(kind_="pin", P=P, C=C)
            info.append(e)
        # 3a. shed (v1.4, process rule: "the manta body stay mostly unchanged aside from a flat partition with
        # the pin coming out orthogonally … reduce the material lost in the space between the body and tips"): a pin
        # part drops its piece of the original joint that reaches into its hole part (the knob through the hole part's
        # loop, or its own loop that the hole part's knob passes through); the hole part likewise (its lug takes the
        # place of its end)
        shed: dict = {}                                # link index → mm³ the pin part dropped
        shed_c: dict = {}                              # hole part → mm³ it dropped
        for e in info:
            if e["kind_"] != "pin":
                continue
            _cancelled(cancel, "articulate_chevron")
            P, C = e["P"], e["C"]
            r_ = _shed(bodies_[P], bodies_[C], sz["fit"], sz["R"], h, overlap=links[e["i"]].get("overlap"),
                       min_mm3=L ** 3)
            if r_ is not None:
                shed[e["i"]] = max(0.0, (_vol(bodies_[P]) - _vol(r_)) * h)
                e["shed_mm3"] = shed[e["i"]]
                bodies_[P] = r_
            r_ = _shed(bodies_[C], bodies_[P], sz["fit"], sz["R"], h, overlap=links[e["i"]].get("overlap"),
                       min_mm3=L ** 3)
            if r_ is not None:
                shed_c[C] = shed_c.get(C, 0.0) + max(0.0, (_vol(bodies_[C]) - _vol(r_)) * h)
                bodies_[C] = r_
        # 3. clear: each hole part gives way to its pin parts (one vertical cut), the pieces it leaves apart dropped
        dropped: dict = {}
        cut_fail: dict = {}
        for C in sorted({e["C"] for e in info if e["kind_"] == "pin"}):
            _cancelled(cancel, "articulate_chevron")
            Ps = [e["P"] for e in info if e["kind_"] == "pin" and e["C"] == C]
            region = _union([_proj(bodies_[P]) for P in Ps]).buffer(_outer(sz["fit"]) + 1e-4, quad_segs=QUAD)
            shapely.prepare(region)
            cut = [as_section(s.difference(region)) if s is not None and not s.is_empty and s.intersects(region)
                   else (s if s is not None else EMPTY) for s in bodies_[C]]
            main, v_main, v_rest = _main_piece(cut, h)
            v0 = _vol(base[C]) * h
            lost = v0 - v_main
            if v0 > 0 and lost > CUT_MAX_SHARE * v0:
                cut_fail[C] = (f"clearing the pin part away would cut {100 * lost / v0:.0f} % of part "
                               f"{C + 1} off")
                continue
            bodies_[C] = main
            dropped[C] = v_rest + shed_c.get(C, 0.0)
        for e in info:
            if e["kind_"] == "pin" and e["C"] in cut_fail:
                e.update(kind_="loose", why=cut_fail[e["C"]])
        cleared = list(bodies_)                        # (each part as cleared, before its flanges, pins and lugs)
        # 4. the joints, link by link (the links of the largest pin part first)
        holes: dict = {}                               # C → [(cx, cy)]
        pins_of: dict = {}                             # P → [(cx, cy)]
        order = sorted([e for e in info if e["kind_"] == "pin"], key=lambda e: (-vols[e["P"]], e["i"]))
        moved = {e["C"] for e in order}
        for e in order:
            _cancelled(cancel, "articulate_chevron")
            P, C = e["P"], e["C"]
            stay = [x for x in range(nbod) if x not in (P, C) and x not in moved]
            others = [x for x in range(nbod) if x not in (P, C)]
            av_f = _union([_proj(bodies_[x]) for x in stay])
            # (v1.4: the lug sits k_f layers up — the other pin parts' flanges below it are no obstacle)
            av_l = _union([_proj(bodies_[x] if x in moved else bodies_[x][k_f:]) for x in others])
            from .joints import _link_point
            pt = _link_point(base, links[e["i"]])
            # v1.4 (17:15): the widest pin that has room AT THE JOINT (a lug added to the hole part where it needs
            # one); 1.4's first build preferred a hole inside the part's own material, wherever that was
            r, s_ = None, None
            for s_try in sizes:
                r_try = _place(bodies_[P], bodies_[C], _proj(cleared[P]), av_f, av_l, holes.get(C, []), pt, s_try, g,
                               cancel)
                if r_try["ok"]:
                    r, s_ = r_try, s_try
                    break
                if s_try is sizes[0]:
                    why0 = r_try["why"]
            if r is None:
                e.update(kind_="loose", why=why0)
                continue
            cx, cy = r["c"]
            n_lug = int(r["n_lug"])
            k_top = min(n, k_f + n_lug + int(s_["k_over"]))
            pin = shapely.Point(cx, cy).buffer(s_["sec"], quad_segs=PIN_DISC_SEGS if not s_["traced"] else QUAD)
            hole = shapely.Point(cx, cy).buffer(_outer(s_["r_hole"]), quad_segs=QUAD)     # (the circle inside it)
            Pn = list(bodies_[P])
            for k in range(k_f):
                Pn[k] = _union([Pn[k], r["F"]])
            for k in range(k_f, k_top):
                Pn[k] = _union([Pn[k], pin])
            Cn = list(bodies_[C])
            # v1.4 (17:15): the lug closes over what is left of the original joint's loop beside it — the hull of the
            # disc and the hole part's own top view there, one line past the disc, clear of the pin part (the fit) and
            # of every other part (the gap)
            reach = shapely.Point(cx, cy).buffer(s_["R"] + L, quad_segs=QUAD)
            near_c = _proj(Cn).intersection(reach)
            lug = shapely.union_all([r["lug"], near_c]).convex_hull.intersection(reach)
            lug = lug.difference(_proj(cleared[P]).buffer(_outer(s_["fit"]) + 1e-4, quad_segs=QUAD))
            if av_l is not None and not av_l.is_empty:
                lug = lug.difference(av_l.buffer(_outer(g) + 1e-4, quad_segs=QUAD))
            lug = _union([lug, r["lug"]])
            for k in range(n):
                s = Cn[k]
                if k < n_lug:
                    s = _union([s, lug])
                if s is not None and not s.is_empty and s.intersects(hole):
                    s = as_section(s.difference(hole))
                Cn[k] = s
            bodies_[P], bodies_[C] = Pn, Cn
            holes.setdefault(C, []).append((cx, cy, s_["r_hole"]))
            pins_of.setdefault(P, []).append((cx, cy))
            e.update(c=(cx, cy), F=r["F"], n_lug=n_lug, k_top=k_top, add_mm3=float(r["add_mm2"]) * n_lug * h,
                     flange_mm=float(r["flange_mm"]), sz=s_, P_proj=_proj(cleared[P]))
        moved = {e["C"] for e in info if e["kind_"] == "pin"}
        # a hole part whose links all went loose stays in place: a flange laid under it (when it was still to move)
        # gives way — that link goes loose too, and the round is made again
        clash_f = [e for e in info if e["kind_"] == "pin" and any(
            x not in moved and x not in (e["P"], e["C"]) and not _proj(bodies_[x]).is_empty and
            e["F"].distance(_proj(bodies_[x])) < 0.99 * g for x in range(nbod))]
        if clash_f and rounds <= PIN_ROUNDS:
            for e in clash_f:
                forced_loose[e["i"]] = "its flange would run under a part that stays where it is"
            continue
        # loose and separate links: the part that gives way (the hole part, else the smaller) is cut clear by g
        apart_sep: set = set()                         # v1.7 work-package: separate parts laid apart, whole
        for e in info:
            if e["kind_"] == "pin":
                continue
            a, b = e["a"], e["b"]
            Y, X = (a, b) if (level.get(a) == 1 or (level.get(b) != 1 and vols[a] <= vols[b])) else (b, a)
            px, py = _proj(bodies_[X]), _proj(bodies_[Y])
            if px.is_empty or py.is_empty or px.distance(py) >= g:
                e["cut_mm3"] = 0.0
                continue
            if e["kind_"] == "separate" and not loose_in_place:
                # v1.7 work-package (work-package's finding; process rule: separate bodies are "split and spread", never
                # cut): a part the original does not hold prints laid apart on the plate, whole
                p_ = Y if Y not in moved else X
                e.update(apart=p_, cut_mm3=0.0, apart_why=f"where they are they come within the {g * 1000:.0f} µm "
                                                          "print gap of each other, so one prints laid apart, whole")
                apart_sep.add(p_)
                continue
            region = px.buffer(_outer(g) + 1e-4, quad_segs=QUAD)
            cut = [as_section(s.difference(region)) if s is not None and not s.is_empty and s.intersects(region)
                   else (s if s is not None else EMPTY) for s in bodies_[Y]]
            main, v_main, _ = _main_piece(cut, h)
            e["cut_mm3"] = max(0.0, (_vol(bodies_[Y]) * h - v_main))
            e["gives_way"] = Y
            bodies_[Y] = main
        # 5. layout: the hole parts print away from their places
        offsets: dict = {}
        units = [[b] for b in range(nbod)]
        if moved or apart_sep:
            lay = printed_layout(bodies_, units, {b: True for b in moved | apart_sep}, g, L, plate_mm, cancel=cancel)
            fail_lay = [b for b, off in lay.items() if off is None]
            if fail_lay and rounds <= PIN_ROUNDS and any(e["kind_"] == "pin" and e["C"] in fail_lay for e in info):
                for e in info:
                    if e["kind_"] == "pin" and e["C"] in fail_lay:
                        forced_loose[e["i"]] = f"no free spot on the {plate_mm:g} mm plate to print part {e['C'] + 1} apart"
                continue
            offsets = {b: off for b, off in lay.items() if off is not None}
        # 5b. every part stands on its own as it prints (its slopes; small parts printed as drop columns kept within
        #     the step: `stand`), never into the gap around the other parts, a hole, or the room over a flange
        printed = [_translate_secs(bodies_[b], *offsets[b]) if b in offsets else bodies_[b] for b in range(nbod)]
        keep = _keep_open(info, offsets, n, k_f)
        for b in range(nbod):
            _cancelled(cancel, "articulate_chevron")
            near = [x for x in range(nbod) if x != b and _proj(printed[x]).distance(_proj(printed[b])) < 2.0 * g]
            ex = []
            for k in range(n):
                gs = [printed[x][k].buffer(_outer(g), quad_segs=QUAD) for x in near
                      if printed[x][k] is not None and not printed[x][k].is_empty]
                if keep[k] is not None and not keep[k].is_empty:
                    gs.append(keep[k])
                ex.append(_union(gs))
            secs = [as_section(s.difference(ex[k])) if s is not None and not s.is_empty and not ex[k].is_empty and
                    s.intersects(ex[k]) else s for k, s in enumerate(printed[b])]
            secs, _a, _w = stand(secs, profile, exclude=ex, cancel=cancel)
            for _ in range(2):                         # v1.4: `stand`'s widening (last) can leave a step — stand again
                if not count_fail_layers(secs, profile, reach_check=True, slicer_noise=True):
                    break
                secs, _a, _w = stand(secs, profile, exclude=ex, cancel=cancel)
            printed[b] = secs
        bodies_ = [_translate_secs(printed[b], -offsets[b][0], -offsets[b][1]) if b in offsets else printed[b]
                   for b in range(nbod)]
        # 6. the assembled pose: every hole part back over its pins, k_f layers up
        n_a = n + k_f
        asm = [_lift(bodies_[b], k_f if b in moved else 0, n_a) for b in range(nbod)]
        pairs = sorted({(min(e["a"], e["b"]), max(e["a"], e["b"])) for e in info})
        hfin = hold_check(asm, h, pairs=pairs, cancel=cancel)
        bad = []
        for e in info:
            rec = hfin.pair(e["a"], e["b"]) or {"level": "loose", "free": [], "lifts": None}
            e["hold"] = rec
            if e["kind_"] == "pin":
                recp = hfin.pair(e["C"], e["P"]) or rec
                e["lifts"] = recp.get("lifts")
                if not in_plane_held(rec):
                    bad.append(e)
        if bad and rounds <= PIN_ROUNDS:
            for e in bad:
                forced_loose[e["i"]] = f"set on its pin, part {e['C'] + 1} {free_words(e['hold'].get('free') or [])}"
            continue
        break
    sections = [_union([printed[b][k] for b in range(nbod)]) for k in range(n)]
    _at("counting the printed parts of the finished design")
    sections, bodies_after, snapped_out = robust_sections(sections)          # v1.7 work-package (L-4a)
    out = derive(stack, sections=sections, op="articulate_chevron", params=params)
    # where a later repair of the layout may not grow: the room the hole part needs over each flange and around the
    # pin, and every hole
    out.meta["keep_open"] = _keep_open(info, offsets, n, k_f)
    out.meta["traced"] = [{"k0": int(k_f), "k1": int(e["k_top"]) - 1,
                           "xy": (float(e["c"][0] + offsets.get(e["P"], (0.0, 0.0))[0]),
                                  float(e["c"][1] + offsets.get(e["P"], (0.0, 0.0))[1])),
                           "r": float(0.5 * e["sz"]["r_print"])}
                          for e in info if e.get("kind_") == "pin" and e.get("c") is not None and e["sz"].get("traced")]
    # checks
    bad_layers = count_fail_layers(out.sections, profile, reach_check=True, slicer_noise=True)
    gaps = []
    projs = [_proj(b) for b in printed]
    for a in range(nbod):
        for b in range(a + 1, nbod):
            if projs[a].distance(projs[b]) >= 1.5 * g:
                continue
            d_, kk = _min_gap(printed[a], printed[b])
            if math.isfinite(d_):
                gaps.append((d_, a, b, kk))
    min_gap = min((d_ for d_, *_ in gaps), default=math.inf)
    n_after = len(bodies_after)
    # the report: one entry per link, as `joints` writes them (the app's lines, the link map, the hold gate)
    asm_xy = [bodies_[b] for b in range(nbod)]
    apts = body_points(asm_xy)
    links_rep = []
    for e in info:
        links_rep.append(_entry(e, e.get("sz") or (sizes[-1] if e["kind_"] == "loose" else sz), g, h, offsets,
                                dropped, level, apts))
    title = jointed_title(links_rep, n_parts=nbod)
    n_pin = sum(1 for e in info if e["kind_"] == "pin")
    n_loose = sum(1 for e in info if e["kind_"] == "loose")
    n_sep = sum(1 for e in info if e["kind_"] == "separate")
    rep.params.update({
        "links": links_rep, "jointed_label": title, "jointed_long": title, "links_total": len(info),
        "links_jointed": n_pin, "links_pins": n_pin, "links_loose": n_loose, "links_separate": n_sep,
        "fused_links": 0, "fit_basis": fit_how, "gap_basis": gap_how, "styles": {"pin": n_pin},
        "min_gap_um": None if not math.isfinite(min_gap) else round(min_gap * 1000, 2),
        "steps_over_limit": len(bad_layers), "material_label": material_text(material, profile),
        "pin_sizes_um": {k: round(float(v) * 1000, 1) for k, v in sz.items() if k in ("arc", "r_print", "r_hole", "wall",
                                                                                     "R", "room")},
        "roles": {str(b + 1): ("pin" if lv == 0 else "hole") for b, lv in sorted(level.items())}, "rounds": rounds})
    if offsets:
        rep.params["assembly"] = {
            "fit_um": round(fit * 1000, 2), "fit_basis": fit_how, "plate_mm": plate_mm, "print_gap_um": round(g * 1000, 2),
            "lift_layers": k_f,
            "moved": [{"ids": [b], "offset_mm": [round(offsets[b][0], 6), round(offsets[b][1], 6)]}
                      for b in sorted(offsets)],
            "bodies": [{"ids": [b], "point": apts[b],
                        "offset_mm": [round(offsets[b][0], 6), round(offsets[b][1], 6)] if b in offsets else [0.0, 0.0],
                        "dz_layers": k_f if b in offsets and b in moved else 0} for b in range(nbod)]}
    rep.params["hold"] = {"original": {"bodies": len(hold0.bodies), "held": hold0.n_held},
                          "design": {"bodies": len(hfin.bodies), "held": hfin.n_held},
                          "pitch_um": round(hfin.pitch_mm * 1000, 2), "rounds": rounds, "body_points": pts0,
                          "seconds": round(hold0.seconds + hfin.seconds, 1),
                          "pose": "assembled" if offsets else "as printed"}
    v0, v1 = volume_mm3(stack), volume_mm3(out)
    rep.added_mm3, rep.removed_mm3 = max(0.0, v1 - v0), max(0.0, v0 - v1)
    iou = volume_iou(stack, out)
    rep.params["volume_iou"] = None if iou is None else round(iou, 4)
    rep.params["timing_s"] = {"total": round(time.perf_counter() - t_start, 1)}
    rep.elements_after = {"bodies": int(n_after), "joints": len(info), "fused_links": 0, "links": len(info),
                          "moving_links": n_pin, "pin_links": n_pin, "loose_links": n_loose, "separate_links": n_sep,
                          "assembled_links": n_pin, "title": title}
    if n_pin == 0 and n_loose:
        rep.summary = (f"{title}: no pin fits at this size, so the parts print loose, {g * 1000:.0f} µm open; each link "
                       "says why.")
    elif n_pin == 0:
        rep.summary = f"{title}: the parts stay apart, as the original's do."
    else:
        pins_um = sorted({float(x["pin_um"]) for x in links_rep if x.get("pin_um")}, reverse=True)
        rep.summary = (f"{title}: {n_pin} pin{'s' if n_pin != 1 else ''} — "
                       + " / ".join(f"{u:.0f}" for u in pins_um) + f" µm pins on {k_f * h * 1000:.0f} µm flanges, "
                       f"each through a hole {fit * 1000:.0f} µm wider all round; the parts with holes print apart and "
                       "are set on the pins"
                       + (f"; {n_loose} loose" if n_loose else "") + (f"; {n_sep} separate, as in the original"
                                                                      if n_sep else "") + ".")
    # v1.4 (gate check, 2026-11-08): say so when a part gave way — the vertical cut takes the original joint's loop or
    # bridge where the parts met (maintainer 09:06: "we no longer need to keep the circular loop geometry"), and that can
    # close an opening the original had (the element counts show it; this line says why)
    gave = sorted({e["C"] for e in info if e["kind_"] == "pin" and float(dropped.get(e["C"]) or 0.0) > 0}
                  | {e["gives_way"] for e in info if e["kind_"] != "pin" and e.get("gives_way") is not None
                     and float(e.get("cut_mm3") or 0.0) > 0})
    if gave:
        rep.summary += (f" Part{'s' if len(gave) > 1 else ''} {', '.join(str(b + 1) for b in gave)} gave way with a "
                        "vertical cut where the parts met: the original joint's loop or bridge there is gone.")
    knobs = sorted({(e["P"], e["C"]) for e in info if e["kind_"] == "pin" and float(e.get("shed_mm3") or 0.0) > 0})
    if knobs:
        rep.summary += (" " + "; ".join(f"part {P + 1} dropped the original joint's knob or loop where it met part "
                                        f"{C + 1}" for P, C in knobs).capitalize() + " (the flange and pin take its "
                        "place).")
    det = [f"pin: the widest single drop column (ArcR {sz['arc'] * 1000:.0f} µm, printed {2 * sz['r_print'] * 1000:.0f} µm"
           f" across); hole {2 * sz['r_hole'] * 1000:.0f} µm ({fit_how}); wall {sz['wall'] * 1000:.0f} µm; flange "
           f"{k_f} layers ({k_f * h * 1000:.0f} µm) on the substrate [ASSUMED]",
           f"gap between parts as printed: {gap_how}",
           "roles: " + ", ".join(f"part {b + 1} {'pins' if lv == 0 else 'holes'}" for b, lv in sorted(level.items()))
           + " (from the largest part, alternating)"]
    det += [x["text"] for x in links_rep]
    det.append(f"hold check (ours), assembled: the original holds {hold0.n_held} of {len(hold0.bodies)} parts, this "
               f"design {hfin.n_held} of {len(hfin.bodies)}")
    det.append(f"closest the parts come as printed: {min_gap * 1000:.0f} µm (target ≥ {g * 1000:.0f} µm)"
               if math.isfinite(min_gap) else "the parts never share a layer")
    if snapped_out:                                    # v1.7 work-package (L-4a): said, never silent
        det.append(f"the finished design's outlines are on a {SNAP_MM * 1000:.1f} µm grid: two near-identical outlines "
                   "on neighbouring layers stopped the geometry library's overlay as they were")
        rep.params["outlines_snapped_um"] = round(SNAP_MM * 1000, 3)
    rep.details = det
    warns = []
    if math.isfinite(min_gap) and min_gap < g * (1 - 1e-6):
        warns.append(f"parts come within {min_gap * 1000:.0f} µm (< {g * 1000:.0f} µm)")
    if bad_layers:
        warns.append(f"{len(bad_layers)} layer(s) step out past the critical angle (first k={bad_layers[0]})")
    if n_after < nbod:
        warns.append(f"body count {nbod} expected, {n_after} found: some parts print as one piece")
    rep.warnings = warns
    return out, rep


# ---------------------------------------------------------------------------------------------------------------------
# v1.4 (process rule–18:30): the PIN STANDS IN THE LOOP THE PART ALREADY HAS
# ---------------------------------------------------------------------------------------------------------------------
#: [ASSUMED] the pin's clearance in its hole, per side, as a share of the droplet — maintainer 18:15 ("for a good fit, the pin
#: and hole dimensions should also be toleranced") and his answer: 15 µm, half a droplet at preset 300 — until the joint
#: coupon's fit row is printed (the preset's ``joint_fit_um`` then sets it)
PIN_CLEAR_D = 0.5
#: [ASSUMED] the pad under a loop (user/process answer, mapping 3 "for a bit of extra material strength"): the loop part's own
#: outline within this many lines of its hole
PAD_L = 1.5
#: [ASSUMED] the grid (mm) the parts of a loose link are put on before the in-place test (`_loop_pins`): 0.1 µm, far
#: under a droplet; it only keeps near-coincident sliced outlines from multiplying in the unions (ours)
SNAP_MM = 1e-4
#: [ASSUMED] the smallest pin is one drop column: its Arc's radius as a share of the droplet (the parametric files'
#: column, ArcR = droplet / 2), printed as the drop model prints it (`one_drop_printed_mm`) — process rule
#: (design rule), asked "Pin size floor: 90 µm, or about 85 µm as the drop model gives": "sounds fine", read as yes to lowering
PIN_ONE_DROP_ARC_D = 0.5


def one_drop_printed_mm(profile: Any) -> float:
    """One drop's printed radius (mm) by the v1.6 drop model (`model.printed_arc_radius_for` of the one-drop column,
    ArcR = `PIN_ONE_DROP_ARC_D` · droplet, i.e. the Arc's stroke / 2): 27.5 µm at preset 300, 28.15 µm at 300-LFP /
    300-NMC (ours)."""
    return float(printed_arc_radius_for(profile, PIN_ONE_DROP_ARC_D * float(profile.droplet_mm)))


def pin_need_mm(profile: Any, clear: float) -> float:
    """The width (mm) of the smallest hole that takes a pin: one drop as it prints and the fit each side, 2 · (one
    drop's printed radius + fit) — design rule [ASSUMED] (was 2 · (droplet + fit), 90 µm): 85.0 µm at preset 300, 86.3 µm at
    300-LFP / 300-NMC with the 15 µm fit (ours)."""
    return 2.0 * (one_drop_printed_mm(profile) + float(clear))


def pin_clearance_mm(profile: Any) -> tuple[float, str]:
    """(the pin's clearance in its hole per side, mm; how it was chosen): the preset's ``joint_fit_um`` (the joint
    coupon's fit row) when it has one, else half a droplet [ASSUMED] (process rule: 15 µm at preset 300)."""
    v = getattr(profile, "joint_fit_um", None)
    if v:
        return float(v) / 1000.0, f"{float(v):g} µm (the preset's joint fit)"
    d = float(profile.droplet_mm)
    return PIN_CLEAR_D * d, (f"{PIN_CLEAR_D * d * 1000:.0f} µm = half a droplet [ASSUMED until the joint coupon's fit "
                             "row is printed]")


def loop_hole(base: list, a: int, b: int, taken: Optional[list] = None) -> Optional[dict]:
    """The link's LOOP: a hole through one part's top view (a vertical shaft clear on every layer) that the other part
    reaches into — the original joint's knob through the loop.  {"C": the part with the loop, "P": the other, "H": the
    hole's polygon, "r_in": its inscribed radius (mm), "c": the inscribed circle's centre}; the widest such hole of the
    two parts; None when neither part has one.  ``taken``: [(part, hole polygon)] already holding another link's pin —
    those holes are passed over, so the link takes its next hole (two pins never stand in one hole)."""
    from .joints import _proj
    best = None
    for X, Y in ((a, b), (b, a)):
        for q in shapely.get_parts(_proj(base[X])):
            if q.geom_type != "Polygon":
                continue
            for ring in q.interiors:
                H = shapely.Polygon(ring)
                if H.area <= 1e-12:
                    continue
                if taken and any(C_ == X and H.intersection(H_).area > 1e-12 for C_, H_ in taken):
                    continue
                shapely.prepare(H)
                if not any(s is not None and not s.is_empty and s.intersects(H) for s in base[Y]):
                    continue
                mic = shapely.maximum_inscribed_circle(H)
                c = tuple(float(v) for v in mic.coords[0])
                r_in = float(shapely.Point(c).distance(shapely.Point(mic.coords[1])))
                if best is None or r_in > best["r_in"]:
                    best = {"C": X, "P": Y, "H": H, "r_in": r_in, "c": c}
    return best


def _tenth_um(mm: float) -> float:
    """A width in mm on the program's 0.1 µm geometry grid (`SNAP_MM`), in µm."""
    return float(f"{float(mm) * 1000.0:.1f}")


def hole_um_text(hole_um: float, need_um: float) -> str:
    """A hole's width for a line that compares it with the width a pin needs: whole µm, or to 0.1 µm when whole µm
    would read as the need while the hole is under it (FOLLOWUPS_v1.7a row L: "89.8 µm …; needs 90 µm", never
    "90 µm …; needs 90 µm")."""
    h, n = float(hole_um), float(need_um)
    if f"{h:.0f}" == f"{n:.0f}" and round(h, 1) < round(n, 1):
        return f"{h:.1f}"
    return f"{h:.0f}"


def _strut_clash_why(F, low, c, pz: dict, strut, pad, low_parts: list, bodies_: list, g: float) -> str:
    """Why a pin's strut, pad and pin (``F``, after the print gap ``g`` round the other parts at its height was taken
    out) cannot be made — the piece that comes within the gap and how close, measured (FOLLOWUPS_v1.7a row J: every
    such link read "its strut would run into another part", also where the pin itself stood within the gap of
    another part's wire through the same hole, ours).  The strut has one route: straight from the nearest point of
    its part's lowest layers to the pin."""
    from .joints import _proj
    pc = shapely.Point(c)
    near = min(low_parts, key=lambda x: _proj(bodies_[x]).distance(pc))
    av = _proj(bodies_[near])
    who = f"part {near + 1}"
    if not F.covers(pc):
        d_ = float(pc.distance(av)) - float(pz["r_print"])
        return (f"its pin would stand {max(0.0, d_) * 1000:.0f} µm from {who} (closer than the {g * 1000:.0f} µm print "
                f"gap)")
    if pad.distance(av) < g and F.geom_type == "MultiPolygon":
        return (f"the pad under its loop would come {float(pad.distance(av)) * 1000:.0f} µm from {who} (closer than "
                f"the {g * 1000:.0f} µm print gap): what is left of it is in pieces")
    return (f"its strut would run into {who} ({float(strut.distance(av)) * 1000:.0f} µm from it, closer than the "
            f"{g * 1000:.0f} µm print gap; its one route is straight from its part's base to the pin)")


def _whole_pad(F, low, c) -> bool:
    """Whether a pin's strut, pad and pin ``F`` (after a cut) still make one piece that reaches its part's lowest layers
    ``low`` and covers the pin's centre ``c``."""
    return F.intersects(low) and F.covers(shapely.Point(c)) and F.geom_type != "MultiPolygon"


def _print_clash(pins: list, printed: list, offsets: dict, g: float) -> list:
    """design rule (FOLLOWUPS_v1.7a row J), step 5c: [(pin entry, part, mm)] for each pin let through as assembled
    (``print_near``) that still comes within the print gap ``g`` of that part WHERE BOTH PRINT — its strut, pad and
    pin (``F``, moved to its part's printed place) against the other part as it prints (``printed``: laid out, and
    turned when it prints turned)."""
    import shapely.affinity as aff
    from .joints import _proj
    out = []
    for e in pins:
        if not e.get("print_near") or e.get("F") is None:
            continue
        dx, dy = offsets.get(e["P"], (0.0, 0.0))
        Fp = aff.translate(e["F"], dx, dy) if (dx or dy) else e["F"]
        for x in e["print_near"]:
            px = _proj(printed[x])
            if px.is_empty:
                continue
            d_ = float(Fp.distance(px))
            if d_ < g:
                out.append((e, x, d_))
    return out


def loop_pin_size(profile: Any, r_in: float, clear: float) -> Optional[dict]:
    """The pin for a hole of inscribed radius `r_in` (mm), `clear` all round at the hole's narrowest (maintainer 18:15: "a
    vertical pillar that fits in that pre-existing geometry … toleranced"): printed radius ``r_print`` = r_in − clear.

    v1.5 (process rule: the pin "should be solid once printed, not hollow … a circular print, or a pillar like
    we have on our test coupons, depending on the size"):
    * a **pillar** (``column``: one Arc a layer, its section a disc of the Arc's radius ``r_sec`` = ArcR =
      `arc_radius_for_printed`(r_print) = r_print − stroke/2 + droplet/2, the v1.6 drop model) while that Arc leaves no
      core unsprayed — 2 · (ArcR − droplet/2) ≤ PIN_CORE_MAX_D · droplet;
    * wider, a **circular print** (``traced``: the section is the pin's own disc, ``r_sec`` = r_print; the stack's
      ``meta["traced"]`` tells the slicer to trace it — outline + fill, the bead inside the outline — not to make it a
      pillar).
    ``r_print`` is at least one drop as it prints (design rule: r_print = max(r_in − clear, `one_drop_printed_mm`), the drop
    model's one-drop column; was one droplet).  None when even one drop does not fit.

    The hole's width and the width one drop needs (`pin_need_mm`: 2 · (one drop's printed radius + clear); was 2 ·
    (droplet + clear) = 90 µm) are compared on the same rounding, the program's 0.1 µm grid (`_tenth_um`), on both
    sides: a hole as wide as the need (inscribed radius read 1e-9 mm short) takes the pin of one drop (FOLLOWUPS_v1.7a
    row L); a hole 0.1 µm under is shown so (`hole_um_text`).  Such a pin prints one drop wide (≤ 0.05 µm under the fit
    a side: the grid)."""
    d = float(profile.droplet_mm)
    r_print = r_in - clear
    if _tenth_um(2.0 * r_in) < _tenth_um(pin_need_mm(profile, clear)):
        return None
    r_print = max(r_print, one_drop_printed_mm(profile))
    arc = arc_radius_for_printed(profile, r_print)                 # v1.6 M1 (was r_print − droplet/2)
    if 2.0 * (arc - 0.5 * d) <= PIN_CORE_MAX_D * d + 1e-12:
        return {"r_sec": arc, "r_print": r_print, "column": True, "traced": False}
    return {"r_sec": r_print, "r_print": r_print, "column": False, "traced": True}


def _levels(nbod: int, edges: list) -> tuple[dict, list]:
    """({part: level}, [indices of `edges` dropped to break a loop of links]): a part with a loop sits one level above
    the part whose pin stands in it (it rests on that part's pad); levels by the longest chain from the parts nothing
    rests under."""
    drop: list = []
    while True:
        live = [(i, P, C) for i, (P, C) in enumerate(edges) if i not in drop]
        lev = {b: 0 for b in range(nbod)}
        for _ in range(nbod + 1):
            changed = False
            for _i, P, C in live:
                if lev[C] < lev[P] + 1:
                    lev[C] = lev[P] + 1
                    changed = True
            if not changed:
                return lev, drop
        # a loop of links: drop the one into the part that rose highest, and try again
        drop.append(max(live, key=lambda t: (lev[t[2]], t[0]))[0])


def _loop_pins(ctx: dict) -> tuple[SectionStack, OpReport]:
    """`articulate_pins` when the design's links have loops (module doc, "v1.4 — the pin stands in the loop").  ``ctx``:
    the caller's state (stack, profile, base bodies, links, the original hold, sizes …)."""
    from shapely.geometry import LineString
    from shapely.ops import nearest_points
    from .hold import body_points, free_words, hold_check, in_plane_held
    from .joints import (_min_gap, _outer, _proj, _translate_secs, _vol, add_pose_words, jointed_title, material_text,
                         part_pose, pose_record, printed_layout, separate_in_place, turned_reason)
    from ..slicer.support import NOISE_AREA_DROPLETS2
    stack, profile, base, links, rep = ctx["stack"], ctx["profile"], ctx["base"], ctx["links"], ctx["rep"]
    raw = ctx.get("raw") or base
    hold0, held0, pts0, cancel = ctx["hold0"], ctx["held0"], ctx["pts0"], ctx["cancel"]
    joins = ctx["joins"]
    n, nbod, g, gap_how, L, h = ctx["n"], ctx["nbod"], ctx["g"], ctx["gap_how"], ctx["L"], ctx["h"]
    plate_mm, material, t_start = ctx["plate_mm"], ctx["material"], ctx["t_start"]
    d = float(profile.droplet_mm)
    delta = float(numbers(profile, n)["delta"])        # the allowed step (the Loose parts design's in-place test)
    noise = NOISE_AREA_DROPLETS2 * d ** 2
    clear, clear_how = pin_clearance_mm(profile)
    k_f = max(1, min(int(math.ceil(PIN_FLANGE_L * L / h - 1e-9)), PAD_LAYERS_MAX))   # v1.5: ≤ 10 layers (maintainer)
    k_over = max(1, int(math.ceil(PIN_OVER_L * L / h - 1e-9)))
    vols = [_vol(b) for b in base]
    forced: dict = {}                                  # link index → why it went loose (an earlier round)
    snap_cache: dict = {}                              # part → its modelled sections on the SNAP_MM grid
    extra: dict = {}                                   # v1.5 P4: link index → extra clearance (mm) from the fit as printed
    tight_loose: list = []                             # v1.7: pins short as printed whose design failed layers
    pose_cache: dict = {}                              # v1.7 work-package: part → its way up when it prints apart
    flat_cache: dict = {}                              # v1.7 work-package: the flat rings' cuts and ways up, every round
    slot_forced: dict = {}                             # v1.7 work-package: link index → why its slotted loop was refused
    slots: list = []
    turned: dict = {}
    fit_rounds = 0
    as_designed: dict = {}                             # v1.7 work-package (L-2): link index → mm its narrowed pin's parts
    rounds = 0                                         # came within, assembled (the pin then kept as designed)
    while True:
        rounds += 1
        _cancelled(cancel, "articulate_chevron")
        bodies_ = [list(b) for b in base]
        info: list = []
        taken: list = []                                 # (part, hole, link) of every hole a pin stands in
        _at("finding the loop each pin stands in")
        for i, ln in enumerate(links):
            a, b = int(ln["arch"]), int(ln["tongue"])
            e = {"i": i, "a": a, "b": b, "orig": held0(a, b), "kind": ln["kind"]}
            if not joins(e["orig"]):                   # (v1.7 work-package: with join_hooked False, a hooked one too)
                e.update(kind_="separate")
            elif i in forced:
                e.update(kind_="loose", why=forced[i])
            else:
                lp = loop_hole(raw, a, b, taken=[(C_, H_) for C_, H_, _ in taken])   # v1.5: the hole as modelled
                lp_any = lp if lp is not None or not taken else loop_hole(raw, a, b)    # (a hole another pin took)
                sz_ = loop_pin_size(profile, lp["r_in"], clear + extra.get(i, 0.0)) if lp is not None else None
                ex_ = float(extra.get(i, 0.0))
                if sz_ is None and lp is not None and ex_ > 0 and loop_pin_size(profile, lp["r_in"], clear) is not None:
                    # v1.7 (process rule, "Use the "as-defined" layer as the no-go"): the pin fits as
                    # designed, so the narrowing towards its fit as printed stops at the narrowest pin that prints
                    # (one drop) [ASSUMED]; the estimate then warns (step 7), it does not make the link loose
                    ex_ = max(0.0, lp["r_in"] - one_drop_printed_mm(profile) - clear)    # (design rule: one drop as printed)
                    sz_ = loop_pin_size(profile, lp["r_in"], clear + ex_)
                if lp is None and lp_any is not None:    # two links, one hole: the second never stands in it
                    first = next((j_ for C_, H_, j_ in taken if C_ == lp_any["C"]
                                  and H_.intersection(lp_any["H"]).area > 1e-12), None)
                    e.update(kind_="loose", held_by=first, why=(f"its loop's hole in part {lp_any['C'] + 1} already "
                                                               f"holds the pin of link "
                                                               f"{first + 1 if first is not None else '?'}, and no "
                                                               "other hole of these parts takes a pin"))
                elif lp is None:
                    e.update(kind_="loose", why="neither part has a loop here to set a pin in")
                elif sz_ is None:
                    need_ = pin_need_mm(profile, clear)                                  # (design rule: the drop model)
                    small = {"hole_mm": 2.0 * lp["r_in"], "need_mm": need_,                 # v1.6: the pin-size line
                             "clear_mm": clear, "layers": _part_layers(raw[lp["C"]])}
                    e.update(kind_="loose", why=(f"the loop's hole is "
                                                 f"{hole_um_text(2 * lp['r_in'] * 1000, need_ * 1000)} µm "
                                                 f"across at its narrowest; a pin of one drop needs "
                                                 f"{need_ * 1000:.0f} µm"
                                                 + ("; as printed it is narrower than that, too narrow for the pin (the "
                                                    "fit check)" if extra.get(i, 0.0) > 0 else "")),
                             small=small)
                else:
                    e.update(kind_="pin", P=lp["P"], C=lp["C"], H=lp["H"], r_in=lp["r_in"], c=lp["c"], pz=sz_,
                             extra_mm=ex_, as_designed_mm=as_designed.get(i))
                    taken.append((lp["C"], lp["H"], i))
            info.append(e)
        pins = [e for e in info if e["kind_"] == "pin"]
        lev, dropped_links = _levels(nbod, [(e["P"], e["C"]) for e in pins])
        for j in dropped_links:
            pins[j].update(kind_="loose", why="its parts close a loop of links: one of them would have to sit at two "
                                              "heights")
        pins = [e for e in pins if e["kind_"] == "pin"]
        # 3. the knob: the part with the pin gives way to the loop part's outline ⊕ the clearance (a vertical cut; the
        #    pieces it leaves apart — the original joint's knob — dropped)
        knob: dict = {}
        _at("cutting each pin's part clear of its loop part")
        for e in sorted(pins, key=lambda e: e["i"]):
            P, C = e["P"], e["C"]
            reg = _filled(_proj(base[C])).buffer(_outer(clear) + 1e-4, quad_segs=QUAD)
            shapely.prepare(reg)
            cut = [as_section(s.difference(reg)) if s is not None and not s.is_empty and s.intersects(reg)
                   else (s if s is not None else EMPTY) for s in bodies_[P]]
            main, v_main, _ = _main_piece(cut, h)
            v_b = _vol(base[P]) * h
            if v_b > 0 and v_b - v_main > CUT_MAX_SHARE * v_b:
                e.update(kind_="loose", why=(f"part {P + 1} would lose {100 * (v_b - v_main) / v_b:.0f} % of itself "
                                             f"inside part {C + 1}'s outline"))
                continue
            e["knob_mm3"] = max(0.0, (_vol(bodies_[P]) - v_main / h) * h)
            knob[e["i"]] = e["knob_mm3"]
            bodies_[P] = main
        pins = [e for e in pins if e["kind_"] == "pin"]
        cleared = list(bodies_)
        _at("setting each pin's strut, pad and pin")
        # 4. the strut, the pad and the pin, on the part the pin belongs to (its own layers: the pad on its lowest k_f)
        for e in sorted(pins, key=lambda e: (lev[e["P"]], e["i"])):
            P, C, c, pz = e["P"], e["C"], e["c"], e["pz"]
            low = _union([s for s in cleared[P][:k_f]])
            if low.is_empty:
                low = _proj(cleared[P])
            q = nearest_points(low, shapely.Point(c))[0]
            dist = float(q.distance(shapely.Point(c)))
            if dist < 1e-9:
                e.update(kind_="loose", why="the pin's place lies inside the part itself")
                continue
            ux, uy = (q.x - c[0]) / dist, (q.y - c[1]) / dist
            w = max(L, 2.0 * pz["r_print"])
            strut = LineString([(q.x + L * ux, q.y + L * uy), c]).buffer(0.5 * w, quad_segs=QUAD)
            # v1.5 (process rule, 11:51 "up to the fullest slice so its an even layer"): the loop part's
            # FULLEST slice near its hole — its outline within PAD_L lines of the hole, on the layer where that is
            # largest — is the footprint both of the even wall under the loop and of the pad under the pin
            Rg = e["H"].buffer(PAD_L * L, quad_segs=QUAD)
            hole_ = e["H"].buffer(1e-4, quad_segs=QUAD)
            areas = [(_filled(s).intersection(Rg).difference(hole_).area if s is not None and not s.is_empty else 0.0)
                     for s in raw[C]]
            k_star = int(np.argmax(areas)) if areas and max(areas) > 0 else 0
            ring = as_section(_filled(raw[C][k_star]).intersection(Rg).difference(hole_))
            pad = shapely.union_all([ring, e["H"]]).intersection(Rg)
            F = shapely.union_all([strut, pad, shapely.Point(c).buffer(pz["r_print"], quad_segs=QUAD)])
            # nothing else may stand where the pad lies, as assembled: the parts at its height or below keep the gap
            low_parts = [x for x in range(nbod) if x not in (P, C) and lev[x] <= lev[P]]
            av = _union([_proj(bodies_[x]) for x in low_parts]) if low_parts else EMPTY
            if not av.is_empty and F.distance(av) < g:
                F0 = F
                F = F.difference(av.buffer(_outer(g) + 1e-4, quad_segs=QUAD))
                if not _whole_pad(F, low, c):
                    # design rule (process rule, "yes"; FOLLOWUPS_v1.7a row J): the print gap holds where the parts
                    # PRINT, not where they only sit once assembled — assembled, the fit alone applies (as for the
                    # pin's own pair).  The pin keeps the fit from the other parts as assembled; where it then stands
                    # within the gap of one, it is tested again once the layout is known (step 5c), in the pose each
                    # part prints in; a clash that remains there keeps this message, with the distance as printed
                    F1 = F0 if F0.distance(av) >= clear else \
                        F0.difference(av.buffer(_outer(clear) + 1e-4, quad_segs=QUAD))
                    if not _whole_pad(F1, low, c):
                        e.update(kind_="loose", why=_strut_clash_why(F, low, c, pz, strut, pad, low_parts, bodies_, g))
                        continue
                    F = F1
                    e["print_near"] = [x for x in low_parts if F.distance(_proj(bodies_[x])) < g]
            F = as_section(F)
            top_c = max((k for k, s in enumerate(base[C]) if s is not None and not s.is_empty
                         and s.intersects(e["H"].buffer(L, quad_segs=QUAD))), default=0)
            lift_rel = (lev[C] - lev[P]) * k_f
            k_top = min(n - 1, lift_rel + top_c + k_over)
            pin = shapely.Point(c).buffer(pz["r_sec"], quad_segs=PIN_DISC_SEGS if pz["column"] else QUAD)
            Pn = list(bodies_[P])
            for k in range(k_f):
                Pn[k] = _union([Pn[k], F])
            for k in range(k_f, k_top + 1):
                Pn[k] = _union([Pn[k], pin])
            bodies_[P] = Pn
            # the even wall under the loop (v1.5; 1.4's collar, maintainer 18:43 "There shouldnt be an open mouth", is now
            # this): from the substrate up to the fullest slice, the loop part's material within PAD_L lines of the
            # hole is that slice's ring, less the hole — replacing the support below there; whatever the model itself
            # has there is kept (never delete a design element)
            collar_mm3 = 0.0
            if not ring.is_empty:
                Cn = list(bodies_[C])
                taken_: dict = {}                      # v1.7 work-package: what the wall took of the support there, per layer
                for k in range(k_star + 1):
                    s0 = Cn[k]
                    a0 = float(s0.area) if s0 is not None and not s0.is_empty else 0.0
                    rest = s0.difference(Rg) if s0 is not None and not s0.is_empty else EMPTY
                    own = (raw[C][k].intersection(Rg).difference(hole_) if raw[C][k] is not None
                           and not raw[C][k].is_empty else EMPTY)
                    Cn[k] = as_section(_union([rest, ring, own]))
                    collar_mm3 += (float(Cn[k].area) - a0) * h
                    if a0 > 0:
                        taken_[k] = s0
                bodies_[C] = Cn
                # v1.7 work-package (L-4c): what the wall took, for a layer it leaves standing past the step (`_collar_gives_back`)
                e["collar_took"] = (taken_, k_star, ring.union(hole_).convex_hull)
            k_lo = k_star + 1 if not ring.is_empty else 0
            e.update(F=F, k_top=k_top, k_through=lift_rel + top_c, strut_mm=dist + L, strut_w_mm=w, pad_mm2=float(pad.area),
                     collar_layers=int(k_lo or 0), collar_mm3=collar_mm3, k_star=k_star,
                     add_mm3=float(F.difference(low).area) * k_f * h, P_proj=_proj(cleared[P]), lift_rel=lift_rel)
        pins = [e for e in pins if e["kind_"] == "pin"]
        # a hole whose pin was dropped in this round goes to the link that was refused it: its first link prints loose
        # from the next round on (for the same reason), and the hole is free
        freed = {e["held_by"] for e in info if e.get("held_by") is not None
                 and info[e["held_by"]]["kind_"] != "pin" and e["held_by"] not in forced}
        if freed and rounds <= PIN_ROUNDS:
            for j_ in freed:
                forced[j_] = info[j_].get("why") or "its pin could not be set"
            continue
        # 4b. v1.7 work-package — the slotted loop, after pins and before loose parts (process rule; module section
        #     "the slotted loop"): a loose link the original locks, between two parts that have no pin
        _at("trying the slotted loop")
        slots = [] if ctx.get("loose_in_place") else _slots_of_round(
            info, pins, raw, base, bodies_, stack, profile, g, noise, clear, L, h, slot_forced, pose_cache, cancel,
            forms=ctx.get("slot_forms", SLOT_FORMS), flat_cache=flat_cache)
        slot_parts = {x for s in slots for x in (s["V"], s["H"])}
        for x in slot_parts:                           # (no pad lifts them: both rest where they are modelled — the
            lev[x] = 0                                 #  levels came from pins this round may have dropped since)
        # loose and separate links, as the Loose parts design makes them (`joints.separate_in_place`): the smaller part
        # gives way in place (a vertical cut, g open) when that leaves no overhang and cuts little of it; else it
        # prints laid apart on the plate
        apart: set = set()
        # v1.7 work-package (process rule, each part in its own pose): a part with no pin and a loose link — one the
        # original holds, now with no joint — is assembled by hand: it prints apart, in the way up that adds the least
        # support and leaves the room of its linked parts open (`joints.part_pose`); its links then print laid apart
        pin_parts = {x for e in pins for x in (e["P"], e["C"])}
        _at("choosing the way up of each part that prints apart")
        turned = {}
        for s in slots:                                # (v1.7 work-package: the slotted loop's H prints in its own way up)
            apart.add(s["H"])
            if s["pose"] is not None and s["pose"].get("pose") is not None:
                turned[s["H"]] = s["pose"]
            if s.get("form") == "flat":                # (v1.7 work-package: the flat ring's opened part too, flat, apart)
                apart.add(s["V"])
                if s.get("vpose") is not None and s["vpose"].get("pose") is not None:
                    turned[s["V"]] = s["vpose"]
        for b in range(nbod):
            # (not in the fallback that cuts loose parts apart in place, as 1.6.0 made it: every part as modelled)
            if ctx.get("loose_in_place") or b in pin_parts or b in slot_parts or \
                    not any(e["kind_"] == "loose" and b in (e["a"], e["b"]) for e in info):
                continue
            if b not in pose_cache:
                linked = sorted({x for e in info if b in (e["a"], e["b"]) for x in (e["a"], e["b"]) if x != b})
                pose_cache[b] = part_pose(b, raw, linked, stack, profile, g, noise, cancel=cancel)
            if pose_cache[b]["pose"] is not None:
                turned[b] = pose_cache[b]
                bodies_[b] = list(pose_cache[b]["secs"])
                apart.add(b)

        def snapped(secs: list, key=None) -> list:
            # sections on a 0.1 µm grid (SNAP_MM): sliced layers differ by a few nm, and the union of many
            # near-coincident outlines in `joints.close_parts` grew to gigabytes (ours: 218 s and 4.7 GB on a chain
            # of three blocks at 160 µm, 4 s and 0.15 GB snapped, the same region to 0.01 %)
            if key is not None and key in snap_cache:
                return snap_cache[key]
            out = [as_section(shapely.set_precision(x, SNAP_MM)) if x is not None and not x.is_empty else EMPTY
                   for x in secs]
            if key is not None:
                snap_cache[key] = out
            return out
        _at("deciding where the loose and separate parts print")
        for e in info:
            if e["kind_"] in ("pin", "slot"):
                continue
            a, b = e["a"], e["b"]
            Y, X = (a, b) if vols[a] <= vols[b] else (b, a)
            e["cut_mm3"] = 0.0
            if X in apart or Y in apart:
                e["apart"] = Y if Y in apart else X
                continue
            px, py = _proj(bodies_[X]), _proj(bodies_[Y])
            if px.is_empty or py.is_empty or px.distance(py) >= g:
                continue
            if e["kind_"] == "separate" and not ctx.get("loose_in_place"):
                # v1.7 work-package (work-package's finding and proposal; process rule, answer 2, and recorded date:
                # separate bodies are spread, never cut): a part the original does not hold is laid apart, whole
                e.update(apart=Y, apart_why=f"where they are they come within the {g * 1000:.0f} µm print gap of each "
                                            "other, so one prints laid apart, whole")
                apart.add(Y)
                continue
            if ctx.get("loose_in_place"):                # 1.6.0's way: the smaller part cut clear by g, in place
                region = px.buffer(_outer(g) + 1e-4, quad_segs=QUAD)
                cut = [as_section(s.difference(region)) if s is not None and not s.is_empty and s.intersects(region)
                       else (s if s is not None else EMPTY) for s in bodies_[Y]]
                main, v_main, _ = _main_piece(cut, h)
                e["cut_mm3"] = max(0.0, (_vol(bodies_[Y]) * h - v_main))
                e["gives_way"] = Y
                bodies_[Y] = main
                continue
            # on a 0.1 µm grid (`snapped`): the same test as the Loose parts design, bounded in time and memory
            sep = separate_in_place(snapped(bodies_[X]), snapped(bodies_[Y]), snapped(raw[X], X), snapped(raw[Y], Y),
                                    g, h, delta, noise, cancel=cancel)
            if sep["ok"]:
                e["cut_mm3"] = float(sep.get("cut_mm3") or 0.0)
                if e["cut_mm3"] > 0:
                    e["gives_way"] = Y
                bodies_[Y] = sep["Y"]
            else:
                e.update(apart=Y, apart_why=sep["why"])
                apart.add(Y)
        # 5. layout: of each pinned pair one part prints away from its place (the smaller, unless the other already
        #    does), and every part of a loose link laid apart; then any two parts that still come within the gap where
        #    they print — the smaller moves
        _at("laying the parts out on the plate")
        moved: set = set(apart)
        for e in sorted(pins, key=lambda e: -max(vols[e["P"]], vols[e["C"]])):
            if e["P"] not in moved and e["C"] not in moved:
                moved.add(e["C"] if vols[e["C"]] <= vols[e["P"]] else e["P"])
        for _ in range(nbod):
            stay = [x for x in range(nbod) if x not in moved]
            hit = next(((x, y) for ii, x in enumerate(stay) for y in stay[ii + 1:]
                        if _proj(bodies_[x]).distance(_proj(bodies_[y])) < g), None)
            if hit is None:
                break
            moved.add(min(hit, key=lambda x: vols[x]))
        offsets: dict = {}
        if moved:
            lay = printed_layout(bodies_, [[b] for b in range(nbod)], {b: True for b in moved}, g, L, plate_mm,
                                 cancel=cancel)
            fail_lay = [b for b, off in lay.items() if off is None]
            if fail_lay and rounds <= PIN_ROUNDS:
                for e in pins:
                    if e["P"] in fail_lay or e["C"] in fail_lay:
                        forced[e["i"]] = f"no free spot on the {plate_mm:g} mm plate to print its parts apart"
                continue
            offsets = {b: off for b, off in lay.items() if off is not None}
        # 5b. every part stands as it prints, never into the gap around the others, its own hole, or the room over a
        #     pad (where the loop part rests)
        printed = [_translate_secs(bodies_[b], *offsets[b]) if b in offsets else bodies_[b] for b in range(nbod)]
        # 5c. design rule (row J): a pin let through as assembled is tested where the parts print; a clash that remains there
        #     makes its link loose, with the distance as printed, and the design is made again
        clash_p = _print_clash(pins, printed, offsets, g)
        if clash_p and rounds <= PIN_ROUNDS:
            for e, x, d_ in clash_p:
                forced[e["i"]] = (f"its pin, strut and pad would come {d_ * 1000:.0f} µm from part {x + 1} where they "
                                  f"print (closer than the {g * 1000:.0f} µm print gap)")
            continue
        keep = _keep_open_loops(pins, offsets, n, k_f, clear)
        slot_room = _slot_room(slots, offsets, n)       # (v1.7 work-package: the channel's room, where its loop prints)
        _at("making every part stand as it prints")
        # v1.7 work-package (blind QA wave 3, L-4b): a pinned part's supports never grow into the room its partner takes once
        # assembled (each prints where the other does not stand, so nothing else keeps that room open)
        from .hold import ASSEMBLED_FIT_SHARE as _share
        rooms_all: dict = {}                           # (v1.7 work-package: each part's partners' room, where it prints)
        stood: dict = {}                               # (each part as it now stands, at its place: the next part's
        for b in range(nbod):                          #  room is taken from it, supports included)
            _cancelled(cancel, "articulate_chevron")
            cur_ = [stood.get(x, bodies_[x]) for x in range(nbod)]
            asm_room = _assembled_room([e for e in pins if b in (e["P"], e["C"])], cur_, lev, offsets, n, k_f,
                                       _share * clear)
            near = [x for x in range(nbod) if x != b and _proj(printed[x]).distance(_proj(printed[b])) < 2.0 * g]
            ex = []
            for k in range(n):
                gs = [printed[x][k].buffer(_outer(g), quad_segs=QUAD) for x in near
                      if printed[x][k] is not None and not printed[x][k].is_empty]
                if keep[k] is not None and not keep[k].is_empty:
                    gs.append(keep[k])
                if b in slot_room and not slot_room[b][k].is_empty:
                    gs.append(slot_room[b][k])
                ex.append(_union(gs))
            secs = [as_section(s.difference(ex[k])) if s is not None and not s.is_empty and not ex[k].is_empty and
                    s.intersects(ex[k]) else s for k, s in enumerate(printed[b])]
            ex_st = ex if b not in asm_room else [_union([ex[k], asm_room[b][k]]) for k in range(n)]
            if b in asm_room:
                rooms_all[b] = asm_room[b]
            secs0 = secs
            secs, _a, _w = stand(secs, profile, exclude=ex_st, cancel=cancel, hole_posts=True)   # (E6: as before)
            secs = _keep_out(secs, secs0, asm_room.get(b))
            for _ in range(2):
                if not count_fail_layers(secs, profile, reach_check=True, slicer_noise=True):
                    break
                secs, _a, _w = stand(secs, profile, exclude=ex_st, cancel=cancel, hole_posts=True)
                secs = _keep_out(secs, secs0, asm_room.get(b))
            took_ = [e["collar_took"] for e in pins if e["C"] == b and e.get("collar_took")]
            if took_:                                  # v1.7 work-package (L-4c): only where a layer still fails
                secs = _collar_gives_back(secs, took_, offsets.get(b, (0.0, 0.0)), ex_st, delta, profile)
            stood[b] = (_translate_secs(secs, -offsets[b][0], -offsets[b][1]) if b in offsets else secs)
            printed[b] = secs
        bodies_ = [_translate_secs(printed[b], -offsets[b][0], -offsets[b][1]) if b in offsets else printed[b]
                   for b in range(nbod)]
        slot_back = {}                                 # v1.7 work-package: a slotted loop's H as it printed, back in place
        for s in slots:
            V_, H_ = s["V"], s["H"]
            s["stand_add_mm3"] = max(0.0, (_vol(printed[V_]) - _vol(s["Vcut"])) * h)
            s["fail_V"] = count_fail_layers(printed[V_], profile, reach_check=True, slicer_noise=True)
            s["Vprinted"] = list(printed[V_])          # (v1.7 work-package: the flat ring's part, one piece as it prints)
            if H_ in turned:
                from .joints import turned_back
                slot_back[H_] = turned_back(bodies_[H_], turned[H_], stack, profile)
            else:
                slot_back[H_] = list(bodies_[H_])
            if s.get("form") == "flat":                # v1.7 work-package: the ring with the gap, back as modelled, too
                s["Vframe"] = list(bodies_[V_])        # (as it prints, in its own frame: the pre-assembly check's)
                if V_ in turned:
                    from .joints import turned_back
                    slot_back[V_] = turned_back(bodies_[V_], turned[V_], stack, profile)
                else:
                    slot_back[V_] = list(bodies_[V_])
        for b in turned:                               # (as assembled, a turned part is back as modelled)
            bodies_[b] = list(base[b])
        for b, secs_ in slot_back.items():
            bodies_[b] = secs_
        # 6. the assembled pose: each part one pad above the part it rests on
        top_l = max(lev.values(), default=0)
        n_a = n + top_l * k_f
        asm = [_lift(bodies_[b], lev[b] * k_f, n_a) for b in range(nbod)]
        pairs = sorted({(min(e["a"], e["b"]), max(e["a"], e["b"])) for e in info})
        _at("checking how the assembled parts hold")
        hfin = hold_check(asm, h, pairs=pairs, cancel=cancel)
        bad = []
        for e in info:
            rec = hfin.pair(e["a"], e["b"]) or {"level": "loose", "free": [], "lifts": None}
            e["hold"] = rec
            if e["kind_"] == "pin":
                recp = hfin.pair(e["C"], e["P"]) or rec
                e["lifts"] = recp.get("lifts")
                if not in_plane_held(rec):
                    bad.append(e)
        if bad and rounds <= PIN_ROUNDS:
            for e in bad:
                forced[e["i"]] = f"set over its pin, part {e['C'] + 1} {free_words(e['hold'].get('free') or [])}"
            continue
        # 6b. v1.7 work-package: each slotted loop, assembled (`_slot_checks`); one that fails prints loose, with the reason,
        #     and the design is made again (a slotted loop that is offered must be right; each round refuses at least
        #     one more, so this ends)
        _at("checking the slotted loops, assembled")
        sbad = _slot_checks(slots, asm, info, clear, L, h, cancel=cancel)
        if sbad:
            slot_forced.update(sbad)
            continue
        # 7. v1.5 (P4): the fit AS PRINTED — the design sliced where each pin and its hole print, the pin's deposit
        #    against the hole's, layer by layer; a pin short of the clearance narrows by the shortfall (FIT_ROUNDS).
        #    v1.7 (process rule, "As designed, warn if tight"): a pin still short then STAYS — the design as
        #    defined decides — and its link carries the preset's estimate as a warning; only where keeping it makes
        #    the design fail layers does its link print loose, as 1.6 did (the case is recorded: a question for maintainer)
        _at("estimating the pins' fit as printed")
        sections = [_union([printed[b][k] for b in range(nbod)]) for k in range(n)]
        keep_now, traced_now = _keep_open_loops(pins, offsets, n, k_f, clear), _traced_pins(pins, offsets, k_f)
        fits = fit_as_printed(sections, stack, profile, pins, offsets, k_f, keep_now, traced_now, cancel=cancel)
        short = []
        for e in pins:
            e["fit"] = fits.get(e["i"])
            f_ = e["fit"]
            if f_ is not None and f_["clear_mm"] is not None and f_["clear_mm"] < clear - FIT_TOL_UM / 1000.0:
                short.append(e)
        narrow = [e for e in short if e["i"] not in as_designed]       # (v1.7 work-package: never one kept as designed)
        if narrow and fit_rounds < FIT_ROUNDS:
            fit_rounds += 1
            for e in narrow:
                extra[e["i"]] = extra.get(e["i"], 0.0) + (clear - e["fit"]["clear_mm"])
            continue
        short_i = {e["i"] for e in short}
        for e in pins:
            e["fit_tight"] = e["i"] in short_i
        # 7b. v1.7 work-package (blind QA L-2; process rule: the as-printed estimate warns, it does not decide): a pin
        #     narrowed towards its fit as printed whose two parts then come closer, assembled, than the hold gate allows
        #     (`hold.ASSEMBLED_FIT_SHARE` of the fit — SYNTH_qa2_ring_angle at 300-LFP / 260 µm: 7 µm, its pin as
        #     designed 15 µm, ours) is a design the estimate made fail its own check — the pin is tried as designed
        #     (no narrowing) before the link is given up; the estimate then warns
        from .hold import ASSEMBLED_FIT_SHARE, _closest
        close = [(e, _closest(asm[e["C"]], asm[e["P"]])) for e in pins
                 if float(extra.get(e["i"], 0.0)) > 0.0 and e["i"] not in as_designed]
        close = [(e, d_) for e, d_ in close if d_ < ASSEMBLED_FIT_SHARE * clear]
        if close:
            for e, d_ in close:
                as_designed[e["i"]] = float(d_)
                extra.pop(e["i"], None)
            continue
        if short and rounds <= PIN_ROUNDS + FIT_ROUNDS + 1 + (1 if as_designed else 0):
            bad_k = _tight_design_fails([_union([printed[b][k] for b in range(nbod)]) for k in range(n)], profile)
            if bad_k:
                # FOLLOWUPS_v1.7a row H (process rule, "As designed, warn if tight"): the estimate never makes
                # a link loose — a tight pin stays and warns, and its design goes on as any other (its layers repaired,
                # or not offered, with why).  A link prints loose here only for a reason of the design itself: where
                # its failing layers stand beside the room the other part takes once assembled, the support those
                # layers need would stand in it (v1.7 work-package, L-4b/d) — said so, without the estimate
                lim_ = delta * 1.02
                gave = False
                for e in short:
                    near_ = []
                    for k in bad_k:
                        x_ = printed[e["C"]][k].difference(printed[e["C"]][k - 1].buffer(lim_, quad_segs=QUAD)) \
                            if k >= 1 and printed[e["C"]][k] is not None and not printed[e["C"]][k].is_empty else EMPTY
                        rm_ = (rooms_all.get(e["C"]) or [EMPTY] * n)[k - 1] if k >= 1 else EMPTY
                        if not x_.is_empty and not rm_.is_empty and x_.distance(rm_) <= L:
                            near_.append(k)
                    if not near_:
                        continue
                    tight_loose.append({"link": e["i"] + 1, "fail_layers": len(bad_k), "first_k": int(bad_k[0]),
                                        "clear_um": round(e["fit"]["clear_mm"] * 1000, 1),
                                        "support_in_partner_room_layers": [int(k) for k in near_]})
                    forced[e["i"]] = (f"with the pin, part {e['C'] + 1} fails {len(near_)} layer(s) (first at "
                                      f"{near_[0] * h * 1000:.0f} µm up) where the support it needs would stand in "
                                      f"the room part {e['P'] + 1} takes once assembled")
                    gave = True
                if not gave:
                    break
                continue
        break
    sections = [_union([printed[b][k] for b in range(nbod)]) for k in range(n)]
    _at("counting the printed parts of the finished design")
    sections, bodies_after, snapped_out = robust_sections(sections)          # v1.7 work-package (L-4a)
    out = derive(stack, sections=sections, op="articulate_chevron", params=rep.params)
    out.meta["keep_open"] = _keep_open_loops(pins, offsets, n, k_f, clear)
    out.meta["traced"] = _traced_pins(pins, offsets, k_f)
    if slots:
        # v1.7 work-package: the channel's room is kept open where its loop prints (the slicer runs the bead inside the
        # material next to it), only round that loop
        import shapely.affinity as aff
        sroom = _slot_room(slots, offsets, n)
        near_v = {v_: _proj(printed[v_]).buffer(2.0 * L, quad_segs=QUAD) for v_ in sroom}
        out.meta["keep_open"] = [_union([out.meta["keep_open"][k]] + [r[k].intersection(near_v[v_]) for v_, r in
                                                                      sroom.items() if not r[k].is_empty])
                                 for k in range(n)]
        sfits = slot_fit_as_printed(sections, stack, profile, slots, offsets, out.meta["keep_open"],
                                    out.meta["traced"], cancel=cancel)
        for s_ in slots:
            s_["fit"] = sfits.get(s_["i"])
    bad_layers = count_fail_layers(out.sections, profile, reach_check=True, slicer_noise=True)
    gaps = []
    projs = [_proj(b) for b in printed]
    for a in range(nbod):
        for b in range(a + 1, nbod):
            if projs[a].distance(projs[b]) >= 1.5 * g:
                continue
            d_, kk = _min_gap(printed[a], printed[b])
            if math.isfinite(d_):
                gaps.append((d_, a, b, kk))
    min_gap = min((d_ for d_, *_ in gaps), default=math.inf)
    n_after = len(bodies_after)
    _at("writing the links' records")
    apts = body_points([bodies_[b] for b in range(nbod)])
    loose_sz = {"room": pin_need_mm(profile, clear)}
    preset = str(getattr(profile, "nozzle_um", "") or "")
    slot_of = {s_["i"]: s_ for s_ in slots}
    links_rep = [(_loop_entry(e, g, h, k_f, offsets, lev, clear, preset=preset) if e["kind_"] == "pin"
                  else _slot_entry(slot_of[e["i"]], g, h, offsets, clear, preset=preset) if e["kind_"] == "slot"
                  else _entry(e, loose_sz, g, h, offsets, {}, lev, apts, loop=True)) for e in info]
    for e, x in zip(info, links_rep):                  # v1.7 work-package: a loose link says why it has no slotted loop
        if e["kind_"] == "slot" and e.get("why"):     # FOLLOWUPS_v1.7a row C: why it has a slotted form, not a pin
            x["pin_why"] = str(e["why"])
            x["text"] = x["text"] + f"; no pin here: {e['why']}"
        if e["kind_"] == "loose" and e.get("slot_why"):
            x["slot_why"] = e["slot_why"]
            if e.get("slot_wait"):
                x["slot_wait"] = dict(e["slot_wait"])
            x["text"] = x["text"] + "; " + e["slot_why"]
            if e.get("slot_forms"):                    # v1.7 work-package: both slotted forms' numbers, side by side
                x["slot_forms"] = e["slot_forms"]
                fw_ = forms_words(e["slot_forms"], "standing")
                if fw_:
                    x["text"] += "; " + fw_
    add_pose_words(links_rep, turned)                  # v1.7 work-package: a turned part says so in its links (B-13)
    title = jointed_title(links_rep, n_parts=nbod)
    n_pin = len(pins)
    n_slot = len(slots)
    n_flat = sum(1 for s_ in slots if s_.get("form") == "flat")     # v1.7 work-package
    n_loose = sum(1 for e in info if e["kind_"] == "loose")
    n_sep = sum(1 for e in info if e["kind_"] == "separate")
    pin_um = sorted({round(2 * e["pz"]["r_print"] * 1000) for e in pins}, reverse=True)
    for k_ in ("lug_um", "hole_um"):
        rep.params.pop(k_, None)
    rep.params.update({
        "joints": "pins in loops", "loose_in_place": bool(ctx.get("loose_in_place")), "fit_um": round(clear * 1000, 2), "clearance_um": round(clear * 1000, 2),
        "clearance_basis": clear_how, "pad_um": round(k_f * h * 1000, 1), "flange_um": round(k_f * h * 1000, 1),
        "links": links_rep, "jointed_label": title, "jointed_long": title, "links_total": len(info),
        "links_jointed": n_pin + n_slot, "links_pins": n_pin, "links_loose": n_loose, "links_separate": n_sep,
        "links_slotted": n_slot, "links_slotted_flat": n_flat, "links_slotted_standing": n_slot - n_flat,
        "fused_links": 0, "fit_basis": clear_how, "gap_basis": gap_how,
        "styles": {"pin": n_pin, **({"slotted loop": n_slot - n_flat} if n_slot - n_flat else {}),
                   **({"flat slotted ring": n_flat} if n_flat else {})},
        "min_gap_um": None if not math.isfinite(min_gap) else round(min_gap * 1000, 2),
        "steps_over_limit": len(bad_layers), "material_label": material_text(material, profile),
        "pin_um": pin_um[0] if pin_um else None,
        "pins_too_small": pins_too_small(info, stack, profile),  # v1.6 (process rule): the pin-size line
        "levels": {str(b + 1): int(lev[b]) for b in range(nbod)},
        "roles": {str(b + 1): ("pin and loop" if any(e["P"] == b for e in pins) and any(e["C"] == b for e in pins)
                               else "pin" if any(e["P"] == b for e in pins)
                               else "loop" if any(e["C"] == b for e in pins)
                               # v1.7 work-package: the slotted loop's two parts
                               else "loop with a channel" if any(s_["V"] == b and s_.get("form") != "flat"
                                                                 for s_ in slots)
                               else "ring with a gap" if any(s_["V"] == b for s_ in slots)   # v1.7 work-package
                               else "slides into a channel" if any(s_["H"] == b and s_.get("form") != "flat"
                                                                   for s_ in slots)
                               else "passes through a gap" if any(s_["H"] == b for s_ in slots) else "")
                  for b in range(nbod)},
        "slotted": [_slot_record(s_) for s_ in slots],
        "rounds": rounds,
        # v1.7 (process rule): the pins the preset's estimate calls tight (they stay; the link warns), and
        # those whose design failed layers with the pin kept (1.6's handling: the link printed loose)
        "fit_warnings": [dict(x["fit_warning"], link=x["link"]) for x in links_rep if x.get("fit_warning")],
        "fit_tight_loose": tight_loose,
        "poses": [pose_record(b, turned[b]) for b in sorted(turned)]})
    rep.params["assembly"] = {
        "fit_um": round(clear * 1000, 2), "fit_basis": clear_how, "plate_mm": plate_mm, "print_gap_um": round(g * 1000, 2),
        "lift_layers": k_f,
        "moved": [{"ids": [b], "offset_mm": [round(offsets[b][0], 6), round(offsets[b][1], 6)]} for b in sorted(offsets)],
        "bodies": [{"ids": [b], "point": apts[b],
                    "offset_mm": [round(offsets[b][0], 6), round(offsets[b][1], 6)] if b in offsets else [0.0, 0.0],
                    "dz_layers": int(lev[b]) * k_f,
                    **({"pose": turned[b]["pose"].text()} if b in turned else {}),
                    # v1.7 work-package: a slotted loop's part printed turned — what the hold gate needs to put it back
                    **({"turn": _turn_record(turned[b], printed[b])} if b in turned and
                       any(s_["H"] == b or (s_.get("form") == "flat" and s_["V"] == b) for s_ in slots) else {})}
                   for b in range(nbod)]}
    rep.params["hold"] = {"original": {"bodies": len(hold0.bodies), "held": hold0.n_held},
                          "design": {"bodies": len(hfin.bodies), "held": hfin.n_held},
                          "pitch_um": round(hfin.pitch_mm * 1000, 2), "rounds": rounds, "body_points": pts0,
                          "seconds": round(hold0.seconds + hfin.seconds, 1), "pose": "assembled"}
    v0, v1 = volume_mm3(stack), volume_mm3(out)
    rep.added_mm3, rep.removed_mm3 = max(0.0, v1 - v0), max(0.0, v0 - v1)
    from .skeleton import volume_iou
    iou = volume_iou(stack, out)
    rep.params["volume_iou"] = None if iou is None else round(iou, 4)
    rep.params["timing_s"] = {"total": round(time.perf_counter() - t_start, 1)}
    rep.elements_after = {"bodies": int(n_after), "joints": len(info), "fused_links": 0, "links": len(info),
                          "moving_links": n_pin + n_slot, "pin_links": n_pin, "loose_links": n_loose,
                          "separate_links": n_sep, "assembled_links": n_pin + n_slot, "slot_links": n_slot,
                          "title": title}
    order = sorted(range(nbod), key=lambda b: (lev[b], b))
    by_lev: dict = {}
    for b in order:
        by_lev.setdefault(lev[b], []).append(str(b + 1))
    heights = "; ".join(("on the substrate: part" if lv == 0 else f"{lv * k_f * h * 1000:.0f} µm up: part")
                        + ("s " if len(bs_) > 1 else " ") + ", ".join(bs_) for lv, bs_ in sorted(by_lev.items()))
    if n_pin:
        rep.summary = (f"{title}: {n_pin} pin{'s' if n_pin != 1 else ''} standing in the loops the parts already have "
                       f"— " + " / ".join(f"{u:.0f}" for u in pin_um) + f" µm pins, {clear * 1000:.0f} µm clear of "
                       f"each hole at its narrowest; each part with a loop, one even wall under its loop, is set over "
                       f"its pin and rests on a flat {k_f * h * 1000:.0f} µm pad under the loop. As assembled — "
                       f"{heights}."
                       + (f" {n_loose} loose." if n_loose else "") + (f" {n_sep} separate, as in the original."
                                                                      if n_sep else ""))
        knobs = [f"part {e['P'] + 1} dropped the original joint's knob through part {e['C'] + 1}'s loop"
                 for e in pins if float(e.get("knob_mm3") or 0.0) > 0]
        if knobs:
            rep.summary += " " + "; ".join(knobs).capitalize() + " (its strut, pad and pin take its place)."
        tight = [x for x in links_rep if x.get("fit_warning")]
        if tight:
            rep.summary += (" Warning: " + "; ".join(f"link {x['link']}: {x['fit_warning']['text']}" for x in tight)
                            + ".")
    elif n_slot:
        rep.summary = f"{title}."
    elif n_loose:
        n_ap = len({e["apart"] for e in info if e.get("apart") is not None})
        rep.summary = (f"{title}: no pin is set, so the parts print loose, {g * 1000:.0f} µm open"
                       + (f" ({n_ap} laid apart on the plate)" if n_ap else "") + "; each link says why.")
    else:
        rep.summary = f"{title}: the parts stay apart, as the original's do."
    if n_flat:                                         # v1.7 work-package
        fl_ = [s_ for s_ in slots if s_.get("form") == "flat"]
        vs_ = sorted({s_["V"] for s_ in fl_})
        rep.summary += (f" {n_flat} flat slotted ring{'s' if n_flat != 1 else ''}: "
                        + ", ".join(f"part {v_ + 1}'s ring" for v_ in vs_) + " gets a straight gap through its wire, "
                        f"{clear * 1000:.0f} µm clear of the wire that passes through it; every ring prints lying flat, "
                        "apart, and each link comes apart only back through its gap (each link says how to assemble "
                        "it).")
    if n_slot - n_flat:                                # v1.7 work-package
        vs = sorted({s_["V"] for s_ in slots if s_.get("form") != "flat"})
        n_st = n_slot - n_flat
        rep.summary += (f" {n_st} slotted loop{'s' if n_st != 1 else ''}: the top of "
                        + ", ".join(f"part {v_ + 1}'s loop" for v_ in vs) + " is opened by one channel each, "
                        f"{clear * 1000:.0f} µm clear of the contour that slides in from above; "
                        + ("that loop prints" if len(vs) == 1 else "those loops print") + " standing, as modelled, on "
                        f"{sum(s_.get('stand_add_mm3') or 0.0 for s_ in {x['V']: x for x in slots if x.get('form') != 'flat'}.values()) * 1e9:,.0f}"
                        " µm³ of added support (each link says how to assemble it).")
    if turned:                                         # v1.7 work-package: stated, never silent (B-13)
        rep.summary += (f" {len(turned)} part{'s' if len(turned) != 1 else ''} print"
                        f"{'' if len(turned) != 1 else 's'} turned, {turned_reason(turned)} (each link says how); the "
                        "model as a whole is not turned.")
    det = [f"pins: round pillars (single drop columns up to the widest the slicer prints) standing in the loops' own "
           f"holes, {clear * 1000:.0f} µm clear at each hole's "
           f"narrowest ({clear_how}); pads {k_f} layers ({k_f * h * 1000:.0f} µm) on the substrate [ASSUMED]",
           f"gap between parts as printed: {gap_how}",
           "as assembled: " + heights]
    det += [x["text"] for x in links_rep]
    if turned:
        det.append("printed turned (ours): " + "; ".join(
            f"part {b + 1} {turned[b]['pose'].text()}, +{turned[b]['added_mm3'] * 1e9:,.0f} µm³ of support (as "
            f"modelled +{turned[b]['kept_mm3'] * 1e9:,.0f})" for b in sorted(turned)) + "; the model as a whole is "
            "not turned")
    det.append(f"hold check (ours), assembled: the original holds {hold0.n_held} of {len(hold0.bodies)} parts, this "
               f"design {hfin.n_held} of {len(hfin.bodies)}")
    det.append(f"closest the parts come as printed: {min_gap * 1000:.0f} µm (target ≥ {g * 1000:.0f} µm)"
               if math.isfinite(min_gap) else "the parts never share a layer")
    if snapped_out:                                    # v1.7 work-package (L-4a): said, never silent
        det.append(f"the finished design's outlines are on a {SNAP_MM * 1000:.1f} µm grid: two near-identical outlines "
                   "on neighbouring layers stopped the geometry library's overlay as they were")
        rep.params["outlines_snapped_um"] = round(SNAP_MM * 1000, 3)
    rep.details = det
    warns = []
    if math.isfinite(min_gap) and min_gap < g * (1 - 1e-6):
        warns.append(f"parts come within {min_gap * 1000:.0f} µm (< {g * 1000:.0f} µm)")
    if bad_layers:
        warns.append(f"{len(bad_layers)} layer(s) step out past the critical angle (first k={bad_layers[0]})")
    if n_after < nbod:
        warns.append(f"body count {nbod} expected, {n_after} found: some parts print as one piece")
    warns += [f"link {x['link']}: {x['fit_warning']['text']}" for x in links_rep if x.get("fit_warning")]
    rep.warnings = warns
    return out, rep


# --------------------------------------------------------------------------------------------------------------------- #
# v1.7 work-package — the slotted loop: user/process keyring joint (recorded date, docs/v1.7/TARTNIK_v1.7_INSTRUCTIONS.md §2.3).
# For a link the original locks that takes no pin: the part with no top-view hole round the link — the pin code's P,
# whose loop stands VERTICAL (its hole runs sideways) — gets one channel straight down through its loop's top, the
# way-on cut of `joints.way_on_cut` (everything within the fit of the other part's way down from above); the other
# part — the pin code's loop part C, whose loop lies HORIZONTAL (a top-view hole) — keeps its shape, prints apart in
# its own way up, and its contour slides down the channel.  Reading 1 (V = the knob part, H = the window) is user/process
# (19:46); readings 2–4 are [VERIFY] and the case of reading 4 (a contour that does not reach the plate when its part
# prints apart) is not built: the link stays loose and says so.
# --------------------------------------------------------------------------------------------------------------------- #
#: the local hold check of a slotted loop is made on a grid of the joint fit ÷ this (the brief, as `joints._assemble`
#: checks its joints: the whole design's grid, its width ÷ 480, misses a 15 µm fit on a design wider than 7.2 mm)
SLOT_PITCH_DIV = 6.0


def slot_hole_need_mm(L: float, clear: float) -> float:
    """§2.3's size floor for a slotted loop: the horizontal loop's hole must pass one arm of the vertical loop — at
    least one printed line — with the fit on each side (ours: 85 µm at preset 300)."""
    return float(L) + 2.0 * float(clear)


def _wire_mm(secs: list) -> float:
    """The widest a wire of these sections is across, on any layer (2 × the largest inscribed radius of a piece)."""
    best = 0.0
    for s in secs:
        if s is None or s.is_empty:
            continue
        for q in shapely.get_parts(s):
            if q.geom_type != "Polygon" or q.area <= 1e-12:
                continue
            mic = shapely.maximum_inscribed_circle(q)
            best = max(best, 2.0 * float(shapely.Point(mic.coords[0]).distance(shapely.Point(mic.coords[1]))))
    return best


def slot_channel(V: list, Hs: list, clear: float, L: float, h: float, cancel=None, from_below: bool = False) -> dict:
    """ONE channel through the vertical loop ``V`` (its layers, as modelled) for every horizontal loop in ``Hs`` (each
    part's layers as it prints, back where it sits once assembled): per H, the way-on cut (`joints.way_on_cut`, fit
    ``clear``), with H's contour — its material in the cut's footprint ⊕ 2 fits — grown to one printed line ``L`` where
    it is thinner (§2.3: "the horizontal loop's contour as printed + the joint fit on each side"); the cuts together,
    and what they leave apart from V's main piece dropped with them (reading 2: one channel per vertical loop — two
    slots leave a floating piece).  Returns {"V": V's layers after, "trim": the channel's room per layer (every H's way
    down ⊕ the fit: nothing may grow there), "cut_mm3" (cut + dropped), "float_mm3" (dropped), "share" (of V),
    "pieces_before", "per": [{"contour": H's contour layers, "wire_mm", "grow_mm", "fp": the cut's top view}],
    "opening_mm": the channel's narrowest width between V's pieces beside it (None when the cut leaves no two)}.
    ``from_below`` (v1.7 work-package): each H comes up into V from below instead — the same cut with the layers counted
    from the top."""
    if from_below:
        r_ = slot_channel(list(V)[::-1], [list(x)[::-1] for x in Hs], clear, L, h, cancel=cancel)
        r_["V"], r_["trim"] = r_["V"][::-1], r_["trim"][::-1]
        for p_ in r_["per"]:
            p_["contour"] = p_["contour"][::-1]
        return r_
    from .joints import way_on_cut
    n = len(V)
    trims = [EMPTY] * n
    per = []
    for Hx in Hs:
        V0, tr0 = way_on_cut(V, Hx, clear, h, cancel=cancel)
        lost = [V[k].difference(V0[k]) for k in range(n) if V[k] is not None and not V[k].is_empty
                and abs(float(V[k].area) - float(V0[k].area)) > 1e-12]
        fp = _union(lost)
        cfp = fp.buffer(2.0 * clear, quad_segs=QUAD) if not fp.is_empty else EMPTY
        contour = [as_section(s.intersection(cfp)) if s is not None and not s.is_empty and not cfp.is_empty
                   and s.intersects(cfp) else EMPTY for s in Hx]
        w = _wire_mm(contour)
        grow = max(0.0, 0.5 * (float(L) - w)) if w > 0 else 0.0
        if grow > 1e-9:
            Hg = [s.buffer(grow, quad_segs=QUAD) if s is not None and not s.is_empty else EMPTY for s in Hx]
            _V1, tr0 = way_on_cut(V, Hg, clear, h, cancel=cancel)
        trims = [_union([trims[k], tr0[k]]) for k in range(n)]
        per.append({"contour": contour, "wire_mm": w, "grow_mm": grow, "fp": fp})
    V1 = [as_section(V[k].difference(trims[k])) if V[k] is not None and not V[k].is_empty and not trims[k].is_empty
          and V[k].intersects(trims[k]) else (V[k] if V[k] is not None else EMPTY) for k in range(n)]
    main, v_main, v_rest = _main_piece(V1, h)
    # (on the 0.1 µm grid of `SNAP_MM`: a cut ring's sections met a GEOS topology error in the stand pass, ours; the
    #  grid is then dropped from the geometry — kept as its precision, later unions of the design follow it and the
    #  reopened STL lost layers of the loop, ours)
    def _grid(x):
        return as_section(shapely.set_precision(shapely.set_precision(x, SNAP_MM), 0.0)) \
            if x is not None and not x.is_empty else EMPTY
    main = [_grid(x) for x in main]
    trims = [_grid(x) for x in trims]
    v0 = sum(float(s.area) for s in V if s is not None and not s.is_empty) * h
    # the channel measured as the flat ring's gap is (`_gap_width_mm`, row B): piece by piece of what the cut took on a
    # layer, the two faces one piece leaves; pieces of V beside two different pieces of the cut are never paired (the
    # manta at 390 µm, 300-LFP read 22 µm through a channel cut at least the wire + 2 fits wide; a synthetic V with a
    # notch beside a 20 µm slit read the slit, ours)
    lost_ = [V[k].difference(main[k]) if V[k] is not None and not V[k].is_empty and not main[k].is_empty
             and abs(float(V[k].area) - float(main[k].area)) > 1e-12 else EMPTY for k in range(n)]
    opening = _gap_width_mm(main, lost_, L)
    return {"V": main, "trim": trims, "cut_mm3": max(0.0, v0 - v_main), "float_mm3": v_rest,
            "share": (max(0.0, v0 - v_main) / v0) if v0 > 0 else 0.0, "per": per, "opening_mm": opening,
            "pieces_before": len(section_bodies(V))}


def slot_contour_low(contour: list, pose_rec: Optional[dict], stack: SectionStack, profile: Any) -> Optional[int]:
    """Reading 4 of §2.3: the lowest layer the horizontal loop's ``contour`` (its layers where it sits once assembled)
    takes when its part prints in its own way up (`joints.part_pose`'s record; None or no turn: as modelled).  0: the
    contour reaches the plate.  None when there is no contour."""
    from .joints import _cut_turned, _part_mesh
    if not any(s is not None and not s.is_empty for s in contour):
        return None
    if not pose_rec or pose_rec.get("pose") is None:
        return next(k for k, s in enumerate(contour) if s is not None and not s.is_empty)
    m = _part_mesh(contour, stack, profile)
    if not len(m.faces):
        return None
    ctr = _cut_turned(pose_rec["pose"].apply(m), float(pose_rec["lo_mm"]), len(contour),
                      float(stack.layer_height_mm), tuple(pose_rec["shift_mm"]))
    return next((k for k, s in enumerate(ctr) if s is not None and not s.is_empty), None)


def slot_local_hold(Vs: list, Hs: list, box, clear: float, h: float, cancel=None) -> dict:
    """The slotted link's hold, assembled, checked locally at a pitch of the fit ÷ SLOT_PITCH_DIV (the brief; the
    design's grid is too coarse for a 15 µm fit): both parts clipped to ``box`` (the channel and the horizontal loop's
    hole, ⊕ a margin), H's straight ways off V.  {"level", "free", "lifts", "pitch_um"}; good = hooked, lifting up."""
    from .hold import hold_check
    cv = [as_section(shapely.clip_by_rect(x, *box)) if x is not None and not x.is_empty else EMPTY for x in Vs]
    ch = [as_section(shapely.clip_by_rect(x, *box)) if x is not None and not x.is_empty else EMPTY for x in Hs]
    pitch = float(clear) / SLOT_PITCH_DIV
    rec = hold_check([cv, ch], h, pairs=[(1, 0)], pitch_mm=pitch, cancel=cancel).pairs.get((1, 0)) or \
        {"level": "loose", "free": [], "lifts": None}
    return {"level": rec["level"], "free": list(rec.get("free") or []), "lifts": rec.get("lifts"),
            "pitch_um": round(pitch * 1000.0, 2)}


def slot_fit_as_printed(sections: list, stack: SectionStack, profile: Any, slots: list, offsets: dict, keep_open: list,
                        traced: list, *, cancel=None) -> dict:
    """The fit of each slotted loop AS PRINTED (the brief; `fit_as_printed` measures round holes, this a channel):
    the design (``sections``, the printed layout) sliced in a window round each channel and each contour, the
    slicer's deposit measured — the channel's narrowest deposit-to-deposit width (between the vertical loop's pieces
    beside it, on its layers) against the contour's widest deposit (2 × the largest inscribed radius, where the
    contour prints).  {link index: {"channel_mm", "contour_mm", "clear_mm": (channel − contour) / 2, or None}}."""
    from ..pipeline import slice_sections
    from ..preview.coverage import deposited_geometry
    import shapely.affinity as aff
    L = float(profile.line_width_mm)
    n = len(sections)
    per, wins = [], []
    for s in slots:
        oV, oH = offsets.get(s["V"], (0.0, 0.0)), offsets.get(s["H"], (0.0, 0.0))
        # (v1.7 work-package: a flat ring's gap where that part prints, a window of one line round it — its two ends)
        fp = s.get("fp_print") if s.get("form") == "flat" else s["fp"]
        if fp is None or fp.is_empty:
            continue
        wv = aff.translate(fp.buffer((1.0 if s.get("form") == "flat" else 3.0) * L, quad_segs=QUAD), *oV)
        cpr = _union([x for x in s["contour_print"] if x is not None and not x.is_empty])
        if cpr.is_empty:
            continue
        wh = aff.translate(cpr.buffer(1.0 * L, quad_segs=QUAD), *oH)
        cut_here = aff.translate(fp.buffer(1e-3, quad_segs=QUAD), *oV)
        per.append((s, wv, wh, cut_here, [aff.translate(x, *oH) if x is not None and not x.is_empty else EMPTY
                                          for x in s["contour_print"]], s["k_cut"]))
        wins += [wv, wh]
    if not per:
        return {}
    W = shapely.union_all(wins)
    shapely.prepare(W)
    crop = SectionStack(sections=[as_section(x.intersection(W)) if x is not None and not x.is_empty else EMPTY
                                  for x in sections], z_mm=list(stack.z_mm), layer_height_mm=stack.layer_height_mm,
                        name=(stack.name or "design") + " (slotted loops as printed)",
                        meta={"keep_open": keep_open, "traced": traced})
    _cancelled(cancel, "articulate_chevron")
    plan = slice_sections(crop, profile).plan
    dep = [deposited_geometry(plan, k) for k in range(plan.n_layers)]
    out: dict = {}
    for s, wv, wh, cut_here, ctr, (k0, k1) in per:
        # the channel as printed measured as the design's (`_gap_width_mm`): per piece of the channel's room on the
        # layer, the deposit's two faces against it (within half a line), never two deposit pieces beside different
        # pieces of the room or two pieces on one side (the manta at 390 µm, 300-LFP read 0.7 µm, ours)
        oV = offsets.get(s["V"], (0.0, 0.0))
        trim = s.get("trim") or []
        ks = list(range(k0, min(k1, len(dep) - 1) + 1))
        dd_ = [dep[k].intersection(wv) if not dep[k].is_empty else EMPTY for k in ks]
        rm_ = [aff.translate(trim[k], *oV).intersection(wv) if k < len(trim) and trim[k] is not None
               and not trim[k].is_empty else EMPTY for k in ks]
        chan = []
        if s.get("form") != "flat":
            c_ = _gap_width_mm(dd_, rm_, L, eps=0.5 * L)
            chan = [] if c_ is None else [c_]
        else:                                          # (the flat ring's gap as printed: measured as before)
            for dd in dd_:
                side = [q for q in shapely.get_parts(dd) if q.geom_type == "Polygon" and q.distance(cut_here) < L]
                for i_ in range(len(side)):
                    for j_ in range(i_ + 1, len(side)):
                        chan.append(float(side[i_].distance(side[j_])))
        wid = []
        for k in range(min(n, len(dep))):
            if ctr[k] is None or ctr[k].is_empty or dep[k].is_empty:
                continue
            dd = dep[k].intersection(ctr[k].buffer(0.5 * L, quad_segs=QUAD))
            if not dd.is_empty:
                wid.append(_wire_mm([dd]))
        c_mm = min(chan) if chan else None
        w_mm = max(wid) if wid else None
        out[s["i"]] = {"channel_mm": c_mm, "contour_mm": w_mm,
                       "clear_mm": 0.5 * (c_mm - w_mm) if c_mm is not None and w_mm is not None else None}
    return out


def _slots_of_round(info: list, pins: list, raw: list, base: list, bodies_: list, stack: SectionStack, profile: Any,
                    g: float, noise: float, clear: float, L: float, h: float, slot_forced: dict, pose_cache: dict,
                    cancel=None, forms: tuple = None, flat_cache: Optional[dict] = None) -> list:
    """Step 4b of `_loop_pins` (v1.7 work-package, work-package): the slotted links of this round.  Each loose link the original locks,
    between two parts with no pin, whose loop part (H, a top-view hole) is wide enough to pass one line of the other
    part's loop with the fit (`slot_hole_need_mm`), and whose contour reaches the plate where H prints in its own way
    up (reading 4 — else the link stays loose and says so: process rule, "loose parts"), may take one of two forms:
    the STANDING slotted loop (work-package: the vertical loop V keeps its pose, one channel per vertical loop through its top
    (`slot_channel`) within `CUT_MAX_SHARE`) or the FLAT slotted ring (work-package, `_flat_rings`: one part of the link gets a
    straight gap through its loop's wire and prints flat).  The form that adds less support (µm³) is taken, then the
    one that cuts the smaller share (`_pick_forms`; process rule, "whichever is easiest to print").  Sets
    ``bodies_`` (the opened part and the part that slides in, as they print) and each link's ``kind_`` = "slot";
    returns the slot records.  ``slot_forced``: {(form, link): why} — a form an earlier round refused for a link."""
    from .joints import _cut_turned, _part_mesh, part_pose, turned_back
    forms = SLOT_FORMS if forms is None else tuple(forms)
    pin_parts = {x for e in pins for x in (e["P"], e["C"])}
    need = slot_hole_need_mm(L, clear)
    cands = []

    def linked_of(b: int) -> list:
        return sorted({x for e2 in info if b in (e2["a"], e2["b"]) for x in (e2["a"], e2["b"]) if x != b})
    for e in info:
        if e["kind_"] != "loose":
            continue
        lp = loop_hole(raw, e["a"], e["b"])
        if lp is None:
            continue                                   # (no loop that runs up and down: no horizontal loop)
        Hb, Vb = int(lp["C"]), int(lp["P"])
        e["slot_roles"] = (Vb, Hb)
        if ("standing", e["i"]) in slot_forced and ("flat", e["i"]) in slot_forced:
            e["slot_why"] = _both_why(slot_forced[("standing", e["i"])], slot_forced[("flat", e["i"])])
            continue
        if Hb in pin_parts or Vb in pin_parts:
            e["slot_why"] = (f"part {(Hb if Hb in pin_parts else Vb) + 1} already has a pin: a slotted loop is not "
                             "made beside one [not built in 1.7]")
            continue
        if 2.0 * lp["r_in"] < need - 1e-9:
            # (the size at which it fits: the model scaled until the hole passes a line and the fit — the hole grows
            #  with the model, the line and the fit do not; an estimate, ours, stepped as the pin-size line)
            hm = _model_height_mm(stack)
            at = (math.ceil(hm * 1000.0 * need / (2.0 * lp["r_in"]) / PIN_FIT_HEIGHT_STEP_UM - 1e-9)
                  * PIN_FIT_HEIGHT_STEP_UM) if hm and lp["r_in"] > 0 else None
            e["slot_small"] = {"hole_mm": 2.0 * lp["r_in"], "need_mm": need, "fits_at_um": at}
            e["slot_why"] = (f"part {Hb + 1}'s loop is {2 * lp['r_in'] * 1000:.0f} µm across; a slotted loop needs "
                             f"{need * 1000:.0f} µm (one line of part {Vb + 1}'s loop and the fit on each side)"
                             + (f"; slotted loops fit when the model is about {at:,.0f} µm tall (est.)" if at else ""))
            continue
        if Hb not in pose_cache:
            pose_cache[Hb] = part_pose(Hb, raw, linked_of(Hb), stack, profile, g, noise, cancel=cancel)
        pr = pose_cache[Hb]
        turned_ = pr.get("pose") is not None
        H_asm = turned_back(pr["secs"], pr, stack, profile) if turned_ else list(base[Hb])
        one = slot_channel(raw[Vb], [H_asm], clear, L, h, cancel=cancel)
        # reading 4 is about the loop's OWN material: H's contour as modelled (not the support it prints on — upside
        # down, that support sits under the loop and reaches the plate; the kr pairs at 300-LFP / 300-NMC, ours)
        contour = _raw_contour(raw[Hb], one["per"][0]["fp"], clear)
        low = slot_contour_low(contour, pr if turned_ else None, stack, profile)
        if low is None or one["cut_mm3"] <= 0.0:
            e["slot_why"] = f"part {Hb + 1} never meets part {Vb + 1} on its way down from above"
            continue
        if low > 0:
            # reading 4 of §2.3: not built — process rule, answer 4: "loose parts" (the flat loop does not reach
            # the plate, so it has nothing to rest on in the channel).  v1.7 work-package: neither slotted form is made here
            e["slot_wait"] = {"part": Hb + 1, "hang_um": round(low * h * 1000.0, 1),
                              "pose": pr["pose"].text() if turned_ else "as modelled"}
            e["slot_why"] = (f"a slotted loop is not made: printed apart ({pr['pose'].text() if turned_ else 'as '
                             f'modelled'}), part {Hb + 1}'s loop would hang {low * h * 1000:.0f} µm above the plate: it "
                             "does not reach the plate, so it has nothing to rest on in the channel — loose parts "
                             "(neither slotted form, standing or flat, is made where the loop does not reach the plate "
                             "— process rule: a loop that hangs on a body above the plate stays loose parts)")
            continue
        cands.append((e, Vb, Hb, pr, H_asm, lp))
    # the STANDING form (work-package): one channel per vertical loop (reading 2), its links in order, each while the channel
    # stays within the cap; a link left out is not given that channel and says why
    st_why: dict = {}
    groups: dict = {}                                  # V → (channel, [cands])
    by_v: dict = {}
    for c in cands:
        if "standing" not in forms:
            st_why[c[0]["i"]] = "not asked for"
            continue
        if ("standing", c[0]["i"]) in slot_forced:
            st_why[c[0]["i"]] = slot_forced[("standing", c[0]["i"])]
            continue
        by_v.setdefault(c[1], []).append(c)
    st_nums: dict = {}                                 # link → the standing form's numbers (the loser's too)
    for Vb, group in sorted(by_v.items()):
        ch, took = None, []
        for c in group:
            tr_ = slot_channel(raw[Vb], [x[4] for x in took + [c]], clear, L, h, cancel=cancel)
            if tr_["share"] > CUT_MAX_SHARE:
                one_ = tr_ if not took else slot_channel(raw[Vb], [c[4]], clear, L, h, cancel=cancel)
                why = (f"the channel would cut {100 * tr_['share']:.0f} % of part {Vb + 1} (at most "
                       f"{100 * CUT_MAX_SHARE:.0f} %)" if not took else
                       f"one channel per loop: with link {took[0][0]['i'] + 1}'s, part {Vb + 1}'s channel would cut "
                       f"{100 * tr_['share']:.0f} % of it (at most {100 * CUT_MAX_SHARE:.0f} %; this link's alone "
                       f"{100 * one_['share']:.0f} %); a second channel in the same loop would leave part {c[2] + 1} "
                       f"no straight way in — it could only reach its place through link {took[0][0]['i'] + 1}'s "
                       "channel and round the loop, which the hold check, made along straight lines, cannot confirm")
                st_why[c[0]["i"]] = why
                st_nums[c[0]["i"]] = {"share": round(float(tr_["share"]), 4), "cut_um3": round(tr_["cut_mm3"] * 1e9),
                                      "support_um3": None, "ok": False, "why": why, "opened_part": Vb + 1}
                slot_forced[("standing", c[0]["i"])] = why
                continue
            ch, took = tr_, took + [c]
        if took:
            groups[Vb] = (ch, took)
    for Vb, (ch, took) in groups.items():
        # the standing loop's support, as step 5b builds it (its channel's room kept open), and the flat-lying parts'
        sec_, _a, _w = stand(ch["V"], profile, exclude=ch["trim"], cancel=cancel)
        v_sup = max(0.0, (_vol_mm3(sec_, h) - _vol_mm3(ch["V"], h)))
        for c in took:
            st_nums[c[0]["i"]] = {"share": round(float(ch["share"]), 4), "cut_um3": round(ch["cut_mm3"] * 1e9),
                                  "support_um3": round((v_sup + _pose_support(c[3])) * 1e9), "ok": True,
                                  "opened_part": Vb + 1, "support_parts_um3": {
                                      str(Vb + 1): round(v_sup * 1e9), str(c[2] + 1): round(_pose_support(c[3]) * 1e9)}}
        groups[Vb] = (ch, took, v_sup)
    # the FLAT form (work-package), for every candidate link not refused it in an earlier round
    fcache = {} if flat_cache is None else flat_cache
    fl = _flat_rings([c for c in cands if ("flat", c[0]["i"]) not in slot_forced and "flat" in forms], raw, base,
                     stack, profile, g, noise, clear, L, h, pose_cache, linked_of, set(), cancel=cancel, cache=fcache)
    fl_why = {i: slot_forced[("flat", i)] for (f_, i) in slot_forced if f_ == "flat"}
    # the choice, per standing loop: its links stay standing when that adds less support than the flat form of the
    # same links (then the smaller share cut); otherwise they print flat
    keep_st: dict = {}
    for Vb, (ch, took, v_sup) in sorted(groups.items()):
        ids = [c[0]["i"] for c in took]
        if all(i in fl["ok"] for i in ids):
            s_st = v_sup + sum(_pose_support(c[3]) for c in took)
            s_fl = _flat_support([fl["ok"][i] for i in ids])
            sh_st = float(ch["share"])
            sh_fl = max(float(fl["ok"][i]["share"]) for i in ids)
            if (s_st, sh_st) < (s_fl, sh_fl):
                keep_st[Vb] = (ch, took)
        else:
            keep_st[Vb] = (ch, took)
    if keep_st:                                        # (the flat rings again, without the standing loops' parts)
        busy = {x for Vb, (ch, took) in keep_st.items() for x in [Vb] + [c[2] for c in took]}
        rest = [c for c in cands if not any(c[0]["i"] == t[0]["i"] for _ch, tk in keep_st.values() for t in tk)
                and ("flat", c[0]["i"]) not in slot_forced and "flat" in forms]
        fl2 = _flat_rings(rest, raw, base, stack, profile, g, noise, clear, L, h, pose_cache, linked_of, busy,
                          cancel=cancel, cache=fcache)
        for i, x in fl["ok"].items():                  # (the numbers of a flat ring not taken stay reported)
            fl2["nums"].setdefault(i, x["nums"])
        fl = fl2
    out = []
    for Vb, (ch, took) in sorted(keep_st.items()):
        bodies_[Vb] = list(ch["V"])
        k_cut = [k for k in range(len(raw[Vb])) if raw[Vb][k] is not None and not raw[Vb][k].is_empty
                 and abs(float(raw[Vb][k].area) - float(ch["V"][k].area)) > 1e-12]
        for c, p in zip(took, ch["per"]):
            e, _v, Hb, pr, H_asm, lp = c
            turned_ = pr.get("pose") is not None
            bodies_[Hb] = list(pr["secs"]) if turned_ else list(base[Hb])
            cpr = _raw_contour(raw[Hb], p["fp"], clear)
            if turned_:
                m = _part_mesh(cpr, stack, profile)
                cpr = _cut_turned(pr["pose"].apply(m), float(pr["lo_mm"]), len(raw[Hb]), h,
                                  tuple(pr["shift_mm"])) if len(m.faces) else [EMPTY] * len(raw[Hb])
            e.update(kind_="slot")
            out.append({"i": e["i"], "form": "standing", "V": Vb, "H": Hb, "orig": e.get("orig"),
                        "pose": pr if turned_ else None, "vpose": None,
                        "pose_text": pr["pose"].text() if turned_ else None, "Vcut": list(ch["V"]),
                        "trim": ch["trim"], "cut_mm3": ch["cut_mm3"], "share": ch["share"],
                        "float_mm3": ch["float_mm3"], "opening_mm": ch["opening_mm"], "wire_mm": p["wire_mm"],
                        "grow_mm": p["grow_mm"], "fp": p["fp"], "contour_print": cpr, "lifts": "up",
                        "k_cut": (k_cut[0], k_cut[-1]) if k_cut else (0, -1), "hole_mm": 2.0 * lp["r_in"],
                        "hole_poly": lp["H"], "n_on_v": len(took),
                        "forms": {"standing": st_nums.get(e["i"]), "flat": fl["nums"].get(e["i"])}})
    for i, x in sorted(fl["ok"].items()):
        e = info[i]
        X, Y = x["X"], x["Y"]
        bodies_[X] = list(x["Xprint"])
        pY = pose_cache[Y]
        bodies_[Y] = list(pY["secs"]) if pY.get("pose") is not None else list(base[Y])
        e.update(kind_="slot")
        out.append(dict(x["rec"], i=i, orig=e.get("orig"),
                        forms={"standing": st_nums.get(i), "flat": fl["nums"].get(i)}))
    taken = {s["i"] for s in out}
    for c in cands:                                    # a link with neither form says why, with both forms' numbers
        e = c[0]
        if e["i"] in taken:
            continue
        sw = st_why.get(e["i"]) or ("its standing loop's part prints for another link" if e["i"] not in st_nums
                                    else "the flat slotted ring adds less support")
        fw = fl["why"].get(e["i"]) or fl_why.get(e["i"]) or ("not asked for" if "flat" not in forms else "not tried")
        e["slot_why"] = _both_why(sw, fw)
        e["slot_forms"] = {"standing": st_nums.get(e["i"]), "flat": fl["nums"].get(e["i"])}
    return out


def _both_why(standing: str, flat: str) -> str:
    """Why a held link has neither slotted form, both reasons in plain words."""
    return f"no slotted loop: standing, {standing}; flat, {flat}"


def _vol_mm3(secs: list, h: float) -> float:
    return sum(float(s.area) for s in secs if s is not None and not s.is_empty) * float(h)


def _pose_support(pr: dict) -> float:
    """The support (mm³) a part adds where it prints in its own way up (`joints.part_pose`; as modelled when kept)."""
    return float(pr["added_mm3"]) if pr.get("pose") is not None else float(pr.get("kept_mm3") or 0.0)


def _flat_support(recs: list) -> float:
    """The support (mm³) the flat slotted rings ``recs`` add: each opened part and each part that slides in, once."""
    per: dict = {}
    for x in recs:
        per[x["X"]] = x["sup_X"]
        per.setdefault(x["Y"], x["sup_Y"])
    return float(sum(per.values()))


def _lost(a: list, b: list) -> list:
    """Per layer, what ``a`` has and ``b`` has not — opened by half a µm: the channel's sections sit on the 0.1 µm
    grid of SNAP_MM, and their difference with the part as modelled leaves slivers along its whole outline."""
    return [as_section(x.difference(y).buffer(-LOST_OPEN_MM, quad_segs=1).buffer(LOST_OPEN_MM, quad_segs=1))
            if x is not None and not x.is_empty else EMPTY for x, y in zip(a, b)]


def _gap_width_mm(secs: list, lost: list, L: float, eps: Optional[float] = None) -> Optional[float]:
    """The gap's narrowest width (mm) through a part's loop: on each layer, the part's faces against what the cut took
    (its sections within a few grid steps of it), grouped within a quarter line — the two faces the gap leaves — and
    the distance between the two largest groups; None when no layer shows two.  Measured PIECE BY PIECE of what the
    cut took on the layer: a gap is the two faces one piece of the cut leaves; faces of two pieces are never paired
    (QA's `rings_round` at 300-LFP / 200.1 µm: two notches the cut leaves on the ring's far side merged into the
    largest face group on 7 layers, and 27 µm between a notch's face and a gap's face was read as the gap — the gap
    through the wire is 95 µm on every layer, ours; FOLLOWUPS_v1.7a row B)."""
    best = None
    eps = 4.0 * LOST_OPEN_MM if eps is None else float(eps)
    for s, x in zip(secs, lost):
        if s is None or s.is_empty or x is None or x.is_empty or x.area <= 1e-12:
            continue
        for xp in shapely.get_parts(x):
            if xp.geom_type != "Polygon" or xp.area <= 1e-12:
                continue
            face = s.intersection(xp.buffer(eps, quad_segs=1))
            if face.is_empty:
                continue
            grp = sorted((q for q in shapely.get_parts(face.buffer(0.25 * L, quad_segs=1))
                          if q.geom_type == "Polygon"), key=lambda q: -q.area)
            if len(grp) < 2:
                continue
            f0, f1 = face.intersection(grp[0]), face.intersection(grp[1])
            if f0.is_empty or f1.is_empty:
                continue
            d_ = float(f0.distance(f1))
            best = d_ if best is None else min(best, d_)
    return best


def flat_gap_floor_mm(wire_mm: float, grow_mm: float, clear: float) -> float:
    """The narrowest gap a flat slotted ring may have (FOLLOWUPS_v1.7a row B): the wire that passes it as it prints —
    its widest section grown to one printed line where it is thinner (`slot_channel`'s ``wire_mm`` + 2 ``grow_mm``) —
    and the fit on each side (the same rule the channel is cut by)."""
    return float(wire_mm) + 2.0 * float(grow_mm) + 2.0 * float(clear)


def _turn_secs(secs: list, rec: dict, stack: SectionStack, profile: Any, n: int, h: float) -> list:
    """Sections in the assembled frame turned into the way up ``rec`` prints its part in (`joints.part_pose`)."""
    from .joints import _cut_turned, _part_mesh
    if rec is None or rec.get("pose") is None:
        return list(secs)
    if not any(s is not None and not s.is_empty for s in secs):
        return [EMPTY] * n
    m = _part_mesh(secs, stack, profile)
    if not len(m.faces):
        return [EMPTY] * n
    return _cut_turned(rec["pose"].apply(m), float(rec["lo_mm"]), n, h, tuple(rec["shift_mm"]))


def _turn_ext(secs: list, rec: Optional[dict], stack: SectionStack, profile: Any, n: int, h: float,
              pad: tuple = (0, 0)) -> list:
    """`_turn_secs` on a frame ``pad`` = (below, above) layers taller than the part's own: another part turned into a
    part's way up reaches below its lowest layer and above its top (chain3's middle ring, turned into an end ring's way
    up, hangs 150 µm under it — cut at the end ring's own planes it lost its lower half, ours)."""
    from .joints import _cut_turned, _part_mesh
    lo_, hi_ = int(pad[0]), int(pad[1])
    if rec is None or rec.get("pose") is None:
        return [EMPTY] * lo_ + list(secs) + [EMPTY] * hi_
    if not any(s is not None and not s.is_empty for s in secs):
        return [EMPTY] * (n + lo_ + hi_)
    m = _part_mesh(secs, stack, profile)
    if not len(m.faces):
        return [EMPTY] * (n + lo_ + hi_)
    return _cut_turned(rec["pose"].apply(m), float(rec["lo_mm"]) - lo_ * h, n + lo_ + hi_, h, tuple(rec["shift_mm"]))


def _turn_pad(secs_list: list, rec: Optional[dict], stack: SectionStack, profile: Any, h: float) -> tuple:
    """(below, above): the layers a frame needs past a part's own for ``secs_list`` (parts as modelled) turned into
    that part's way up ``rec`` to keep all of them."""
    from .joints import _part_mesh
    if rec is None or rec.get("pose") is None:
        return (0, 0)
    n = len(secs_list[0]) if secs_list else 0
    lo, hi = float(rec["lo_mm"]), float(rec["lo_mm"]) + n * h
    b, a = 0, 0
    for secs in secs_list:
        if not any(s is not None and not s.is_empty for s in secs):
            continue
        m = _part_mesh(secs, stack, profile)
        if not len(m.faces):
            continue
        z = rec["pose"].apply(m).bounds[:, 2]
        b = max(b, int(math.ceil((lo - float(z[0])) / h - 1e-9)))
        a = max(a, int(math.ceil((float(z[1]) - hi) / h - 1e-9)))
    return (max(0, b), max(0, a))


def _flat_rings(cands: list, raw: list, base: list, stack: SectionStack, profile: Any, g: float, noise: float,
                clear: float, L: float, h: float, pose_cache: dict, linked_of, busy: set, cancel=None,
                cache: Optional[dict] = None) -> dict:
    """v1.7 work-package — the FLAT slotted ring (process rule, "3 slotted rings"; 21:57, "On a flat orientation
    (xy plane) the slot would be the top face if oriented vertically"; recorded date, "seperate links with geometry
    slots should be an option").  For each candidate link, ONE part (X) gets a gap through its loop's wire; the other
    (Y) passes through it.  Both print in their own way up, lying flat (`joints.part_pose`, as the loose parts do), and
    the gap is cut WHERE X PRINTS: Y as it prints (its own way up and support), turned into X's way up where it sits
    once assembled, comes straight down onto X from above, and X loses everything within the fit of that way down
    (`slot_channel`: the standing form's cut and fit rule, here in X's frame) — so the gap is cut straight down as X
    prints, narrows upward (no new underside: nothing in the gap needs support), and Y comes apart only one way, back
    up out through the gap (hooked).  THE RULE (ours): of the two ways (X = the link's vertical loop or its horizontal
    loop), the one that cuts the least material — counted with any gap X already has from an earlier link — while X
    lies flat, stays one piece (pieces a cut leaves apart are dropped and counted as cut) and loses at most
    `CUT_MAX_SHARE` of itself, and while that way out is not level as modelled (a link whose only way apart is
    sideways reads loose — a straight way up or down is the hold a design makes, as the pins' and the standing loop's);
    the links in order.  A part in ``busy`` (a standing loop's) takes no gap and does not pass through one.  Returns
    {"ok": {link: option}, "why": {link: why no flat ring}, "nums": {link: numbers of both ways}}.  ``cache``: the cuts
    of earlier rounds (the same cut of the same part is not made again)."""
    from .joints import _proj, part_pose, turned_back
    cur: dict = {}                                     # part → its layers as it prints, with the gaps given so far
    cur_ids: dict = {}                                 # part → the links whose gaps it has so far
    cache = {} if cache is None else cache
    ok: dict = {}
    why: dict = {}
    nums: dict = {}
    n = len(raw[0]) if raw else 0

    def pose_of(b: int) -> dict:
        if b not in pose_cache:
            pose_cache[b] = part_pose(b, raw, linked_of(b), stack, profile, g, noise, cancel=cancel)
        return pose_cache[b]

    def up_z(pr: dict) -> float:
        """The z of the way up X prints in, as modelled (its print frame's up, turned back)."""
        if pr.get("pose") is None:
            return 1.0
        return float(np.asarray(pr["pose"].matrix(), dtype=float)[2, 2])
    for c in cands:
        e, Vb, Hb = c[0], c[1], c[2]
        i = e["i"]
        tried = []
        for X, Y in ((Vb, Hb), (Hb, Vb)):
            if X in busy or Y in busy:
                tried.append({"X": X, "Y": Y, "why": f"part {(X if X in busy else Y) + 1} prints standing for "
                                                     "another link's slotted loop"})
                continue
            pX, pY = pose_of(X), pose_of(Y)
            rec = {"X": X, "Y": Y}
            if not pX.get("flat"):
                rec["why"] = f"part {X + 1} cannot lie flat where it prints apart"
                tried.append(rec)
                continue
            uz = up_z(pX)
            rX = pX if pX.get("pose") is not None else None
            rec["frame"] = "print"
            rec["lifts"] = "up" if uz > 0 else "down"
            key = ("cut", X, Y, tuple(cur_ids.get(X, ())))
            if key not in cache:
                X0 = list(pX["secs_raw"]) if pX.get("pose") is not None else list(raw[X])
                Y_asm = turned_back(pY["secs"], pY, stack, profile) if pY.get("pose") is not None else list(base[Y])
                rX = pX if pX.get("pose") is not None else None
                pad = _turn_pad([Y_asm], rX, stack, profile, h)
                Y_ext = _turn_ext(Y_asm, rX, stack, profile, n, h, pad)
                Xnow = cur.get(X, X0)
                X_ext = [EMPTY] * pad[0] + list(Xnow) + [EMPTY] * pad[1]
                ch = slot_channel(X_ext, [Y_ext], clear, L, h, cancel=cancel)
                b0 = pad[0]                            # (back to the part's own layers)
                ch = dict(ch, V=ch["V"][b0:b0 + n], trim=ch["trim"][b0:b0 + n],
                          per=[dict(p_, contour=p_["contour"][b0:b0 + n]) for p_ in ch["per"]])
                cache[key] = {"X0": X0, "Y_in": Y_ext[b0:b0 + n], "ch": ch}
            ch, X0, Y_in = cache[key]["ch"], cache[key]["X0"], cache[key]["Y_in"]
            v0 = _vol_mm3(X0, h)
            cut = max(0.0, v0 - _vol_mm3(ch["V"], h))
            share = cut / v0 if v0 > 0 else 0.0
            rec.update(ch=ch, X0=X0, Y_in=Y_in, share=share, cut_mm3=cut, float_mm3=float(ch["float_mm3"]))
            if ch["cut_mm3"] <= 0.0:
                rec["why"] = f"where part {X + 1} prints, part {Y + 1} never meets it on its way down"
            elif share > CUT_MAX_SHARE:
                rec["why"] = (f"a gap in part {X + 1} would cut {100 * share:.0f} % of it (at most "
                              f"{100 * CUT_MAX_SHARE:.0f} %)")
            else:                                      # FOLLOWUPS_v1.7a row B: never narrower than the wire + fit
                p0_ = ch["per"][0]
                floor_ = flat_gap_floor_mm(p0_["wire_mm"], p0_["grow_mm"], clear)
                gap_ = _gap_width_mm(ch["V"], _lost(cur.get(X, X0), ch["V"]), L)
                rec.update(gap_mm=gap_, floor_mm=floor_)
                if gap_ is not None and gap_ < floor_ - FIT_TOL_UM / 1000.0:
                    rec["why"] = (f"the gap in part {X + 1}'s ring would be {gap_ * 1000:.0f} µm wide, narrower than "
                                  f"part {Y + 1}'s wire as it prints ({(floor_ - 2.0 * clear) * 1000:.0f} µm) with the "
                                  f"{clear * 1000:.0f} µm fit on each side ({floor_ * 1000:.0f} µm)")
            tried.append(rec)
        # (as modelled first: the hold the offer gate reads; then the least material cut)
        good = sorted([r for r in tried if "why" not in r], key=lambda r: (r.get("frame") != "model", r["cut_mm3"],
                                                                           r["X"]))
        pick = good[0] if good else None
        nums[i] = {"ways": [{"opened_part": r["X"] + 1, "passes": r["Y"] + 1,
                             "cut": "straight down as modelled" if r.get("frame") == "model" else
                             "straight down where it prints",
                             "share": None if "share" not in r else round(float(r["share"]), 4),
                             "cut_um3": None if "cut_mm3" not in r else round(r["cut_mm3"] * 1e9),
                             "ok": r is pick, **({"why": r["why"]} if r.get("why") else {})} for r in tried]}
        if pick is None:
            why[i] = "; ".join(r["why"] for r in tried if r.get("why")) or "no part of the link can take a gap"
            nums[i].update(ok=False, why=why[i])
            continue
        X = pick["X"]
        prev = cur.get(X, pick["X0"])
        pick["lost"] = pick["lost_p"] if pick.get("frame") == "model" else _lost(prev, pick["ch"]["V"])
        cur[X] = list(pick["ch"]["V"])
        cur_ids[X] = tuple(cur_ids.get(X, ())) + (i,)
        pick["c"] = c
        ok[i] = pick
    # each part with a gap, as it prints: its gaps' room (nothing grows there) and the support it needs — never in a
    # gap, never within the fit of a part that passes through it as that part prints (assembled, the supports of two
    # flat rings met 2 µm apart on chain3 otherwise, ours)
    printed_x: dict = {}
    for X in sorted({ok[i]["X"] for i in ok}):
        picks = [ok[i] for i in sorted(ok) if ok[i]["X"] == X]
        room = [_union([pk["ch"]["trim"][k] for pk in picks if not pk["ch"]["trim"][k].is_empty]) for k in range(n)]
        near = [[y.buffer(clear, quad_segs=QUAD) if y is not None and not y.is_empty else EMPTY for y in pk["Y_in"]]
                for pk in picks]
        ex = [_union([room[k]] + [y[k] for y in near if not y[k].is_empty]) for k in range(n)]
        prt, _ = support_below(cur[X], profile, exclude=ex, cancel=cancel, printed_holes=False)
        v0 = _vol_mm3(picks[0]["X0"], h)
        cut_all = max(0.0, v0 - _vol_mm3(cur[X], h))
        printed_x[X] = {"print": prt, "room": room, "share": cut_all / v0 if v0 > 0 else 0.0, "cut_mm3": cut_all}
    for i in sorted(ok):
        pick = ok[i]
        X, Y, ch, c = pick["X"], pick["Y"], pick["ch"], pick["c"]
        pX, pY, px = pose_cache[X], pose_cache[Y], printed_x[X]
        turned_ = pX.get("pose") is not None
        Xbare, Xprint = list(cur[X]), px["print"]
        sup_X = max(0.0, _vol_mm3(Xprint, h) - _vol_mm3(Xbare, h))
        sup_Y = _pose_support(pY)
        gap = _gap_width_mm(Xbare, pick["lost"], L)
        fp_p = _union([x for x in pick["lost"] if x is not None and not x.is_empty])
        kk = [k for k, x in enumerate(pick["lost"]) if x is not None and not x.is_empty and x.area > 1e-12]
        hole_p = _filled(_proj(pick["X0"])).difference(_proj(pick["X0"]))
        p0 = ch["per"][0]
        # (the part that passes, where it prints: its contour in the gap, for the fit as printed)
        fp_m = _union([x for x in (pick["lost_model"] if pick.get("frame") == "model" else
                                   _turn_back_secs(pick["lost"], pX if turned_ else None, stack, profile))
                       if x is not None and not x.is_empty])
        cpr = _raw_contour(raw[Y], fp_m, clear)
        cpr = _turn_secs(cpr, pY if pY.get("pose") is not None else None, stack, profile, n, h)
        lp = c[5]
        pick.update(sup_X=sup_X, sup_Y=sup_Y, Xprint=Xprint)
        pick["rec"] = {"form": "flat", "V": X, "H": Y, "pose": pY if pY.get("pose") is not None else None,
                       "vpose": pX if turned_ else None,
                       "pose_text": pY["pose"].text() if pY.get("pose") is not None else None,
                       "vpose_text": pX["pose"].text() if turned_ else None, "Vcut": Xbare,
                       "trim": px["room"], "cut_mm3": pick["cut_mm3"], "share": pick["share"],
                       "float_mm3": pick["float_mm3"], "opening_mm": gap, "wire_mm": p0["wire_mm"],
                       "grow_mm": p0["grow_mm"], "fp": fp_m, "fp_print": fp_p, "hole_print": hole_p,
                       "contour_print": cpr, "lifts": pick["lifts"], "lost_print": pick["lost"],
                       "frame": pick.get("frame") or "print",
                       "k_cut": (kk[0], kk[-1]) if kk else (0, -1), "hole_mm": 2.0 * lp["r_in"],
                       "hole_poly": lp["H"], "n_on_v": sum(1 for j in ok if ok[j]["X"] == X),
                       "support_X_mm3": sup_X, "support_Y_mm3": sup_Y, "stack": stack, "profile": profile,
                       "flat_X": bool(pX.get("flat")), "flat_Y": bool(pY.get("flat"))}
        nums[i].update(ok=True, opened_part=X + 1, passes=Y + 1, share=round(float(pick["share"]), 4),
                       cut_um3=round(pick["cut_mm3"] * 1e9), gap_um=None if gap is None else round(gap * 1000, 1),
                       support_um3=round((sup_X + sup_Y) * 1e9),
                       support_parts_um3={str(X + 1): round(sup_X * 1e9), str(Y + 1): round(sup_Y * 1e9)})
        pick["nums"] = nums[i]
    return {"ok": ok, "why": why, "nums": nums}


def _turn_back_secs(secs: list, rec: Optional[dict], stack: SectionStack, profile: Any) -> list:
    """Sections in a part's way up (`joints.part_pose`'s ``rec``) back where they sit as modelled."""
    from .joints import turned_back
    if rec is None or rec.get("pose") is None:
        return list(secs)
    if not any(s is not None and not s.is_empty for s in secs):
        return [EMPTY] * len(secs)
    return turned_back(secs, rec, stack, profile)


def _raw_contour(Hs: list, fp, clear: float) -> list:
    """The horizontal loop's own contour: its layers as modelled inside the channel's top view ⊕ 2 fits."""
    cfp = fp.buffer(2.0 * clear, quad_segs=QUAD) if fp is not None and not fp.is_empty else EMPTY
    return [as_section(s.intersection(cfp)) if s is not None and not s.is_empty and not cfp.is_empty
            and s.intersects(cfp) else EMPTY for s in Hs]


def _slot_room(slots: list, offsets: dict, n: int) -> dict:
    """{vertical loop part: per layer, the channel's room where that part prints} — nothing may grow there (the
    stand pass): every horizontal loop's way down ⊕ the fit."""
    import shapely.affinity as aff
    out: dict = {}
    for s in slots:
        if s["V"] in out:
            continue
        off = offsets.get(s["V"], (0.0, 0.0))
        out[s["V"]] = [aff.translate(t, *off) if t is not None and not t.is_empty else EMPTY for t in s["trim"]]
    return out


def _slot_checks(slots: list, asm: list, info: list, clear: float, L: float, h: float, cancel=None) -> dict:
    """The brief's checks of each slotted loop after the cut, assembled (step 6b of `_loop_pins`): its loop, standing
    with the channel's room kept open, fails no layer; the two parts keep at least `hold.ASSEMBLED_FIT_SHARE` of the
    fit (the offer gate's own rule); the hold checked locally at fit ÷ SLOT_PITCH_DIV is hooked, lifting straight up —
    no way out in the plane, so the arms end above the contour.  {link index: why it fails} for those that do not."""
    from .hold import ASSEMBLED_FIT_SHARE, _closest, free_words
    bad: dict = {}
    for s in slots:
        V_, H_ = s["V"], s["H"]
        key = (s.get("form") or "standing", s["i"])
        flat = s.get("form") == "flat"
        if s.get("fail_V"):
            bad[key] = (f"{'lying flat, with its gap' if flat else 'standing, with its channel cut'}, part {V_ + 1} "
                        f"still fails {len(s['fail_V'])} layer(s) (first k={s['fail_V'][0]})")
            continue
        if flat and len(section_bodies(s.get("Vprinted") or [])) > 1:
            bad[key] = f"as it prints, part {V_ + 1} with its gap is not one piece"
            continue
        d_ = _closest(asm[V_], asm[H_])
        if d_ < ASSEMBLED_FIT_SHARE * clear:
            bad[key] = (f"assembled, parts {H_ + 1} and {V_ + 1} come within {d_ * 1000:.0f} µm of each other "
                        f"(the fit is {clear * 1000:.0f} µm)")
            continue
        m = 4.0 * L
        if flat and s.get("frame") == "model":
            # (cut as modelled: hooked as modelled, one way off — the standing loop's check)
            reg = _union([s["fp"], s["hole_poly"]])
            x0, y0, x1, y1 = reg.bounds
            rec = slot_local_hold(asm[V_], asm[H_], (x0 - m, y0 - m, x1 + m, y1 + m), clear, h, cancel=cancel)
            rec["frame"] = "as modelled"
        elif flat:
            # v1.7 work-package: the flat ring's hold, checked where the opened part prints (its way up), both parts turned
            # alike as assembled — the gap's way out is straight up there
            reg = _union([s["fp_print"], s["hole_print"]])
            x0, y0, x1, y1 = reg.bounds
            vp, n_ = s.get("vpose"), len(asm[V_])
            pad = _turn_pad([asm[V_], asm[H_]], vp, s["stack"], s["profile"], h)
            # the opened part as it prints, in its own frame — the geometry its gap was cut in, never turned back as
            # modelled and turned again: a part rebuilt from its layers and cut again in the same frame has its layer
            # faces on the cut planes (chain3 at 300 µm, layer 25: 943 vertices within 0.1 µm of the plane, no clear
            # height for `slicer.slice.plane_cuts`, so the plane is cut on the faces: 63,368 µm² against 37,988 and
            # 38,111 µm² 0.2 µm below and above), and the twice-turned ring grew 2,926 µm² into its own gap, touching
            # the part that passes — "the gap leaves it no straight way through" (FOLLOWUPS_v1.7a, after A1; ours)
            Xa = ([EMPTY] * pad[0] + list(s["Vframe"]) + [EMPTY] * pad[1]
                  if s.get("Vframe") is not None and len(s["Vframe"]) == n_ else
                  _turn_ext(asm[V_], vp, s["stack"], s["profile"], n_, h, pad))
            Ya = _turn_ext(asm[H_], vp, s["stack"], s["profile"], n_, h, pad)
            box = (x0 - m, y0 - m, x1 + m, y1 + m)
            rec = slot_local_hold(Xa, Ya, box, clear, h, cancel=cancel)
            # "held except through the gap" (the brief): the same check with the gap filled again (what the cut took,
            # back in place) is locked — so every way out it now finds runs through the gap
            lp_ = s.get("lost_print") or []
            Xu = list(Xa)
            for k, x in enumerate(lp_):
                if x is not None and not x.is_empty and 0 <= k + pad[0] < len(Xu):
                    Xu[k + pad[0]] = _union([Xu[k + pad[0]], x])
            rec_u = slot_local_hold(Xu, Ya, box, clear, h, cancel=cancel)
            rec.update(frame="where the opened part prints", as_modelled_lifts=s.get("lifts"),
                       gap_filled=rec_u["level"], through_gap=bool(rec["free"]) and rec_u["level"] == "locked")
            # the offer gate (`hold.hold_gate`) reads a design's links as modelled and takes a joint that comes apart
            # one way up or down; a ring whose part slides out sideways through its gap reads "loose" there
            reg_m = _union([s["fp"], s["hole_poly"]])
            mx0, my0, mx1, my1 = reg_m.bounds
            rm_ = slot_local_hold(asm[V_], asm[H_], (mx0 - m, my0 - m, mx1 + m, my1 + m), clear, h, cancel=cancel)
            rec["as_modelled"] = rm_["level"]
        else:
            reg = _union([s["fp"], s["hole_poly"]])
            x0, y0, x1, y1 = reg.bounds
            rec = slot_local_hold(asm[V_], asm[H_], (x0 - m, y0 - m, x1 + m, y1 + m), clear, h, cancel=cancel)
        s["hold"] = rec
        s["closest_mm"] = d_
        e = info[s["i"]]
        e["hold"] = rec
        if flat and s.get("frame") != "model":
            good_ = bool(rec.get("through_gap") and "up" in rec["free"])
            if rec["free"] and not rec.get("through_gap"):
                bad[key] = (f"assembled, part {H_ + 1} comes apart other than through its gap (with the gap filled "
                            f"again it still {free_words(rec_u['free'])})")
                continue
        else:
            good_ = rec["level"] == "hooked" and rec.get("lifts") == s.get("lifts", "up")
        if not good_:
            bad[key] = (f"assembled, part {H_ + 1} {free_words(rec['free'])}" if rec["free"] else
                        f"assembled, part {H_ + 1} cannot go in: the "
                        + ("gap leaves it no straight way through" if flat else "channel leaves it no way down"))
    return bad


def _slot_record(s: dict) -> dict:
    """What the report keeps of one slotted loop (optimize_summary.json; the numbers maintainer looks at, ours)."""
    f_ = s.get("fit") or {}
    return {"link": s["i"] + 1, "vertical_part": s["V"] + 1, "horizontal_part": s["H"] + 1,
            "channel_um": None if s.get("opening_mm") is None else round(s["opening_mm"] * 1000, 1),
            "cut_um3": round(float(s["cut_mm3"]) * 1e9), "cut_share": round(float(s["share"]), 4),
            "dropped_um3": round(float(s.get("float_mm3") or 0.0) * 1e9),
            "contour_um": round(float(s.get("wire_mm") or 0.0) * 1000, 1),
            "grown_um": round(float(s.get("grow_mm") or 0.0) * 1000, 1),
            "hole_um": round(float(s["hole_mm"]) * 1000, 1), "stands": True,
            "support_added_um3": round(float(s.get("stand_add_mm3") or 0.0) * 1e9),
            "horizontal_pose": s.get("pose_text") or "as modelled",
            "hold": dict(s.get("hold") or {}),
            "closest_um": None if s.get("closest_mm") is None else round(float(s["closest_mm"]) * 1000, 1),
            "fit_printed_um": {k: (round(float(v) * 1000, 1) if v is not None else None)
                               for k, v in (("channel", f_.get("channel_mm")), ("contour", f_.get("contour_mm")),
                                            ("clear", f_.get("clear_mm")))},
            "channels_on_this_loop": int(s.get("n_on_v") or 1),
            # v1.7 work-package: which slotted form, and both forms' numbers for this link (ours; the one not taken too)
            "form": s.get("form") or "standing", "forms": s.get("forms") or {},
            **({"opened_pose": s.get("vpose_text") or "as modelled", "way_in": "from above, as the opened part prints",
                "gap_um": None if s.get("opening_mm") is None else round(s["opening_mm"] * 1000, 1),
                "stands": False} if s.get("form") == "flat" else {})}


def _turn_record(rec: dict, printed_secs: list) -> dict:
    """A turned part, for the hold gate (`hold.hold_gate`): its turn, the frame it was cut in, and a point of it where
    it prints (to find it in the design)."""
    from .hold import body_points
    pt = body_points([printed_secs])[0]
    return {"matrix": [[float(v) for v in row] for row in rec["pose"].matrix()], "lo_mm": float(rec["lo_mm"]),
            "shift_mm": [float(rec["shift_mm"][0]), float(rec["shift_mm"][1])], "print_point": pt}


def slot_fit_warning_text(clear_um: float, fit_um: float, preset: str) -> str:
    """The words of a slotted loop whose channel, as printed (the preset's estimate), is tighter than the fit."""
    who = f"with preset {preset}" if preset else "with this preset"
    sit = (f"the contour would sit {clear_um:.0f} µm (est.) clear of the channel's sides" if clear_um >= 0 else
           f"the contour would be {-clear_um:.0f} µm (est.) a side wider than the channel")
    return f"as printed {who} {sit}, under the {fit_um:.0f} µm fit: it may print tight with this ink"


def _slot_entry(s: dict, g: float, h: float, offsets: dict, clear: float, preset: str = "") -> dict:
    """One slotted link's report entry (the fields the app, the hold gate and the scorecard read)."""
    from .hold import free_words
    from .joints import dir_words
    V, Hb = s["V"], s["H"]
    hold = s.get("hold") or {}
    off = offsets.get(Hb, (0.0, 0.0))
    dmove = math.hypot(*off)
    where = (f"from where it prints ({dmove:.1f} mm toward {dir_words(*off)} of its place)" if dmove > 1e-9
             else "from where it prints (its own place)")
    turn = s.get("pose_text")
    steps = [f"take part {Hb + 1} {where}" + (f", turned back as modelled (it prints {turn})" if turn else ""),
             f"slide it down part {V + 1}'s channel, its loop over the loop of part {V + 1}, until it rests"]
    chan_um = s.get("opening_mm")
    ch_words = (f"the top of part {V + 1}'s loop is opened {chan_um * 1000:.0f} µm" if chan_um is not None else
                f"part {V + 1}'s loop is opened at its top")
    fp = s.get("fit") or {}
    e_ = {"link": s["i"] + 1, "gap_um": round(g * 1000, 1), "print_gap_um": round(g * 1000, 1),
          "original_hold": s.get("orig"), "free": list(hold.get("free") or []), "lifts": hold.get("lifts"),
          "slot_um": None if chan_um is None else round(chan_um * 1000, 1), "span_um": None,
          "free_text": free_words(hold.get("free") or []), "bodies": [str(Hb + 1), str(V + 1)],
          "body_index": [Hb, V], "style": "slotted loop", "style_text": "slotted loop", "arch": str(V + 1),
          "tongue": str(Hb + 1), "captured": True, "moves": True, "state": "assemble", "tier": None,
          "hold": hold.get("level") or "hooked", "shape": "slot", "fit_um": round(clear * 1000, 1),
          "clearance_um": round(clear * 1000, 1), "moved_part": str(Hb + 1), "onto_part": str(V + 1),
          "offset_mm": [round(off[0], 4), round(off[1], 4)], "steps": steps,
          "channel_um": None if chan_um is None else round(chan_um * 1000, 1),
          "cut_um3": round(float(s["cut_mm3"]) * 1e9), "cut_share": round(float(s["share"]), 4),
          "dropped_um3": round(float(s.get("float_mm3") or 0.0) * 1e9),
          "contour_um": round(float(s.get("wire_mm") or 0.0) * 1000, 1),
          "grown_um": round(float(s.get("grow_mm") or 0.0) * 1000, 1),
          "hole_um": round(float(s["hole_mm"]) * 1000, 1), "stands": True, "turned_part": Hb + 1 if turn else None,
          "support_um3": round(float(s.get("stand_add_mm3") or 0.0) * 1e9),
          "hold_pitch_um": hold.get("pitch_um"), "level": 0,
          "hold_text": "slid down its channel: lifts straight off upward",
          "fit_printed": {k: (round(float(v) * 1000, 1) if v is not None else None) for k, v in
                          (("channel_um", fp.get("channel_mm")), ("contour_um", fp.get("contour_mm")),
                           ("clear_um", fp.get("clear_mm")))}}
    e_["form"] = s.get("form") or "standing"           # v1.7 work-package: which slotted form, both forms' numbers
    e_["forms"] = s.get("forms") or {}
    if e_["form"] == "flat":
        return _flat_entry(s, e_, g, offsets, clear, preset)
    e_["text"] = (f"link {e_['link']}: slotted loop — {ch_words} (one channel, {clear * 1000:.0f} µm clear of part "
                  f"{Hb + 1}'s contour"
                  + (f", which prints as one {e_['contour_um'] + 2 * e_['grown_um']:.0f} µm line"
                     if e_["grown_um"] > 0 else "")
                  + f"; {e_['cut_um3']:,} µm³ cut, {100 * e_['cut_share']:.0f} % of part {V + 1}"
                  + (f", {e_['dropped_um3']:,} µm³ of it a piece the channel left apart" if e_["dropped_um3"] else "")
                  + f"); part {Hb + 1} slides in from above and lifts straight off upward; part {V + 1} prints "
                  f"standing, as modelled, on {e_['support_um3']:,} µm³ of added support"
                  + (f"; as printed {e_['fit_printed']['clear_um']:.0f} µm clear" if e_["fit_printed"]["clear_um"]
                     is not None else "")
                  + "; to assemble: " + "; then ".join(steps))
    fw = None
    c_ = fp.get("clear_mm")
    if c_ is not None and c_ < clear - FIT_TOL_UM / 1000.0:
        fw = {"tight": True, "preset": preset, "clear_um": round(c_ * 1000, 1), "fit_um": round(clear * 1000, 1),
              "channel_um": e_["fit_printed"]["channel_um"], "contour_um": e_["fit_printed"]["contour_um"],
              "text": slot_fit_warning_text(c_ * 1000, clear * 1000, preset)}
    e_["fit_tight"] = fw is not None
    e_["fit_warning"] = fw
    if fw is not None:
        e_["text"] += "; warning: " + fw["text"]
    fw_ = forms_words(e_["forms"], e_["form"])
    if fw_:
        e_["text"] += "; " + fw_
    return e_


def _gap_fill_record(s: dict) -> list:
    """v1.7 work-package: what a flat ring's gap took, back where the opened part sits once assembled — [[layer, WKT], …] —
    for the offer gate's check that the gap is the only way apart (`hold.hold_gate`)."""
    lp = s.get("lost_print") or []
    if not lp:
        return []
    back = _turn_back_secs(lp, s.get("vpose"), s["stack"], s["profile"]) if s.get("vpose") is not None else list(lp)
    return [[k, x.wkt] for k, x in enumerate(back) if x is not None and not x.is_empty and x.area > 1e-12]


def forms_words(forms: dict, taken: str) -> str:
    """v1.7 work-package: both slotted forms of a link side by side, the one taken first (process rule, "whichever
    is easiest to print": support added, then the share cut; ours)."""
    def one(name: str, x: Optional[dict]) -> str:
        if not x:
            return f"{name}: not tried"
        if not x.get("ok"):
            return f"{name}: not made ({x.get('why') or 'a check failed'})" + (
                f", {100 * float(x['share']):.0f} % cut" if x.get("share") is not None else "")
        sup = x.get("support_um3")
        return (f"{name}: " + (f"{int(sup):,} µm³ of support added, " if sup is not None else "")
                + f"{100 * float(x.get('share') or 0.0):.0f} % of part {x.get('opened_part')} cut")
    if not forms:
        return ""
    order = (("flat", "flat slotted ring"), ("standing", "standing slotted loop"))
    if taken != "flat":
        order = order[::-1]
    return "the two slotted forms (ours) — " + "; ".join(one(nm, forms.get(k)) for k, nm in order)


def _flat_entry(s: dict, e_: dict, g: float, offsets: dict, clear: float, preset: str) -> dict:
    """v1.7 work-package: one flat slotted ring's report entry — the fields of `_slot_entry`, in its own words."""
    from .joints import dir_words
    V, Hb = s["V"], s["H"]
    def where(b: int) -> str:
        off = offsets.get(b, (0.0, 0.0))
        dm = math.hypot(*off)
        return (f"from where it prints ({dm:.1f} mm toward {dir_words(*off)} of its place)" if dm > 1e-9
                else "from where it prints (its own place)")
    tv, th = s.get("vpose_text"), s.get("pose_text")
    steps = [f"take part {V + 1} {where(V)}, lying as it prints",
             f"take part {Hb + 1} {where(Hb)}",
             f"pass part {Hb + 1}'s wire straight down through the gap in part {V + 1}'s ring into its hole, part "
             f"{Hb + 1} held as it sits on part {V + 1} once assembled" + (f" (it prints {th})" if th else "")]
    gap = s.get("opening_mm")
    e_.update(steps=steps, style="flat slotted ring", style_text="flat slotted ring", stands=False,
              gap_um=None if gap is None else round(gap * 1000, 1), channel_um=None if gap is None else
              round(gap * 1000, 1), slot_um=None if gap is None else round(gap * 1000, 1),
              moved_part=str(Hb + 1), onto_part=str(V + 1), opened_pose=tv or "as modelled",
              way_in="from above, as the opened part prints",
              support_um3=round(float(s.get("stand_add_mm3") or 0.0) * 1e9),
              support_parts_um3={str(V + 1): round(float(s.get("stand_add_mm3") or 0.0) * 1e9),
                                 str(Hb + 1): round(float(s.get("support_Y_mm3") or 0.0) * 1e9)},
              hold_text="through the gap: comes apart only back through its gap",
              # (process rule, told a C-ring can come apart back through its gap: "Yes, again, seperate
              #  links with geometry slots should be an option" — held except through its gap; the offer gate checks
              #  it so: as cut it comes apart, with the gap filled again it is locked)
              lifts=s.get("lifts"), free_text="comes apart only back through its gap", hold="through its gap",
              hold_readings={"as_cut": (s.get("hold") or {}).get("level"),
                             "gap_filled": (s.get("hold") or {}).get("gap_filled")},
              gap_fill=_gap_fill_record(s),
              turned_part=Hb + 1 if th else None)
    fp = e_.get("fit_printed") or {}
    e_["text"] = (f"link {e_['link']}: flat slotted ring — the original holds parts {V + 1} and {Hb + 1} linked; this "
                  f"design makes the joint: part {V + 1}'s ring gets a straight gap"
                  + (f" {gap * 1000:.0f} µm wide" if gap is not None else "")
                  + f" through its wire ({clear * 1000:.0f} µm clear of part {Hb + 1}'s wire as it prints, on each "
                  f"side; {e_['cut_um3']:,} µm³ cut, {100 * e_['cut_share']:.0f} % of part {V + 1}"
                  + (f", {e_['dropped_um3']:,} µm³ of it a piece the gap left apart" if e_["dropped_um3"] else "")
                  + f"); both parts print lying flat, apart; part {Hb + 1} passes through the gap and comes apart "
                  f"only back through its gap (the hold check, ours: as cut it comes apart, "
                  f"{(s.get('hold') or {}).get('level') or '?'}; with the gap filled again, "
                  f"{(s.get('hold') or {}).get('gap_filled') or '?'}); part {V + 1} prints on {e_['support_um3']:,} µm³ "
                  "of added support"
                  + (f"; as printed {fp['clear_um']:.0f} µm clear" if fp.get("clear_um") is not None else "")
                  + "; to assemble: " + "; then ".join(steps))
    fw = None
    f_ = s.get("fit") or {}
    c_ = f_.get("clear_mm")
    if c_ is not None and c_ < clear - FIT_TOL_UM / 1000.0:
        fw = {"tight": True, "preset": preset, "clear_um": round(c_ * 1000, 1), "fit_um": round(clear * 1000, 1),
              "channel_um": fp.get("channel_um"), "contour_um": fp.get("contour_um"),
              "text": slot_fit_warning_text(c_ * 1000, clear * 1000, preset).replace("channel's sides",
                                                                                       "gap's sides")}
    e_["fit_tight"] = fw is not None
    e_["fit_warning"] = fw
    if fw is not None:
        e_["text"] += "; warning: " + fw["text"]
    fw_ = forms_words(e_["forms"], "flat")
    if fw_:
        e_["text"] += "; " + fw_
    return e_


def _collar_gives_back(secs: list, took: list, off: tuple, ex: list, delta: float, profile: Any) -> list:
    """v1.7 work-package (blind QA wave 3, L-4c; QA's `ring_angle` at 300 / 354 µm): the even wall under a turned loop stands
    a few µm from the support `stand` grows beside it (under the loop's arm), and where that support widens by more
    than the step over a slit narrower than a line the layer fails (ours: 1.3 µm × 63 µm at layer 25, reaching 3.2 µm
    past the layer below against a 2.4 µm step; the slit 8 µm wide on the layers under it) — a sliver `stand` does not
    fill.  Only when the part still fails a layer within the wall's height: under each failing piece (within one line
    of it) the slit of the layer below — that layer closed over half a line (`buffer` out and in) — is filled by one
    column straight down to the substrate, never into the loop's hole or ``ex``.  Kept only when the part then fails fewer layers;
    otherwise the layers are returned as they were.  ``took``: [(…, the wall's top layer, the convex hull of the wall's
    ring and hole)] at the part's place; ``off``: where it prints."""
    import shapely.affinity as aff
    bad = count_fail_layers(secs, profile, reach_check=True, slicer_noise=True)
    if not bad:
        return secs
    nb_ = numbers(profile)
    L_, lim = float(nb_["L"]), delta * 1.02
    r = SLIT_CLOSE_L * L_
    out = list(secs)
    for _before, k_star, wall in took:
        wall_t = aff.translate(wall, off[0], off[1])
        for k in [k for k in bad if 1 <= k <= k_star + 1]:
            if out[k] is None or out[k].is_empty or out[k - 1] is None or out[k - 1].is_empty:
                continue
            need = out[k].difference(out[k - 1].buffer(lim, quad_segs=QUAD))
            if need.is_empty:
                continue
            zone = need.buffer(L_, quad_segs=QUAD)
            cur = out[k - 1]
            col = cur.buffer(r, quad_segs=QUAD).buffer(-r, quad_segs=QUAD).intersection(zone).difference(cur)
            col = col.difference(wall_t.difference(cur.buffer(1e-4, quad_segs=QUAD)))         # (never the hole)
            if col.is_empty or col.area <= 0:
                continue
            for j in range(k - 1, -1, -1):             # (one column, straight down to the substrate)
                fill = col
                if ex is not None and j < len(ex) and ex[j] is not None and not ex[j].is_empty:
                    fill = fill.difference(ex[j])
                if not fill.is_empty and fill.area > 0:
                    out[j] = as_section(_union([out[j], fill]))
    if len(count_fail_layers(out, profile, reach_check=True, slicer_noise=True)) < len(bad):
        return out
    return secs


def _keep_out(secs: list, before: list, room: Optional[list]) -> list:
    """v1.7 work-package (L-4b): what `stand` added (``secs`` over ``before``) taken out of ``room`` again — `stand` is asked
    to keep out of it, but a support of the turned ring still grew there (ours: 11,427 µm²·layers over 23 layers of
    QA's `ring_angle` at 300-LFP / 354 µm, the optimizer's own stack).  The part's own design is never cut."""
    if not room:
        return secs
    out = list(secs)
    for k, s_ in enumerate(secs):
        r_ = room[k] if k < len(room) else None
        if s_ is None or s_.is_empty or r_ is None or r_.is_empty or not s_.intersects(r_):
            continue
        b_ = before[k] if k < len(before) and before[k] is not None else EMPTY
        bad_ = r_.difference(b_) if not b_.is_empty else r_
        if s_.intersects(bad_):
            out[k] = as_section(s_.difference(bad_))
    return out


def _assembled_room(pins: list, bodies_: list, lev: dict, offsets: dict, n: int, k_f: int, r: float) -> dict:
    """v1.7 work-package (blind QA wave 3, L-4b; QA's `ring_angle` at 300-LFP / 354 µm): per pinned part that prints at
    another place than its partner, per layer of where it prints — the partner as assembled (its design before
    supports, at its place, one pad up or down) grown by ``r`` (the hold gate's least distance, `hold.ASSEMBLED_FIT_SHARE`
    of the fit): its supports may not grow there.  Without it the turned ring's own support, under its low side, stood
    where the pin's part sits once assembled (ours: 80,156 µm²·layers, from the first layer over the pad), and the hold
    gate refused the design ("its parts come within 0 µm").  {part: [geometry per layer]}."""
    import shapely.affinity as aff
    room: dict = {}
    for e in pins:
        for b, x in ((e["P"], e["C"]), (e["C"], e["P"])):
            ob, ox = tuple(offsets.get(b, (0.0, 0.0))), tuple(offsets.get(x, (0.0, 0.0)))
            if ob == ox:
                continue
            dk = (lev[b] - lev[x]) * k_f               # (b's printed layer k ↔ x's own layer k + dk, as assembled)
            lst = room.setdefault(b, [[] for _ in range(n)])
            for k in range(n):
                kx = k + dk
                if 0 <= kx < len(bodies_[x]) and bodies_[x][kx] is not None and not bodies_[x][kx].is_empty:
                    lst[k].append(aff.translate(bodies_[x][kx], ob[0], ob[1]).buffer(r + 1e-4, quad_segs=QUAD))
    return {b: [_union(gs) if gs else EMPTY for gs in lst] for b, lst in room.items()}


def _keep_open_loops(pins: list, offsets: dict, n: int, k_f: int, clear: float) -> list:
    """Per layer of the printed layout, where nothing may grow: over each pad, from its top up (where the loop part
    rests; the pin itself excepted), and every loop's hole the pin goes through — each where its part prints."""
    import shapely.affinity as aff
    out = []
    for k in range(n):
        gs = []
        for e in pins:
            if e.get("F") is None:
                continue
            offP = offsets.get(e["P"], (0.0, 0.0))
            offC = offsets.get(e["C"], (0.0, 0.0))
            if k >= k_f:
                pin = shapely.Point(*e["c"]).buffer(e["pz"]["r_sec"], quad_segs=PIN_DISC_SEGS)
                room = e["F"].buffer(clear, quad_segs=QUAD).difference(e["P_proj"]).difference(pin)
                gs.append(aff.translate(room, *offP))
            gs.append(aff.translate(e["H"], *offC))
        out.append(_union(gs))
    return out


def fit_as_printed(sections: list, stack: SectionStack, profile: Any, pins: list, offsets: dict, k_f: int,
                   keep_open: list, traced: list, *, cancel=None) -> dict:
    """v1.5 (P4; maintainer 09:33, "pillar tolerances versus the hole, as the model vs the 'as printed' geometry make it look
    quite different"): each pin and its hole AS PRINTED — the design (`sections`, the printed layout) sliced in a window
    round each hole and each pin (with the stack's kept-open spaces and traced pins), and the slicer's deposit
    (`preview.coverage.deposited_geometry`: beads of the line width, drops of the Arc) measured layer by layer.
    Returns {link index: {"hole_mm": the hole's narrowest printed width round its centre, over the loop part's layers
    that close round it; "pin_mm": the pin's widest printed width above its pad; "clear_mm": (hole − pin) / 2, or None
    when either was not found}}."""
    from ..pipeline import slice_sections
    from ..preview.coverage import deposited_geometry
    L = float(profile.line_width_mm)
    n = len(sections)
    per, wins = [], []
    for e in pins:
        if e.get("F") is None:
            continue
        oC, oP = offsets.get(e["C"], (0.0, 0.0)), offsets.get(e["P"], (0.0, 0.0))
        hc = shapely.Point(e["c"][0] + oC[0], e["c"][1] + oC[1])
        pc = shapely.Point(e["c"][0] + oP[0], e["c"][1] + oP[1])
        wh = hc.buffer(e["r_in"] + 3.0 * L, quad_segs=QUAD)
        wp = pc.buffer(e["pz"]["r_print"] + 2.0 * L, quad_segs=QUAD)
        per.append((e, hc, pc, wh, wp))
        wins += [wh, wp]
    if not per:
        return {}
    W = shapely.union_all(wins)
    shapely.prepare(W)
    crop = SectionStack(sections=[as_section(s.intersection(W)) if s is not None and not s.is_empty else EMPTY
                                  for s in sections], z_mm=list(stack.z_mm), layer_height_mm=stack.layer_height_mm,
                        name=(stack.name or "design") + " (pins as printed)",
                        meta={"keep_open": keep_open, "traced": traced})
    _cancelled(cancel, "articulate_chevron")
    plan = slice_sections(crop, profile).plan
    dep = [deposited_geometry(plan, k) for k in range(plan.n_layers)]
    out: dict = {}
    for e, hc, pc, wh, wp in per:
        reach = e["r_in"] + 2.0 * L
        rays = [shapely.LineString([(hc.x, hc.y), (hc.x + reach * math.cos(a), hc.y + reach * math.sin(a))])
                for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)]
        hole = []
        for k in range(min(n, len(dep))):
            des = sections[k]
            if des is None or des.is_empty or not des.intersects(wh):
                continue
            dl = des.intersection(wh)
            if dl.contains(hc) or not all(r.intersects(dl) for r in rays):
                continue                               # the loop part does not close round the hole on this layer
            dd = dep[k].intersection(wh) if not dep[k].is_empty else EMPTY
            if not dd.is_empty:
                hole.append(2.0 * hc.distance(dd))
        pin = []
        for k in range(k_f + 1, min(int(e.get("k_top") or 0), len(dep) - 1) + 1):
            dd = dep[k].intersection(wp) if not dep[k].is_empty else EMPTY
            comp = [g for g in shapely.get_parts(dd) if g.geom_type == "Polygon" and g.covers(pc)]
            if comp:
                pin.append(2.0 * pc.hausdorff_distance(comp[0].exterior))
        h_mm = min(hole) if hole else None
        p_mm = max(pin) if pin else None
        out[e["i"]] = {"hole_mm": h_mm, "pin_mm": p_mm,
                       "clear_mm": (0.5 * (h_mm - p_mm) if h_mm is not None and p_mm is not None else None),
                       "hole_layers": len(hole), "pin_layers": len(pin)}
    return out


def _traced_pins(pins: list, offsets: dict, k_f: int) -> list:
    """v1.5: the pins the slicer traces (a solid circular print, not one Arc — `loop_pin_size`), where each prints:
    [{"k0", "k1", "xy", "r"}] — the slicer does not make a section a pillar whose centroid lies within ``r`` of ``xy``
    on layers k0…k1, and runs its outline bead inside the outline."""
    out = []
    for e in pins:
        if e.get("F") is None or not e["pz"].get("traced"):
            continue
        ox, oy = offsets.get(e["P"], (0.0, 0.0))
        out.append({"k0": int(k_f), "k1": int(e["k_top"]), "xy": (float(e["c"][0] + ox), float(e["c"][1] + oy)),
                    "r": float(0.5 * e["pz"]["r_print"])})
    return out


def _tight_design_fails(sections: list, profile: Any) -> list:
    """v1.7: the FAIL layers of a pin design that keeps a pin the preset's estimate calls tight (the rule check of the
    design's own layers, `count_fail_layers`).  The link then prints loose only where those layers need support in the
    room its partner takes once assembled (FOLLOWUPS_v1.7a row H: the estimate itself never decides)."""
    return count_fail_layers(sections, profile, reach_check=True, slicer_noise=True)


def fit_warning_text(clear_um: float, fit_um: float, preset: str) -> str:
    """v1.7 (process rule, "As designed, warn if tight"): the words of a pin's warning when the preset's
    estimate of its fit as printed is under the fit as designed."""
    who = f"with preset {preset}" if preset else "with this preset"
    if clear_um >= 0:
        sit = f"its pin would sit {clear_um:.0f} µm (est.) clear of the hole"
    else:
        sit = f"its pin would overlap the hole by {-clear_um:.0f} µm (est.) a side"
    return f"as printed {who} {sit}, under the {fit_um:.0f} µm fit: it may print tight with this ink"


def fit_warning(e: dict, clear: float, preset: str) -> Optional[dict]:
    """The warning record of a pinned link whose fit as printed (the preset's estimate, `fit_as_printed`) is under
    the fit (``e["fit_tight"]``, step 7): {"tight": True, "preset", "clear_um" (the estimate), "fit_um", "hole_um",
    "pin_um" (as printed), "text"}; None when the estimate is not short."""
    f_ = e.get("fit") or {}
    if not e.get("fit_tight") or f_.get("clear_mm") is None:
        return None
    c_um, fit_um = float(f_["clear_mm"]) * 1000.0, clear * 1000.0
    return {"tight": True, "preset": preset, "clear_um": round(c_um, 1), "fit_um": round(fit_um, 1),
            "hole_um": round(float(f_["hole_mm"]) * 1000.0, 1) if f_.get("hole_mm") is not None else None,
            "pin_um": round(float(f_["pin_mm"]) * 1000.0, 1) if f_.get("pin_mm") is not None else None,
            "text": fit_warning_text(c_um, fit_um, preset)}


def _loop_entry(e: dict, g: float, h: float, k_f: int, offsets: dict, lev: dict, clear: float,
                preset: str = "") -> dict:
    """One pinned link's report entry (the fields `joints._link_entry` writes that the app and the hold gate read).
    ``preset``: the preset's name, for the fit warning (`fit_warning`)."""
    from .hold import free_words
    from .joints import dir_words
    P, C = e["P"], e["C"]
    hold = e.get("hold") or {}
    off = offsets.get(C, (0.0, 0.0))
    dmove = math.hypot(*off)
    H = e["H"]
    hx, hy = (H.bounds[2] - H.bounds[0]) * 1000, (H.bounds[3] - H.bounds[1]) * 1000
    pin_um = 2 * e["pz"]["r_print"] * 1000
    lvl = hold.get("level") or "hooked"
    where = (f"from where it prints ({dmove:.1f} mm toward {dir_words(*off)} of its place)" if dmove > 1e-9
             else "from where it prints (its own place)")
    steps = [f"take part {C + 1} {where}",
             f"lower it over part {P + 1}'s pin, its loop around the pin, until it rests on the pad"]
    e_ = {"link": e["i"] + 1, "gap_um": round(g * 1000, 1), "print_gap_um": round(g * 1000, 1),
          "original_hold": e.get("orig"), "free": list(hold.get("free") or []), "lifts": hold.get("lifts"),
          "slot_um": None, "span_um": None, "free_text": free_words(hold.get("free") or []),
          "bodies": [str(C + 1), str(P + 1)], "body_index": [C, P], "style": "pin and hole",
          "style_text": "pin in its loop", "arch": str(C + 1), "tongue": str(P + 1), "captured": True, "moves": True,
          "state": "assemble", "tier": None, "hold": lvl, "shape": "pin_hole", "fit_um": round(clear * 1000, 1),
          "clearance_um": round(clear * 1000, 1),
          "as_designed_um": (round(float(e["as_designed_mm"]) * 1000, 1) if e.get("as_designed_mm") is not None
                             else None),
          "design_clear_um": round((clear + float(e.get("extra_mm") or 0.0)) * 1000, 1), "moved_part": str(C + 1), "onto_part": str(P + 1),
          "offset_mm": [round(off[0], 4), round(off[1], 4)], "steps": steps, "xy_mm": [float(e["c"][0]), float(e["c"][1])],
          "top_um": round(e["k_top"] * h * 1000.0, 1), "pin_um": round(pin_um, 1),
          # (process rule: the pin is about as tall as the part it goes through — that part's top round its
          #  hole, as it lies when assembled, in the pin part's layers; the pin ends one line above it, 14:30)
          "through_top_um": round(float(e.get("k_through") or 0) * h * 1000.0, 1),
          "hole_um": round(2 * e["r_in"] * 1000, 1), "loop_hole_um": [round(hx, 1), round(hy, 1)],
          "flange_um": round(k_f * h * 1000, 1), "flange_mm": round(float(e.get("strut_mm") or 0.0), 4),
          "strut_um": round(float(e.get("strut_mm") or 0.0) * 1000, 1),
          "strut_w_um": round(float(e.get("strut_w_mm") or 0.0) * 1000, 1),
          "added_mm3": round(float(e.get("add_mm3") or 0.0), 6), "removed_mm3": round(float(e.get("knob_mm3") or 0.0), 6),
          "shed_mm3": round(float(e.get("knob_mm3") or 0.0), 6), "level": int(lev[C]),
          "hold_text": "set over its pin: turns, lifts straight off upward"}
    f_ = e.get("fit") or {}
    e_["fit_printed"] = {k: (round(float(v) * 1000, 1) if v is not None else None) for k, v in
                         (("hole_um", f_.get("hole_mm")), ("pin_um", f_.get("pin_mm")), ("clear_um", f_.get("clear_mm")))}
    e_["text"] = (f"link {e_['link']}: pin in its loop — part {P + 1} gets a {e_['strut_w_um']:.0f} µm wide strut "
                  f"({e_['strut_um']:.0f} µm long) and a pad under part {C + 1}'s loop, {e_['flange_um']:.0f} µm thick "
                  f"on the substrate, and a {pin_um:.0f} µm pin ({'one drop column' if e['pz']['column'] else 'a solid circular print'}, up "
                  f"to {e_['top_um']:,.0f} µm) standing "
                  f"in the loop's own hole ({hx:.0f} × {hy:.0f} µm, {2 * e['r_in'] * 1000:.0f} µm at its narrowest: "
                  f"{e_['design_clear_um']:.0f} µm clear all round there"
                  + (f" ({e_['design_clear_um'] - clear * 1000:.0f} µm more so that it prints {clear * 1000:.0f})"
                     if e.get("extra_mm") and not e.get("fit_tight") else "")
                  # v1.7 (work-package): a pin the estimate still calls tight says what was added and what the estimate
                  # still is — never "so that it prints 15" beside an estimate under 15
                  + (f" ({e_['design_clear_um'] - clear * 1000:.0f} µm added for a {clear * 1000:.0f} µm fit as "
                     f"printed; the estimate as printed is still {e_['fit_printed']['clear_um']:.0f} µm)"
                     if e.get("extra_mm") and e.get("fit_tight") and e_["fit_printed"].get("clear_um") is not None
                     else "")
                  + (f"; as printed {e_['fit_printed']['clear_um']:.0f} µm" if e_["fit_printed"].get("clear_um")
                     is not None and not (e.get("extra_mm") and e.get("fit_tight")) else "")
                  # v1.7 work-package (L-2): the pin kept as designed, and why
                  + (f"; kept as designed: narrowed towards the estimate as printed, the parts came within "
                     f"{float(e['as_designed_mm']) * 1000:.0f} µm of each other assembled"
                     if e.get("as_designed_mm") is not None else "")
                  + f"); part {C + 1} keeps its shape"
                  + (f", under its loop one even wall from its base up to the loop's fullest slice "
                     f"({e.get('collar_layers')} layers)" if e.get("collar_layers") else "")
                  + ", rests on the pad and turns about the pin; to assemble: " + "; then ".join(steps)
                  + (f"; part {P + 1} dropped the original joint's knob ({e_['shed_mm3'] * 1e9:,.0f} µm³)"
                     if e_["shed_mm3"] > 0 else ""))
    fw = fit_warning(e, clear, preset)
    e_["fit_tight"] = fw is not None
    e_["fit_warning"] = fw
    if fw is not None:
        e_["text"] += "; warning: " + fw["text"]
    return e_


def _entry(e: dict, sz: dict, g: float, h: float, offsets: dict, dropped: dict, level: dict, apts: list,
           loop: bool = False) -> dict:
    """One link's report entry (the fields `joints._link_entry` writes that the app and the hold gate read).
    ``loop``: a link of the pins-in-loops design (`_loop_pins`)."""
    from .hold import free_words
    from .joints import dir_words
    a, b = e["a"], e["b"]
    hold = e.get("hold") or {}
    base = {"link": e["i"] + 1, "gap_um": round(g * 1000, 1), "print_gap_um": round(g * 1000, 1),
            "original_hold": e.get("orig"), "free": list(hold.get("free") or []), "lifts": hold.get("lifts"),
            "slot_um": None, "span_um": None, "free_text": free_words(hold.get("free") or [])}
    if e["kind_"] == "pin":
        P, C = e["P"], e["C"]
        off = offsets.get(C, (0.0, 0.0))
        d = math.hypot(*off)
        lvl = hold.get("level") or "hooked"
        steps = [f"take part {C + 1} from where it prints ({d:.1f} mm toward {dir_words(*off)} of its place)",
                 f"lower it onto part {P + 1}'s pin, hole over the pin, until it rests on the flange"]
        removed = float(dropped.get(C) or 0.0)
        shed_v = float(e.get("shed_mm3") or 0.0)
        e_ = dict(base, bodies=[str(C + 1), str(P + 1)], body_index=[C, P], style="pin and hole",
                  style_text="pin and hole", arch=str(C + 1), tongue=str(P + 1), captured=True, moves=True,
                  state="assemble", tier=None, hold=lvl, shape="pin_hole", fit_um=round(sz["fit"] * 1000, 1),
                  moved_part=str(C + 1), onto_part=str(P + 1), offset_mm=[round(off[0], 4), round(off[1], 4)],
                  steps=steps, xy_mm=list(e["c"]), top_um=round(e["k_top"] * h * 1000.0, 1),
                  pin_um=round(2 * sz["r_print"] * 1000, 1), hole_um=round(2 * sz["r_hole"] * 1000, 1),
                  flange_um=round(sz["k_f"] * h * 1000, 1), flange_mm=round(float(e.get("flange_mm") or 0.0), 4),
                  added_mm3=round(float(e.get("add_mm3") or 0.0), 6), removed_mm3=round(removed, 6),
                  shed_mm3=round(shed_v, 6),
                  hold_text=("set on its pin: turns, lifts straight off upward" if lvl in ("hooked", "locked") or
                             e.get("lifts") else "set on its pin"))
        e_["text"] = (f"link {e_['link']}: pin and hole — part {P + 1} gets a flat {e_['flange_um']:.0f} µm flange on "
                      f"the substrate with a {e_['pin_um']:.0f} µm pin (one drop column, up to {e_['top_um']:,.0f} µm); "
                      f"part {C + 1} gets a {e_['hole_um']:.0f} µm hole ({e_['fit_um']:.0f} µm fit all round), prints "
                      f"{d:.1f} mm toward {dir_words(*off)} of its place, ≥ {g * 1000:.0f} µm from every other part, "
                      f"and rests on the flange once set on the pin — it turns about the pin and lifts straight off "
                      f"upward; to assemble: " + "; then ".join(steps)
                      + (f"; part {C + 1} lost {removed * 1e9:,.0f} µm³ of the original joint where it met part {P + 1}"
                         if removed > 0 else "")
                      + (f"; part {P + 1} dropped the original joint's knob or loop ({shed_v * 1e9:,.0f} µm³) where it "
                         f"met part {C + 1}" if shed_v > 0 else "")
                      + (f", +{e_['added_mm3'] * 1e9:,.0f} µm³ around the hole" if e_["added_mm3"] > 0 else ""))
        return e_
    sep = e["kind_"] == "separate"
    need = round(sz["room"] * 1000.0, 0)
    e_ = dict(base, bodies=[str(a + 1), str(b + 1)], body_index=[a, b], style="separate" if sep else "loose",
              style_text="loose parts", arch=str(a + 1), tongue=str(b + 1), captured=False, moves=False,
              state="separate" if sep else "loose", tier=None, hold=hold.get("level"), apart=False,
              need_um=None if sep or (loop and not e.get("small")) else need, xy_mm=None,
              cut_mm3=round(float(e.get("cut_mm3") or 0.0), 6), moved_part=None, offset_mm=[0.0, 0.0], pins=True)
    gw, ap = e.get("gives_way"), e.get("apart")
    off = offsets.get(ap, (0.0, 0.0)) if ap is not None else (0.0, 0.0)
    if ap is not None and math.hypot(*off) > 0:        # laid apart on the plate, as the Loose parts design does
        e_.update(apart=True, moved_part=str(ap + 1), offset_mm=[round(off[0], 4), round(off[1], 4)])
        where = (f"part {ap + 1} prints {math.hypot(*off):.1f} mm toward {dir_words(*off)} of its place, "
                 f"≥ {g * 1000:.0f} µm from every other part" + (f" ({e['apart_why']})" if e.get("apart_why") else ""))
    elif gw is not None:
        where = f"part {gw + 1} gives way: a vertical cut, {g * 1000:.0f} µm open"
    else:
        where = f"{g * 1000:.0f} µm apart"
    e_["hold_text"] = "separate parts, as in the original" if sep else "loose: nothing holds them together"
    # (the room a pin needs is named only where the hole's size is the reason: the size reason says it itself)
    room = "" if loop else f" (a pin needs ≈ {need:,.0f} µm of room)"
    e_["text"] = (f"link {e_['link']}: " + ("separate parts, as in the original" if sep else
                                            f"loose — {e.get('why') or 'no pin fits here'}{room}") + f"; {where}")
    if not sep and e.get("why"):                       # v1.7 work-package (L-4d): the chain's reason in the link's own line
        e_["pin_why"] = str(e["why"])
    return e_


# --------------------------------------------------------------------------------------------------------------------- #
# v1.6 — the pin-size line (process rule, "why did you revert the pin and joint changes"): at 220 µm the manta's
# Jointed design is "5 loose parts" in 1.5.0 and 1.6 alike, because its loops are too small for a pin of one drop; the
# card, the CLI's summary and optimize_summary.json say so, with the height at which the pins fit
# --------------------------------------------------------------------------------------------------------------------- #
#: the height the pins fit from is rounded up to this step (µm)
PIN_FIT_HEIGHT_STEP_UM = 10.0


def _model_height_mm(stack: SectionStack) -> Optional[float]:
    """The design's height (mm): the scaled model's Z extent when the stack was cut from a mesh, else layers × h."""
    ext = (stack.meta or {}).get("extents_mm")
    if isinstance(ext, (list, tuple)) and len(ext) >= 3 and float(ext[2]) > 0:
        return float(ext[2])
    n = len(stack.sections or [])
    return n * float(stack.layer_height_mm) if n else None


def _part_layers(secs: list) -> int:
    """The layers a part stands on (its top layer + 1): the loop's wall under it (P1) and the pin through it stack
    their beads about that many times on the same path."""
    ks = [k for k, s in enumerate(secs or ()) if s is not None and not s.is_empty]
    return (max(ks) + 1) if ks else 0


def _widening_um(profile: Any, small: dict, scale: float) -> float:
    """How much wider a line prints once stacked over the loop part's layers at `scale` × the design's size (µm,
    ours): the preset's width by layers (`ProcessProfile.line_width_at_um`) less one layer's; 0 without a table."""
    n = max(1, int(round(int(small.get("layers") or 1) * scale)))
    return max(0.0, float(profile.line_width_at_um(n)) - float(profile.line_width_at_um(1)))


def _printed_hole_um(profile: Any, small: dict, scale: float) -> float:
    """The loop's hole as printed at `scale` × the design's size (µm, ours): the hole grows with the model and its
    beads close it by their widening (`_widening_um`).  Without a width table the hole as modelled."""
    return float(small["hole_mm"]) * 1000.0 * scale - _widening_um(profile, small, scale)


def _pin_fits_at(profile: Any, small: dict, scale: float) -> bool:
    """Whether a pin fits the loop at `scale` × the design's size, as the fit check measures it (ours): the pin is
    sized from the hole as modelled (`loop_pin_size`); a pin printed as a filled circle widens with its layers as the
    loop's wall does, and the fit check narrows it once by the shortfall — so the hole needs a one-drop pin, its
    clearance all round and both widenings: hole ≥ `pin_need_mm` (2 · (one drop's printed radius + clearance), design rule)
    + the loop's + the pin's widening
    [ASSUMED] (ours: both over the loop part's layers; 1.5.0 and 1.6 measure the SYNTH chain at 300-LFP, 420 µm, as a
    hole of 82 µm and a pin of 264 µm, modelled 189 and 159)."""
    hole_um = float(small["hole_mm"]) * 1000.0 * scale
    clear = float(small.get("clear_mm") or 0.0)
    pz = loop_pin_size(profile, hole_um / 2000.0, clear)
    if pz is None:
        return False
    grow = _widening_um(profile, small, scale)
    return hole_um >= float(small["need_mm"]) * 1000.0 + grow + (grow if pz.get("traced") else 0.0) - 1e-6


def pins_too_small(info: list, stack: SectionStack, profile: Any) -> Optional[dict]:
    """The links left loose because their loop is too small for a pin of one drop, as one record (None when there are
    none): {"links", "n", "holes_um": [narrowest, widest] as modelled, "printed_um": the narrowest as printed (ours),
    "need_um", "height_um", "fit_height_um", "uniform", "capped_by_width"}.  A link counts when no pin fits its loop
    at this size (`_pin_fits_at`: a one-drop pin, its clearance all round and, on a preset with a width by layers, the
    loop's and the pin's widening); one the fit as printed dropped for another reason does not.  The hole scales with
    the model (a uniform scale), so the pins fit from the height at which every such loop takes its pin: height × need
    ÷ hole (ours, linear in the model's size), then up in steps of PIN_FIT_HEIGHT_STEP_UM until `_pin_fits_at` holds;
    None when the model is scaled in Z on its own (the hole does not follow the height)."""
    small = [e for e in info if e.get("kind_") == "loose" and e.get("small")
             and not _pin_fits_at(profile, e["small"], 1.0)]
    if not small:
        return None
    holes = sorted(float(e["small"]["hole_mm"]) for e in small)
    need_um = max(float(e["small"]["need_mm"]) for e in small) * 1000.0
    meta = stack.meta or {}
    zs = meta.get("z_scale")
    uniform = zs is None or abs(float(zs) - 1.0) < 1e-9
    h_mm = _model_height_mm(stack)
    fit = None
    if uniform and h_mm and holes[0] > 0:
        # (blind QA of wave 3, L-6: worked out from the hole AS DESIGNED — the fit is judged as designed, maintainer
        #  recorded date, "As designed, warn if tight"; the widening as printed only warns — so the same model gives
        #  the same height at every preset with the same line, ours)
        h_um, step = h_mm * 1000.0, PIN_FIT_HEIGHT_STEP_UM
        fit = math.ceil(h_um * need_um / (holes[0] * 1000.0) / step - 1e-9) * step
    printed = min(_printed_hole_um(profile, e["small"], 1.0) for e in small)
    return {"links": [int(e["i"]) + 1 for e in small], "n": len(small),
            "holes_um": [round(holes[0] * 1000.0, 1), round(holes[-1] * 1000.0, 1)],
            "printed_um": round(max(0.0, printed), 1), "need_um": round(need_um, 1),
            "height_um": None if h_mm is None else round(h_mm * 1000.0, 1),
            "fit_height_um": None if fit is None else float(fit), "uniform": bool(uniform),
            "capped_by_width": bool(meta.get("capped_by_width"))}


def pin_size_line(rec: Optional[dict]) -> str:
    """"Too small for pins: the loops are 52–59 µm across, a pin needs 85 µm. Pins fit when the model is about N µm tall (est.)."
    — the card's line under its title, the CLI's note and optimize_summary.json's; "" without a record.  The need is
    `pin_need_mm` (85.0 µm at preset 300, 86.3 µm at 300-LFP / 300-NMC, shown in whole µm)."""
    if not rec:
        return ""
    lo, hi = (hole_um_text(float(v), float(rec["need_um"])) for v in rec["holes_um"])   # (row L: never "90 … 90")
    span = f"{lo}" if lo == hi else f"{lo}–{hi}"
    loops = f"the loop is {span} µm across" if int(rec.get("n") or 1) == 1 else f"the loops are {span} µm across"
    pr = rec.get("printed_um")
    if pr is not None and float(pr) < float(rec["holes_um"][0]) - 0.5:       # a preset whose lines widen as they stack
        loops += (" (closed as printed: the lines widen as they stack)" if float(pr) < 0.5 else
                  f" (about {float(pr):.0f} µm as printed: the lines widen as they stack)")
    s = f"Too small for pins: {loops}, a pin needs {float(rec['need_um']):.0f} µm."
    fit = rec.get("fit_height_um")
    if fit:
        # (v1.7 work-package round 2, 2026-11-14: the MODEL's height — maintainer 14:18 read "Pins fit from about N µm tall" as
        #  the pin's)
        s += f" Pins fit when the model is about {float(fit):,.0f} µm tall (est.)"
        s += (", wider than the width limit allows now." if rec.get("capped_by_width") else ".")
    elif not rec.get("uniform", True):
        s += " The model is scaled in height on its own here: a wider print gives the loops room."
    return s


def pin_size_of(cand: Any) -> Optional[dict]:
    """The pin-size record of a design (its Jointed operator's report), None when its loops all took a pin."""
    for r in reversed(list(getattr(cand, "ops", None) or [])):
        rec = (getattr(r, "params", None) or {}).get("pins_too_small")
        if rec:
            return rec
    return None


def pin_size_note(cand: Any) -> str:
    """The run's note for a design whose loops are too small for pins: "<name>: too small for pins: …" ("" otherwise)."""
    line = pin_size_line(pin_size_of(cand))
    if not line:
        return ""
    return f"{getattr(cand, 'name', 'Jointed')}: {line[:1].lower()}{line[1:]}"


__all__ = ["articulate_pins", "loop_hole", "loop_pin_size", "one_drop_printed_mm", "pin_clearance_mm", "pin_hole_sizes",
           "pin_need_mm", "pin_roles", "pin_size_line", "pin_size_note", "pin_size_of", "pins_too_small"]
