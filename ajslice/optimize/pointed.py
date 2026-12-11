"""
ajslice.optimize.pointed — a hollow kept by giving it a pointed top (1.8, package E6 stage B; design rule;
`docs/v1.8/POINTED_TOP.md`).

maintainer (design rule): "A cavity is fine to keep (hollow geometry) so long as its not a bride of suspended material. IE, a
square or circular hole through a part on the yz plane, could be a diamond of a given critical angle, a chevron like
this one /\\, but likely not a chevron like this one \\/ as it would result in a bridge at its peak."  Since package F1
the slicer judges exactly that: a ceiling that steps in within the critical angle down to a last gap narrower than one
trace is a closing (it prints); any flatter stretch is a bridge (FAIL).  Until this package the optimizer filled a
hollow whose ceiling has a bridge.  This module offers, for a SPACE of one body (a room, a sealed cavity, a socket:
`elements.classify_hollows`) whose ceiling the original's own slice fails (``Element.ceiling_ok0`` False), the two
ways to keep it, least change first:

* **cut** — *the top cut to a point*: going up from the room's floor, each layer's void is the room's own void united
  with the void of the layer below eroded by the step δ (θc, SUPPORT_SLACK inside the limit): a round hole becomes a
  teardrop, a square one a gable, a flat-roofed room a pyramid / ridge roof in the material above it.  Allowed only
  where every cut keeps at least one min trace of wall to everything that is not the room (the outside, another hole,
  another body: the cut ⊕ t lies in the layer's own material or the room).
* **add** — *a pointed ceiling inside*: a seed narrower than the min trace on the room's ridge at its top layer
  (an erosion of the top void down to 0.8 t across; the slicer prints over the last gap), then going down each layer's
  void is the room's void within δ of the void above: material is added under the flat part only, the hole gets
  smaller, its floor and lower walls are untouched (the first layer the step no longer reaches ends it).

Each variant is judged on a slice of the room's box (the ACTIVE profile, the same checks: no FAIL over the room or
the cut, and the room kept at least VIABLE_SHARE open in print); the one that changes the least volume is taken.  The
existing gates still decide every design (0 FAIL, the element gate, separate bodies never cut or joined).  Angles and
sizes come from the profile (critical angle, layer height, min trace); no constant is tuned to an angle, an ink or a
model.  Units mm (contracts); µm in text.
"""
from __future__ import annotations

import logging
import math
from typing import Optional, Sequence

import shapely

from . import elements as EL
from .contracts import OpReport, SectionStack
from .stack import EMPTY, as_section, derive, layer_geometry, section_parts

log = logging.getLogger(__name__)

#: the seed on the room's ridge is this share of the min trace across (under one trace: the slicer prints over it —
#: the last gap of a closing).  Registered in `ajslice.assumptions` (ours [ASSUMED])
SEED_TRACE_SHARE = 0.8

MODES = ("cut", "add")
WORDS = {"cut": "hollow kept, pointed top cut above", "add": "hollow kept, pointed ceiling added inside"}

try:                                                   # the Assumptions page (E-14)
    from ..assumptions import Assumption, register as _register_assumption
    _register_assumption(Assumption(
        "SEED_TRACE_SHARE", __name__, lambda: SEED_TRACE_SHARE, "× the min trace",
        "a pointed ceiling added inside a hollow closes on a ridge this share of one trace across: under one trace, "
        "so the slicer prints over it (the last gap of a closing, design rule)", "E6 stage B (ours) [ASSUMED]", ""))
except Exception:                                      # (never fatal: the module works without the page)
    log.debug("pointed: assumption not registered", exc_info=True)


def _step(profile, dz: float) -> float:
    """δ' — the step a pointed top recedes by per layer: the support's own (`openings.step_mm`, SUPPORT_SLACK inside)."""
    from .openings import SLACK, SUPPORT_SLACK, step_mm
    return step_mm(profile, dz) * (1.0 - SUPPORT_SLACK) / (1.0 - SLACK)


def _u(gs):
    gs = [g for g in gs if g is not None and not g.is_empty]
    return as_section(shapely.union_all(gs)) if gs else EMPTY


def _drops(stack: SectionStack, k: int):
    """Layer k's pillar drops (`layer_geometry` less its section)."""
    g = layer_geometry(stack, k)
    s_ = stack.sections[k]
    return EMPTY if g is None or s_ is None else as_section(g.difference(s_))


def _inr(g) -> float:
    return 0.5 * max((EL._inscribed_d(q) for q in section_parts(g)), default=0.0)


def variant(stack: SectionStack, profile, e: EL.Element, mode: str) -> tuple[Optional[dict], dict]:
    """({k: new section}, info) of the pointed top `mode` ("cut" | "add") for space `e` of `stack`, or (None, info
    with "why") where it is not allowed.  info: "voids" ({k: the room's void after}), "added_mm3", "removed_mm3",
    "layers" (first, last layer changed)."""
    room = {k: as_section(g) for k, g in (e.room or {}).items() if g is not None and not g.is_empty}
    if not room:
        return None, {"why": "no room"}
    dz = float(stack.layer_height_mm)
    d = _step(profile, dz)
    t = float(profile.min_trace_mm)
    eps2 = (1e-3 * d) ** 2
    ks = sorted(room)
    k0, k1 = ks[0], ks[-1]
    secs: dict = {}
    voids: dict = {}
    added = removed = 0.0
    if mode == "add":
        top = room[k1]
        r = _inr(top)
        seed = top if r <= 0.5 * SEED_TRACE_SHARE * t else as_section(top.buffer(-(r - 0.5 * SEED_TRACE_SHARE * t),
                                                                                   quad_segs=8))
        if seed.is_empty:
            return None, {"why": "no ridge left at the top"}
        cur = None
        for k in range(k1, k0 - 1, -1):
            v = room.get(k)
            if v is None:
                break
            nv = seed if cur is None else as_section(v.intersection(cur.buffer(d, quad_segs=8)))
            fill = as_section(v.difference(nv))
            if cur is not None and (fill.is_empty or fill.area <= eps2):
                break                                  # the step reaches the room's own walls: unchanged below
            if nv.is_empty:
                return None, {"why": f"the pointed ceiling closes the room at layer {k}"}
            if not fill.is_empty and fill.area > eps2:
                g = stack.sections[k]
                secs[k] = _u([as_section(g) if g is not None else EMPTY, fill])
                added += float(fill.area) * dz
            voids[k] = nv
            cur = nv
    elif mode == "cut":
        n = stack.n_layers
        prev = None
        for k in range(k0, n):
            v = room.get(k, EMPTY)
            m = v if prev is None else _u([v, as_section(prev.buffer(-d, quad_segs=8))])
            if m.is_empty:
                break
            cut = as_section(m.difference(v)) if not v.is_empty else m
            if not cut.is_empty and cut.area > eps2:
                g = stack.sections[k]
                gs = as_section(g) if g is not None else EMPTY
                # one trace of wall round the cut to everything that is not this room (the outside, another hole,
                # another body, the model's top): the cut ⊕ t lies in the layer's material or the room's void
                out = cut.buffer(t, quad_segs=8).difference(_u([gs, v]))
                if not out.is_empty and out.area > eps2:
                    return None, {"why": f"the cut above would leave less than one trace of wall at layer {k}"}
                secs[k] = as_section(gs.difference(cut))
                removed += float(gs.intersection(cut).area) * dz
                voids[k] = m
            elif k in room:
                voids[k] = v
            prev = m
            if k > k1 and m.is_empty:
                break
        # one trace of wall ABOVE the cut too: the layers over its top hold it in material (never the model's top)
        if secs:
            kt = max(k for k in secs if k > k1) if any(k > k1 for k in secs) else None
            if kt is not None:
                top_cut = as_section(voids[kt])
                m_up = int(math.ceil(t / dz - 1e-9))
                for j in range(kt + 1, kt + 1 + m_up):
                    gj = stack.sections[j] if j < n else None
                    if gj is None or not as_section(gj).buffer(1e-9).contains(top_cut.difference(voids.get(j, EMPTY))):
                        return None, {"why": f"the cut above would leave less than one trace of material over it "
                                             f"(layer {j})"}
    else:
        raise ValueError(f"mode must be one of {MODES}")
    if not secs:
        return None, {"why": "nothing to change"}
    return secs, {"voids": voids, "added_mm3": added, "removed_mm3": removed,
                  "layers": (min(secs), max(secs))}


def _local(stack: SectionStack, profile, e: EL.Element, secs: dict, voids: dict) -> tuple[list, float]:
    """(FAIL spots over the room or its new void, the room's open share in print) of the stack with `secs`, from a
    slice of the box round the room and the changed layers (as `openings._local_check`)."""
    from ..pipeline import slice_sections
    from .openings import _R
    from .repair import fails_of
    R = _R()
    n = stack.n_layers
    a = min(min(e.room), min(secs))
    b = max(max(e.room), max(secs))
    k_lo, k_hi = max(0, a - 1), min(n - 1, b + 2)
    foot = _u(list(e.room.values()) + list(voids.values()))
    L = float(profile.line_width_mm)
    box = shapely.box(*foot.bounds).buffer(3.0 * L + 0.05, join_style=2)
    sub_secs = [R._clip(_u([secs[k], _drops(stack, k)]) if k in secs else layer_geometry(stack, k), box.bounds, 0.0)
                for k in range(k_lo, k_hi + 1)]
    sub = SectionStack(sub_secs, [float(stack.z_mm[k]) for k in range(k_lo, k_hi + 1)], float(stack.layer_height_mm),
                       f"{stack.name}_pointed")
    res = slice_sections(sub, profile)
    d = _step(profile, float(stack.layer_height_mm))
    fails = []
    for f in fails_of(res):
        kg = f.k + k_lo
        reg = _u([e.room.get(kg - 1), voids.get(kg - 1), voids.get(kg)])
        g = shapely.Point(f.xy) if f.xy else f.polygon
        near = reg.buffer(0.5 * L) if not reg.is_empty else EMPTY   # (another hollow nearby is not this one's)
        if g is not None and not near.is_empty and g.intersects(near):
            f.k = kg
            fails.append(f)
    pv = EL.printed_views(res, profile)
    views = [EMPTY] * n
    for i, g in enumerate(pv):
        views[k_lo + i] = g
    return fails, EL.open_share(e, views)


def point_spaces(stack: SectionStack, profile, spaces: Sequence[EL.Element], *, cancel=None
                 ) -> tuple[SectionStack, Optional[OpReport], dict]:
    """Every space of `spaces` (ceilings with a bridge) given the pointed top that prints and changes the least volume
    (module doc).  Returns (stack, report or None, {id(element): info}) — info: "pointed" ("cut" | "add"), "tried"
    [(mode, why or fails, share)], "voids", "added_mm3", "removed_mm3", or "pointed_why" when neither prints."""
    infos: dict = {}
    chosen: list = []
    for e in spaces:
        if cancel is not None and hasattr(cancel, "check"):
            cancel.check()
        tried = []
        best = None
        for mode in MODES:
            secs, info = variant(stack, profile, e, mode)
            if secs is None:
                tried.append((mode, info.get("why"), None))
                continue
            fails, share = _local(stack, profile, e, secs, info["voids"])
            tried.append((mode, len(fails), round(share, 3)))
            if fails or share < EL.VIABLE_SHARE:
                continue
            change = info["added_mm3"] + info["removed_mm3"]
            if best is None or change < best[0] - 1e-15:
                best = (change, mode, secs, info, share)
        inf = {"pointed_tried": tried}
        if best is not None:
            _c, mode, secs, info, share = best
            inf.update({"pointed": mode, "voids": info["voids"], "added_mm3": info["added_mm3"],
                        "removed_mm3": info["removed_mm3"], "pointed_local_print": round(share, 3),
                        "pointed_secs": secs})
            chosen.append(e)
        else:
            inf["pointed_why"] = "; ".join(f"{m}: {w if isinstance(w, str) else f'{w} FAIL spot(s), {s} open'}"
                                          for m, w, s in tried)
        infos[id(e)] = inf
    if not chosen:
        return stack, None, infos
    return apply(stack, profile, chosen, infos)


def apply(stack: SectionStack, profile, chosen: Sequence[EL.Element], infos: dict
          ) -> tuple[SectionStack, Optional[OpReport], dict]:
    """`stack` with the chosen pointed tops of `chosen` (their sections in ``infos``) and the report."""
    if not chosen:
        return stack, None, infos
    secs = list(stack.sections)
    for e in chosen:
        for k, g in infos[id(e)]["pointed_secs"].items():
            old = stack.sections[k]
            old = as_section(old) if old is not None else EMPTY
            cur = as_section(secs[k]) if secs[k] is not None else EMPTY
            # each space changes only its own room's neighbourhood: what it removes and what it adds
            secs[k] = _u([cur.difference(old.difference(g)), g.difference(old)])
    crit = float(profile.critical_angle_deg)
    lines, n_cut, n_add, add3, rem3 = [], 0, 0, 0.0, 0.0
    for e in chosen:
        i = infos[id(e)]
        x, y = (round(v * 1000.0) for v in e.where_mm)
        a, b = e.span
        if i["pointed"] == "cut":
            n_cut += 1
        else:
            n_add += 1
        add3 += i["added_mm3"]
        rem3 += i["removed_mm3"]
        lines.append(f"{'Hollow' if not e.is_socket else 'Socket'} near ({x}, {y}) µm, layers {a}–{b}: "
                     f"{WORDS[i['pointed']]} — its top closes at ≥ {crit:g}° to a last gap under one trace "
                     f"({i['added_mm3'] * 1e9:,.0f} µm³ added, {i['removed_mm3'] * 1e9:,.0f} µm³ removed, ours)")
    new = derive(stack, sections=secs, op="point_hollows", params={"cut": n_cut, "add": n_add})
    parts = []
    if n_cut:
        parts.append(f"{n_cut} hollow{'s' if n_cut != 1 else ''} kept, pointed top cut above")
    if n_add:
        parts.append(f"{n_add} hollow{'s' if n_add != 1 else ''} kept, pointed ceiling added inside")
    rep = OpReport(op="point_hollows", params={"cut": n_cut, "add": n_add},
                   summary=("Kept " + " and ".join(p.replace(" kept,", ",", 1) for p in parts)
                            + f" (the ceiling closes at ≥ {crit:g}°, no bridge)"),
                   details=lines, added_mm3=float(add3), removed_mm3=float(rem3), elements_before={},
                   elements_after={"hollows kept with a pointed top": n_cut + n_add}, warnings=[])
    return new, rep, infos


__all__ = ["MODES", "WORDS", "SEED_TRACE_SHARE", "apply", "point_spaces", "variant"]
