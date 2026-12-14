"""
ajslice.optimize.bridge — the Solid body of an articulated design by BRIDGING its links (v1.2, module, item 2).

process rule: "join the outer edges, and maybe add a fillet of appropriate size so it looks clean"; 02:54:
"filling links is fine".  So the Solid body keeps every part as designed and only fills the gap between the two bodies
of each link, with a rounded join; the low-poly remake of the whole body (`lowpoly.lowpoly_rigid`, G4) is the fallback
when the bridged design does not print.

Method (ours):
1. **bodies and links** — the connected bodies of the stack (`joints._body_sections`) and the pairs that G5 links
   (`joints._find_links`: their top views overlap, or they come closer than the joint gap on a layer).
2. **in the layer** — per link and layer, the gap between the two bodies is filled where it is narrower than the
   joint gap g (what G5 calls a link: a closing by g / 2, only its pieces that touch BOTH bodies), and the join is
   rounded by a closing of radius r (the fillet), keeping only corner pieces next to the filled gap (≤
   FILLET_AREA_MAX_R2 · r²).  A body's own notches, holes and openings, and a wider space between the two bodies (a
   design opening: the link pair's tongue tip to the other part's face), are left as designed.  r = max(gap, 2 line widths) [ASSUMED] (maintainer: "a
   fillet of appropriate size"), the gap being the closest the two bodies come on a layer.
3. **through the layers** — where one body passes over the other (an interlock: an arch over a tongue), the space
   between them is filled where one body lies within m layers below and the other within m layers above (m = the
   joint gap g, or the measured gap between them there, in layers), inside the link zone.
4. **link zone** — everything added lies within (r + gap + r) of both bodies' top views and near their overlap: the
   rest of the design is kept exactly as designed.
Units: mm in geometry, µm in text.  The [ASSUMED] numbers are module constants (ours).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import shapely

from ..progress import poll
from .contracts import SectionStack
from .skeleton import QUAD, _cancelled, numbers, sanitize_stack, section_bodies
from .stack import EMPTY, as_section, derive, section_parts

#: the fillet radius: r = max(gap, FILLET_MIN_L line widths) [ASSUMED] (maintainer 02:40: "a fillet of appropriate size")
FILLET_MIN_L = 2.0
#: a fill piece "touches" a body when it lies within this of it (mm; numerical) (ours)
TOUCH_MM = 1e-6
#: fill pieces smaller than this (mm²) are numerical slivers of the closing, not bridges (ours)
MIN_PIECE_MM2 = 1e-9
#: a fillet is a corner piece next to the bridged gap no larger than this × r² (a 90° corner rounds off (1 − π/4) r²,
#: a 45° one ≈ 1.24 r²); a bigger concave space is a design opening, never closed (ours)
FILLET_AREA_MAX_R2 = 2.0


def fillet_radius_mm(gap_mm: float, profile: Any) -> float:
    """r = max(gap, FILLET_MIN_L line widths) [ASSUMED]."""
    return max(float(gap_mm), FILLET_MIN_L * float(profile.line_width_mm))


def link_zone(proj_a, proj_b, overlap, gap_mm: float, r_mm: float):
    """Where a link's bridge may go: within gap + 2r of both bodies' top views (the closing adds material only within
    r of the join), together with the overlap of the two top views grown by the same."""
    reach = float(gap_mm) + 2.0 * float(r_mm)
    z = proj_a.buffer(reach, quad_segs=QUAD).intersection(proj_b.buffer(reach, quad_segs=QUAD))
    if overlap is not None and not overlap.is_empty:
        z = z.union(overlap.buffer(reach, quad_segs=QUAD))
    return as_section(z) if not z.is_empty else EMPTY


def _pieces(fill, zone, keep) -> list:
    if zone is not None and not zone.is_empty:
        fill = fill.intersection(zone)
    if fill.is_empty:
        return []
    return [q for q in section_parts(as_section(fill)) if q.area >= MIN_PIECE_MM2 and keep(q)]


def bridge_layer(a, b, r_mm: float, zone=None, gap_max: Optional[float] = None):
    """The fill that bridges sections a and b on one layer, within `zone`: (1) the GAP — the closing of a ∪ b by
    min(r, gap_max / 2), minus a ∪ b, only its pieces that touch both (gaps narrower than `gap_max`: what G5 calls a
    link; a wider space between them is a design opening, kept); (2) the FILLETS — the closing of that by r, only its
    corner pieces next to the gap no larger than FILLET_AREA_MAX_R2 · r².  EMPTY when the two do not come within reach."""
    if a is None or b is None or a.is_empty or b.is_empty:
        return EMPTY
    rg = float(r_mm) if gap_max is None else min(float(r_mm), 0.5 * float(gap_max))
    if a.distance(b) >= 2.0 * rg:
        return EMPTY
    u = shapely.union(a, b)
    box = None
    if zone is not None and not zone.is_empty:
        x0, y0, x1, y1 = zone.bounds
        m = 2.0 * r_mm
        box = (x0 - m, y0 - m, x1 + m, y1 + m)
        u = shapely.clip_by_rect(u, *box)               # the closing only matters near the zone (big bodies)
    c = u.buffer(rg, quad_segs=QUAD).buffer(-rg, quad_segs=QUAD)
    gap = _pieces(c.difference(u), zone, lambda q: q.distance(a) <= TOUCH_MM and q.distance(b) <= TOUCH_MM)
    if not gap:
        return EMPTY
    G = as_section(shapely.union_all(gap))
    if rg < float(r_mm) - 1e-12:                       # the fillets of the join, corner pieces only
        u2 = shapely.union(u, G)
        c2 = u2.buffer(r_mm, quad_segs=QUAD).buffer(-r_mm, quad_segs=QUAD)
        lim = FILLET_AREA_MAX_R2 * float(r_mm) ** 2
        fil = _pieces(c2.difference(u2), zone, lambda q: q.area <= lim and q.distance(G) <= TOUCH_MM)
        if fil:
            G = as_section(shapely.union_all([G] + fil))
    return G


def _min_gap(a: list, b: list) -> float:
    best = math.inf
    for x, y in zip(a, b):
        if x is None or y is None or x.is_empty or y.is_empty:
            continue
        best = min(best, float(x.distance(y)))
    return best


def bridge_links(stack: SectionStack, profile: Any, links: Optional[list] = None, r_mm: Optional[float] = None, *,
                 cancel=None) -> tuple[SectionStack, dict]:
    """(bridged stack, info) — the module doc.  ``links``: G5's links on THIS stack's bodies (`joints._find_links` on
    `joints._body_sections(stack, section_bodies(stack.sections))`: dicts with "arch", "tongue", "overlap"); None =
    found here with the joint gap of the profile.  ``r_mm``: the fillet radius for every link (default per link:
    `fillet_radius_mm`).  info: {"bodies_before", "bodies_after", "links": [{"bodies", "gap_um", "r_um", "layers",
    "added_mm3", "zone"}], "added_mm3"}.  Nothing outside the link zones changes."""
    from .joints import _body_sections, _find_links, _proj, joint_gap_mm
    stack = sanitize_stack(stack)
    n = stack.n_layers
    h = float(stack.layer_height_mm)
    groups = section_bodies(stack.sections)
    bodies = _body_sections(stack, groups)
    info = {"bodies_before": len(bodies), "bodies_after": len(bodies), "links": [], "added_mm3": 0.0}
    if len(bodies) < 2 or n == 0:
        return derive(stack, op=None), info
    z = list(stack.z_mm)
    g, _ = joint_gap_mm(profile, "ceramic", n_layers=n)   # (the gap below which G5 calls two bodies linked)
    if links is None:
        links = _find_links(bodies, z, g, cancel)
    secs = list(stack.sections)
    added_tot = 0.0
    for ln in links:
        _cancelled(cancel, "lowpoly_rigid")
        a_i, b_i = int(ln["arch"]), int(ln["tongue"])
        A, B = bodies[a_i], bodies[b_i]
        pa, pb = _proj(A), _proj(B)
        gap = _min_gap(A, B)
        if not math.isfinite(gap):                    # never on the same layer: only stacked (an arch over a tongue)
            gap = 0.0
        ov = ln.get("overlap")
        vg = None
        if ov is not None and not ov.is_empty:          # stacked: the vertical gap counts too (the tongue's top to the
            vg = _vertical_gap(A, B, ov, h)            # arch's roof)
            if vg is not None:
                gap = max(gap, vg) if gap > 0 else vg
        r = float(r_mm) if r_mm is not None else fillet_radius_mm(gap, profile)
        zone = link_zone(pa, pb, ov, gap, r)
        if zone.is_empty:
            continue
        shapely.prepare(zone)
        fills = [EMPTY] * n
        n_lay = 0
        for k in range(n):
            poll()  # a stop point per unit: the user's stop only
            if k % 32 == 0:
                _cancelled(cancel, "lowpoly_rigid")
            f = bridge_layer(A[k], B[k], r, zone, gap_max=g)
            if not f.is_empty:
                fills[k] = f
        # through the layers: one body within m layers below, the other within m layers above, in the zone — where
        # one passes over the other the space between them is the link itself (the tongue's top to the arch's roof)
        m = max(1, int(math.ceil(max(g, vg or 0.0) / h)) + 1)
        if ov is not None and not ov.is_empty:
            ab = [as_section(shapely.union(A[k], fills[k])) if not fills[k].is_empty else A[k] for k in range(n)]
            bb = [B[k] for k in range(n)]
            za = [shapely.clip_by_rect(x, *zone.bounds) if not x.is_empty else EMPTY for x in ab]
            zb = [shapely.clip_by_rect(x, *zone.bounds) if not x.is_empty else EMPTY for x in bb]
            from .lowpoly import _RunUnion
            wa, wb = _RunUnion(za, m), _RunUnion(zb, m)
            for k in range(1, n - 1):
                lo_a, hi_b = wa.union(max(0, k - m), k - 1), wb.union(k + 1, min(n - 1, k + m))
                lo_b, hi_a = wb.union(max(0, k - m), k - 1), wa.union(k + 1, min(n - 1, k + m))
                v = []
                for lo, hi in ((lo_a, hi_b), (lo_b, hi_a)):
                    if not lo.is_empty and not hi.is_empty:
                        x = lo.intersection(hi)
                        if not x.is_empty:
                            v.append(x)
                if v:
                    x = as_section(shapely.union_all(v).intersection(zone))
                    if not x.is_empty:
                        x = x.difference(shapely.union(A[k], B[k])) if not (A[k].is_empty and B[k].is_empty) else x
                        if not x.is_empty and x.area > MIN_PIECE_MM2:
                            fills[k] = as_section(shapely.union(fills[k], x)) if not fills[k].is_empty else \
                                as_section(x)
        added = 0.0
        for k in range(n):
            if fills[k].is_empty:
                continue
            new = as_section(shapely.union(secs[k], fills[k])) if secs[k] is not None and not secs[k].is_empty \
                else fills[k]
            added += float(new.area) - (float(secs[k].area) if secs[k] is not None else 0.0)
            secs[k] = new
            n_lay += 1
        added_tot += added * h
        info["links"].append({"bodies": [a_i, b_i], "gap_um": round(gap * 1000.0, 2), "r_um": round(r * 1000.0, 2),
                              "layers": n_lay, "added_mm3": round(added * h, 9), "zone": zone})
    out = derive(stack, sections=secs)
    info["bodies_after"] = len(section_bodies(out.sections))
    info["added_mm3"] = added_tot
    return out, info


def _vertical_gap(A: list, B: list, overlap, h: float) -> Optional[float]:
    """The vertical gap between two stacked bodies over their overlap: the fewest empty layers between one body's
    material and the other's above it there (mm), None when none is stacked over the other."""
    def ks(body):
        return [k for k, s in enumerate(body) if s is not None and not s.is_empty and s.intersects(overlap)
                and s.intersection(overlap).area > MIN_PIECE_MM2]
    ka, kb = ks(A), ks(B)
    if not ka or not kb:
        return None
    best = None
    sa, sb = set(ka), set(kb)
    for lo, hi in ((sa, sb), (sb, sa)):
        for k in sorted(lo):
            j = k + 1
            while j < k + 10_000 and j not in hi and j not in lo and j <= max(hi):
                j += 1
            if j in hi and j > k + 1:
                gap = (j - k - 1) * h
                best = gap if best is None else min(best, gap)
    return best


__all__ = ["FILLET_MIN_L", "bridge_layer", "bridge_links", "fillet_radius_mm", "link_zone"]
