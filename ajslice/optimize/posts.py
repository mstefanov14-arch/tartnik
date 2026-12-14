"""
ajslice.optimize.posts — a post keeps one radius (v1.5 B1, process rule: "make the printed file as close to the
3D body as possible, while maintaining printability via AJ").

The slicer prints a compact section as one drop per layer and tracks the drops into columns (`slicer.classify`): a
section whose drop would be wider than the one below by more than the step limit starts a NEW column with its own
radius (its SUPPORT is then checked against the drop below).  A post that widens as it rises — Benchy's window posts,
grown by the support into pointed arches and by the repair's re-angle — therefore prints as a stack of short columns
whose radius steps from one to the next (27 → 30 → 34 → 45 µm at 470 µm, ours): a ridge at every step.

`steady_posts(stack, profile, result)` finds every post — a chain of columns, each starting on the layer after the one
before it ends, within a drop of its last centre (the slicer's own tracking rule) — whose radii differ, and makes its
drop sections as wide as its widest drop on every layer: each section gets the disc of that radius round its own
centroid (its outline ∪ the disc — only material is added, the centres stay where they were, so the lean the checks
passed is the same).  The slicer then tracks one column with one radius.  The discs keep out of what the repair keeps
out of (other bodies, see-through openings, the kept elements' open part, `repair.KeepOut`); a post whose disc would
reach into one is left as it was, and so is one whose steady version the slice does not confirm (it would FAIL, or
still step) — the caller re-slices and keeps the steady stack only then.  Explicit pillars (``XP_``: an operator's
own drops) are the operator's.

Units mm (contracts); µm in text.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import shapely
from shapely.geometry import Point

from .contracts import OpReport, SectionStack
from .stack import EMPTY, as_section, derive, section_parts, volume_mm3

log = logging.getLogger(__name__)

#: two pieces of a post whose radii differ by less than this are already one radius (ours: 0.1 µm, under the 0.01 µm
#: print precision × 10 of the .lsp's arc radius)
SAME_RADIUS_MM = 1e-4
#: a disc's outline resolution (as the slicer's drop footprint, 16 segments per quarter circle)
QUAD = 16
#: rounds of widening to the largest drop the widened sections give (a section larger than its disc grows the radius)
ROUNDS = 3


def post_chains(columns, droplet_mm: float) -> list[list]:
    """The posts of a slice: chains of its columns where each one starts on the layer after the previous one ends,
    its first centre within one droplet of the previous one's last (the slicer's tracking step, `classify._track`);
    every column belongs to one chain (a chain of one is a post that never changed radius).  Explicit pillars are left
    out.  Returns [[Column, …], …] in layer order."""
    cols = [c for c in columns if c.centers and not str(c.id).startswith("XP_")]
    by_start: dict = {}
    for c in cols:
        by_start.setdefault(int(c.centers[0][0]), []).append(c)
    nxt: dict = {}
    taken: set = set()
    for c in sorted(cols, key=lambda c: (c.centers[-1][0], c.id)):
        k1, x1, y1 = c.centers[-1]
        best, dmin = None, math.inf
        for d in by_start.get(int(k1) + 1, []):
            if id(d) in taken:
                continue
            _, x2, y2 = d.centers[0]
            dist = math.hypot(x2 - x1, y2 - y1)
            if dist <= droplet_mm * (1.0 + 1e-9) and dist < dmin:
                best, dmin = d, dist
        if best is not None:
            nxt[id(c)] = best
            taken.add(id(best))
    chains = []
    for c in sorted(cols, key=lambda c: (c.centers[0][0], c.id)):
        if id(c) in taken:
            continue
        ch = [c]
        while id(ch[-1]) in nxt:
            ch.append(nxt[id(ch[-1])])
        chains.append(ch)
    return chains


def _part_at(g, xy, r: float):
    """The part of `g` the drop at xy prints (its centroid nearest xy, within r)."""
    if g is None or g.is_empty:
        return None
    best, dmin = None, math.inf
    for p in section_parts(g):
        c = p.centroid
        d = math.hypot(c.x - xy[0], c.y - xy[1])
        if d < dmin:
            best, dmin = p, d
    return best if dmin <= r else None


def _steady(secs: list, chain: list, R: float, r_find: float, keep, cap: float) -> Optional[dict]:
    """The post `chain` at radius R: {k: new part} for every layer (or None when a part is missing or a disc would
    reach into the keep-out).  Widened to the largest drop the new parts give, up to ROUNDS times (never past cap)."""
    centres = [(k, x, y) for c in chain for (k, x, y) in c.centers]
    for _ in range(ROUNDS):
        new: dict = {}
        r_max = 0.0
        for (k, x, y) in centres:
            p = _part_at(secs[k], (x, y), r_find)
            if p is None:
                return None
            c = p.centroid
            disc = Point(c.x, c.y).buffer(R, quad_segs=QUAD)
            add = disc.difference(p)
            if not add.is_empty and add.area > 1e-14 and keep is not None:
                ko = keep.at(k, keep.body_at(k, p))
                if ko is not None and not ko.is_empty and add.intersects(ko) and add.intersection(ko).area > 1e-12:
                    return None                        # it would narrow an opening or reach another body
            q = as_section(shapely.union(p, disc))
            new[k] = (p, q)
            r_max = max(r_max, math.sqrt(float(q.area) / math.pi))
        r_need = min(r_max, cap)
        if r_need <= R + SAME_RADIUS_MM:
            return new
        R = r_need
    return new


def steady_posts(stack: SectionStack, profile, result, *, keep=None) -> tuple[SectionStack, Optional[OpReport], list]:
    """Every post of `result` (the slice of `stack`) whose drops change radius on the way up, its drop sections widened
    to its widest drop on every layer (module doc).  `keep`: a `repair.KeepOut` of `stack` (built here when None).
    Returns (stack, report, left) — (stack, None, left) when no post could be steadied; `left` = the line saying which
    posts keep their steps and why (empty when none)."""
    from ..model import printed_arc_radius_for
    from ..slicer.classify import ARC_R_CAP_DROPLETS
    d = float(profile.droplet_mm)
    # v1.6 (work-package; M1, D1): the discs are SECTIONS, which the classifier prints at their width — so a section is as
    # wide as the drop prints (`model.printed_arc_radius_for`), at most the widest one Arc prints (was the ArcR and its
    # cap, 3 droplets / 2, used as a section radius)
    cap = printed_arc_radius_for(profile, ARC_R_CAP_DROPLETS * d)
    r_find = max(float(profile.pillar_max_diam_mm), 4.0 * d)
    chains = [ch for ch in post_chains(result.plan.columns, d) if len(ch) > 1
              and max(c.radius_mm for c in ch) - min(c.radius_mm for c in ch) > SAME_RADIUS_MM]
    if not chains:
        return stack, None, []
    if keep is None:
        from .repair import KeepOut
        keep = KeepOut(stack, profile)
    secs = list(stack.sections)
    done, left = [], []
    for ch in chains:
        R = printed_arc_radius_for(profile, max(c.radius_mm for c in ch))     # v1.6: the widest drop's printed radius
        new = _steady(secs, ch, R, r_find, keep, cap)
        radii = [round(c.radius_mm * 1000.0, 1) for c in ch]
        k0, k1 = ch[0].centers[0][0], ch[-1].centers[-1][0]
        if new is None:
            left.append((k0, k1, radii))
            continue
        for k, (p, q) in new.items():
            if q.equals(p):
                continue
            others = [o for o in section_parts(secs[k]) if not o.equals(p)]
            secs[k] = as_section(shapely.union_all([q] + others))
        r_out = max(math.sqrt(float(q.area) / math.pi) for (_p, q) in new.values())
        done.append((k0, k1, radii, round(min(r_out, cap) * 1000.0, 1),
                     (round(ch[0].centers[0][1] * 1000.0), round(ch[0].centers[0][2] * 1000.0))))
    left_line = None
    if left:
        steps = "; ".join(f"layers {k0}–{k1}: {' → '.join(f'{v:g}' for v in radii)} µm" for (k0, k1, radii) in left[:4])
        left_line = (f"{len(left)} post{'s keep their' if len(left) != 1 else ' keeps its'} stepped drop radii ({steps}"
                     + (", …" if len(left) > 4 else "") + "): one radius all the way up would reach into the opening "
                     "beside it or another part lower down")
    if not done:
        return stack, None, [left_line] if left_line else []
    new_st = derive(stack, sections=secs, op="repair", params={"steady_posts": len(done)})
    v0, v1 = volume_mm3(stack), volume_mm3(new_st)
    lines = []
    for (k0, k1, radii, r, (x, y)) in done:
        steps = " → ".join(f"{v:g}" for v in radii)
        lines.append(f"Post near ({x + 0}, {y + 0}) µm, layers {k0}–{k1}: one drop radius {r:g} µm all the way up "
                     f"(it stepped {steps} µm)")
    if left_line:
        lines.append(left_line[0].upper() + left_line[1:])
    rep = OpReport(op="repair", params={"steady_posts": len(done), "left": len(left)},
                   summary=(f"Gave {len(done)} post{'s' if len(done) != 1 else ''} one drop radius"
                            f"{' each' if len(done) != 1 else ''}, the widest it needs, so it prints without a step "
                            f"(+{max(0.0, v1 - v0):.3g} mm³)"),
                   details=lines, added_mm3=max(0.0, v1 - v0), removed_mm3=0.0,
                   elements_before={}, elements_after={}, warnings=[])
    return new_st, rep, [left_line] if left_line else []


__all__ = ["post_chains", "steady_posts"]
