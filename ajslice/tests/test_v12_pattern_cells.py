"""v1.2 item 3 (Mike 2026-11-05: on the coasters "one single element will survive in an odd spot, and the rest of
the 2D coaster design is just solid in-fill"): identical elements get identical decisions — a re-tiled pattern keeps
only holes whose whole symmetric orbit fits, a lone survivor sits at the centre, and a pattern too small for one
printable cell is redesigned (a centred opening) instead of being left with openings that close in print."""
import math

import pytest
from shapely.geometry import Point, Polygon

from ajslice.optimize import pattern as P

L, C = 0.0563, 0.075            # 300-LFP bead width and clearance (mm)


def _ring(n, r, rad, center=(0.0, 0.0), phase=0.0):
    return [Point(center[0] + r * math.cos(phase + 2 * math.pi * i / n),
                  center[1] + r * math.sin(phase + 2 * math.pi * i / n)).buffer(rad, quad_segs=12) for i in range(n)]


def _hexagon(R, holes):
    shell = [(R * math.cos(math.pi / 3 * i), R * math.sin(math.pi / 3 * i)) for i in range(6)]
    return Polygon(shell, [list(h.exterior.coords) for h in holes])


def _is_symmetric(holes, center, tol):
    """Every hole's 180° image or 120° image is present (2- or 3-fold symmetric set), or one hole at the centre."""
    if len(holes) == 1:
        c = holes[0].centroid
        return math.hypot(c.x - center[0], c.y - center[1]) <= tol
    pts = [(h.centroid.x, h.centroid.y) for h in holes]
    for k in (3, 2):
        ok = True
        for x, y in pts:
            t = 2 * math.pi / k
            xr = center[0] + (x - center[0]) * math.cos(t) - (y - center[1]) * math.sin(t)
            yr = center[1] + (x - center[0]) * math.sin(t) + (y - center[1]) * math.cos(t)
            if min(math.hypot(xr - a, yr - b) for a, b in pts) > tol:
                ok = False
                break
        if ok:
            return True
    return False


def test_symmetric_holes_keeps_full_orbits_only():
    ring = _ring(6, 0.3, 0.05)
    assert len(P._symmetric_holes(ring, (0, 0), 6, 0.02)) == 6
    five = ring[:5]                                   # one missing: the largest symmetric sub-set (2-fold) remains
    kept = P._symmetric_holes(five, (0, 0), 6, 0.02)
    assert len(kept) == 4 and _is_symmetric(kept, (0, 0), 0.02)


def test_lone_survivor_must_be_central():
    off = [Point(0.2, 0.1).buffer(0.05)]
    assert P._symmetric_holes(off, (0, 0), 6, 0.02) == []
    on = [Point(0.005, 0.0).buffer(0.05)]
    assert len(P._symmetric_holes(on, (0, 0), 6, 0.02)) == 1


@pytest.mark.parametrize("variant", ["utilization", "fine"])
def test_small_coaster_redesign_is_symmetric_and_not_left_unprintable(variant):
    # a 6-fold coaster ~0.6 mm across with 18 holes far below the printable opening (like user/process coasters at 4 mm)
    holes = _ring(6, 0.09, 0.012) + _ring(12, 0.18, 0.012, phase=math.pi / 12)
    sec = _hexagon(0.32, holes)
    new, rep = P.coarsen_section(sec, L, C, variant)
    assert not rep.get("unchanged"), rep
    new_holes = [Polygon(r) for g in getattr(new, "geoms", [new]) for r in g.interiors]
    assert new_holes, rep
    assert _is_symmetric(new_holes, (0.0, 0.0), 0.03), [(h.centroid.x, h.centroid.y) for h in new_holes]


def test_identical_openings_get_identical_decisions():
    # 3 × 3 identical square openings: whatever the operator keeps is symmetric about the centre (no lone corner)
    sq = [Polygon([(x - 0.02, y - 0.02), (x + 0.02, y - 0.02), (x + 0.02, y + 0.02), (x - 0.02, y + 0.02)])
          for x in (-0.15, 0.0, 0.15) for y in (-0.15, 0.0, 0.15)]
    sec = Polygon([(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)], [list(h.exterior.coords) for h in sq])
    new, rep = P.coarsen_section(sec, L, C, "utilization")
    new_holes = [Polygon(r) for g in getattr(new, "geoms", [new]) for r in g.interiors]
    assert new_holes
    assert _is_symmetric(new_holes, (0.0, 0.0), 0.03)
