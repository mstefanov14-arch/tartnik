"""v1.6: Tartnik's own generators step within the overhang rule (the check of what prints; the D2, D5, M1).

* `lattice._cap`: the cap grows from what the lattice's top PRINTS (its drops' printed discs, one line wide at least),
  clipped to the hull of what the body prints; every region holds a loop from its first layer, a core drop goes only
  where its printed disc fits inside its region (D2), and a region narrower than one line gets one drop one line wide
  only where the layer below holds it (the agreed one-line exception), else it is left out of that layer.  The capped
  pillar-strut lattice of the brief (cell 300, 2 x 2, base pad, cap) raised on 132 / 293 / 196 SUPPORT FAILs after
  (ours); it builds with 0 FAIL at 300, 300-LFP and 300-NMC.
* (`optimize.infill` is not changed here: its closing under the top cannot meet the rule under M1 + D1 —
  its report says why.)
* `optimize.posts`: a steadied post's section is as wide as its widest drop prints, up to the widest one Arc prints.

Every rule at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°, 3.59 µm) (M3); geometry built here (ours).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile, Severity, printed_arc_radius_for
from ajslice.optimize.contracts import SectionStack

PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _step_mm(p: ProcessProfile) -> float:
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


def _stack(secs, p: ProcessProfile, name: str = "Body") -> SectionStack:
    dz = p.layer_height_mm
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * dz for k in range(len(secs))], layer_height_mm=dz,
                        name=name)


def _sup(flags, sev):
    return [f for f in flags if f.code == "SUPPORT" and f.severity.value == sev]


# --------------------------------------------------------------------------- #
# the lattice cap
# --------------------------------------------------------------------------- #
_PLANS: dict = {}


def _capped(pre: str, shape: str):
    """The brief's capped pillar-strut lattice ("ps") and a second shape, a capped square truss ("truss")."""
    from ajslice.lattice import lattice
    key = (pre, shape)
    if key not in _PLANS:
        p = _prof(pre)
        if shape == "ps":
            _PLANS[key] = lattice("pillar_strut", p, cell_um=300, nx=2, ny=2, base_pad=True, cap=True)
        else:
            _PLANS[key] = lattice("truss", p, cell_um=200, nx=2, ny=2, cell_shape="square", cap=True, cap_layers=2)
    return _PLANS[key]


@pytest.mark.parametrize("shape", ["ps", "truss"])
@pytest.mark.parametrize("pre", PRESETS)
def test_a_capped_lattice_builds_with_0_fail(pre, shape):
    """lattice() raises on a FAIL of its own check (`check_lattice`, the rule); a SUPPORT WARN may only be D5's
    band (a one-layer jut named as such)."""
    plan = _capped(pre, shape)
    assert not [f for f in plan.flags if f.severity == Severity.FAIL]
    assert all("juts " in f.message for f in _sup(plan.flags, "warn"))
    cap = plan.lattice_info["cap"]
    assert cap["angle_deg"] >= plan.profile.critical_angle_deg and cap["regions_left_out"] == 0


@pytest.mark.parametrize("pre", PRESETS)
def test_every_cap_deposit_prints_inside_its_section(pre):
    """D2: a cap loop's bead and a cap drop's printed disc lie inside the cap section of their layer (one-line drops,
    the exception, are counted and none is needed here); the first cap section lies within one step of what the top
    layer prints."""
    from ajslice.lattice import _printed_footprint
    from ajslice.preview.coverage import bulge_polyline
    plan = _capped(pre, "ps")
    p = plan.profile
    cap_ks = plan.lattice_info["section_layers"]
    assert plan.lattice_info["cap"]["one_line_drops"] == 0
    tol = 2.5e-4      # 0.25 µm: polygon facets — an inset of half a line at 8 segments per quarter circle falls short
    #                   by up to 27.5 × (1 − cos(π / 32)) = 0.13 µm (ours)
    n_drops = 0
    for c in plan.columns:
        if not c.id.startswith("CAP"):
            continue
        (k, x, y), = c.centers
        disc = Point(x, y).buffer(printed_arc_radius_for(p, c.radius_mm), quad_segs=32)
        assert plan.design[k].buffer(tol).contains(disc), c.id
        n_drops += 1
    assert n_drops > 0
    for pf in plan.paths:
        if pf.k in cap_ks and pf.id.startswith("CAP") and pf.k % 7 == 0:
            pts = bulge_polyline(pf.vertices, pf.bulges, pf.closed)
            bead = shapely.LineString(list(map(tuple, pts)) + [tuple(pts[0])]).buffer(p.line_width_mm / 2.0)
            assert plan.design[pf.k].buffer(tol).contains(bead), pf.id
    top = _printed_footprint(p, plan.columns, plan.paths, cap_ks[0] - 1)
    jut = shapely.hausdorff_distance(plan.design[cap_ks[0]], plan.design[cap_ks[0]].intersection(top))
    assert jut <= _step_mm(p) * (1.0 + 1e-6)


@pytest.mark.parametrize("pre", PRESETS)
def test_a_region_narrower_than_a_line_prints_one_line_only_where_held(pre):
    """A one-line drop printed below, cut by the cap's clip to a section narrower than one line: one drop one line
    wide per layer, each within the allowed step of the drop below; an island with nothing below is left out."""
    from ajslice.lattice import _cap
    p = _prof(pre)
    r1 = printed_arc_radius_for(p, p.droplet_mm / 2.0)
    below = Point(0, 0).buffer(r1, quad_segs=16)
    clip = box(-0.3, -0.3, 0.3, 0.4 * r1)
    res = _cap(p, below.intersection(clip), clip, 10, p.critical_angle_deg, 2, "T", top_print=below)
    assert res["one_line_drops"] >= 1 and res["regions_left_out"] == 0
    prev = (0.0, 0.0)
    for c in res["columns"]:
        if c.id.endswith("_drop"):
            (k, x, y), = c.centers
            assert c.radius_mm == pytest.approx(p.droplet_mm / 2.0)
            assert math.hypot(x - prev[0], y - prev[1]) <= _step_mm(p)
            prev = (x, y)
    island = shapely.union_all([below, box(0.15, 0.15, 0.17, 0.155)])
    res = _cap(p, island, box(-0.3, -0.3, 0.3, 0.3), 10, p.critical_angle_deg, 1, "T", top_print=below)
    assert res["regions_left_out"] >= 1


# --------------------------------------------------------------------------- #
# posts: one radius, as wide as the widest drop prints
# --------------------------------------------------------------------------- #
def test_a_steadied_post_is_sized_by_the_printed_drop():
    """A post whose sections step from 55 to 100 µm (D1: ArcR 15 → 37.5 µm) is widened to 100 µm on every layer
    (was capped at a 45 µm section radius — the ArcR cap read as a section radius — so it kept a step)."""
    from ajslice.optimize.posts import steady_posts
    from ajslice.pipeline import slice_sections

    class _NoKeep:
        def at(self, k, b):
            return None

        def body_at(self, k, p):
            return None
    p = _prof("300")
    secs = [box(-0.15, -0.15, 0.15, 0.15)] * 3
    secs += [Point(0.0, 0.0).buffer(0.0275 if k < 12 else 0.050, quad_segs=32) for k in range(3, 24)]
    st = _stack(secs, p, "Post")
    res = slice_sections(st, p, name="Post")
    new, rep, left = steady_posts(st, p, res, keep=_NoKeep())
    assert rep is not None and not left
    for k in range(3, 24):
        assert new.sections[k].area == pytest.approx(math.pi * 0.050 ** 2, rel=0.01), k
