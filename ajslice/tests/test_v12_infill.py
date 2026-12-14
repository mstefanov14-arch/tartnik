"""
v1.2, item A2 — *Fill with lattice* (`ajslice.optimize.infill`; docs/PLAN_v1.2.md §4, docs/RESEARCH_v1.2.md
§3–§5). Function tests on small SYNTHETIC bodies at 300-LFP (55° [ASSUMED]); one measurable property each.

The brief's "2 mm cube / 2 mm cylinder" are 1.2 mm across × 0.6 mm tall here (a 2 mm cube is 1,000 layers of 2 µm:
minutes per test; the method is the same on every layer). A body much shorter than this has no lattice left: closing
the top skin over the cavity takes ≈ 1.4 × the gap between strut tops in height at 55° (no bridges), ours.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile
from ajslice.optimize import infill as I
from ajslice.optimize.contracts import SectionStack


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")


def _stack(sec, h_mm: float, dz: float = 0.002) -> SectionStack:
    n = int(round(h_mm / dz))
    return SectionStack(sections=[sec] * n, z_mm=[(k + 0.5) * dz for k in range(n)], layer_height_mm=dz, name="Body")


_CACHE: dict = {}


def _fill(lfp, shape: str, density: float, **kw):
    key = (shape, density, tuple(sorted(kw.items())))
    if key not in _CACHE:
        sec = box(-0.6, -0.6, 0.6, 0.6) if shape == "cube" else Point(0, 0).buffer(0.6, quad_segs=32)
        st = _stack(sec, 0.60)
        _CACHE[key] = (st,) + I.fill_with_lattice(st, lfp, cell="node", density=density, **kw)
    return _CACHE[key]


# --------------------------------------------------------------------------- #
# the self-supporting clamp
# --------------------------------------------------------------------------- #
def test_clamp_cuts_a_spike_above_a_void_and_keeps_a_uniform_field():
    step = 0.0014
    rho = np.zeros((3, 5, 5))
    rho[0, 2, 2] = 0.3                                      # one supported voxel on the bottom layer
    rho[1, 2, 2] = 0.5                                      # a spike right above it: cut to what is below
    rho[1, 0, 0] = 0.4                                      # a spike above a void: cut to nothing
    out = I.clamp_self_supporting(rho, 0.002, step, dx=step)
    assert out[1, 2, 2] == pytest.approx(0.3) and out[1, 0, 0] == 0.0
    uni = np.full((4, 3, 3), 0.2)
    assert np.array_equal(I.clamp_self_supporting(uni, 0.002, step, dx=step), uni)
    # a layer-uniform map: falling with z is kept, rising is clamped (the battery direction passes unchanged)
    assert list(I.clamp_self_supporting([0.3, 0.2, 0.1], 0.002, step)) == [0.3, 0.2, 0.1]
    assert list(I.clamp_self_supporting([0.1, 0.3], 0.002, step)) == [0.1, 0.1]
    # a disc of radius `step` reaches the voxel next door when the voxels are smaller than the step
    sp = np.zeros((2, 3, 3))
    sp[0, 1, 1] = 0.25
    sp[1, 1, 2] = 0.4
    assert I.clamp_self_supporting(sp, 0.002, step, dx=step / 2)[1, 1, 2] == pytest.approx(0.25)


# --------------------------------------------------------------------------- #
# skin, outline, density, support
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", ["cube", "cylinder"])
def test_skin_is_at_least_skin_lines_wide_and_the_outline_is_unchanged(lfp, shape):
    st, new, rep = _fill(lfp, shape, 0.15)
    w = 2 * lfp.line_width_mm
    for k in range(0, new.n_layers, 7):
        s0, s1 = st.sections[k], new.sections[k]
        void = s0.difference(s1)
        # the void lies at least the skin's width inside the outline
        assert void.difference(s0.buffer(-w * (1 - 1e-6), quad_segs=16)).area < 1e-9, k
        # the outline (exterior) is unchanged
        ext0 = shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(s0)])
        ext1 = shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(s1)])
        assert ext0.intersection(ext1).area / ext0.union(ext1).area >= 0.99
    info = new.meta["infill"]
    assert info["solid_bottom_layers"] >= 4 and info["skin_lines"] == 2
    assert all(new.sections[k].equals(st.sections[k]) for k in range(info["solid_bottom_layers"]))   # solid bottom
    assert rep.summary.startswith("Lattice infill: node cells") and "(ours)" in rep.summary


@pytest.mark.parametrize("density", [0.10, 0.20])
def test_realised_density_within_3_points(lfp, density):
    st, new, rep = _fill(lfp, "cube", density)
    info = new.meta["infill"]
    assert abs(info["realised_density"] - density) <= 0.03, info["realised_density"]
    # and on the unbounded cell, the solve itself (ours)
    w = I.solve_cell_width("node", density, lfp)
    assert abs(w["realised"] - density) <= 0.005 * density + 1e-9
    assert f"{density * 100:.0f} %" in rep.summary
    assert info["material_saved"] > 0.05                     # a lattice is really left inside (not all closing cap)


def test_every_strut_piece_has_support_below(lfp):
    """No floating disc: every part of every layer (as the slicer counts it) is within the allowed step of the layer
    below, or continues a strut / node drop column below it (a strut's own previous drop)."""
    st, new, rep = _fill(lfp, "cube", 0.15)
    delta = lfp.layer_height_mm / math.tan(math.radians(lfp.critical_angle_deg))
    mt = lfp.min_trace_mm
    prev = I._slicer_view(new.sections[0], mt)[1]
    floating = []
    for k in range(1, new.n_layers):
        cur = I._slicer_view(new.sections[k], mt)[1]
        dil = prev.buffer(delta * 1.01, quad_segs=16)
        for part in shapely.get_parts(cur):
            if not part.intersects(prev.buffer(delta * 1.01, quad_segs=8)):
                floating.append((k, round(part.area * 1e6, 1)))
        prev = cur
    assert not floating, floating[:5]
    assert new.meta["infill"]["dropped_unsupported"] >= 0


def test_grade_falls_by_tier_and_the_width_changes_only_at_a_tier_boundary():
    p40 = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    # v1.3 (2026-11-06): 0.8 mm tall (was 0.5 mm) — the closing under the top (posts → leaf field, ≈ 150 µm at
    # 40° and 10 %) now takes height; the assertions below are unchanged
    st = _stack(box(-0.6, -0.6, 0.6, 0.6), 0.8)            # (preset 300: shorter tiers, two fit under the closing)
    new, rep = I.fill_with_lattice(st, p40, cell="node", density=0.2, grade=[(0, 0.25), (0.5, 0.10)])
    tiers = new.meta["infill"]["tiers"]
    assert len(tiers) >= 2
    asked = [t["density_asked"] for t in tiers]
    assert asked[0] == pytest.approx(0.25) and asked[-1] == pytest.approx(0.10)
    assert all(a >= b for a, b in zip(asked, asked[1:]))
    real = [t["realised"] for t in tiers if t["realised"] is not None]
    assert real[0] > real[-1]
    for t0, t1 in zip(tiers, tiers[1:]):                    # contiguous whole tiers; one width per tier
        assert t1["k0"] == t0["k1"]
    widths = [t["a_um"] for t in tiers]
    assert widths[0] < widths[-1]
    assert any(t["snapped_starts"] for t in tiers[1:])      # the wider tier starts on the nodes below


def test_thin_walled_body_gets_no_infill_and_says_why(lfp):
    ring = Point(0, 0).buffer(1.0, quad_segs=32).difference(Point(0, 0).buffer(0.8, quad_segs=32))   # 200 µm wall
    st = _stack(ring, 0.2)
    new, rep = I.fill_with_lattice(st, lfp)
    assert all(a.equals(b) for a, b in zip(st.sections, new.sections))
    assert "not added" in rep.summary and "skin" in rep.summary
    assert new.meta["infill"]["skipped"]
    cand, why = I.infill_candidate(st, lfp, spec="node:15")
    assert cand is None and "not offered" in why and "skin" in why


def test_parse_infill_spec():
    assert I.parse_infill_spec("node:15") == ("node", 0.15)
    assert I.parse_infill_spec("diamond:0.2") == ("diamond", 0.2)
    assert I.parse_infill_spec("bcc:10") == ("node", 0.1)
    assert I.parse_infill_spec(True) == ("node", 0.15) and I.parse_infill_spec(None) is None
    with pytest.raises(ValueError):
        I.parse_infill_spec("gyroid:15")
    assert I.candidate_name("node", 0.15) == "Lattice infill (node, 15 %)"


# --------------------------------------------------------------------------- #
# the slicer's verdict (the brief: 0 FAIL)
# --------------------------------------------------------------------------- #
# v1.3 (2026-11-06): xfail removed — it passes (posts at the nodes, a leaf field under the top, and SUPPORT
# counting the printed drops below)
@pytest.mark.slow
@pytest.mark.parametrize("shape", ["cube", "cylinder"])
def test_slice_has_0_fail(lfp, shape):
    from ajslice.pipeline import slice_sections
    from ajslice.optimize.repair import fail_layers
    st, new, rep = _fill(lfp, shape, 0.15)
    res = slice_sections(new, lfp, name="Body")
    assert fail_layers(res) == []
