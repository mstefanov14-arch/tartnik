"""
v1.2 B2 — the Solid body of an articulated design by BRIDGING its links, and both options every time (
02:40: "join the outer edges, and maybe add a fillet of appropriate size so it looks clean"; 02:54: "filling links is
fine"; the desktop app showed only Jointed for the manta).

Function tests on tiny SYNTHETIC inputs (built here, or fixtures/optimizer/synthetic).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
from pathlib import Path

import pytest
import shapely
import trimesh

from ajslice.model import ProcessProfile
from ajslice.optimize.contracts import OpReport, SectionStack

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"
H = 0.002


@pytest.fixture(scope="module")
def p40():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")


def _stack(secs: list) -> SectionStack:
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * H for k in range(len(secs))], layer_height_mm=H,
                        name="synthetic")


# two blocks across a straight gap: A wide, B narrower, so the join has two concave corners (fillets)
GAP = 0.06                                  # (closer than the joint gap at 300: a link)
A_BOX = shapely.box(-1.0, -0.4, -GAP / 2, 0.4)
B_BOX = shapely.box(GAP / 2, -0.2, 0.8, 0.2)
N = 30


@pytest.fixture(scope="module")
def blocks(p40):
    from ajslice.optimize.bridge import bridge_links
    st = _stack([shapely.union(A_BOX, B_BOX)] * N)
    out, info = bridge_links(st, p40)
    return st, out, info


def test_bridge_links_one_connected_body_per_layer(blocks):
    st, out, info = blocks
    assert info["bodies_before"] == 2 and info["bodies_after"] == 1 and len(info["links"]) == 1
    for k in range(N):
        assert out.sections[k].geom_type == "Polygon", k                    # one connected part on every layer


def test_bridge_links_keeps_the_outline_outside_the_link_zone(blocks):
    st, out, info = blocks
    zone = info["links"][0]["zone"]
    for k in range(N):
        a, b = st.sections[k].difference(zone), out.sections[k].difference(zone)
        iou = a.intersection(b).area / a.union(b).area
        assert iou >= 0.99, (k, iou)


def test_bridge_links_adds_the_gap_and_the_fillets(blocks, p40):
    """Added area per layer ≈ the gap (gap × B's face) + two fillets of r = max(gap, 2 lines) at the concave corners
    ((1 − π/4) r² each), within 20 %."""
    from ajslice.optimize.bridge import fillet_radius_mm
    st, out, info = blocks
    r = fillet_radius_mm(GAP, p40)
    assert abs(r - max(GAP, 2 * p40.line_width_mm)) < 1e-12 and info["links"][0]["r_um"] == pytest.approx(r * 1000)
    want = GAP * 0.4 + 2 * (1 - math.pi / 4) * r * r
    for k in range(N):
        got = out.sections[k].area - st.sections[k].area
        assert abs(got - want) <= 0.2 * want, (k, got, want)


def test_bridge_links_rounds_every_join_to_at_least_r_minus_one_line(blocks, p40):
    """The smallest radius at the join ≥ r − one line width: a closing by that radius adds (almost) nothing there —
    under 10 % of what it adds at the two sharp corners of the unbridged join ((1 − π/4) rr² each; a join of radius
    ρ < rr adds (1 − π/4)(rr² − ρ²) per corner, so this holds only for ρ ≳ 0.95 rr; the rest is the chords of the
    polygonal arc)."""
    from ajslice.optimize.bridge import fillet_radius_mm
    st, out, info = blocks
    r = fillet_radius_mm(GAP, p40)
    rr = r - p40.line_width_mm
    zone = info["links"][0]["zone"]
    for k in (0, N // 2, N - 1):
        s = out.sections[k]
        c = s.buffer(rr, quad_segs=16).buffer(-rr, quad_segs=16)
        extra = c.difference(s).intersection(zone).area
        assert extra < 0.1 * 2 * (1 - math.pi / 4) * rr * rr, (k, extra)
    sharp = st.sections[0].buffer(GAP, join_style="mitre").buffer(-GAP, join_style="mitre")    # (the check bites:
    c = sharp.buffer(rr, quad_segs=16).buffer(-rr, quad_segs=16)                               #  a sharp join fails)
    assert c.difference(sharp).intersection(zone).area > 0.5 * 2 * (1 - math.pi / 4) * rr * rr


def test_bridge_links_fills_between_stacked_bodies(p40):
    """An arch over a tongue (SYNTH_arch_tongue): the gap beside the tongue and the space between its top and the roof
    are filled — one body, every layer of the link connected."""
    from ajslice.optimize.bridge import bridge_links
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_arch_tongue.stl")), p40, name="arch_tongue")
    out, info = bridge_links(st, p40)
    assert info["bodies_after"] == 1, info
    tongue_top = max(k for k, s in enumerate(st.sections) if s.intersects(shapely.Point(0.0, 0.5)))
    roof = min(k for k, s in enumerate(st.sections) if s.intersects(shapely.Point(0.0, 0.0)) and k > tongue_top)
    for k in range(tongue_top + 1, roof):                          # under the roof, over the tongue: filled
        assert out.sections[k].contains(shapely.Point(0.0, 0.0)), k


def test_bridged_operator_is_a_solid_body_that_prints(p40):
    from ajslice.optimize.candidates import articulated_name
    from ajslice.optimize.lowpoly import lowpoly_rigid
    from ajslice.pipeline import slice_sections
    st = _stack([shapely.union(A_BOX, B_BOX)] * N)
    out, rep = lowpoly_rigid(st, p40, mode="bridge")
    assert rep.op == "lowpoly_rigid" and rep.params["mode"] == "bridge" and rep.params["links_bridged"] == 1
    assert articulated_name([rep], "x") == "Solid body (1 link bridged)"
    assert rep.elements_before["bodies"] == 2 and rep.elements_after["bodies"] == 1
    assert int(slice_sections(out, p40).layer_status_counts().get("fail", 0)) == 0


def test_bridge_keeps_a_design_opening_between_the_parts(p40):
    """Only gaps narrower than the joint gap are bridged: the link pair's see-through opening (its tongue's tip 167 µm
    from the other part's face) stays open — never delete a design element — while the link is joined."""
    from ajslice.optimize.lowpoly import lowpoly_rigid
    from ajslice.optimize.metrics import openings_top
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_link_pair.stl")), p40, target_height_mm=0.5)
    out, rep = lowpoly_rigid(st, p40, mode="bridge")
    amin = 0.25 * p40.line_width_mm ** 2
    assert openings_top(st, amin) == openings_top(out, amin) == 1
    assert rep.elements_before["bodies"] == 2 and rep.elements_after["bodies"] == 1


def test_the_names():
    from ajslice.optimize.candidates import SOLID_BODY_NAME, articulated_name, is_solid_name
    from ajslice.optimize.lowpoly import solid_label
    assert solid_label(5) == "Solid body (5 links bridged)" and solid_label(1) == "Solid body (1 link bridged)"
    assert articulated_name([OpReport(op="lowpoly_rigid")], "x") == SOLID_BODY_NAME == "Solid body (low-poly)"
    assert is_solid_name("Solid body (5 links bridged)") and is_solid_name(SOLID_BODY_NAME)
    assert not is_solid_name("Jointed (5 of 5 links locked)")


# --------------------------------------------------------------------------- #
# both options every time
# --------------------------------------------------------------------------- #
def _link_pair_run(profile, cached: bool = False, **kw):
    # 2026-11-13 (separate, not articulated): the pair of outputs is tested on SYNTH_pin_hinge (the original
    # holds 2 of 2); SYNTH_link_pair's original holds neither part, so it is one design of separate parts
    # 2026-11-14, (a shared cached run): with `cached` the run is read from the test
    # cache when the same mesh, profile and options were stored before (an earlier run of the suite on the same code);
    # a test that patches an operator first always runs it here (cached=False).  `test_v11_core3d.py` makes the same
    # run but computes it itself: it asserts the result's profile IS the object it passed in
    from ajslice.tests.test_v17_t3 import cached_or_fresh
    return cached_or_fresh(trimesh.load(str(SYN / "SYNTH_pin_hinge.stl")), profile, cached, intent="preserve",
                           operators=("lowpoly_rigid", "articulate_chevron"), **kw)


def test_candidates_articulated_gives_exactly_jointed_and_solid_body(p40):
    cands = _link_pair_run(p40, cached=True)                     # (2026-11-14: was `_link_pair_run(p40)`)
    names = [c.name for c in cands]
    # v1.3 (2026-11-06): the Jointed title is "Jointed · …" (≤ 6 words), so the kind is the part before
    # " (" or " · "
    assert len(cands) == 2 and {n.split(" (")[0].split(" · ")[0] for n in names} == {"Jointed", "Solid body"}, \
        (names, cands.notes)
    solid = next(c for c in cands if c.name.startswith("Solid body"))
    assert solid.name == "Solid body (1 link bridged)", solid.name               # bridging first, not the remake
    assert cands.articulated and cands.not_offered == []
    for c in cands:
        assert c.metrics.fail_layers == 0, c.name


def test_candidates_articulated_with_the_solid_chain_failing_still_says_why(p40, monkeypatch):
    """The Solid chain forced to fail: still two entries — the Jointed candidate and a "not offered" Solid body with
    why (`Candidates.not_offered`, and a `skipped` record the app's missing pane reads)."""
    from ajslice.optimize import registry

    def boom(*a, **k):
        raise RuntimeError("forced failure (test)")
    registry.load_all()
    monkeypatch.setitem(registry.OPERATORS, "lowpoly_rigid", boom)
    cands = _link_pair_run(p40)
    # v1.3 (2026-11-06): the Jointed title is "Jointed · …" — the kind is the part before " (" or " · "
    assert [c.name.split(" (")[0].split(" · ")[0] for c in cands] == ["Jointed"], [c.name for c in cands]
    assert len(cands) + len(cands.not_offered) == 2
    e = cands.not_offered[0]
    assert e["output"] == "solid_body" and e["name"] == "Solid body" and "forced failure" in e["why"], e
    assert "the links bridged" in e["why"] and "the low-poly remake" in e["why"]
    assert any(s.get("output") == "solid_body" for s in cands.skipped)
