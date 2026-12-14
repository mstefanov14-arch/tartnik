"""1.8 (package F3, D-170; triage item 5; RULES B-6; `docs/v1.8/CEILINGS.md`): a ceiling over open space is told
apart from the flat ceiling of a sealed hollow — as a fact on the SUPPORT flag (``ajslice_ceiling``: "open" /
"sealed"; ``ajslice_bridge``: "hole" / "between" / "around") and in its plain words — and no verdict changes.

SYNTHETIC shapes built here as section stacks (nothing is read from a file), at preset 300 (Mike's values: 30 µm
droplet, 2 µm layer, 40°) and at preset 300-LFP: a tabletop on two walls (open at both ends), the same closed at one
end, the sealed cavity with a flat roof, a hole through the block with a flat top (seen in the yz plane), a bridge
between two towers, an arch that closes within the angle (no FAIL: F1), a cup roofed over half its mouth, a sealed
ring cavity round a post, and the vault that closes 1.5 δ a layer (a shallow sealed ceiling)."""
from __future__ import annotations

import pytest
import shapely
from shapely.geometry import box

from ajslice.optimize.contracts import SectionStack
from ajslice.optimize.repair import fails_of
from ajslice.pipeline import slice_sections
from ajslice.rules import morph as M
from ajslice.slicer import support as SUP

from .test_v18_closings import PRESETS, cavity, profile, yz_hole

B6 = "turn the model (upside down, say; Tartnik never turns it by itself), make it solid, or it is unprintable"


def stack(secs, p, name) -> SectionStack:
    dz = p.layer_height_mm
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * dz for k in range(len(secs))], layer_height_mm=dz,
                        name=name)


def table(p, closed_end: bool = False) -> SectionStack:
    """The triage's tabletop: two 60 µm walls 120 µm apart, 50 layers, then a slab over both (10 layers); closed at
    one end by a third wall."""
    legs = box(0, 0, 0.06, 0.3).union(box(0.18, 0, 0.24, 0.3))
    if closed_end:
        legs = legs.union(box(0, 0.24, 0.24, 0.3))
    return stack([legs] * 50 + [box(0, 0, 0.24, 0.3)] * 10, p, "SYNTH_table" + ("_closed_end" if closed_end else ""))


def towers(p) -> SectionStack:
    """Two 80 µm towers 120 µm apart, 40 layers, then a deck over both (10 layers)."""
    t = box(0, 0, 0.08, 0.08).union(box(0.2, 0, 0.28, 0.08))
    return stack([t] * 40 + [box(0, 0, 0.28, 0.08)] * 10, p, "SYNTH_towers")


def half_roofed_cup(p) -> SectionStack:
    """A 300 µm cup (60 µm walls, a 20-layer floor), roofed over half its mouth on layer 60, open above the rest: the
    space under the half roof is a hole of the layer below, and it reaches the outside through the open half."""
    outer = box(0, 0, 0.3, 0.3)
    cup = outer.difference(box(0.06, 0.06, 0.24, 0.24))
    roofed = outer.difference(box(0.15, 0.06, 0.24, 0.24))
    return stack([outer] * 20 + [cup] * 40 + [roofed] * 10, p, "SYNTH_half_roofed_cup")


def ring_cavity(p) -> SectionStack:
    """A 300 µm block with a sealed ring cavity round an 80 µm post standing on the floor, a flat roof on layer 60."""
    outer = box(0, 0, 0.3, 0.3)
    ring = outer.difference(box(0.06, 0.06, 0.24, 0.24)).union(box(0.11, 0.11, 0.19, 0.19))
    return stack([outer] * 20 + [ring] * 40 + [outer] * 10, p, "SYNTH_ring_cavity")


#: name → (developer, the ceiling the rule names, the FAIL layer of the ceiling — None: no SUPPORT FAIL)
SHAPES = {
    "table": (table, "open", 50),
    "table_closed_end": (lambda p: table(p, True), "open", 50),
    "sealed_flat": (lambda p: cavity("flat", p), "sealed", 70),
    "through_flat_top": (lambda p: yz_hole("square", p), "open", 80),
    "towers": (towers, "open", 40),
    "through_arch": (lambda p: yz_hole("diamond", p), None, None),
    "half_roofed_cup": (half_roofed_cup, "open", 60),
    "ring_cavity": (ring_cavity, "sealed", 60),
}

_CACHE: dict = {}


def run(preset: str, name: str, ceilings: bool = True):
    key = (preset, name, ceilings)
    if key not in _CACHE:
        p = profile(preset)
        st = SHAPES[name][0](p) if name in SHAPES else cavity("vault", p, 1.5)
        if ceilings:
            _CACHE[key] = slice_sections(st, p)
        else:                                  # the check without F3's pass: the flags as they were at the base
            mp = pytest.MonkeyPatch()
            mp.setattr(SUP, "_ceilings", lambda *a, **k: None)
            try:
                _CACHE[key] = slice_sections(st, p)
            finally:
                mp.undo()
    return _CACHE[key]


def support_fails(res) -> list:
    return [f for f in res.plan.flags if f.code == "SUPPORT" and f.severity.value == "fail"]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_the_ceiling_is_named_as_a_fact(preset, name):
    _, want, k = SHAPES[name]
    res = run(preset, name)
    f = support_fails(res)
    if want is None:
        assert not f, [x.message for x in f]
        return
    at = [x for x in f if x.k == k]
    assert at, ([x.k for x in f], k)
    assert {getattr(x, "ajslice_ceiling", None) for x in at} == {want}
    for x in at:
        if want == "open":
            assert "a ceiling over open space (the space under it reaches the outside of the part)" in x.message
            assert B6 in x.message and "it gets no support built under it" in x.message
            assert "it needs a support built into the part" not in x.message
        else:
            assert "this is the ceiling of a sealed hollow (closed on every side)" in x.message
            assert "with a pointed top like that the hollow is kept" in x.message
            assert "a ceiling over open space" not in x.message


@pytest.mark.parametrize("preset", PRESETS)
def test_the_bridge_fact_says_how_it_is_held(preset):
    """F1's "between" (two parts), "hole" (in a hole of the layer below), and F3's "around" (one part holding it on
    more than one side: the U of the tabletop closed at one end)."""
    def bridges(name):
        _, _, k = SHAPES[name]
        return {getattr(x, "ajslice_bridge", None) for x in support_fails(run(preset, name)) if x.k == k}
    assert bridges("table") == {"between"}
    assert bridges("towers") == {"between"}
    assert bridges("through_flat_top") == {"between"}
    assert bridges("table_closed_end") == {"around"}
    assert bridges("sealed_flat") == {"hole"}
    assert bridges("half_roofed_cup") == {"hole"}
    assert bridges("ring_cavity") == {"hole"}           # in the outer wall's hole (F1's test comes first), post or not


@pytest.mark.parametrize("preset", PRESETS)
def test_the_sealed_roof_keeps_f1s_words(preset):
    m = [x for x in support_fails(run(preset, "sealed_flat")) if x.k == 70][0].message
    assert "a flat overhang: a bridge over open space in a hole of layer 69" in m
    assert "it needs a support built into the part or a geometry change" in m
    assert "a ceiling may close in only at the critical angle" in m


@pytest.mark.parametrize("preset", PRESETS)
def test_a_shallow_sealed_ceiling_says_a_pointed_top_is_kept(preset):
    """The vault closing 1.5 δ a layer: angled FAILs in a hole of the layer below, sealed — the words add that a top
    within the angle keeps the hollow."""
    f = [x for x in support_fails(run(preset, "vault_1.5")) if getattr(x, "ajslice_ceiling", None)]
    assert f and {x.ajslice_ceiling for x in f} == {"sealed"}
    assert all("an angled build below the critical angle" in x.message for x in f)
    assert all("a top that closes in within the critical angle" in x.message for x in f)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES) + ["vault_1.5"])
def test_no_verdict_changes(preset, name):
    """Severity, layer, spot, place and ids of every flag, every layer's status: as without F3's pass; a message
    differs only on a flag that carries the ceiling fact."""
    a, b = run(preset, name, ceilings=False), run(preset, name)
    assert [L.severity for L in a.layer_status()] == [L.severity for L in b.layer_status()]
    assert len(a.plan.flags) == len(b.plan.flags)
    for x, y in zip(a.plan.flags, b.plan.flags):
        assert (x.severity, x.code, x.k, x.xy_mm, x.feature_id, x.feature_ids) == \
            (y.severity, y.code, y.k, y.xy_mm, y.feature_id, y.feature_ids)
        assert x.message == y.message or getattr(y, "ajslice_ceiling", None) is not None
        assert getattr(x, "ajslice_ceiling", None) is None
    ra, rb = a.support, b.support
    assert sorted(ra.layers) == sorted(rb.layers)
    for k in ra.layers:
        assert ra.layers[k].spot_kind == rb.layers[k].spot_kind
        assert ra.layers[k].spot_severity == rb.layers[k].spot_severity
        assert [s.protrusion_um for s in ra.layers[k].spots] == [s.protrusion_um for s in rb.layers[k].spots]


@pytest.mark.parametrize("preset", PRESETS)
def test_the_readers_get_the_fact(preset):
    """The optimizer's list of FAILs (`repair.fails_of`) and the layer's explanation read the fact, not the words."""
    res = run(preset, "table")
    f = [x for x in fails_of(res) if x.code == "SUPPORT" and x.k == 50]
    assert f and {x.ceiling for x in f} == {"open"} and {x.kind for x in f} == {"flat"}
    t = res.explain_layer(50).text
    assert "It is a ceiling over open space" in t and B6 in t
    res = run(preset, "sealed_flat")
    assert {x.ceiling for x in fails_of(res) if x.code == "SUPPORT" and x.k == 70} == {"sealed"}
    assert "the ceiling of a sealed hollow" in res.explain_layer(70).text


@pytest.mark.parametrize("preset", PRESETS)
def test_the_island_graph_agrees(preset):
    """Independent of the code under test (the rule module and shapely): the tabletop's slab is a *merge* over the
    outside of the layer below; the sealed roof is one island on one island, over a hole closed below (the floor) and
    above (the roof)."""
    p = profile(preset)
    R = M.rules_from_profile(p, 1)
    st = table(p)
    g = M.island_graph(st.sections, R.step, quad_segs=8, area_eps=1e-14)
    assert (50, 0) in g.of("merge")
    filled = shapely.Polygon(st.sections[49].geoms[0].exterior).union(
        shapely.Polygon(st.sections[49].geoms[1].exterior))
    assert st.sections[50].difference(filled).area > 0.01          # the slab reaches over the outside of layer 49
    st = cavity("flat", p)
    g = M.island_graph(st.sections, R.step, quad_segs=8, area_eps=1e-14)
    assert len(g.below[(70, 0)]) == 1 and (70, 0) not in g.of("merge")
    hole = shapely.Polygon(st.sections[69].interiors[0])
    assert all(shapely.Polygon(st.sections[j].interiors[0]).equals(hole) for j in range(20, 70))
    assert hole.within(st.sections[19]) and hole.within(st.sections[70])


def test_the_voids_walk_up_and_down():
    """`_Voids` on bare stacks: a hollow closed by the substrate is sealed; one open at its top layer, or reaching the
    outside of a layer above or below, is open."""
    ring = box(0, 0, 1, 1).difference(box(0.3, 0.3, 0.7, 0.7))
    roof = box(0, 0, 1, 1)
    spot = box(0.4, 0.4, 0.6, 0.6)
    assert SUP._Voids({0: [ring], 1: [ring], 2: [roof]}).reaches_outside(2, spot) is False     # on the substrate
    assert SUP._Voids({0: [ring], 1: [ring], 2: [roof], 3: [ring]}).reaches_outside(2, spot) is False
    assert SUP._Voids({0: [roof], 1: [ring], 2: [ring]}).reaches_outside(2, spot) is True       # top layer: sky
    window = box(0, 0, 1, 1).difference(box(0.3, 0.3, 1.1, 0.7))                                # a side opening
    assert SUP._Voids({0: [roof], 1: [window], 2: [ring], 3: [roof]}).reaches_outside(3, spot) is True
    assert SUP._Voids({0: [roof], 1: [ring], 2: [roof]}).reaches_outside(2, box(2, 2, 3, 3)) is True
    assert SUP._Voids({0: [roof], 1: [roof], 2: [roof]}).reaches_outside(2, spot) is None       # nothing under it
