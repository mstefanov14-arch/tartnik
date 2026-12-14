"""v1.6: angled struts under ceilings (2026-11-10: "we shouldnt have supports in the traditional removed
way, and the ones we do have should make sense to the print (a printed wall, or angled strut to make an overhang
possible for instance.)"; 2026-10-25: "a branching fractal tree would be fine, a suspension bridge would not").

* `optimize.strut_support` holds a ceiling with drop columns, one printed drop wide, at the critical angle or steeper,
  each ending in a cone that opens at the critical angle under the roof — permanent, part of the print.
* Struts stand at least the printed drop + the clearance apart (M1, edge to edge of what prints); every strut drop is
  checked as it prints: no FAIL, no ledge WARN, no ANGLE; the design reopens from its sections (its STL) with no FAIL.
* Struts stand on the substrate or on the part below (a floor), never in a window's see-through tunnel (brief);
  a room stays a room.
* Nothing may lose a 1.5 capability: the chain is tried after every other one and its design
  is offered BESIDE the others (`candidates._pick_keeping_socket`), never in place of one.

Every rule runs at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°, 3.59 µm) (M3) on SYNTHETIC shapes made
here (a cap on a post, a closed room, a cantilever, a slab on two walls) and the SYNTH_v160 fixtures (table, window
wall) — none of the maintainer's samples, no third-party model.  Numbers "(ours)".
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
from pathlib import Path

import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile, Severity
from ajslice.optimize.contracts import SectionStack
from ajslice.optimize.stack import layer_geometry, plain_stack, section_parts, volume_mm3
from ajslice.pipeline import slice_sections

PRESETS = ("300", "300-LFP", "300-NMC")
SYN = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v160"


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _stack(spec, p: ProcessProfile, name: str) -> SectionStack:
    """Sections from [(shape mm, z0 µm, z1 µm)]: heights in µm, so every preset gets the same part."""
    h = p.layer_height_um
    n = int(round(max(z1 for _, _, z1 in spec) / h))
    secs = []
    for k in range(n):
        z = (k + 0.5) * h
        parts = [g for g, z0, z1 in spec if z0 <= z < z1]
        secs.append(shapely.union_all(parts) if parts else shapely.Polygon())
    hm = p.layer_height_mm
    return SectionStack(secs, [(k + 0.5) * hm for k in range(n)], hm, name)


# SYNTHETIC shapes (mm; heights µm)
def pedestal(p):
    """A 360 µm square cap 30 µm thick on a Ø 60 µm post 160 µm tall: a roof open all round (no see-through opening)."""
    return _stack([(Point(0, 0).buffer(0.03, quad_segs=32), 0, 160), (box(-0.18, -0.18, 0.18, 0.18), 160, 190)],
                  p, "PEDESTAL")


def room(p):
    """A closed box: a 30 µm floor, walls 60 µm thick, a 30 µm roof over a 240 µm room."""
    o, i = box(-0.18, -0.18, 0.18, 0.18), box(-0.12, -0.12, 0.12, 0.12)
    return _stack([(o, 0, 30), (o.difference(i), 30, 200), (o, 200, 230)], p, "ROOM")


def cantilever(p):
    """A 60 µm square post 230 µm tall with an arm 60 µm wide reaching 240 µm out of it at the top (30 µm thick)."""
    return _stack([(box(-0.15, -0.03, -0.09, 0.03), 0, 230), (box(-0.15, -0.03, 0.15, 0.03), 200, 230)], p,
                  "CANTILEVER")


def bridge(p):
    """A 400 × 300 µm slab on two walls 60 µm thick and 280 µm apart: seen from the front, a see-through opening that
    reaches the substrate (struts may stand in it, on a grid along the view axes)."""
    w = shapely.union_all([box(-0.2, -0.15, -0.14, 0.15), box(0.14, -0.15, 0.2, 0.15)])
    return _stack([(w, 0, 180), (box(-0.2, -0.15, 0.2, 0.15), 180, 210)], p, "BRIDGE")


SHAPES = {"pedestal": pedestal, "room": room, "cantilever": cantilever, "bridge": bridge}


def _fails(res) -> list:
    return sorted({f.k for f in res.plan.flags if f.severity == Severity.FAIL})


_RUNS: dict = {}


def _run(name: str, preset: str):
    """(profile, original, strut design, its report, its slice) — once per shape and preset."""
    key = (name, preset)
    if key not in _RUNS:
        from ajslice.optimize.strut_support import strut_support
        p = _prof(preset)
        st = SHAPES[name](p)
        new, rep = strut_support(st, p)
        _RUNS[key] = (p, st, new, rep, slice_sections(new, p))
    return _RUNS[key]


# --------------------------------------------------------------------------- #
# registration
# --------------------------------------------------------------------------- #
def test_the_operator_is_registered_beside_widen_below():
    from ajslice.assumptions import find
    from ajslice.optimize import registry
    from ajslice.optimize.contracts import OPERATOR_NAMES, check_operator
    st = registry.load_all()
    assert st["strut_support"] == "ok", st
    assert "strut_support" in registry.EXTRA_OPERATOR_NAMES and "strut_support" not in OPERATOR_NAMES
    assert check_operator(registry.get("strut_support")) == []
    assert registry.get("widen_below") is not None                 # G1 is still there
    for name in ("CEILING_MIN_DROPS", "STRUT_STEP_FACTOR", "CONE_STEP_FACTOR", "TIP_COVER_FACTOR", "CONE_MAX_FACTOR",
                 "LEAN_MIN_SAVING", "CHANNEL_STEP_SHARE"):
        a = find(name, "ajslice.optimize.strut_support")
        assert a is not None and a.value() is not None and "[ASSUMED]" in a.source, name


@pytest.mark.parametrize("preset", PRESETS)
def test_the_strut_geometry_follows_the_drop_model_and_the_preset(preset):
    """The pitch is the printed drop (M1) + the clearance, edge to edge; the strut leans steeper than the critical
    angle; the cone grows under one allowed step a layer — all from the preset, none a constant (ours)."""
    from ajslice.model import printed_arc_radius_for
    from ajslice.optimize.strut_support import strut_geometry
    p = _prof(preset)
    g = strut_geometry(p)
    r_p = printed_arc_radius_for(p, p.droplet_mm / 2.0)
    assert g["r_p"] == pytest.approx(r_p) and 2 * g["r_p"] == pytest.approx(p.line_width_mm)
    assert g["pitch"] == pytest.approx(2 * r_p + p.clearance_mm)
    assert g["strut_deg"] > p.critical_angle_deg
    assert g["cone_step"] < p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


# --------------------------------------------------------------------------- #
# the roof held, as it prints
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_a_roof_on_struts_prints_with_no_fail_and_no_ledge(preset, name):
    from ajslice.optimize.repair import fail_layers, ledge_layers
    p, st, new, rep, res = _run(name, preset)
    assert _fails(slice_sections(st, p)), "the shape must need a support (it is the test)"
    assert rep.params["struts"] >= 1 and rep.summary.startswith("Held the roof with"), rep.summary
    assert fail_layers(res) == [], [(f.k, f.code, f.message[:90]) for f in res.plan.flags
                                    if f.severity == Severity.FAIL][:4]
    assert ledge_layers(res) == []                                   # no ledge WARN (D5)
    # every strut passes ANGLE as it prints: no column leans below the critical angle
    assert not any(f.code == "ANGLE" for f in res.plan.flags)
    assert all(c.min_lean_deg >= p.critical_angle_deg - 1e-9 for c in res.plan.columns)
    # everything added is part of the design: sections only (the STL carries them), nothing taken away
    assert not new.pillars
    for k in range(st.n_layers):
        a, b = layer_geometry(st, k), layer_geometry(new, k)
        assert a.difference(b).area < 1e-12, k


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_the_design_reopens_from_its_sections_with_no_fail(preset, name):
    """D4 / the offer gate: the design as its STL reopens (plain sections, no hint) slices with 0 FAIL."""
    from ajslice.optimize.repair import fail_layers
    p, _st, new, _rep, _res = _run(name, preset)
    flat = plain_stack(new, p)
    flat.meta.pop("no_strut", None)
    assert fail_layers(slice_sections(flat, p)) == []


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", ["pedestal", "bridge", "room"])
def test_struts_stand_a_printed_drop_plus_the_clearance_apart(preset, name):
    """On every layer, the strut drops (added parts no wider than one printed drop) are at least the pitch apart,
    centre to centre: their printed edges at least the clearance apart (ours)."""
    from ajslice.optimize.strut_support import strut_geometry
    p, st, new, _rep, _res = _run(name, preset)
    g = strut_geometry(p, st)
    for k in range(st.n_layers):
        add = layer_geometry(new, k).difference(layer_geometry(st, k).buffer(1e-6))
        drops = [q.centroid for q in section_parts(add) if q.area > 1e-10 and
                 2.0 * math.sqrt(q.area / math.pi) <= 2 * g["r_p"] * 1.02 and q.area > 0.8 * math.pi * g["r_p"] ** 2]
        for i in range(len(drops)):
            for j in range(i + 1, len(drops)):
                assert drops[i].distance(drops[j]) >= g["pitch"] * (1.0 - 1e-6), (k, drops[i], drops[j])


@pytest.mark.parametrize("preset", PRESETS)
def test_the_cone_opens_at_the_critical_angle_and_never_juts(preset):
    """Every layer of what is added lies within one allowed step of the layer below as designed (the cones widen at
    most one step a layer going up; the struts move less than one step a layer)."""
    p, st, new, _rep, _res = _run("pedestal", preset)
    d = p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))
    for k in range(1, st.n_layers):
        add = layer_geometry(new, k).difference(layer_geometry(st, k).buffer(1e-6))
        if add.is_empty:
            continue
        held = layer_geometry(new, k - 1).buffer(d * 1.001, quad_segs=16)
        assert add.difference(held).area < 1e-10, (k, add.difference(held).area * 1e6)


#: (ours, measured 2026-11-11) the share of the closed room's volume the struts and cones take: 0.34 at 300 (40°),
#: 0.54 at 300-LFP (55°), 0.82 at 300-NMC (69.1°: a cone that opens at 69° is 2.6 × as tall as it is wide, and the
#: room is 170 µm tall); the room's floor stays 91 / 91 / 48 % open
ROOM_FILLED_MAX = {"300": 0.40, "300-LFP": 0.60, "300-NMC": 0.88}


@pytest.mark.parametrize("preset", PRESETS)
def test_struts_stand_on_the_floor_of_a_room_and_the_room_stays_a_room(preset):
    """Brief: in a room, struts stand on the room's own floor (at 300-NMC the cones are taller than the room
    and stand on the floor themselves); the room is never filled — open space stays all the way up to the cones."""
    p, st, new, rep, _res = _run("room", preset)
    assert rep.params["struts"] >= 1
    inner = box(-0.12, -0.12, 0.12, 0.12)
    v_room = v_add = 0.0
    floor_open = None
    for k in range(st.n_layers):
        z = (k + 0.5) * p.layer_height_um
        if 30 < z < 200:
            a = layer_geometry(new, k).intersection(inner).area
            v_room += inner.area
            v_add += a
            if floor_open is None:
                floor_open = 1.0 - a / inner.area
            assert a < inner.area * (1.0 - 1e-6) or z > 200 - 3 * p.layer_height_um, k   # never closed below the roof
    assert v_add < ROOM_FILLED_MAX[preset] * v_room, v_add / v_room
    assert floor_open > 0.45, floor_open
    # nothing stands outside the room: every strut is on its floor (the cones' foot inside the floor at 300-NMC)
    for k in range(st.n_layers):
        z = (k + 0.5) * p.layer_height_um
        if z < 30:
            assert layer_geometry(new, k).equals(layer_geometry(st, k)) or \
                layer_geometry(new, k).difference(layer_geometry(st, k)).area < 1e-12


# --------------------------------------------------------------------------- #
# the fixtures: a window stays open; the table's underside stays open
# --------------------------------------------------------------------------- #
def _fixture_stack(name: str, height_um: float, p):
    import trimesh
    from ajslice.optimize.stack import stack_from_mesh
    m = trimesh.load(SYN / f"SYNTH_v160_{name}.stl", force="mesh")
    return stack_from_mesh(m, p, target_height_mm=height_um / 1000.0)


@pytest.mark.parametrize("preset", PRESETS)
def test_no_strut_or_cone_enters_a_window(preset):
    """Brief: "never through a window" — nothing is added in the window wall's see-through tunnel."""
    from ajslice.optimize.strut_support import openings_split, strut_support
    p = _prof(preset)
    st = _fixture_stack("window_wall", 300.0, p)
    windows, _ground = openings_split(st, p)
    assert any(w is not None for w in windows)                      # the window is found
    new, _rep = strut_support(st, p)
    for k in range(st.n_layers):
        if windows[k] is None:
            continue
        add = layer_geometry(new, k).difference(layer_geometry(st, k))
        assert add.intersection(windows[k]).area < 1e-12, k


_TABLE: dict = {}


def _table(preset: str):
    if preset not in _TABLE:
        from ajslice.optimize.strut_support import strut_support
        p = _prof(preset)
        st = _fixture_stack("table", 300.0, p)
        new, rep = strut_support(st, p)
        _TABLE[preset] = (p, st, new, rep, slice_sections(new, p))
    return _TABLE[preset]


@pytest.mark.parametrize("preset", PRESETS)
def test_the_table_on_struts_prints_and_reopens_with_no_fail(preset):
    """SYNTH_v160_table at 300 µm: 0 FAIL, no ledge WARN, every strut steeper than the critical angle, and the STL
    reopens with 0 FAIL — at every preset."""
    from ajslice.optimize.repair import fail_layers, ledge_layers
    p, st, new, rep, res = _table(preset)
    assert rep.params["struts"] >= 4, rep.summary
    assert fail_layers(res) == [] and ledge_layers(res) == []
    assert all(c.min_lean_deg >= p.critical_angle_deg - 1e-9 for c in res.plan.columns)
    assert fail_layers(slice_sections(plain_stack(new, p), p)) == []


#: (ours, 2026-11-11) the share of the table's front / side opening left open in the strut design (the offer gate's
#: judge, design / print): 300 (40°) keeps it; at 300-LFP (55°) and 300-NMC (69.1°) the cones that open at the
#: angle fill its upper half (20.5 % open at 55°, under KEEP_SHARE 25 %), so the gate does not offer the design there
#: — the hollow supports are offered as before
TABLE_KEPT = {"300": True, "300-LFP": False, "300-NMC": False}


@pytest.mark.parametrize("preset", PRESETS)
def test_the_tables_underside_is_judged_as_the_offer_gate_judges_it(preset):
    """The table's underside is a see-through opening from the front and the side; the strut design keeps it at 40°
    (the struts stand behind each other on the grid lines).  Where the cones close it the offer gate refuses the
    design (`elements.judge` "lost"), so a design that closes an opening is never offered (ours)."""
    from ajslice.optimize import elements as EL
    p, st, new, _rep, res = _table(preset)
    els = [e for e in EL.find_elements(st, p) if e.kind in ("front", "side")]
    assert {e.kind for e in els} == {"front", "side"}
    EL.with_print_shares(els, slice_sections(st, p), p)
    judged = EL.judge(els, new, res, p, height_um=st.n_layers * p.layer_height_um)
    kept = all(j["status"] != "lost" for j in judged)
    assert kept == TABLE_KEPT[preset], [(j["kind"], j["status"], j["text"]) for j in judged]
    if kept:
        assert all(EL.open_share(e, EL.design_views(new)) >= EL.KEEP_SHARE for e in els)


# --------------------------------------------------------------------------- #
# the optimizer: offered beside the others, never in place of one
# --------------------------------------------------------------------------- #
def test_the_optimizer_offers_the_struts_beside_what_it_offered_before():
    """The table at preset 300: the designs 1.5 and the first 1.6 build offered (the hollow supports) are still offered, and the
    strut design is offered beside them with 0 FAIL, its openings kept and its STL reopening with no new FAIL."""
    import trimesh
    from ajslice.optimize.candidates import STRUT_CHAIN, is_strut_design, optimize
    p = _prof("300")
    m = trimesh.load(SYN / "SYNTH_v160_table.stl", force="mesh")
    out = optimize(m, p, intent="preserve", target_height_mm=0.3)
    names = [c.name for c in out]
    others = [c for c in out if not is_strut_design(c)]
    struts = [c for c in out if is_strut_design(c)]
    assert len(others) >= 2 and all("support" in c.name.lower() for c in others), names     # 1.5's offer (ours)
    assert len(struts) == 1, (names, out.notes)
    c = struts[0]
    assert c.name in ("Upright struts", "Angled struts"), c.name
    assert c.metrics.fail_layers == 0
    assert (c.stack.meta.get("stl_gate") or {}).get("layers") == []
    assert not any(j["status"] == "lost" for j in (c.stack.meta.get("elements_judged") or []))
    assert not any(STRUT_CHAIN in n and "not offered" in n for n in out.notes), out.notes


def test_a_strut_design_never_takes_an_earlier_designs_place():
    """`_pick_keeping_socket`: the others are picked from the rest exactly as before (same set, same order) and the
    strut design goes in at its rank beside them."""
    from types import SimpleNamespace

    from ajslice.optimize import candidates as C

    def cand(name, viou, strut=False):
        meta = {C.STRUT_META: {"struts": 3}} if strut else {}
        m = SimpleNamespace(volume_iou=viou, silhouette_iou={"top": viou, "front": viou, "side": viou},
                            print_time_s=1.0, fail_layers=0, elements={})
        return SimpleNamespace(name=name, intent="preserve", ops=[], metrics=m,
                               stack=SimpleNamespace(meta=meta, n_layers=10))
    a, b, c, d = cand("a", 0.9), cand("b", 0.8), cand("c", 0.7), cand("d", 0.6)
    s_best = cand("struts", 0.95, strut=True)
    before = C._pick_keeping_socket(sorted([a, b, c, d], key=C._rank_key), 3)
    after = C._pick_keeping_socket(sorted([a, b, c, d, s_best], key=C._rank_key), 3)
    assert [x.name for x in before] == ["a", "b", "c"]
    assert [x.name for x in after] == ["struts", "a", "b", "c"]
    s_low = cand("struts", 0.5, strut=True)
    after = C._pick_keeping_socket(sorted([a, b, c, d, s_low], key=C._rank_key), 3)
    assert [x.name for x in after] == ["a", "b", "c", "struts"]
