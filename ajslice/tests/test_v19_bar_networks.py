"""1.9 (rows D1d, D1b, D1g): thin-bar networks — recognised (`optimize.networks.find_bar_network`), and their three
designs: the bars thickened to one trace (D1d), the solid shape they outline when thickening merges too much of the
pattern (D1b), a coarser pattern when it keeps more of the look (D1g).  Every model here is SYNTHETIC, made in the test:
a lattice skin (a cylinder whose wall is a diamond lattice of thin round bars) and a small Voronoi (the edges of a
spherical Voronoi diagram of 30 seeds as thin round bars), plus models that are not networks.  Every check runs at
presets 300 and 300-LFP.  The optimizer run on the Voronoi ball (`test_the_optimizer_*`) is slow."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import os
import types
from pathlib import Path

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point

from ajslice.model import ProcessProfile
from ajslice.optimize import networks as NW
from ajslice.optimize.contracts import OpReport, SectionStack
from ajslice.optimize.stack import EMPTY, as_section, section_parts

PRESETS = [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300LFP")]
LAYER_MM = 0.004                                       # (the test models' own layers: 4 µm, to keep the tests short)
BAR_R_MM = 0.005                                       # round bars 10 µm thick: a third of the 30 µm min trace


def _prof(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


# --------------------------------------------------------------------------- #
# SYNTHETIC models, cut into layers here
# --------------------------------------------------------------------------- #
def bars_stack(segments, r_mm: float, height_mm: float, layer_mm: float = LAYER_MM,
               name: str = "SYNTH_bars") -> SectionStack:
    """Round bars (3-D segments of radius r) cut into layers: on each layer, the part of every bar's axis inside the
    layer's slab, grown by r (a horizontal bar: its axis grown by the half-chord at that height)."""
    n = int(round(height_mm / layer_mm))
    seg = [(np.array(a, float), np.array(b, float)) for a, b in segments]
    secs = []
    for k in range(n):
        z = (k + 0.5) * layer_mm
        z0, z1 = z - 0.5 * layer_mm, z + 0.5 * layer_mm
        geoms = []
        for a, b in seg:
            lo, hi = (a, b) if a[2] <= b[2] else (b, a)
            if hi[2] < z0 - r_mm or lo[2] > z1 + r_mm:
                continue
            dz = hi[2] - lo[2]
            if dz < 1e-12:
                if abs(lo[2] - z) <= r_mm:
                    w = math.sqrt(max(0.0, r_mm * r_mm - (lo[2] - z) ** 2))
                    geoms.append(LineString([lo[:2], hi[:2]]).buffer(w, quad_segs=4))
                continue
            t0, t1 = max(0.0, (z0 - lo[2]) / dz), min(1.0, (z1 - lo[2]) / dz)
            if t0 > t1:                                # only the bar's round end reaches the layer
                p = lo if z1 < lo[2] else hi
                d = abs(p[2] - z)
                if d <= r_mm:
                    geoms.append(Point(p[:2]).buffer(math.sqrt(r_mm * r_mm - d * d), quad_segs=4))
                continue
            p0, p1 = lo + t0 * (hi - lo), lo + t1 * (hi - lo)
            g = LineString([p0[:2], p1[:2]]) if np.linalg.norm(p1[:2] - p0[:2]) > 1e-9 else Point(p0[:2])
            geoms.append(g.buffer(r_mm, quad_segs=4))
        secs.append(as_section(shapely.union_all(geoms)) if geoms else EMPTY)
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * layer_mm for k in range(n)], layer_height_mm=layer_mm,
                        name=name)


def lattice_skin(radius: float = 0.15, height: float = 0.4, n_around: int = 12, rows: int = 8,
                 rings: bool = True) -> list:
    """A cylinder's wall as a diamond lattice: bars leaning both ways between nodes, a ring at the foot and the top."""
    segs = []
    dz = height / rows
    for j in range(rows):
        for i in range(n_around):
            a0 = 2 * math.pi * (i + 0.5 * (j % 2)) / n_around
            for s in (-1, 1):
                a1 = a0 + s * math.pi / n_around
                segs.append(((radius * math.cos(a0), radius * math.sin(a0), j * dz),
                             (radius * math.cos(a1), radius * math.sin(a1), (j + 1) * dz)))
    if rings:
        for zz in (BAR_R_MM, height - BAR_R_MM):
            for i in range(2 * n_around):
                a0, a1 = 2 * math.pi * i / (2 * n_around), 2 * math.pi * (i + 1) / (2 * n_around)
                segs.append(((radius * math.cos(a0), radius * math.sin(a0), zz),
                             (radius * math.cos(a1), radius * math.sin(a1), zz)))
    return segs


def voronoi_ball(radius: float = 0.25, n_seeds: int = 30, seed: int = 7) -> tuple[list, int]:
    """The edges of the spherical Voronoi diagram of `n_seeds` points (fixed seed) as bars on a ball standing on the
    plate; and the loops it has by construction (edges − vertices + 1)."""
    from scipy.spatial import SphericalVoronoi
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n_seeds, 3))
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    sv = SphericalVoronoi(pts, radius=1.0)
    sv.sort_vertices_of_regions()
    edges = set()
    for reg in sv.regions:
        for a, b in zip(reg, reg[1:] + reg[:1]):
            edges.add((min(a, b), max(a, b)))
    v = sv.vertices * radius + np.array([0.0, 0.0, radius])
    return [(v[a], v[b]) for a, b in sorted(edges)], len(edges) - len(sv.vertices) + 1


_CACHE: dict = {}


def skin_stack() -> SectionStack:
    if "skin" not in _CACHE:
        _CACHE["skin"] = bars_stack(lattice_skin(), BAR_R_MM, 0.4, name="SYNTH_lattice_skin")
    return _CACHE["skin"]


def ball_stack() -> tuple[SectionStack, int]:
    if "ball" not in _CACHE:
        segs, loops = voronoi_ball()
        _CACHE["ball"] = (bars_stack(segs, BAR_R_MM, 0.5, name="SYNTH_voronoi_ball"), loops)
    return _CACHE["ball"]


def portholed_vessel(radius: float = 0.15, wall: float = 0.015, height: float = 0.4, rows: int = 3, per_row: int = 8,
                     hole_r: float = 0.025, layer_mm: float = LAYER_MM) -> SectionStack:
    """A thin-walled cylinder (a vase, a hull: walls thinner than one trace) with `rows` × `per_row` round portholes
    through its wall and a floor: every part is thin, it has as many through-loops as portholes — and it is walls, not
    bars."""
    n = int(round(height / layer_mm))
    ring = Point(0, 0).buffer(radius, quad_segs=16).difference(Point(0, 0).buffer(radius - wall, quad_segs=16))
    floor = Point(0, 0).buffer(radius, quad_segs=16)
    secs = []
    for k in range(n):
        z = (k + 0.5) * layer_mm
        if z < 2 * wall:
            secs.append(as_section(floor))
            continue
        cuts = []
        for r in range(rows):
            zc = height * (r + 1) / (rows + 1)
            if abs(z - zc) >= hole_r:
                continue
            half = math.sqrt(hole_r * hole_r - (z - zc) ** 2)
            for i in range(per_row):
                a = 2 * math.pi * (i + 0.5 * (r % 2)) / per_row
                strip = shapely.box(radius - 2 * wall, -half, radius + wall, half)
                cuts.append(shapely.affinity.rotate(strip, a, origin=(0, 0), use_radians=True))
        secs.append(as_section(ring.difference(shapely.union_all(cuts)) if cuts else ring))
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * layer_mm for k in range(n)], layer_height_mm=layer_mm,
                        name="SYNTH_portholed_vessel")


def prism(poly, height_mm: float = 0.2, layer_mm: float = LAYER_MM, name: str = "SYNTH_prism") -> SectionStack:
    n = int(round(height_mm / layer_mm))
    return SectionStack(sections=[as_section(poly)] * n, z_mm=[(k + 0.5) * layer_mm for k in range(n)],
                        layer_height_mm=layer_mm, name=name)


# --------------------------------------------------------------------------- #
# recognised
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_a_lattice_skin_and_a_voronoi_ball_are_recognised(preset):
    p = _prof(preset)
    st, built = ball_stack()
    for stack, lo, hi in ((skin_stack(), 20, 10 ** 6), (st, built - 2, built + 2)):
        net = NW.find_bar_network(stack, p)
        assert net.found, net.why
        assert lo <= net.loops <= hi, (stack.name, net.loops, net.counts)
        assert net.bodies == 1 and net.bar_share >= NW.NETWORK_MIN_BAR_SHARE and net.thin_share >= net.bar_share
        assert abs(net.bar_um[1] - 2 * BAR_R_MM * 1000) <= 1.5, net.bar_um           # the bars' own 10 µm
        h = stack.n_layers * stack.layer_height_mm * 1000.0
        assert net.height_um == pytest.approx(h, abs=0.1)
        assert net.height_trace_um == pytest.approx(h * p.min_trace_um / net.bar_um[1], abs=1.0)
        assert net.height_line_um == pytest.approx(h * p.line_width_mm * 1000 / net.bar_um[1], abs=1.0)
        line = NW.network_line(net)
        assert line.startswith("Bar network:") and len(line) <= 100 and f"{net.loops:,} through-loops" in line
        d = net.as_dict()
        assert d["found"] and d["line"] == line and d["loops_shown"] == net.loops
    assert "through-loops" in NW.network_tip(net) and "widest circle" in NW.network_tip(net)


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_models_that_are_not_networks(preset):
    p = _prof(preset)
    block = prism(shapely.box(0, 0, 0.3, 0.3))
    holes = [Point(0.03 + 0.04 * i, 0.03 + 0.04 * j).buffer(0.012) for i in range(7) for j in range(7)]
    plate = prism(shapely.box(0, 0, 0.3, 0.3).difference(shapely.union_all(holes)), 0.05)     # a coaster's holes
    ring = prism(Point(0, 0).buffer(0.1).difference(Point(0, 0).buffer(0.09)))
    posts = prism(shapely.union_all([Point(0.05 * i, 0.05 * j).buffer(0.004) for i in range(6) for j in range(6)]))
    thick = bars_stack(lattice_skin(), 0.025, 0.4)                                # the same lattice, 50 µm bars
    # 2026-12-13 (1.9): thin walls with openings are walls, not bars — a vessel 15 µm thick with 24 portholes
    vessel = portholed_vessel()
    for st, word in ((block, "through-loop"), (plate, "trace wide"), (ring, "through-loop"), (posts, "bodies"),
                     (thick, "trace wide"), (vessel, "walls, not bars")):
        net = NW.find_bar_network(st, p)
        assert not net.found, (st.name, net)
        assert word in net.why, (word, net.why)
        assert NW.network_line(net).startswith("No bar network:")
    assert NW.find_bar_network(plate, p).loops == 49                                # each hole runs through: a loop
    net = NW.find_bar_network(vessel, p)
    assert net.loops >= NW.NETWORK_MIN_LOOPS and net.bodies == 1                  # enough loops, one body …
    assert net.thin_share >= NW.NETWORK_MIN_BAR_SHARE > net.bar_share             # … mostly thin, little of it bars
    assert "Section area in bars" in NW.network_tip(net)


def test_the_mesh_own_loop_count_is_reported():
    import trimesh
    torus = trimesh.creation.torus(major_radius=1.0, minor_radius=0.3)
    assert NW.mesh_genus(torus) == 1
    assert NW.mesh_genus(trimesh.creation.box()) == 0
    open_box = trimesh.creation.box()
    open_box.update_faces(np.arange(len(open_box.faces)) > 1)                       # two faces gone: not watertight
    assert NW.mesh_genus(open_box) is None
    net = NW.find_bar_network(skin_stack(), _prof("300"), genus=123)
    assert net.loops_mesh == 123 and net.loops_shown == 123 and "123 through-loops" in NW.network_line(net)


# --------------------------------------------------------------------------- #
# the three designs
# --------------------------------------------------------------------------- #
def _contains(a: SectionStack, b: SectionStack) -> bool:
    """Every layer of `b` holds the layer of `a` (to 1e-12 mm²)."""
    return all(x is None or x.is_empty or float(x.difference(y).area) <= 1e-12 for x, y in zip(a.sections, b.sections))


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_thickened_bars_are_one_trace_and_their_merges_are_counted(preset):
    """D1d: every bar at least one trace wide, nothing removed, the loops that stay open counted; the Voronoi ball's
    pattern survives (it is offered), the lattice skin's merges (D1b: the solid shape instead)."""
    p = _prof(preset)
    mt = float(p.min_trace_mm)
    st, _ = ball_stack()
    new, rep = NW.network_thicken(st, p)
    assert _contains(st, new)
    for k in range(0, new.n_layers, 7):
        for q in section_parts(new.sections[k]):
            assert NW.part_width_mm(q) >= mt - 1e-4, (k, NW.part_width_mm(q))
    pr = rep.params
    assert pr["loops_after"] == NW.stack_loops(new, p) and pr["loops_before"] == NW.stack_loops(st, p)
    assert pr["merge_share"] == pytest.approx(1 - pr["loops_after"] / pr["loops_before"], abs=1e-3)
    assert pr["merge_share"] <= NW.NETWORK_MERGE_MAX and not NW.merge_too_much(rep)
    assert 0.0 <= pr["look"] <= pr["look_before"] <= 1.0
    meta = types.SimpleNamespace(meta={})
    assert NW.chain_verdict(NW.THICK_CHAIN, [rep], [], {}, meta) is None
    assert "loops stay open as printed" in meta.meta["network_why"]
    skin, rep_s = NW.network_thicken(skin_stack(), p)
    assert NW.merge_too_much(rep_s) and rep_s.params["merge_share"] > NW.NETWORK_MERGE_MAX
    why = NW.chain_verdict(NW.THICK_CHAIN, [rep_s], [], {}, None)
    assert why and "the solid shape is offered instead" in why and f"{rep_s.params['merge_share']:.0%}" in why
    line = NW.design_line(types.SimpleNamespace(ops=[rep]))
    assert line.startswith("Bars at least 30 µm") and len(line) <= 100


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_solid_shape_holds_the_bars_and_closes_the_pattern(preset):
    """D1b: the solid shape the bars outline — it holds every bar, has no hole in a layer, and leaves at most
    NETWORK_ENVELOPE_LOOPS_LEFT of the loops; it is offered when the thickened bars merge too much."""
    p = _prof(preset)
    st = skin_stack()
    new, rep = NW.network_solid(st, p)
    assert _contains(st, new)
    assert all(not q.interiors for g in new.sections for q in section_parts(g))
    assert rep.params["loops_after"] <= NW.NETWORK_ENVELOPE_LOOPS_LEFT * rep.params["loops_before"]
    assert NW.stack_loops(new, p) == rep.params["loops_after"]
    mid = new.sections[new.n_layers // 2]
    assert float(mid.area) > 0.9 * math.pi * 0.15 ** 2                       # the cylinder's disc, not its ring
    assert NW.look_share(new, p, NW.envelope(st, p)[0]) == 0.0                   # nothing can be seen through
    thick = OpReport(op="network_thicken", params={"merge_share": 0.9, "loops_before": 100})
    meta = types.SimpleNamespace(meta={})
    assert NW.chain_verdict(NW.SOLID_CHAIN, [rep], [], {"network_thicken": thick}, meta) is None
    assert "90% of the pattern's 100 loops merge" in meta.meta["network_why"]
    assert NW.design_line(types.SimpleNamespace(ops=[rep])).startswith("The bar pattern filled")


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_coarser_pattern_has_pointed_windows_and_is_offered_by_its_look(preset):
    """D1g: diamond windows whose edges lean less than the critical angle allows (each layer's window grows or shrinks
    by at most one layer × tan of that lean), bars one trace, windows as large as stays open as printed; offered
    when its look (the outline seen through as printed) beats the thickened bars'."""
    p = _prof(preset)
    num = NW.coarse_numbers(skin_stack(), p)
    mt, L = float(p.min_trace_mm), float(p.line_width_mm)
    assert num["pitch"] - 2 * num["a"] == pytest.approx(mt)                     # the bar between two windows
    assert num["phi_deg"] == pytest.approx(90.0 - p.critical_angle_deg - NW.NETWORK_COARSE_EDGE_MARGIN_DEG)
    assert 2 * num["a"] == pytest.approx(p.clearance_at_mm(skin_stack().n_layers) + (1 + NW.NETWORK_COARSE_MARGIN_L) * L)
    h = 0.002
    step = math.tan(math.radians(num["phi_deg"]))
    for z in (0.05, 0.13, 0.21):
        a = {i: q for i, q in NW._voids_at(z, (-0.3, -0.3, 0.3, 0.3), num)}
        b = {i: q for i, q in NW._voids_at(z + h, (-0.3, -0.3, 0.3, 0.3), num)}
        for i in set(a) & set(b):                       # a window's half-diagonal changes by h × tan(lean) at most
            ra, rb = math.sqrt(a[i].area / 2), math.sqrt(b[i].area / 2)
            assert abs(ra - rb) <= h * step + 1e-9
    new, rep = NW.network_coarsen(skin_stack(), p)
    pr = rep.params
    assert pr["windows"] >= 1 and pr["pitch_um"] == pytest.approx(num["pitch"] * 1000, abs=0.1)
    assert NW.stack_loops(new, p) == pr["loops_after"]
    env = NW.envelope(skin_stack(), p)[0]
    for g, e in zip(new.sections, env):                                           # the skin lies in the shape
        assert g.is_empty or float(g.difference(e.buffer(1e-6)).area) <= 1e-12   # (within 1 nm: the 0.1 nm grid)
    good = OpReport(op="network_coarsen", params={"look": 0.3})
    poor = OpReport(op="network_coarsen", params={"look": 0.1})
    thick = OpReport(op="network_thicken", params={"look": 0.2})
    ok, why = NW.coarse_offered(good, thick)
    assert ok and "30% of the outline seen through" in why and "the thickened bars 20%" in why
    ok, why = NW.coarse_offered(poor, thick)
    assert not ok and "keeps no more of the look" in why
    assert NW.coarse_offered(poor, None)[0]                                       # the solid shape keeps none
    assert NW.chain_verdict(NW.COARSE_CHAIN, [poor], [], {"network_thicken": thick}, None).startswith("it keeps no")


@pytest.mark.tier0
def test_the_look_is_the_outline_seen_through():
    p = _prof("300")
    disc = Point(0, 0).buffer(0.2)
    dots = shapely.union_all([Point(0.19 * math.cos(t), 0.19 * math.sin(t)).buffer(0.005)
                              for t in np.linspace(0, 2 * math.pi, 6, endpoint=False)])
    solid = prism(disc, 0.02)
    lace = prism(dots, 0.02)
    env = [disc] * solid.n_layers
    assert NW.look_share(solid, p, env) == 0.0
    look = NW.look_share(lace, p, env)
    assert 0.5 < look < 1.0                               # six dots one printed line wide on a 1.26 mm outline
    assert NW.look_share(solid, p, [EMPTY] * solid.n_layers) is None


@pytest.mark.tier0
def test_the_designs_are_registered_named_and_judged_as_re_tiled():
    from ajslice.optimize import registry
    from ajslice.optimize.candidates import _retiled_kinds, candidate_name
    registry.load_all()
    for op in NW.NETWORK_OPS:
        assert registry.get(op) is getattr(NW, op)
    p = _prof("300-LFP")
    for op, word in (("network_thicken", "Thickened bars"), ("network_solid", "Solid shape (bar pattern filled)"),
                     ("network_coarsen", "Coarser pattern")):
        reps = [OpReport(op=op), OpReport(op="widen_below", params={"mode": "shell", "added_ratio": 0.2})]
        assert candidate_name(reps, p) == f"{word} + hollow support"
        assert _retiled_kinds(reps) == NW.SKIP_KINDS[op] and "hole" in NW.skip_kinds(reps)
    assert _retiled_kinds([OpReport(op="widen_below")]) == ()
    chains = NW.chains("preserve")
    assert [c for c, _ in chains] == [NW.THICK_CHAIN, NW.SOLID_CHAIN, NW.COARSE_CHAIN]
    assert chains[1][1][-1] == ("widen_below", {"mode": "solid"}) and chains[0][1][-1][1]["mode"] == "shell"
    assert NW.chains("solid")[0][1][-1][1]["mode"] == "solid"
    from ajslice import assumptions as AS
    for n in ("NETWORK_MIN_LOOPS", "NETWORK_MIN_BAR_SHARE", "NETWORK_MERGE_MAX", "NETWORK_ENVELOPE_RADII_T",
              "NETWORK_ENVELOPE_LOOPS_LEFT", "NETWORK_COARSE_EDGE_MARGIN_DEG", "NETWORK_COARSE_MARGIN_L",
              "NETWORK_COARSE_KEEP", "LOOK_STEP_T", "NETWORK_WIDTH_SAMPLE"):
        a = AS.find(n, "ajslice.optimize.networks")
        assert a is not None and a.value() == getattr(NW, n) and "[ASSUMED]" in a.source


@pytest.mark.tier0
def test_a_design_that_replaces_the_pattern_states_a_change_of_symmetry():
    """The solid shape and the coarser pattern say a change of the design's measured symmetry (model, design) in
    their own report — the orders in its element counts and one line, as the lattice operator says its own — on a
    copy (reports are cached); kept, unknown, the thickened bars and any other design: the reports as they are."""
    from ajslice.optimize.candidates import element_losses
    from ajslice.optimize.contracts import Candidate, Metrics
    for op in NW.LOSSES_SAID:
        rep = OpReport(op=op, params={"loops_before": 44, "loops_after": 0}, details=["filled"],
                       elements_before={"loops": 44}, elements_after={"loops": 0})
        rest = OpReport(op="repair")
        out = NW.symmetry_said([rep, rest], (4, 1))
        new = out[0]
        assert new is not rep and out[1] is rest
        assert new.elements_before == {"loops": 44, "symmetry": 4} and new.elements_after == {"loops": 0, "symmetry": 1}
        assert new.details[0] == "filled" and new.details[-1].startswith("symmetry order 4 → 1 (")
        assert rep.elements_before == {"loops": 44} and rep.details == ["filled"]           # (the cached one as it was)
        # the loss is still a loss: named and ranked as before
        m = Metrics(volume_iou=0.5, silhouette_iou={"top": 0.9, "front": 0.9, "side": 0.9}, mean_dist_um=1.0,
                    max_dist_um=2.0, volume_ratio=3.0, added_mm3=0.0, removed_mm3=0.0, elements={"symmetry": (4, 1)})
        lost = element_losses(Candidate(name="x", intent="preserve", ops=out, stack=None, metrics=m))
        assert ("symmetry", "loses its 4-fold symmetry") in lost
        for pair in ((4, 4), None, (None, 1), ()):
            got = NW.symmetry_said([rep, rest], pair)
            assert got[0] is rep and got[1] is rest
    thick = OpReport(op="network_thicken")
    assert NW.symmetry_said([thick], (4, 1))[0] is thick
    other = OpReport(op="lattice_coarsen")
    assert NW.symmetry_said([other], (6, 3))[0] is other


def test_the_app_shows_the_stated_change_of_symmetry():
    """The optimizer sheet's "What changed" lines say it: the counts before → after, and the report's line."""
    from ajslice.gui.optimizer import kept_line
    rep = NW.symmetry_said([OpReport(op="network_solid", elements_before={"loops": 44},
                                     elements_after={"loops": 0})], (4, 1))[0]
    assert kept_line(rep.elements_before, rep.elements_after) == "Changed: loops 44 → 0, symmetry 4 → 1."
    assert rep.details == ["symmetry order 4 → 1 (the outline seen from above, of the design as offered: its support "
                           "and repair included)"]


# --------------------------------------------------------------------------- #
# the optimizer and the app
# --------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_optimizer_finds_the_network_and_offers_its_designs(preset):
    """The Voronoi ball through the optimizer (the network chains and the support only, for time): the run says what
    it found; the thickened bars are tried first and, as they keep the pattern, the solid shape is not tried; every
    design offered prints (0 FAIL) and says why it is offered; a network design not offered says why."""
    from ajslice.optimize.candidates import optimize
    p = _prof(preset)
    st, _ = ball_stack()
    res = optimize(st, p, intent="preserve", target_height_mm=None, max_width_mm=None,
                   operators=list(NW.NETWORK_OPS) + ["widen_below"])
    assert res.network.get("found") and res.network["line"].startswith("Bar network:")
    assert res.notes and res.notes[0].startswith("The model is a thin-bar network") or \
        any(n.startswith("The model is a thin-bar network") for n in res.notes)
    merge = res.network["merge"]["network_thicken"]
    assert merge["merge_share"] <= NW.NETWORK_MERGE_MAX
    said = " ".join(res.notes)
    for c in res:
        assert c.metrics.fail_layers == 0 and c.result.layer_status_counts().get("fail", 0) == 0
        if NW.network_op(c.ops):
            assert c.stack.meta.get("network_why") and NW.design_line(c)
    kinds = {NW.network_op(c.ops) for c in res}
    assert "network_solid" not in kinds
    if "network_thicken" in kinds:
        assert f"{NW.SOLID_CHAIN}: not tried — the thickened bars keep the pattern" in said
    else:
        assert f"{NW.THICK_CHAIN}: not offered" in said
    if "network_coarsen" not in kinds:
        assert f"{NW.COARSE_CHAIN}: not offered" in said


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from ajslice.gui import style
    app = QApplication.instance() or QApplication([])
    style.apply(app, "dark")
    return app


def test_the_sheet_says_the_network_in_one_line_and_each_design_in_one_line(qapp):
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.optimizer import CandidatePane, NoCandidate, OptimizerSheet, network_lines
    from ajslice.optimize.contracts import Candidate, Metrics
    p = _prof("300-LFP")
    net = NW.find_bar_network(skin_stack(), p).as_dict()
    note = "The model is a thin-bar network: 109 through-loops, bars about 10 µm thick."
    run = types.SimpleNamespace(network=net, notes=[note], reasons=[], suggestions=[], skipped=[])
    line, tip = network_lines(run)
    assert line == net["line"] and len(line) <= 100 and note in tip and "widest circle" in tip
    assert network_lines(types.SimpleNamespace(network={}, notes=[])) == ("", "")
    host = QWidget()
    sh = OptimizerSheet(host, active_profile=lambda: ("300-LFP", p))
    sh.show_network(run)
    assert not sh.network_note.isHidden() and line in sh.network_note._text.text()
    sh.show_network(types.SimpleNamespace(network={}, notes=[]))
    assert sh.network_note.isHidden()
    nc = NoCandidate(None, {}, run=run)
    assert nc.network_line == line and nc.network_note == note
    st = skin_stack()
    rep = OpReport(op="network_solid", params={"loops_before": 109, "loops_after": 0, "look": 0.0})
    st2 = SectionStack(sections=st.sections, z_mm=st.z_mm, layer_height_mm=st.layer_height_mm,
                       meta={"network_why": "the solid shape the bars outline, offered because …"})
    m = Metrics(volume_iou=0.5, silhouette_iou={"top": 0.9, "front": 0.9, "side": 0.9}, mean_dist_um=1.0,
                max_dist_um=2.0, volume_ratio=3.0, added_mm3=0.0, removed_mm3=0.0)
    pane = CandidatePane("A · Solid shape", candidate=Candidate(name="Solid shape (bar pattern filled)",
                                                               intent="preserve", ops=[rep], stack=st2, metrics=m),
                         gl=False)
    assert pane.network_line is not None
    assert pane.network_line.text() == NW.design_line(types.SimpleNamespace(ops=[rep]))
    assert pane.network_line.toolTip().startswith("the solid shape the bars outline")
    plain = CandidatePane("B · x", candidate=Candidate(name="x", intent="preserve", ops=[], stack=st2, metrics=m),
                          gl=False)
    assert plain.network_line is None
    for w in (pane, plain, sh):
        w.deleteLater()
    host.deleteLater()


# --------------------------------------------------------------------------- #
# a third-party model (skipped unless AJSLICE_TEST_MODELS is set)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_voronoi_cat_is_a_network(preset):
    root = os.environ.get("AJSLICE_TEST_MODELS")
    path = Path(root) / "cat.stl" if root else None
    if path is None or not path.is_file():
        pytest.skip("the cat (a third-party model) is read from AJSLICE_TEST_MODELS")
    import trimesh
    net = NW.find_bar_network(trimesh.load(path), _prof(preset), target_height_mm=0.5, max_width_mm=8.0)
    assert net.found and net.bodies == 1 and net.loops_mesh == 282 and net.loops >= 200
    assert net.bar_um[1] < 30.0 and net.height_trace_um > 500.0
    assert net.bar_share >= NW.NETWORK_MIN_BAR_SHARE


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("model, why", [pytest.param("benchy.stl", "trace wide", id="benchy"),
                                        pytest.param("manta.stl", "bodies", id="manta")])
def test_a_boat_and_linked_bodies_are_not_networks(model, why, preset):
    """2026-12-13 (1.9): the Benchy at 500 µm (thin walls, portholes, 22 loops) was called a network by the share of
    its thin PARTS; by the share of its material in bars it is not.  The manta: six linked bodies."""
    root = os.environ.get("AJSLICE_TEST_MODELS")
    path = Path(root) / model if root else None
    if path is None or not path.is_file():
        pytest.skip("the third-party models are read from AJSLICE_TEST_MODELS")
    import trimesh
    net = NW.find_bar_network(trimesh.load(path), _prof(preset), target_height_mm=0.5, max_width_mm=8.0)
    assert not net.found and why in net.why, net.why
