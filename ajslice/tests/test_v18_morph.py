"""1.8 D4: `ajslice.rules.morph`, the calculus's operations on layer sets — its properties
(docs/v1.8/PRINTABILITY_CALCULUS.md §11) at the values of preset 300 (30 µm droplet, 2 µm layer, 40°) and of
preset 300-LFP, and the island graph's events on SYNTHETIC stacks built here (nothing is read from a file)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile
from ajslice.rules import morph as M

PRESETS = ("300", "300-LFP")


def profile(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def rules(preset: str) -> M.Rules:
    return M.rules_from_profile(profile(preset), 50)


#: SYNTHETIC layer shapes, mm
SHAPES = {
    "SYNTH_arm": box(0, 0, .2, .2).union(box(.2, .09, .3, .11)),
    "SYNTH_ring_island": box(0, 0, .3, .3).difference(box(.09, .09, .21, .21)).union(box(.12, .12, .18, .18)),
    "SYNTH_disc": Point(.1, .1).buffer(.05, quad_segs=32),
    "SYNTH_L": box(0, 0, .3, .05).union(box(0, 0, .05, .3)),
    "SYNTH_comb": box(0, 0, .4, .05).union(box(0, 0, .02, .2)).union(box(.06, 0, .08, .2)).union(box(.12, 0, .16, .2)),
    "SYNTH_two": box(0, 0, .1, .1).union(box(.14, 0, .24, .1)),
}


def _ops(R: M.Rules) -> dict:
    q, e = R.quad_segs, R.area_eps
    return {"grow": lambda g: M.grow(g, R.step, quad_segs=q),
            "shrink": lambda g: M.shrink(g, R.step, quad_segs=q),
            "open": lambda g: M.opening(g, R.line / 2, quad_segs=q),
            "close": lambda g: M.closing(g, R.clearance / 2, quad_segs=q),
            "thin": lambda g: M.thin_part(g, R.line, quad_segs=q, area_eps=e),
            "gaps": lambda g: M.gap_closing(g, R.clearance, quad_segs=q, area_eps=e)}


def _area(g) -> float:
    return 0.0 if g is None else g.area


def displacement_um(a, b) -> float:
    """Mean distance between two results (µm): the area of their symmetric difference over the longer outline.
    (A Hausdorff distance would also see the zero-width spikes a buffer leaves where pieces touch at a point.)"""
    if a is None or b is None:
        return 0.0 if (a is None and b is None) else math.inf
    per = max(a.boundary.length, b.boundary.length)
    # the overlay on a 1 pm grid: GEOS's plain symmetric difference of two near-identical multipolygons can return
    # both whole (seen: two shrunk squares 3e-14 µm apart, 2026-11-30)
    sd = shapely.symmetric_difference(a, b, grid_size=1e-9)
    return sd.area / per * 1000.0 if per > 0 else 0.0


# ------------------------------------------------------------------------------------------------- the profile
@pytest.mark.parametrize("preset", PRESETS)
def test_the_values_come_from_the_profile(preset):
    p, R = profile(preset), rules(preset)
    assert R.step == pytest.approx(p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg)))
    assert (R.line, R.trace, R.droplet, R.stroke) == (p.line_width_mm, p.min_trace_mm, p.droplet_mm, p.arc_stroke_mm)
    assert R.clearance == p.clearance_mm and R.clearance_n == p.clearance_at_mm(50)
    # the calculus §1, worked (ours): δ = 2.3835 µm at 300, 1.4004 µm at 300-LFP
    assert R.step * 1000 == pytest.approx({"300": 2.3835, "300-LFP": 1.4004}[preset], abs=1e-4)


def test_no_function_reads_a_module_level_number():
    """Every number an operation uses is an argument (or a `Rules` field read from the profile): no function of the
    module reads a name the module binds to a number."""
    src = Path(M.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    numbers = set()
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else ([node.target] if isinstance(node, ast.AnnAssign)
                                                                     else [])
        val = getattr(node, "value", None)
        if isinstance(val, ast.Constant) and isinstance(val.value, (int, float)) and not isinstance(val.value, bool):
            numbers |= {t.id for t in targets if isinstance(t, ast.Name)}
    assert numbers == {"ROTATION_TOL_UM", "IDEMPOTENCE_TOL_SAGITTAS"}, numbers
    read = {n.id for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.Lambda))
            for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert not (read & numbers), read & numbers


# ------------------------------------------------------------------------------------------------- §11 properties
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_opening_and_closing_are_idempotent(preset, name):
    """Within `morph.IDEMPOTENCE_TOL_SAGITTAS` chord sagittas of the radius (the polygon buffer re-lays its arcs)."""
    R = rules(preset)
    S = SHAPES[name]
    for r in (R.step, R.trace / 2, R.line / 2):
        tol = M.IDEMPOTENCE_TOL_SAGITTAS * r * (1 - math.cos(math.pi / (4 * R.quad_segs))) * 1000.0
        o1 = M.opening(S, r, quad_segs=R.quad_segs)
        o2 = M.opening(o1, r, quad_segs=R.quad_segs)
        assert displacement_um(o1, o2) <= tol, (r, displacement_um(o1, o2), tol)
        c1 = M.closing(S, r, quad_segs=R.quad_segs)
        c2 = M.closing(c1, r, quad_segs=R.quad_segs)
        assert displacement_um(c1, c2) <= tol, (r, displacement_um(c1, c2), tol)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_growing_and_shrinking_are_monotone(preset, name):
    R = rules(preset)
    q, eps = R.quad_segs, 1e-12                      # mm²: float dust of a difference
    B = SHAPES[name]
    A = M.shrink(B, R.step, quad_segs=q)               # A ⊆ B
    assert _area(A.difference(B)) <= eps
    for r in (R.step, R.line / 2):
        assert _area(M.grow(A, r, quad_segs=q).difference(M.grow(B, r, quad_segs=q))) <= eps
        sA, sB = M.shrink(A, r, quad_segs=q), M.shrink(B, r, quad_segs=q)
        assert sA is None or _area(sA.difference(sB)) <= eps
    for r, r2 in ((R.step, 2 * R.step), (R.line / 2, R.line)):
        assert _area(M.grow(B, r, quad_segs=q).difference(M.grow(B, r2, quad_segs=q))) <= eps
    # hence (S) at a smaller δ implies (S) at a larger one: the unsupported part only shrinks as δ grows
    below = M.shrink(B, 4 * R.step, quad_segs=q)
    if below is not None:
        u = [sum(x.area for x in M.unsupported(B, below, s, quad_segs=q, area_eps=R.area_eps))
             for s in (R.step, 2 * R.step, 4 * R.step, 5 * R.step)]
        assert all(a + eps >= b for a, b in zip(u, u[1:])), u


def _results(R: M.Rules, S, below):
    out = {k: f(S) for k, f in _ops(R).items()}
    spots = M.support_spots(S, below, R.step, [(j, below) for j in range(2, R.window_layers + 1)],
                            flat_factor=R.flat_factor, noise_edge=R.noise_edge, noise_area=R.noise_area,
                            quad_segs=R.quad_segs, area_eps=R.area_eps)
    return out, sorted(s.kind for s in spots)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_results_do_not_change_under_translation(preset, name):
    """The kinds of the spots are the same; the sets within `morph.ROTATION_TOL_UM` (GEOS lays the buffer's chords
    a few nm differently at other coordinates: 0.0086 µm at most, ours, 2026-11-30)."""
    R = rules(preset)
    S = SHAPES[name]
    below = affinity.translate(S, 1.5 * R.step, 0)       # a layer below, shifted by 1.5 δ: a jut
    dx, dy = 1.234567, -5.678901
    a, ka = _results(R, affinity.translate(S, dx, dy), affinity.translate(below, dx, dy))
    b, kb = _results(R, S, below)
    assert ka == kb
    for k in a:
        moved = None if b[k] is None else affinity.translate(b[k], dx, dy)
        assert displacement_um(a[k], moved) <= M.ROTATION_TOL_UM, (k, displacement_um(a[k], moved))


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_results_do_not_change_under_rotation_within_the_registered_tolerance(preset, name):
    """The buffer's chords are laid from each segment's own direction, so a rotation moves them a little: measured
    0.0086 µm at most (mean displacement, ours, 2026-11-30, these shapes, angles and both presets); registered as
    `morph.ROTATION_TOL_UM`.  The kinds of the spots never change."""
    R = rules(preset)
    S = SHAPES[name]
    below = affinity.translate(S, 1.5 * R.step, 0)
    b, kb = _results(R, S, below)
    for ang in (7.0, 17.0, 33.0, 45.0, 90.0, 123.0, 200.0):
        rot = lambda g: None if g is None else affinity.rotate(g, ang, origin=(0, 0))   # noqa: E731
        a, ka = _results(R, rot(S), rot(below))
        assert ka == kb, ang
        for k in a:
            assert displacement_um(a[k], rot(b[k])) <= M.ROTATION_TOL_UM, (ang, k, displacement_um(a[k], rot(b[k])))


# ------------------------------------------------------------------------------------------------- support (S)
@pytest.mark.parametrize("preset", PRESETS)
def test_a_block_moved_sideways_warns_then_fails_as_the_calculus_runs_c(preset):
    """Appendix A run c, on sets: a 200 µm block moved 1.5 δ in one layer is a jut (WARN), 3.1 δ is flat (FAIL),
    0.9 δ nothing.  The protrusion is the move (to the buffer's 0.12 %)."""
    R = rules(preset)
    b = box(0, 0, .2, .2)
    win = [(j, b) for j in range(2, 6)]
    for f, kinds in ((0.9, []), (1.5, ["jut"]), (3.1, ["flat"])):
        top = affinity.translate(b, f * R.step, 0)
        sp = M.support_spots(top, b, R.step, win, flat_factor=R.flat_factor, noise_edge=R.noise_edge,
                             noise_area=R.noise_area, quad_segs=R.quad_segs, area_eps=R.area_eps)
        assert [s.kind for s in sp] == kinds, f
        for s in sp:
            pr = M.protrusion(s.polygon, b, tol=1e-7, quad_segs=R.quad_segs, area_eps=R.area_eps)
            assert pr == pytest.approx(f * R.step, rel=2e-3)
    assert M.layer_verdict([]) == "ok"


# ------------------------------------------------------------------------------------------------- the island graph
def _stack(preset: str, kind: str) -> tuple[list, M.Rules]:
    """SYNTHETIC stacks (mm), s = 0.9 δ per layer where a shape moves."""
    R = rules(preset)
    s, L = 0.9 * R.step, R.line
    out = []
    if kind == "pillar":
        out = [Point(0, 0).buffer(.02, quad_segs=16) for _ in range(20)]
    elif kind == "arch":                         # two legs leaning in at 0.9 δ a layer until they meet, then one
        for k in range(60):
            gap = 0.06 - 2 * s * k
            if gap > 0:
                out.append(box(-gap / 2 - L, 0, -gap / 2, L).union(box(gap / 2, 0, gap / 2 + L, L)))
            else:
                out.append(box(-L, 0, L, L))
    elif kind == "fork":                         # one post, then two leaning out
        for k in range(40):
            if k < 10:
                out.append(box(-L, 0, L, L))
            else:
                o = s * (k - 9)
                out.append(box(-L - o, 0, -o, L).union(box(o, 0, L + o, L)))
    elif kind == "ledge":                        # a block, then a block 10 δ wider on one side
        out = [box(0, 0, .2, .2)] * 10 + [box(0, 0, .2 + 10 * R.step, .2)] * 5
    else:                                        # closed cavities, the calculus's Appendix A on 120 layers
        outer = box(0, 0, .3, .3)
        for k in range(120):
            if k < 20:
                out.append(outer)
                continue
            if kind == "vee":                    # round here: a square's corner moves s·√2 a layer, past δ
                hv = L / 2 + s * (k - 20)
                hole = box(.09, .09, .21, .21)
                out.append(outer if hole.difference(Point(.15, .15).buffer(hv, quad_segs=16)).is_empty else
                           outer.difference(hole).union(Point(.15, .15).buffer(hv, quad_segs=16).intersection(hole)))
                continue
            half = (0.06 if k < 70 else 0.0) if kind == "flat_roof" else (0.06 if k < 40 else 0.06 - s * (k - 39))
            out.append(outer.difference(box(.15 - half, .15 - half, .15 + half, .15 + half)) if half > 0 else outer)
    return out, R


def _events(preset: str, kind: str) -> list:
    layers, R = _stack(preset, kind)
    g = M.island_graph(layers, R.step, quad_segs=R.quad_segs, area_eps=R.area_eps)
    return sorted({e for _, _, e in g.events if e != "end"} | ({"end"} if g.of("end") else set())), g


@pytest.mark.parametrize("preset", PRESETS)
def test_island_graph_events_of_known_stacks(preset):
    ev, g = _events(preset, "pillar")
    assert ev == [] and len(g.bodies()) == 1
    ev, g = _events(preset, "arch")
    assert ev == ["merge"] and len(g.of("merge")) == 1 and len(g.bodies()) == 1
    ev, g = _events(preset, "fork")
    assert ev == ["split"] and g.of("split") == [(9, 0)]
    ev, g = _events(preset, "ledge")
    assert ev == ["sideways"] and g.of("sideways") == [(10, 0)]
    # a closed cavity with a flat roof: the roof stands on the ring alone — a sideways step past δ over the void
    ev, g = _events(preset, "flat_roof")
    assert ev == ["sideways"] and g.of("sideways") == [(70, 0)]
    # a pointed roof (a vault narrowing by 0.9 δ a side a layer): every layer within δ — no event at all
    ev, g = _events(preset, "vault")
    assert ev == []
    # the V: the floor splits into the ring and the V's seed; they merge where the V meets the walls
    ev, g = _events(preset, "vee")
    # (where the disc first touches the four walls the pieces meet at points for a layer: a second split / merge pair)
    assert ev == ["merge", "split"] and g.of("split")[0] == (19, 0) and g.of("merge")
    assert len(g.bodies()) == 1


def test_island_graph_start_end_and_plain_overlap():
    R = rules("300")
    layers = [box(0, 0, .1, .1), None, box(0, 0, .1, .1), box(.5, .5, .6, .6)]
    g = M.island_graph(layers, R.step, quad_segs=R.quad_segs, area_eps=R.area_eps)
    assert g.of("start") == [(2, 0), (3, 0)] and g.of("end") == [(0, 0), (2, 0)]
    g0 = M.island_graph([box(0, 0, 1, 1), box(1, 0, 2, 1)], 0.0, quad_segs=R.quad_segs, area_eps=R.area_eps)
    assert len(g0.bodies()) == 2                     # touching only: no area in common (as `section_bodies`)


# ------------------------------------------------------------------------------------------------- holes and gaps
@pytest.mark.parametrize("preset", PRESETS)
def test_holes_the_code_way_and_the_calculus_way(preset):
    """§10 items 1–2 on one layer: a 20 µm hole is printed over either way; a 10 µm ring round an island is kept
    open by the code's test (it measures the ring with the island) and is narrower than t by the calculus's."""
    R = rules(preset)
    small = box(0, 0, .2, .2).difference(box(.09, .09, .11, .11))
    assert len(M.subtrace_holes(small, R.trace)) == 1
    assert len(M.subtrace_holes(small, R.trace, islands=[], quad_segs=R.quad_segs, area_eps=R.area_eps)) == 1
    ring = box(0, 0, .3, .3).difference(box(.09, .09, .21, .21))
    island = box(.1, .1, .2, .2)
    assert M.subtrace_holes(ring, R.trace) == []
    assert len(M.subtrace_holes(ring, R.trace, islands=[island], quad_segs=R.quad_segs, area_eps=R.area_eps)) == 1
    assert M.subtrace_polygon(box(0, 0, .02, .5), R.trace) and not M.subtrace_polygon(box(0, 0, .2, .2), R.trace)


@pytest.mark.parametrize("preset", PRESETS)
def test_close_pairs_and_the_gap_closing(preset):
    R = rules(preset)
    a, b = box(0, 0, .1, .1), box(.1 + R.clearance / 2, 0, .2, .1)
    assert [(i, j) for i, j, _ in M.close_pairs([a, b], R.clearance)] == [(0, 1)]
    assert M.close_pairs([a, box(.1 + 1.01 * R.clearance, 0, .2, .1)], R.clearance) == []
    g = M.gap_closing(a.union(b), R.clearance, quad_segs=R.quad_segs, area_eps=R.area_eps)
    assert g is not None and 0.9 * R.clearance / 2 * .1 < g.area <= R.clearance / 2 * .1   # ends rounded


def test_the_registry_holds_the_rotation_tolerance_and_the_nine_older_constants():
    """D4: the nine constants the calculus (§10) found outside the registry, and this module's own."""
    from ajslice import assumptions as AS
    for mod, name in (("ajslice.model", "ANGLE_EPS_DEG"), ("ajslice.slicer.widen", "GRID_MM"),
                      ("ajslice.rules.constraints", "CLEARANCE_TOL_MM"),
                      ("ajslice.pipeline", "DROPPED_LAYER_WARN_SHARE"), ("ajslice.optimize.repair", "ROOF_OPEN_SHARE"),
                      ("ajslice.slicer.support", "SAME_DROP_TOL_MM"), ("ajslice.slicer.support", "AREA_EPS_MM2"),
                      ("ajslice.slicer.classify", "WALL_MAX_WIDTH_DROPLETS"),
                      ("ajslice.slicer.classify", "ARC_R_CAP_DROPLETS"), ("ajslice.rules.morph", "ROTATION_TOL_UM"),
                      ("ajslice.rules.morph", "IDEMPOTENCE_TOL_SAGITTAS")):
        a = AS.find(name, mod)
        assert a is not None, (mod, name)
        assert AS.value_text(a) and not AS.value_text(a).startswith("(not found"), (mod, name)
    assert not AS.LOAD_ERRORS, AS.LOAD_ERRORS
