"""1.8 (package F1; triage items 1, 2, 6; `docs/v1.8/CLOSINGS.md`): a hole that closes within the critical angle
is a closing, not a flat roof — and a ceiling with any stretch flatter than the angle stays a FAIL (a cavity —
hollow geometry — may stay so long as it is not a bridge of suspended material).

SYNTHETIC shapes built here as section stacks (nothing is read from a file), at preset 300 (the values: 30 µm
droplet, 2 µm layer, 40°) and at preset 300-LFP: the triage's pointed vault, V and flat-roofed cavity; holes seen in
the yz plane, through the block and sealed inside it (a diamond at the critical angle and 5° flatter, /\\, \\/, a
square, a round hole, a teardrop at the angle); vaults closing at 0.9 δ and 1.5 δ a layer.  For each, the verdict the
rule expects is asserted; the verdict before this package is in `BEFORE` (measured at v18-w3 6795528, ours)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
from pathlib import Path

import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon, box

from ajslice.model import ProcessProfile
from ajslice.optimize.contracts import SectionStack
from ajslice.pipeline import slice_sections
from ajslice.rules import morph as M
from ajslice.rules.constraints import _DesignLayers, closes_within_angle
from ajslice.slicer import support as SUP
from ajslice.slicer.slice import close_subtrace_holes, close_subtrace_rings

PRESETS = ("300", "300-LFP")


def profile(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def step(p) -> float:
    """δ = layer height / tan(critical angle), mm."""
    return p.layer_height_mm / math.tan(math.radians(p.critical_angle_deg))


# ------------------------------------------------------------------------------------------------- the shapes
def cavity(kind: str, p, rate: float = 0.9, n: int = 120) -> SectionStack:
    """The triage's cavity runs (CALCULUS_TRIAGE.md, PRINTABILITY_CALCULUS.md Appendix A): a 300 µm block, a 120 µm
    square cavity from layer 20; "flat": vertical walls to layer 69, solid from 70; "vault": narrowing by `rate` δ a
    side a layer from layer 40; "vee": a square island from the floor, one line wide, growing by `rate` δ a side a
    layer until it meets the walls."""
    dz, d, w0 = p.layer_height_mm, step(p), p.line_width_mm
    outer, secs = box(0, 0, 0.3, 0.3), []
    for k in range(n):
        if k < 20:
            secs.append(outer)
            continue
        if kind == "vee":
            hv = min(0.06, w0 / 2 + rate * d * (k - 20))
            secs.append(outer if hv >= 0.06 - 1e-12 else outer.difference(box(0.09, 0.09, 0.21, 0.21)).union(
                box(0.15 - hv, 0.15 - hv, 0.15 + hv, 0.15 + hv)))
            continue
        half = (0.06 if k < 70 else 0.0) if kind == "flat" else (0.06 if k < 40 else 0.06 - rate * d * (k - 39))
        secs.append(outer.difference(box(0.15 - half, 0.15 - half, 0.15 + half, 0.15 + half)) if half > 0 else outer)
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(n)], layer_height_mm=dz,
                        name=f"SYNTH_cavity_{kind}")


def hole_profile(kind: str, theta_deg: float):
    """(w(z), H): the half-width (mm, in y) of a hole along x at height z above its bottom, and its height — the hole
    as seen in the yz plane, 120 µm wide at its widest."""
    W = 0.06
    t = math.tan(math.radians(theta_deg))
    if kind == "diamond":
        H = W * t
        return (lambda z: (z / t) if z <= H else max(0.0, W - (z - H) / t)), 2 * H
    if kind == "peak":                         # /\ : flat floor, pointed top at the angle
        return (lambda z: max(0.0, W - z / t)), W * t
    if kind == "valley":                       # \/ : pointed floor, flat top
        return (lambda z: min(W, z / t)), W * t
    if kind == "square":
        return (lambda z: W), 2 * W
    if kind == "round":
        return (lambda z: math.sqrt(max(0.0, W * W - (z - W) ** 2))), 2 * W
    if kind == "teardrop":                     # round, its top drawn to a point along the tangents at the angle
        a = math.pi / 2 - math.radians(theta_deg)
        zt, wt = W + W * math.sin(a), W * math.cos(a)
        return (lambda z: math.sqrt(max(0.0, W * W - (z - W) ** 2)) if z <= zt else max(0.0, wt - (z - zt) / t)), \
            zt + wt * t
    raise ValueError(kind)


def yz_hole(kind: str, p, theta_deg: float | None = None, sealed: bool = False) -> SectionStack:
    """A 300 µm block with a hole along x, 40 µm above the substrate, 30 µm of block above it.  Through: the hole
    cuts the block into two pieces on its layers; `sealed`: it stops 50 µm short of both x faces (a hole of each
    layer's section)."""
    dz = p.layer_height_mm
    w, H = hole_profile(kind, p.critical_angle_deg if theta_deg is None else theta_deg)
    z0 = 0.04
    n = int(math.ceil((z0 + H + 0.03) / dz))
    outer, secs = box(0, 0, 0.3, 0.3), []
    x0, x1 = (0.05, 0.25) if sealed else (-0.01, 0.31)
    for k in range(n):
        z = (k + 0.5) * dz - z0
        hw = w(z) if 0 <= z <= H else 0.0
        secs.append(outer.difference(box(x0, 0.15 - hw, x1, 0.15 + hw)) if hw > 1e-9 else outer)
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(n)], layer_height_mm=dz,
                        name=f"SYNTH_{'sealed' if sealed else 'through'}_{kind}")


#: name → (builder, the rule's verdict: "pass" = no FAIL layer, "fail" = a FAIL layer)
SHAPES = {
    "vault": (lambda p: cavity("vault", p, 0.9), "pass"),
    "vault_1.5": (lambda p: cavity("vault", p, 1.5), "fail"),
    "vee": (lambda p: cavity("vee", p), "pass"),
    "flat": (lambda p: cavity("flat", p), "fail"),
}
for _s in (False, True):
    _t = "sealed" if _s else "through"
    SHAPES.update({
        f"{_t}_diamond": (lambda p, s=_s: yz_hole("diamond", p, sealed=s), "pass"),
        f"{_t}_diamond_5flatter": (lambda p, s=_s: yz_hole("diamond", p, p.critical_angle_deg - 5, sealed=s), "fail"),
        f"{_t}_peak": (lambda p, s=_s: yz_hole("peak", p, sealed=s), "pass"),
        f"{_t}_valley": (lambda p, s=_s: yz_hole("valley", p, sealed=s), "fail"),
        f"{_t}_square": (lambda p, s=_s: yz_hole("square", p, sealed=s), "fail"),
        f"{_t}_round": (lambda p, s=_s: yz_hole("round", p, sealed=s), "fail"),
        f"{_t}_teardrop": (lambda p, s=_s: yz_hole("teardrop", p, sealed=s), "pass"),
    })

#: the FAIL layers before this package (v18-w3 at 6795528, `scratch/f1/shapes.py`, ours); [] = no FAIL layer
BEFORE = {
    "300": {"vault": [60], "vault_1.5": "43–", "vee": [], "flat": [70], "through_diamond": [],
            "through_diamond_5flatter": "46–", "through_peak": [], "through_valley": [45], "through_square": [80],
            "through_round": "75–", "through_teardrop": [], "sealed_diamond": [64], "sealed_diamond_5flatter": "46–",
            "sealed_peak": [39], "sealed_valley": [45], "sealed_square": [80], "sealed_round": "75–",
            "sealed_teardrop": [83]},
    "300-LFP": {"vault": [75], "vault_1.5": "43–", "vee": [], "flat": [70], "through_diamond": [],
                "through_diamond_5flatter": "60–", "through_peak": [], "through_valley": [63], "through_square": [80],
                "through_round": "70–", "through_teardrop": [], "sealed_diamond": [95],
                "sealed_diamond_5flatter": "60–", "sealed_peak": [52], "sealed_valley": [63], "sealed_square": [80],
                "sealed_round": "70–", "sealed_teardrop": [92]},
}

_CACHE: dict = {}


def run(preset: str, name: str):
    key = (preset, name)
    if key not in _CACHE:
        p = profile(preset)
        stack = SHAPES[name][0](p)
        _CACHE[key] = (p, stack, slice_sections(stack, p))
    return _CACHE[key]


def fail_layers(res) -> list:
    return [L.k for L in res.layer_status() if L.severity == "fail"]


# ------------------------------------------------------------------------------------------------- the verdicts
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_the_verdict_is_the_rules(preset, name):
    """A closing within the angle passes; a ceiling with a stretch flatter than the angle FAILs."""
    _, _, res = run(preset, name)
    fails = fail_layers(res)
    want = SHAPES[name][1]
    assert (not fails) if want == "pass" else bool(fails), (BEFORE[preset][name], fails)
    if want == "fail":                         # a FAIL of the rule is a SUPPORT FAIL (the ceiling), never another check
        assert any(f.code == "SUPPORT" and f.severity.value == "fail" for f in res.plan.flags)


@pytest.mark.parametrize("preset", PRESETS)
def test_the_pointed_vault_passes_and_prints_its_last_gap_over(preset):
    """Item 1: the vault's sides close 0.9 δ a layer; the layer whose hole drops under the minimum trace prints over
    it (the slicer fills it, as before) and is not a flat roof: no SUPPORT flag on any layer."""
    p, stack, res = run(preset, "vault")
    assert not [f for f in res.plan.flags if f.code == "SUPPORT"]
    filled = [L.k for L in res.plan.layers if L.filled_holes]
    assert filled, "the last gaps are printed over"
    k = filled[0]
    hole_below = [Polygon(r) for q in res.plan.layers[k - 1].polygons for r in q.interiors]
    assert hole_below and min(h.bounds[2] - h.bounds[0] for h in hole_below) >= p.min_trace_mm


@pytest.mark.parametrize("preset", PRESETS)
def test_the_flat_roof_is_a_bridge_in_plain_words(preset):
    """The rule, the other side: the flat roof keeps its FAIL, and its text says it is a bridge over open space
    in a hole, and what a closing ceiling would be."""
    _, _, res = run(preset, "flat")
    f = [f for f in res.plan.flags if f.code == "SUPPORT" and f.severity.value == "fail"]
    assert [x.k for x in f] == [70]
    m = f[0].message
    assert "a flat overhang: a bridge over open space in a hole of layer 69" in m
    assert "juts ≈60.00 µm" in m
    assert "a ceiling may close in only at the critical angle" in m and "30 µm" in m


@pytest.mark.parametrize("preset", PRESETS)
def test_a_flat_top_between_two_parts_is_a_bridge(preset):
    """The \\/ and square holes through the block: the top joins two parts — "between parts" in the words."""
    for name in ("through_valley", "through_square"):
        _, _, res = run(preset, name)
        f = [f for f in res.plan.flags if f.code == "SUPPORT" and f.severity.value == "fail"]
        assert f and "a bridge over open space between parts of layer" in f[0].message, name


# -------------------------------------------------------------------------------------------------: the ring
HOST = box(0, 0, 0.3, 0.3).difference(box(0.09, 0.09, 0.21, 0.21))
ISLAND = box(0.105, 0.105, 0.195, 0.195)                  # a 15 µm ring round it


def test_a_ring_of_one_body_is_printed_over_and_the_island_joins():
    """Layer 0 solid, layer 1 the wall and an island standing on layer 0 (one body, like the V): the ring is printed
    over (F1b: only within one body)."""
    t = 0.03
    got = close_subtrace_rings([[box(0, 0, 0.3, 0.3)], [HOST, ISLAND]], t)
    assert got is not None
    polys, gaps, n, area = got
    assert n == 1 and len(polys[1]) == 1 and not polys[1][0].interiors
    assert polys[1][0].area == pytest.approx(0.09, rel=1e-9)
    assert area == pytest.approx(0.12 ** 2 - 0.09 ** 2, rel=1e-9)
    assert len(gaps[1]) == 1 and len(gaps[1][0].interiors) == 1          # the gap is the ring, the island not in it
    # a ring wider than a trace (the corners included) stays
    assert close_subtrace_rings([[box(0, 0, 0.3, 0.3)], [HOST, box(0.13, 0.13, 0.17, 0.17)]], t) is None


def test_a_ring_between_two_bodies_is_left_as_drawn():
    """F1b (the rule of 2026-12-03): a pin in a bore — the island never touches the wall on any layer:
    two bodies.  The slicer never closes a gap between two bodies: nothing changes."""
    t = 0.03
    assert close_subtrace_rings([[HOST, ISLAND]] * 5, t) is None
    assert close_subtrace_rings([[], [HOST, ISLAND], [HOST, ISLAND]], t) is None


def test_a_mixed_layer_closes_only_the_ring_of_one_body():
    t = 0.03
    right = shapely.affinity.translate(HOST, 0.5)
    pin = shapely.affinity.translate(ISLAND, 0.5)
    floor = [box(0, 0, 0.3, 0.3)]                            # under the left part only: its island stands on it
    got = close_subtrace_rings([floor + [right], [HOST, ISLAND, right, pin]], t)
    assert got is not None
    polys, gaps, n, _ = got
    assert n == 1 and len(polys[1]) == 3                     # the left ring closed, the right pin still apart
    assert sum(1 for q in polys[1] if q.interiors) == 1 and any(q.equals(pin) for q in polys[1])


def test_the_islands_own_hole_stays_when_its_ring_is_filled():
    t = 0.03
    host = box(0, 0, 0.4, 0.4).difference(box(0.05, 0.05, 0.35, 0.35))
    island = box(0.06, 0.06, 0.34, 0.34).difference(box(0.12, 0.12, 0.28, 0.28))   # 10 µm ring; its own 160 µm hole
    got = close_subtrace_rings([[box(0, 0, 0.4, 0.4)], [host, island]], t)
    polys, _, n, _ = got
    assert n == 1 and len(polys[1]) == 1 and len(polys[1][0].interiors) == 1
    assert Polygon(polys[1][0].interiors[0]).area == pytest.approx(0.16 ** 2, rel=1e-9)


def test_the_hole_rule_alone_never_closes_a_ring():
    """`close_subtrace_holes` (one layer; also the optimizer's views) keeps every ring: rings are the stack's."""
    polys = [HOST, ISLAND]
    out, n, _ = close_subtrace_holes(polys, 0.03, [])
    assert n == 0 and len(out) == 2 and all(a is b for a, b in zip(out, polys))


# ------------------------------------------------------------------------------------------------- F1b: two bodies
def pin_in_bore(p, one_body: bool, ball: bool = False, n: int = 60) -> SectionStack:
    """SYNTHETIC: a 300 µm block with a round bore (Ø 120 µm) and a pin in it, 10 µm clear all round (narrower than
    one trace).  Two bodies: the bore goes down to the substrate and the pin stands there on its own (or, `ball`, a
    ball hangs in the bore from layer 10 to 40 — nothing joins it to the block).  One body: the block is solid for 10
    layers and the pin rises from that floor (as the V does)."""
    from shapely.geometry import Point
    dz = p.layer_height_mm
    block = box(0, 0, 0.3, 0.3)
    bore = Point(0.15, 0.15).buffer(0.06, quad_segs=32)
    secs = []
    for k in range(n):
        if one_body and k < 10:
            secs.append(block)
            continue
        r = 0.05
        if ball:
            if not 10 <= k < 40:
                secs.append(block.difference(bore))
                continue
            r = 0.05 * math.sqrt(max(0.0, 1 - ((k - 25) / 16.0) ** 2))
        pin = Point(0.15, 0.15).buffer(r, quad_segs=32) if r > 0.016 else None
        secs.append(block.difference(bore).union(pin) if pin is not None else block.difference(bore))
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(n)], layer_height_mm=dz,
                        name=f"SYNTH_{'ball' if ball else 'pin'}_{'one' if one_body else 'two'}")


def _no_rings(monkeypatch):
    import ajslice.pipeline as PL
    import ajslice.slicer.slice as SL
    monkeypatch.setattr(SL, "apply_subtrace_rings", lambda *a, **k: 0)
    monkeypatch.setattr(PL, "apply_subtrace_rings", lambda *a, **k: 0, raising=False)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("ball", [False, True], ids=["pin", "ball"])
def test_two_bodies_slice_exactly_as_without_the_ring_rule(preset, ball, monkeypatch, tmp_path):
    """A pin in its bore / a ball in its socket, 10 µm clear: layers, flags and the .lsp are those of the slice with
    the ring rule switched off — the gap is left as drawn and still reported."""
    from ajslice.lisp.emit import emit_lisp
    p = profile(preset)
    st = pin_in_bore(p, one_body=False, ball=ball)
    a = slice_sections(st, p)
    with monkeypatch.context() as m:
        _no_rings(m)
        b = slice_sections(st, p)
    assert [[q.wkb for q in L.polygons] for L in a.plan.layers] == [[q.wkb for q in L.polygons] for L in b.plan.layers]
    assert [(f.severity.value, f.code, f.k, f.message) for f in a.plan.flags] == \
        [(f.severity.value, f.code, f.k, f.message) for f in b.plan.flags]
    assert not any(L.filled_holes for L in a.plan.layers)
    fa = emit_lisp(a.plan, tmp_path / "a", slice_report=a.summary()).path
    fb = emit_lisp(b.plan, tmp_path / "b", slice_report=b.summary()).path
    assert Path(fa).read_bytes() == Path(fb).read_bytes()


@pytest.mark.parametrize("preset", PRESETS)
def test_the_same_pin_as_one_body_has_its_ring_printed_over(preset):
    p = profile(preset)
    res = slice_sections(pin_in_bore(p, one_body=True), p)
    ring = [L.k for L in res.plan.layers if L.filled_holes]
    assert ring and ring[0] == 10
    assert all(len(res.plan.layers[k].polygons) == 1 for k in ring)


@pytest.mark.parametrize("preset", PRESETS)
def test_the_v_passes_now_because_its_ring_closes_within_the_angle(preset):
    """Item 2: the V's ring is printed over once it is narrower than a trace — the island joins the walls there —
    and that layer is a closing, not a roof."""
    p, stack, res = run(preset, "vee")
    assert not fail_layers(res)
    ring_layers = [L.k for L in res.plan.layers if L.filled_holes and 20 <= L.k < 40]
    assert ring_layers, "the ring is printed over"
    k = ring_layers[0]
    assert len(res.plan.layers[k].polygons) == 1                     # the island joined the walls
    assert len(res.plan.layers[k - 1].polygons) == 2                 # the layer below: walls and island apart


# -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
def test_a_closing_that_joins_is_not_a_clearance_near_miss(preset):
    """Item 6: the /\\ through-hole's two faces close in at the angle over many layers and join — INFO, not WARN."""
    _, _, res = run(preset, "through_peak")
    c = [f for f in res.plan.flags if f.code == "CLEARANCE"]
    assert c and all(f.severity.value == "info" for f in c), [(f.severity.value, f.message[:80]) for f in c]
    assert any("close in within the critical angle and join at layer" in f.message for f in c)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_closing_flatter_than_the_angle_stays_a_near_miss(preset):
    """The diamond 5° flatter than the angle: its faces close faster than 2 δ a layer — the WARN stays."""
    _, _, res = run(preset, "through_diamond_5flatter")
    assert any(f.code == "CLEARANCE" and f.severity.value == "warn" for f in res.plan.flags)


def test_closes_within_angle_on_gap_runs():
    p = profile("300")
    d = step(p)

    from ajslice.model import SliceLayer

    class _Plan:                                   # two walls closing in, joined below layer 10 (one body)
        profile = p
        layers = [SliceLayer(k=k, z_mm=(k + 0.5) * p.layer_height_mm,
                             polygons=[box(0, 0, 1, 1)] if k < 10 or k >= 30 else [box(0, 0, 0.45, 1), box(0.55, 0, 1, 1)])
                  for k in range(32)]
        design = {k: box(0, 0, 1, 1) for k in (30,)}
    L = _DesignLayers(_Plan())
    mids = {k: (0.5, 0.5) for k in range(10, 30)}
    ok = {k: 0.05 - 2 * d * (k - 10) for k in range(10, 30)}
    assert closes_within_angle(L, mids, ok) is not None
    fast = {k: 0.05 - 2.2 * d * (k - 10) for k in range(10, 30)}              # flatter than the angle
    assert closes_within_angle(L, mids, fast) is None
    still = {**ok, 20: ok[19]}                                           # stops closing for a layer
    assert closes_within_angle(L, mids, still) is None
    wide = {k: g - ok[29] + 0.04 for k, g in ok.items()}                       # its last gap 40 µm: wider than a trace
    assert closes_within_angle(L, mids, wide) is None
    two = _Plan()                                  # the same walls never joined below: two bodies (F1b)
    two.layers = [SliceLayer(k=k, z_mm=x.z_mm, polygons=[box(0, 0, 0.45, 1), box(0.55, 0, 1, 1)] if k < 30
                             else [box(0, 0, 0.52, 1), box(0.55, 0, 1, 1)]) for k, x in enumerate(_Plan.layers)]
    two.design = {}                                # (and the design does not hold the middle above: no join either)
    assert closes_within_angle(_DesignLayers(two), mids, ok) is None
    two.design = _Plan.design                      # held above by a third shape, still two bodies on the top layer
    assert closes_within_angle(_DesignLayers(two), mids, ok) is None


# ------------------------------------------------------------------------------------------------- the rule module
def _module_verdicts(p, stack, res) -> dict:
    """k → the rule module's SUPPORT verdict on the layer as printed, with the last gaps it computes itself from the
    stack's own sections (`morph.closing_gaps`, shapely), against what the code's check says."""
    R = M.rules_from_profile(p, stack.n_layers)
    q, e = R.quad_segs, R.area_eps
    from ajslice.optimize.stack import section_parts
    P = {}
    for L in res.plan.layers:
        drops = [(x, y, c.radius_at(L.k)) for c in res.plan.columns for (k, x, y) in c.centers if k == L.k]
        P[L.k] = M.as_printed(L.polygons, drops, R.droplet, R.stroke, quad_segs=q)
    out = {}
    for k in sorted(P):
        if k == 0 or P[k] is None:
            continue
        closed = M.closing_gaps(section_parts(stack.sections[k]), R.trace, quad_segs=q, area_eps=e)
        # a drop repeating its column's drop below is the column rules' (as the code leaves it out)
        rep = [M.printed_disc(x, y, c.radius_at(k), R.droplet, R.stroke, quad_segs=q) for c in res.plan.columns
               for (kk, x, y) in c.centers if kk == k and (k - 1, x, y) in set(c.centers)
               and c.radius_at(k) == c.radius_at(k - 1)]
        wins = [(j, P.get(k - j)) for j in range(2, min(R.window_layers, k) + 1)]
        spots = M.support_spots(P[k], P.get(k - 1), R.step, wins, flat_factor=R.flat_factor,
                                noise_edge=R.noise_edge, noise_area=R.noise_area, quad_segs=q, area_eps=e,
                                closed=closed, exempt=M.union(rep))
        out[k] = M.layer_verdict(spots)
    return out


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", ["vault", "vault_1.5", "vee", "flat", "sealed_diamond", "sealed_diamond_5flatter",
                                  "sealed_peak", "sealed_teardrop",
                                  "sealed_valley"])
def test_the_rule_module_gives_the_same_layer_verdicts(preset, name):
    p, stack, res = run(preset, name)
    mod = _module_verdicts(p, stack, res)
    code = {k: (res.support.layers[k].severity if k in res.support.layers else "ok") for k in mod}
    assert {k: v for k, v in mod.items() if v != "ok"} == {k: v for k, v in code.items() if v != "ok"}


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("name", ["vee", "vault", "sealed_peak", "through_diamond"])
def test_the_slicers_bodies_are_the_optimizers(preset, name):
    """`slicer.slice._polygon_bodies` (intersecting and not only touching) gives the bodies of
    `optimize.skeleton.section_bodies` (an overlap of positive area) on the slicer's own layers."""
    from ajslice.optimize.skeleton import section_bodies
    from ajslice.optimize.stack import section_parts
    from ajslice.slicer.slice import _polygon_bodies
    _, _, res = run(preset, name)
    secs = [shapely.union_all(L.polygons) if L.polygons else None for L in res.plan.layers]
    parts = [section_parts(g) if g is not None else [] for g in secs]
    mine = _polygon_bodies(parts)
    groups: dict = {}
    for key, b in mine.items():
        groups.setdefault(b, []).append(key)
    assert sorted(sorted(g) for g in groups.values()) == sorted(sorted(g) for g in section_bodies(secs))
