"""The deposit check (`slicer.deposit_support`, package D5 of the 1.8 line): a printed piece that starts over nothing or
mostly over nothing is a WARN, judged on what prints, behind a switch that is off by default.

Every stack here is SYNTHETIC (shapes built in the test, mm); every test runs at presets 300 (the values) and
300-LFP, with the allowed step δ of the preset."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile, Severity
from ajslice.rules import morph as M
from ajslice.slicer import deposit_support as D

PRESETS = ("300", "300-LFP")


def profile(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def _z(n: int, h: float) -> list:
    return [(k + 0.5) * h for k in range(n)]


def _step(P: ProcessProfile) -> float:
    return M.allowed_step(P.layer_height_mm, P.critical_angle_deg)


def _run(P: ProcessProfile, layers: list, **kw) -> D.DepositSupportReport:
    return D.deposit_findings(layers, _z(len(layers), P.layer_height_mm), P.critical_angle_deg, **kw)


def _disc(x: float, y: float, r: float):
    return Point(x, y).buffer(r, quad_segs=32)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_pillar_has_no_finding(preset):
    P = profile(preset)
    rep = _run(P, [_disc(0.0, 0.0, P.line_width_mm / 2)] * 20)
    assert rep.findings == [] and rep.n_pieces == 19 and rep.shares == []


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cone_standing_on_its_tip_on_the_layer_below_has_no_finding(preset):
    P = profile(preset)
    d = _step(P)
    pad = [_disc(0.0, 0.0, 0.05)] * 5
    cone = [_disc(0.0, 0.0, 0.005 + 0.9 * d * i) for i in range(15)]     # widens within the angle
    rep = _run(P, pad + cone)
    assert rep.findings == []


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cone_whose_tip_starts_in_mid_air_starts_over_nothing(preset):
    P = profile(preset)
    d = _step(P)
    pad = [_disc(0.0, 0.0, 0.05)] * 5
    layers = list(pad) + [shapely.union_all([pad[0], _disc(0.3, 0.0, 0.005 + 0.9 * d * i)]) for i in range(15)]
    rep = _run(P, layers)
    assert [(f.k, f.kind) for f in rep.findings] == [(5, "nothing")]
    f = rep.findings[0]
    assert f.share == 1.0 and f.xy_mm[0] == pytest.approx(0.3, abs=1e-6) and f.step_mm == pytest.approx(d)
    assert "starts over nothing" in f.message() and "nothing to land on" in f.message()
    # the same layer is the island graph's one start event with the δ link (the calculus's (S), floating)
    g = M.island_graph(layers, d, quad_segs=16, area_eps=1e-14)
    assert [k for k, _i in g.of("start")] == [5]
    flags = D.deposit_support_flags(rep)
    assert [(fl.severity, fl.code, fl.k) for fl in flags] == [(Severity.WARN, D.CODE, 5)]


@pytest.mark.parametrize("preset", PRESETS)
def test_a_piece_half_off_a_ledge_is_mostly_over_nothing_above_the_threshold_only(preset):
    P = profile(preset)
    d = _step(P)
    w = 0.1
    ledge = box(0.0, 0.0, w, w)
    r = M.outer_radius(d, 16)
    thr = D.DEPOSIT_MOSTLY_SHARE

    def stack(share):                                   # a box of width w, moved so that `share` of it is past δ
        x0 = share * w + r
        return [ledge] * 3 + [box(x0, 0.0, x0 + w, w)]

    above = _run(P, stack(min(0.95, thr + 0.1)))
    assert [(f.k, f.kind) for f in above.findings] == [(3, "mostly")]
    assert above.findings[0].share == pytest.approx(min(0.95, thr + 0.1), abs=1e-3)
    assert "mostly over nothing" in above.findings[0].message()
    below = _run(P, stack(max(0.05, thr - 0.1)))
    assert below.findings == []
    assert below.shares and below.shares[0][2] == pytest.approx(max(0.05, thr - 0.1), abs=1e-3)
    # the threshold is an argument too (the share is measured either way)
    assert [f.kind for f in _run(P, stack(max(0.05, thr - 0.1)), share=0.01).findings] == ["mostly"]


@pytest.mark.parametrize("preset", PRESETS)
def test_a_seam_smaller_than_the_noise_area_is_not_a_piece(preset):
    P = profile(preset)
    from ajslice.slicer.support import NOISE_AREA_DROPLETS2
    noise = NOISE_AREA_DROPLETS2 * P.droplet_mm ** 2
    seam = box(0.4, 0.0, 0.4 + 1e-4, 1e-3)                              # 0.1 µm², as measured on a kr_base design
    layers = [_disc(0, 0, 0.05), shapely.union_all([_disc(0, 0, 0.05), seam])]
    assert [f.kind for f in _run(P, layers).findings] == ["nothing"]
    assert _run(P, layers, min_piece_mm2=noise).findings == []
    drop = _disc(0.4, 0.0, P.droplet_mm / 2)                           # one drop disc is larger: still judged
    layers = [_disc(0, 0, 0.05), shapely.union_all([_disc(0, 0, 0.05), drop])]
    assert [f.kind for f in _run(P, layers, min_piece_mm2=noise).findings] == ["nothing"]


@pytest.mark.parametrize("preset", PRESETS)
def test_the_first_layer_is_never_flagged(preset):
    P = profile(preset)
    rep = _run(P, [_disc(0.5, 0.5, 0.05)])
    assert rep.findings == [] and rep.n_layers == 0
    # a stack that starts higher: its first layer is not judged, the one above it is
    rep = D.deposit_findings([_disc(0, 0, 0.05), _disc(0.4, 0, 0.05)], [0.011, 0.011 + P.layer_height_mm],
                             P.critical_angle_deg, first=5)
    assert [(f.k, f.kind) for f in rep.findings] == [(6, "nothing")]
    # an empty layer below: what follows starts over nothing
    rep = _run(P, [_disc(0, 0, 0.05), None, _disc(0, 0, 0.05)])
    assert [(f.k, f.kind) for f in rep.findings] == [(2, "nothing")]


def _floating_stack(P: ProcessProfile):
    """SYNTHETIC: a 120 µm pad for 6 layers, and a second pad that starts in mid-air on layer 6."""
    from ajslice.optimize.contracts import SectionStack
    h = P.layer_height_mm
    a, b = box(0.0, 0.0, 0.12, 0.12), box(0.3, 0.0, 0.42, 0.12)
    secs = [a] * 6 + [shapely.union_all([a, b])] * 6
    return SectionStack(secs, _z(12, h), h, "SYNTH_floating_pad")


@pytest.mark.parametrize("preset", PRESETS)
def test_the_switch_off_gives_no_new_flag_and_on_only_adds_warnings(preset):
    from ajslice.pipeline import slice_sections
    P = profile(preset)
    st = _floating_stack(P)
    base = slice_sections(st, P)
    off = slice_sections(st, P, deposit_support=False)
    on = slice_sections(st, P, deposit_support=True)
    fl = lambda r: [(f.severity, f.code, f.k, f.message) for f in r.plan.flags]   # noqa: E731
    assert fl(off) == fl(base) and not any(f.code == D.CODE for f in off.plan.flags)
    assert "deposit_support" not in off.timings
    added = [f for f in on.plan.flags if f.code == D.CODE]
    assert [f for f in fl(on) if f[1] != D.CODE] == fl(off)
    assert added and all(f.severity == Severity.WARN for f in added)
    assert [(f.k, "starts over nothing" in f.message) for f in added] == [(6, True)]
    # nothing else changes: the same paths, columns and sections; the plan carries no deposit cache
    assert [(p.k, p.vertices) for p in on.plan.paths] == [(p.k, p.vertices) for p in off.plan.paths]
    assert [(c.id, c.centers) for c in on.plan.columns] == [(c.id, c.centers) for c in off.plan.columns]
    assert set(on.plan.__dict__) == set(off.plan.__dict__)          # no cache of the check left on the plan
    assert any(n.startswith("deposit check (as printed): 1 piece(s) start over nothing") for n in on.notes)
    st6 = {s.k: s for s in on.layer_status()}[6]
    assert D.CODE in st6.codes


def test_the_switch_is_off_by_default_on_the_command_line_and_the_threshold_is_registered():
    from ajslice import assumptions as A
    from ajslice.cli import build_parser
    p = build_parser()
    for argv in (["slice", "x.stl"], ["optimize", "x.stl", "--intent", "preserve", "--out", "o"]):
        assert getattr(p.parse_args(argv), "deposit_support", False) is False
        assert "deposit_support" not in vars(p.parse_args(argv))      # off: the recorded arguments are as before
        assert p.parse_args(argv + ["--deposit-support"]).deposit_support is True
    a = A.find("DEPOSIT_MOSTLY_SHARE", "ajslice.slicer.deposit_support")
    assert a is not None and a.value() == pytest.approx(D.DEPOSIT_MOSTLY_SHARE * 100) and "[ASSUMED]" in a.source
