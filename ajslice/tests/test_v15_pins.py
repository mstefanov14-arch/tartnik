"""v1.5 pins (Mike 2026-11-09 11:51) on SYNTHETIC parts: the wall under a loop is the loop's fullest slice extruded up
from the base (P1), the pad is at most 10 layers (P2), and a pin wider than one solid Arc is a traced circular print
(P3)."""
from __future__ import annotations

import pytest
import shapely
import shapely.affinity as aff

from ajslice.model import ProcessProfile
from ajslice.tests.test_v14_loop_pins import RING_C, RING_IN, _pair, _run


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)


@pytest.fixture(scope="module")
def run(p300):
    return _run(p300, _pair(), "SYNTH_v15_pair")


def _loop_part(new, rep):
    from ajslice.optimize.hold import _body_at
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import section_bodies
    rec = next(r for r in rep.params["assembly"]["bodies"] if r["ids"][0] == 1)
    off = rec["offset_mm"]
    bodies = _body_sections(new, section_bodies(new.sections))
    bi = _body_at(bodies, [rec["point"][0] + off[0], rec["point"][1] + off[1], int(rec["point"][2])])
    return [aff.translate(s, -off[0], -off[1]) for s in bodies[bi]]


def test_the_wall_under_the_loop_is_the_fullest_slice_extruded(run, p300):
    """Mike 11:51: "up to the fullest slice so its an even layer" — from layer 0 to the ring's fullest layer the loop
    part's material round the hole is one and the same ring (the ring's legs no longer show below it)."""
    from ajslice.optimize.pins import PAD_L
    st, new, rep = run
    part = _loop_part(new, rep)
    hole = shapely.Point(RING_C).buffer(RING_IN, quad_segs=32)
    Rg = hole.buffer(PAD_L * p300.line_width_mm, quad_segs=32)
    top = part[30].intersection(Rg).difference(hole)                    # the fullest slice: the whole ring (30–49)
    assert top.area > 0
    for k in (0, 10, 20, 29):
        s = part[k].intersection(Rg).difference(hole)
        assert s.symmetric_difference(top).area < 0.02 * top.area, k   # the same ring on every layer below
        assert s.distance(shapely.Point(RING_C)) >= RING_IN - 1e-3, k   # the hole stays clear for the pin


def test_the_pad_is_at_most_ten_layers(run, p300):
    st, new, rep = run
    asm = rep.params["assembly"]
    assert asm["lift_layers"] <= 10
    assert {r["ids"][0]: r["dz_layers"] for r in asm["bodies"]} == {0: 0, 1: asm["lift_layers"]}
    e = next(x for x in rep.params["links"] if x.get("state") == "assemble")
    assert e["flange_um"] == pytest.approx(asm["lift_layers"] * p300.layer_height_mm * 1000, abs=0.1)


def test_a_wide_pin_is_a_traced_circular_print(run, p300):
    """Mike 11:51: "a circular print, or a pillar like we have on our test coupons, depending on the size" — the
    ring's 210 µm pin is too wide for one solid Arc, so the stack tells the slicer to trace it where it prints."""
    st, new, rep = run
    tr = new.meta.get("traced")
    assert tr and len(tr) == 1
    t = tr[0]
    e = next(x for x in rep.params["links"] if x.get("state") == "assemble")
    offa = next(r for r in rep.params["assembly"]["bodies"] if r["ids"][0] == 0)["offset_mm"]
    assert t["xy"] == pytest.approx((RING_C[0] + offa[0], RING_C[1] + offa[1]), abs=1e-3)   # the hole's inscribed centre
    assert t["k0"] == rep.params["assembly"]["lift_layers"] and t["k1"] > t["k0"]
    pin = new.sections[t["k0"] + 1].intersection(shapely.Point(t["xy"]).buffer(RING_IN))
    assert pin.area == pytest.approx(3.14159 * (e["pin_um"] / 2000.0) ** 2, rel=0.03)   # the pin's own disc


def _assembled(rep):
    return next(x for x in rep.params["links"] if x.get("state") == "assemble")


def test_each_pin_is_measured_as_printed(run, p300):
    """Mike 09:33: "pillar tolerances versus the hole, as the model vs the 'as printed' geometry make it look quite
    different" (P4) — the pin's deposit against its hole's deposit after the slice: the pin keeps the clearance as
    printed, and the link says so."""
    from ajslice.optimize.pins import FIT_TOL_UM, pin_clearance_mm
    st, new, rep = run
    e = _assembled(rep)
    fp = e["fit_printed"]
    clear_um = pin_clearance_mm(p300)[0] * 1000
    assert fp["hole_um"] is not None and fp["pin_um"] is not None
    assert e["hole_um"] == pytest.approx(2 * RING_IN * 1000, abs=1)      # the hole as modelled (no support narrows it)
    assert fp["hole_um"] == pytest.approx(e["hole_um"], abs=2)           # and it prints at that width
    assert fp["clear_um"] >= clear_um - FIT_TOL_UM
    assert e["design_clear_um"] == pytest.approx(clear_um)               # no narrowing needed here
    assert f"as printed {fp['clear_um']:.0f} µm" in e["text"]


def test_a_pin_short_as_printed_is_narrowed(p300, monkeypatch):
    """P4: when the deposit leaves less than the clearance, the pin narrows by the shortfall and is measured again."""
    import ajslice.optimize.pins as P
    real, calls = P.fit_as_printed, []

    def short_once(*a, **k):                                            # the first measure reads 4 µm short a side
        out = real(*a, **k)
        calls.append(1)
        if len(calls) == 1:
            for v in out.values():
                v["hole_mm"] -= 0.008
                v["clear_mm"] -= 0.004
        return out

    monkeypatch.setattr(P, "fit_as_printed", short_once)
    st, new, rep = _run(p300, _pair(), "SYNTH_v15_short")
    e = _assembled(rep)
    clear_um = P.pin_clearance_mm(p300)[0] * 1000
    assert len(calls) >= 2
    assert e["design_clear_um"] > clear_um + 2.0                          # the pin was narrowed by the shortfall
    assert e["pin_um"] == pytest.approx(e["hole_um"] - 2 * e["design_clear_um"], abs=0.2)
    assert "so that it prints" in e["text"]


def test_a_pin_that_never_fits_as_printed_stays_and_warns(p300, monkeypatch):
    """P4, changed 2026-11-14 by Mike's decision (11:59: "too pessimistic, pillars CAN be made at as little as 20-30
    microns in diameter if printing silver for instance. Don't overfit to our preset-inks. Use the "as-defined" layer
    as the no-go. So it might be too tight for LFP, but could work perfectly fine for others."; asked how a pin's fit is
    then judged: "As designed, warn if tight"). Was: still short after the narrowing rounds → the link prints loose
    and says why. Now: the narrowing rounds still run, then the pin STAYS (it fits as designed) and its link says, with
    the numbers, that the preset's estimate calls it tight — never a FAIL either way."""
    import ajslice.optimize.pins as P
    real = P.fit_as_printed

    def always_short(*a, **k):
        out = real(*a, **k)
        for v in out.values():
            v["clear_mm"] = 0.0
        return out

    monkeypatch.setattr(P, "fit_as_printed", always_short)
    st, new, rep = _run(p300, _pair(), "SYNTH_v15_never")
    pinned = [x for x in rep.params["links"] if x.get("state") == "assemble"]
    assert len(pinned) == 1                                               # the pin stays
    assert pinned[0]["fit_tight"] and pinned[0]["fit_warning"]["clear_um"] == 0.0
    assert "it may print tight" in pinned[0]["text"]                      # and its link says why it warns
    assert not rep.params["fit_tight_loose"]
