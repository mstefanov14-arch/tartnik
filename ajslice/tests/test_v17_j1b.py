"""v1.7 WP-J1b (Mike 2026-11-14 11:59: "Use the "as-defined" layer as the no-go"; asked how a pin's fit is judged:
"As designed, warn if tight") on SYNTHETIC parts: a pin that fits as designed stays when the preset's as-printed
estimate is short of the fit; the narrowing towards the fit as printed still runs first; the link carries the warning
as data (its record, its line, the GUI's link object, the op summary). `fit_as_printed` is patched, as
`test_v15_pins.py` does, so the measures are set by the test."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from ajslice.model import ProcessProfile
from ajslice.tests.test_v14_loop_pins import _pair, _run

SHORT_UM = 4.0          # the estimate the patched measure reports, µm a side (a test value, not a measurement)


@pytest.fixture(scope="module")
def p300():
    return ProcessProfile.from_nozzle(300)


def _short_measure(P, calls: list, clear_mm: float):
    real = P.fit_as_printed

    def short(*a, **k):
        out = real(*a, **k)
        calls.append(1)
        for v in out.values():
            v["clear_mm"] = clear_mm
        return out
    return short


@pytest.fixture(scope="module")
def short_run(p300):
    """The pair with every measure SHORT_UM clear: the narrowing rounds run, then the pin stays and warns."""
    import ajslice.optimize.pins as P
    mp = pytest.MonkeyPatch()
    calls: list = []
    mp.setattr(P, "fit_as_printed", _short_measure(P, calls, SHORT_UM / 1000.0))
    try:
        st, new, rep = _run(p300, _pair(), "SYNTH_j1b_short")
    finally:
        mp.undo()
    return st, new, rep, calls


@pytest.fixture(scope="module")
def good_run(p300):
    return _run(p300, _pair(), "SYNTH_j1b_good")


def _pin(rep):
    return next(x for x in rep.params["links"] if x.get("state") == "assemble")


def test_a_short_estimate_keeps_the_pin_and_sets_the_warning(short_run, p300):
    import ajslice.optimize.pins as P
    st, new, rep, calls = short_run
    e = _pin(rep)
    clear_um = P.pin_clearance_mm(p300)[0] * 1000
    fw = e["fit_warning"]
    assert e["fit_tight"] is True
    assert fw["tight"] is True and fw["preset"] == "300"
    assert fw["clear_um"] == pytest.approx(SHORT_UM) and fw["fit_um"] == pytest.approx(clear_um, abs=0.1)
    assert "it may print tight with this ink" in fw["text"] and "preset 300" in fw["text"]
    assert f"{SHORT_UM:.0f} µm (est.)" in fw["text"]
    assert rep.params["fit_warnings"] == [dict(fw, link=e["link"])]
    assert rep.params["fit_tight_loose"] == []
    assert rep.params["links_pins"] == 1 and rep.params["steps_over_limit"] == 0


def test_the_narrowing_still_happens_first(short_run, p300):
    """The FIT_ROUNDS rounds of narrowing (1.5 P4) run before the pin is kept: measured FIT_ROUNDS + 1 times, the pin
    narrower than as designed by the shortfalls."""
    import ajslice.optimize.pins as P
    st, new, rep, calls = short_run
    e = _pin(rep)
    clear_um = P.pin_clearance_mm(p300)[0] * 1000
    assert len(calls) == P.FIT_ROUNDS + 1
    assert e["design_clear_um"] == pytest.approx(clear_um + P.FIT_ROUNDS * (clear_um - SHORT_UM), abs=0.2)
    assert e["pin_um"] == pytest.approx(e["hole_um"] - 2 * e["design_clear_um"], abs=0.2)


def test_a_good_estimate_sets_no_warning(good_run):
    from ajslice.gui.design import links_of
    from ajslice.optimize.joints import link_lines
    st, new, rep = good_run
    e = _pin(rep)
    assert e["fit_tight"] is False and e["fit_warning"] is None
    assert rep.params["fit_warnings"] == [] and rep.params["fit_tight_loose"] == []
    assert "Warning" not in rep.summary and not any("may print tight" in w for w in rep.warnings)
    assert "may print tight" not in e["text"]
    assert all("warning" not in ln for ln in link_lines(rep))
    ln = links_of(SimpleNamespace(ops=[rep], stack=new))
    assert [x.warning for x in ln] == [""] * len(ln)


def test_the_warning_reaches_the_line_the_gui_and_the_op_summary(short_run):
    from ajslice.gui.design import links_of
    from ajslice.optimize.joints import LINE_MAX, link_lines
    st, new, rep, calls = short_run
    e = _pin(rep)
    fw = e["fit_warning"]
    assert "warning: " + fw["text"] in e["text"]                         # the link's own words (its *Why*)
    row = next(r for r in link_lines(rep) if r["link"] == e["link"])
    assert row["warning"] == fw and "may print tight with 300 (est.)" in row["line"]
    assert len(row["line"]) <= LINE_MAX and not row["line"].endswith("…")
    gl = links_of(SimpleNamespace(ops=[rep], stack=new))
    g = gl[e["link"] - 1]
    assert g.moves and g.warning == fw["text"] and fw["text"] in g.text  # a warning on a link that still moves
    assert fw["text"] in rep.summary                                      # the op summary
    assert any(fw["text"] in w for w in rep.warnings)
    assert any(fw["text"] in d for d in rep.details)


def test_a_kept_pin_that_fails_layers_keeps_its_pin_and_warns(p300, monkeypatch):
    """Where keeping a tight pin makes the design fail layers, the pin stays with its warning and the design goes on to
    the repair like any other; the estimate never makes the link loose.  Changed 2026-11-21 (1.7a package A3,
    FOLLOWUPS_v1.7a row H; Mike 2026-11-14 11:59, "As designed, warn if tight", and his go on 1.7a 2026-11-20 23:53):
    was "prints loose as in 1.6" — the link loose with "as printed its pin would sit … clear" as its reason and a
    `fit_tight_loose` record.  A link still prints loose here for a reason of the design itself (the support its
    failing layers need would stand in its partner's room: `test_v17_j7`), recorded there."""
    import ajslice.optimize.pins as P
    monkeypatch.setattr(P, "fit_as_printed", _short_measure(P, [], 0.0))
    monkeypatch.setattr(P, "_tight_design_fails", lambda secs, prof: [12])
    st, new, rep = _run(p300, _pair(), "SYNTH_j1b_fails")
    pins = [x for x in rep.params["links"] if x.get("state") == "assemble"]
    assert len(pins) == 1 and pins[0]["fit_tight"] and pins[0]["fit_warning"]["clear_um"] == 0.0
    assert not any("as printed its pin would sit" in (x.get("text") or "") for x in rep.params["links"])
    assert rep.params["fit_tight_loose"] == []


def test_the_narrowing_stops_at_one_drop_when_the_pin_fits_as_designed(p300, monkeypatch):
    """A shortfall larger than the room left: the pin narrows to one drop (the narrowest that prints) and stays,
    instead of vanishing — the design as defined decides [ASSUMED]."""
    import ajslice.optimize.pins as P
    monkeypatch.setattr(P, "fit_as_printed", _short_measure(P, [], -0.2))      # 200 µm overlap a side
    st, new, rep = _run(p300, _pair(), "SYNTH_j1b_onedrop")
    e = _pin(rep)
    # 2026-11-24, design rule (maintainer 01:09, "sounds fine", read as yes to lowering [ASSUMED]): one drop is its printed width by
    # the drop model, 55 µm at preset 300 (ours; was one droplet's radius each side, 60 µm)
    assert e["pin_um"] == pytest.approx(2000 * P.one_drop_printed_mm(p300), abs=0.2) == pytest.approx(55.0, abs=0.2)
    assert e["fit_tight"] and e["fit_warning"]["clear_um"] == pytest.approx(-200.0)
    assert "overlap the hole by 200 µm (est.) a side" in e["fit_warning"]["text"]
