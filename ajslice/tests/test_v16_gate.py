"""v1.6 (orchestrator, 2026-11-11): the 1.5 route — `optimize` falls back to the rooms as they are when the element
redesign held a room open on columns and no design built on it was offered.

Mike 2026-11-11 14:08: "nothing about what ive specified should revert functionality of 1.5".  Found by the
1.5-regression gate on his Benchy (470 µm, preset 300, preserve): 1.5.0 offered "Hollow support" (0 FAIL); 1.6 held
the cabin open on columns, every design built on that either failed or closed the cabin's front opening, and nothing
was offered.  The Benchy itself is a third-party model and stays out of the repo: the run is the orchestrator's check
(scratch); these tests pin the wiring.
"""
from __future__ import annotations

import dataclasses

import pytest

from ajslice.optimize import candidates as C
from ajslice.optimize import elements as EL


def _empty(rooms: bool) -> C.Candidates:
    r = C.Candidates([], notes=["nothing"], why="nothing prints")
    r.rooms_supported = rooms
    return r


def _one(tag: str) -> C.Candidates:
    r = C.Candidates([tag], notes=[f"{tag} note"])
    r.rooms_supported = False
    return r


@pytest.fixture
def calls(monkeypatch):
    seen: list = []

    def install(first, second):
        def fake(source, profile, **kw):
            seen.append(kw.get("keep_rooms", True))
            return first if len(seen) == 1 else second
        monkeypatch.setattr(C, "_optimize", fake)
        return seen
    return install


def test_rooms_held_open_and_nothing_offered_tries_the_15_route(calls):
    seen = calls(_empty(True), _one("design"))
    out = C.optimize(None, None, intent="preserve")
    assert seen == [True, False]                       # the 1.5 route: keep_rooms=False
    assert list(out) == ["design"]
    assert out.notes[0].startswith("Holding the room under the roof open on columns gave no design")
    assert "as 1.5 did" in out.notes[0]


def test_a_design_offered_runs_once(calls):
    seen = calls(_one("design"), _one("other"))
    out = C.optimize(None, None, intent="preserve")
    assert seen == [True] and list(out) == ["design"]


def test_no_room_held_open_runs_once(calls):
    seen = calls(_empty(False), _one("other"))
    out = C.optimize(None, None, intent="preserve")
    assert seen == [True] and len(out) == 0 and out.why == "nothing prints"


def test_the_15_route_offers_nothing_either_keeps_the_first_answer(calls):
    first = _empty(True)
    seen = calls(first, _empty(False))
    out = C.optimize(None, None, intent="preserve")
    assert seen == [True, False] and out is first     # the first run's why / suggestions / closest stay


def test_the_15_route_judges_copies_of_the_cached_elements():
    """The fallback resets viability on copies: the cached elements (the other intent reuses them) are untouched."""
    e = EL.Element(kind="hole", k0=3, k1=9, regions={}, width_mm=0.1, where_mm=(0.0, 0.0), roofed=True,
                   hollow="space", viable=True, redesign="supported", share_redesign=0.4, info={"columns": 1})
    c = dataclasses.replace(e, viable=None, redesign="", share_redesign=None, share_redesign_design=None, info={})
    assert (e.viable, e.redesign, e.share_redesign, e.info) == (True, "supported", 0.4, {"columns": 1})
    assert (c.viable, c.redesign, c.share_redesign, c.info) == (None, "", None, {})
    assert c.is_space and c.span == e.span


def test_the_loose_parts_design_carries_the_pin_chains_size_line():
    """v1.6.0 (Mike's manta at 220 µm, 2026-11-11 14:07: "Jointed · 5 loose parts"): the pin chain measured the loops
    (52–59 µm, a pin needs 90 µm, pins fit from about 390 µm tall, ours) but its design was dropped; the Loose parts
    fallback offered carries that record, so the card and the run say it.  A design with pins, or with its own record,
    is left alone."""
    from ajslice.optimize.contracts import OpReport
    from ajslice.optimize.pins import pin_size_line, pin_size_note, pin_size_of
    rec = {"links": [1, 2], "n": 2, "holes_um": [52.1, 59.1], "printed_um": 52.1, "need_um": 90.0, "height_um": 220.0,
           "fit_height_um": 390.0, "uniform": True, "capped_by_width": False}

    def cand(name, params):
        c = C.Candidate(name=name, intent="preserve", ops=[OpReport(op="articulate_chevron", params=params)], stack=None)
        return c
    loose = cand("Jointed · 2 loose parts", {"loose_only": True, "links": [{"state": "loose"}, {"state": "loose"}]})
    pins = cand("Jointed · 2 pins", {"links": [{"state": "assemble"}, {"state": "assemble"}]})
    solid = C.Candidate(name="Solid body", intent="preserve", ops=[OpReport(op="lowpoly_rigid")], stack=None)
    assert C.carry_pin_size([loose, pins, solid], rec) == 1
    assert pin_size_of(loose) == rec and pin_size_of(pins) is None and pin_size_of(solid) is None
    assert pin_size_note(loose) == ("Jointed · 2 loose parts: too small for pins: the loops are 52–59 µm across, a pin "
                                    "needs 90 µm. Pins fit when the model is about 390 µm tall (est.).")
    # (2026-11-14, work-package round 2: "Pins fit from about" → "Pins fit when the model is about" — the model's height; maintainer
    #  14:18 read the note as the pin's height; the coordinator's wording)
    assert pin_size_line(pin_size_of(loose)).startswith("Too small for pins")
    assert C.carry_pin_size([loose], None) == 0
