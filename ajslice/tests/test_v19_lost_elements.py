"""
1.9 (D1a, D1c, D1e, D1f) — a design that prints is offered even when it loses an element no printable design keeps;
an element under the element floor is reported, never a veto; a repair may close a gap inside one body, never one
between two bodies; the option "Allow elements that cannot print to be lost" (on by default).

SYNTHETIC geometry only, built here — never a third-party model.  Both presets: 300 (critical 40°, droplet 30 µm,
layer 2 µm) and 300-LFP (55° [ASSUMED]).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import types

import pytest

pytest.importorskip("shapely")

import shapely  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize.contracts import SectionStack  # noqa: E402

pytest.importorskip("PySide6")
from .test_gui_app import qapp  # noqa: E402,F401

H = 0.002
PRESETS = [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300lfp")]


def prof(key: str) -> ProcessProfile:
    if key == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(key)


def stk(secs, meta=None, name: str = "SYNTH_t") -> SectionStack:
    return SectionStack(list(secs), [(k + 0.5) * H for k in range(len(secs))], H, name, meta=dict(meta or {}))


# --------------------------------------------------------------------------------------------- D1c: the element floor
@pytest.mark.tier0
@pytest.mark.parametrize("key", PRESETS)
def test_the_element_floor_is_one_trace_across_or_two_layers(key):
    from ajslice.optimize import elements as EL
    p = prof(key)
    mt = float(p.min_trace_mm)

    def el(w_mm, k0, k1, kind="hole"):
        return EL.Element(kind=kind, k0=k0, k1=k1, regions={}, width_mm=w_mm, where_mm=(0.0, 0.0))
    one = EL.below_floor(el(0.016, 18, 18), p)               # a 16 µm hole on one layer: both reasons
    assert "16 µm across, under one trace" in one and "on 1 layer" in one, one
    assert EL.below_floor(el(0.5 * mt, 0, 40), p).startswith(f"{0.5 * mt * 1000:.0f} µm across")
    assert EL.below_floor(el(3 * mt, 10, 11), p) == "on 2 layers"
    assert EL.below_floor(el(2 * mt, 0, 5, "bore"), p) == ""          # a bore of two traces on six layers decides
    assert EL.below_floor(el(0.188, 0, 45, "front"), p) == ""         # a wide opening on many layers decides
    assert EL.FLOOR_TRACES == 1.0 and EL.FLOOR_LAYERS == 2
    from ajslice import assumptions as A
    assert A.find("FLOOR_TRACES", "ajslice.optimize.elements") is not None
    assert A.find("FLOOR_LAYERS", "ajslice.optimize.elements") is not None


@pytest.mark.tier0
@pytest.mark.parametrize("key", PRESETS)
def test_a_one_layer_hole_a_design_closes_is_reported_and_never_lost(key):
    """A design that fills a 16 µm hole on one layer and a wide hole on ten: the first is "floor" (said, never the
    gate's case), the second "lost" — and the design-only prescreen agrees."""
    from ajslice.optimize import elements as EL
    p = prof(key)
    small = Point(0.0, 0.0).buffer(0.008)
    big = box(0.25, -0.05, 0.35, 0.05)
    e1 = EL.Element(kind="hole", k0=3, k1=3, regions={3: small}, width_mm=0.016, where_mm=(0.0, 0.0),
                    share_print0=1.0)
    e2 = EL.Element(kind="hole", k0=0, k1=9, regions={k: big for k in range(10)}, width_mm=0.1, where_mm=(0.3, 0.0),
                    share_print0=1.0)
    solid = box(-0.5, -0.5, 0.5, 0.5)
    st = stk([solid] * 10)
    views = [solid] * 10
    js = EL.judge([e1, e2], st, None, p, height_um=20.0, views=(views, views))
    assert [j["status"] for j in js] == ["floor", "lost"], js
    assert "below the element floor" in js[0]["text"] and "on 1 layer" in js[0]["floor_why"], js[0]
    assert "floor_why" not in js[1]                          # (every other record as before)
    assert any("below the element floor" in t for t in EL.summary_lines(js))
    assert EL.lost_in_design([e1, e2], st, p) == [e2]
    # kept open, the small hole is simply kept
    open_views = [shapely.difference(solid, small)] * 10
    js2 = EL.judge([e1], st, None, p, height_um=20.0, views=(open_views, open_views))
    assert js2[0]["status"] == "kept", js2


# --------------------------------------------------------------------------------------------- D1a: the helpers
def _cand(name, lost_keys, *, unprintable=None):
    js = [{"kind": k, "k0": a, "k1": b, "where_um": [x, 0.0], "width_um": w, "status": "lost",
           "text": f"closes the {k} opening at layers {a}–{b} ({w:.0f} µm wide) (63 % open in the original's print, "
                   f"0 % in this one)"} for k, a, b, x, w in lost_keys]
    meta = {"elements_judged": js}
    return types.SimpleNamespace(name=name, stack=types.SimpleNamespace(meta=meta), ops=[])


@pytest.mark.tier0
def test_a_design_that_loses_more_than_another_printable_one_is_left_out():
    from ajslice.optimize import candidates as C
    bore = ("bore", 0, 5, -115.0, 59.0)
    front = ("front", 0, 45, 0.0, 188.0)
    side = ("side", 10, 30, 5.0, 90.0)
    a = _cand("A", [bore])
    b = _cand("B", [bore, front])                            # loses all A loses, and more: left out
    c = _cand("C", [side])                                   # loses something else: offered beside A
    assert [x.name for x in C.least_lost([a, b, c])] == ["A", "C"]
    rec = C.lost_records(a, [a, b, c])
    assert len(rec) == 1 and rec[0]["unprintable"] is False   # C keeps the bore (and loses the side opening)
    rec_b = C.lost_records(b, [a, b])                        # no other design keeps the bore; A keeps the opening
    assert {r["kind"]: r["unprintable"] for r in rec_b} == {"bore": True, "front": False}, rec_b
    a.stack.meta["elements_lost"] = C.lost_records(a, [a, b])
    assert C.lost_lines(a) == ["Loses the bore opening at layers 0–5 (59 µm wide): no design that prints keeps it "
                               "at this size"]
    assert C.lost_label("closes the bore near (-115, -3) µm at layers 0–5 (59 µm across) (11 % open in the "
                        "original's print, 79 % in its redesign's, 0 % in this one)") == \
        "the bore near (-115, -3) µm at layers 0–5 (59 µm across)"


# --------------------------------------------------------------------------------------------- D1e: the repair
def _tee(p):
    """One body: a stem 100 µm square, 30 layers, under a cap reaching 100 µm out to one side (10 layers); the gap
    under the cap is held open as a kept element would be (``keep_open_elements``)."""
    stem = box(-0.05, -0.05, 0.05, 0.05)
    cap = box(-0.05, -0.05, 0.15, 0.05)
    gap = box(0.05, -0.06, 0.16, 0.06)
    return stk([stem] * 30 + [cap] * 10, {"keep_open_elements": [gap if k < 30 else None for k in range(40)]})


@pytest.mark.parametrize("key", PRESETS)
def test_a_support_may_close_a_gap_inside_one_body_when_asked(key):
    from ajslice.optimize.envelope import label_bodies
    from ajslice.optimize.repair import fail_layers, repair_until_printable
    from ajslice.pipeline import slice_sections
    p = prof(key)
    st = _tee(p)
    res = slice_sections(st, p)
    assert fail_layers(res) == [30]
    _s0, _r0, res0 = repair_until_printable(st, p, res)                  # as before: the gap stays open, it fails
    assert fail_layers(res0) == [30]
    info: dict = {}
    s1, reps, res1 = repair_until_printable(st, p, res, close_inside_body=True, info=info)
    assert fail_layers(res1) == [], fail_layers(res1)
    assert info.get("inside_body") is True and info.get("inside_body_s", 0.0) >= 0.0
    closed = reps[0].params.get("closed_inside_body")
    assert closed and min(closed) >= 0 and max(closed) <= 29, closed
    assert any("close a gap inside one body" in d for d in reps[0].details), reps[0].details
    assert label_bodies(s1)[2] == 1
    from ajslice.optimize.candidates import inside_words
    assert inside_words(reps) == f"layers {min(closed)}–{max(closed)}"


@pytest.mark.parametrize("key", PRESETS)
def test_a_support_never_joins_two_bodies(key):
    """Body A (a stem under a cap reaching out) beside body B, 20 µm apart, under that cap: the only support for the
    cap would join them — with or without the inside-body rounds it is never built, and the bodies stay two."""
    from ajslice.optimize.envelope import label_bodies
    from ajslice.optimize.repair import fail_layers, repair_until_printable
    from ajslice.pipeline import slice_sections
    p = prof(key)
    stem = box(-0.05, -0.05, 0.05, 0.05)
    cap = box(-0.05, -0.05, 0.15, 0.05)
    b = box(0.07, -0.05, 0.15, 0.05)
    st = stk([shapely.union_all([stem, b])] * 22 + [stem] * 8 + [cap] * 10)
    assert label_bodies(st)[2] == 2
    res = slice_sections(st, p)
    gap = box(0.05, -0.05, 0.07, 0.05)
    for inside in (False, True):
        s1, _reps, res1 = repair_until_printable(st, p, res, close_inside_body=inside)
        assert fail_layers(res1), inside                     # still fails: the cap is not held through B
        assert label_bodies(s1)[2] == 2, inside
        for k in range(22):                                  # nothing added in the gap between the bodies
            assert s1.sections[k].intersection(gap).area < 1e-9, (inside, k)


# --------------------------------------------------------------------------------------------- D1a end to end
def _bridge(leg_um: float):
    """SYNTHETIC, one body: two legs 100 × 300 µm, `leg_um` tall, 200 µm apart, under a flat roof 400 × 300 × 40 µm
    (a front opening 200 µm wide under a bridge)."""
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("manifold3d")
    g, lh, r, lw, d = 0.2, leg_um / 1000.0, 0.04, 0.1, 0.3
    w = 2 * lw + g
    a = trimesh.creation.box((lw, d, lh))
    a.apply_translation((-w / 2 + lw / 2, 0, lh / 2))
    b = trimesh.creation.box((lw, d, lh))
    b.apply_translation((w / 2 - lw / 2, 0, lh / 2))
    c = trimesh.creation.box((w, d, r))
    c.apply_translation((0, 0, lh + r / 2))
    return trimesh.boolean.union([a, b, c], engine="manifold")


@pytest.mark.slow
@pytest.mark.parametrize("key", PRESETS)
def test_an_opening_no_printable_design_keeps_is_lost_and_named(key, qapp):
    """The roof over a 200 µm opening under 30 µm legs cannot be held at either angle without closing the opening:
    every design that prints closes it.  On (default): they are offered, each naming the opening it loses, the run's
    first note says why; the pane says it under its title.  Off: no design, as before."""
    from ajslice.gui.optimizer import CandidatePane, lost_pane_lines
    from ajslice.optimize import candidates as C
    p = prof(key)
    m = _bridge(30.0)
    h = float(m.extents[2])
    on = C.optimize(m, p, intent="preserve", target_height_mm=h, max_width_mm=8.0, name="SYNTH_bridge")
    assert len(on) and on.lost_offered, (on.why, on.notes[:4])
    assert on.notes[0] == C.LOST_OFFERED_NOTE
    for c in on:
        assert C._prints(c), c.name
        lost = c.stack.meta.get("elements_lost") or []
        assert lost and all(e["kind"] == "front" and e["unprintable"] for e in lost), (c.name, lost)
        assert C.lost_lines(c)[0].startswith("Loses the front opening at layers"), C.lost_lines(c)
        rec = C.candidate_record(c)
        assert rec["elements_lost"] and rec["lost_lines"] == C.lost_lines(c)
    pane = CandidatePane("A · x", candidate=on[0], gl=False)
    texts = [w._text.text() for w in pane.lost_rows]
    assert texts and texts[0].startswith("Lost: front opening, layers 0–"), texts
    assert "no design that prints keeps it" in texts[0] and len(texts[0]) <= 100, texts
    assert lost_pane_lines(on[0])[0][1].startswith("closes the front opening")
    off = C.optimize(m, p, intent="preserve", target_height_mm=h, max_width_mm=8.0, name="SYNTH_bridge",
                     allow_loss=False)
    assert not len(off) and not off.lost_offered
    assert "closed an element" in off.why or "closes an element" in off.why, off.why
    # each design offered had been said "not offered — it closes …": that line is taken back (the others stay)
    closes = [sum(1 for s_ in r.skipped if s_["reason"] == "elements") for r in (on, off)]
    assert closes[0] == closes[1] - len(on), (closes, len(on))


@pytest.mark.slow
def test_an_opening_a_printable_design_keeps_is_never_lost():
    """At preset 300 (40°) the same opening under 60 µm legs is kept (the support corbels in at the angle): the designs
    offered keep it, and a design that closes it is not offered (said in the notes)."""
    from ajslice.optimize import candidates as C
    p = prof("300")
    m = _bridge(60.0)
    res = C.optimize(m, p, intent="preserve", target_height_mm=float(m.extents[2]), max_width_mm=8.0,
                     name="SYNTH_bridge")
    assert len(res) and not res.lost_offered
    assert all(not C.element_losses(c) and not c.stack.meta.get("elements_lost") for c in res)
    assert C.LOST_OFFERED_NOTE not in res.notes


# --------------------------------------------------------------------------------------------- D1f: the option
@pytest.mark.tier0
def test_the_option_is_named_explained_on_by_default_and_reaches_the_run(qapp):
    from ajslice.gui import optimizer as O
    from ajslice.gui import settings_nav as N
    from ajslice.gui.illustrations import PANELS, TIPS, OptionPicture
    from ajslice.optimize import candidates as C
    import inspect
    assert O.LOSS_LABEL == "Allow elements that cannot print to be lost"
    assert O.TRIM_LABEL == "Also offer a trimmed design"
    assert len(O.LOSS_LINE) <= 100 and "\n" not in O.LOSS_LINE
    assert inspect.signature(C.optimize).parameters["allow_loss"].default is True
    assert O.run_params({"intent": "preserve", "allow_removal": False, "allow_loss": True}).get("allow_loss") is None
    assert O.run_params({"intent": "preserve", "allow_removal": False, "allow_loss": False})["allow_loss"] is False
    e = N.entry("opt.lose")
    assert e is not None and e.section == "optimizer" and e.picture == "lose" and N._note_line("lose") == O.LOSS_LINE
    assert [x.key for x in N.INDEX].index("opt.lose") < [x.key for x in N.INDEX].index("opt.trim")
    pic = OptionPicture("lose")
    pic.resize(260, pic.height())
    img = pic.grab().toImage()
    assert len({img.pixel(x, y) for x in range(0, 260, 7) for y in range(0, pic.height(), 5)}) > 4
    assert PANELS["lose"] == ("Model", "Offered") and TIPS["lose"].startswith("Illustration")


@pytest.mark.parametrize("off", [pytest.param(False, id="on"), pytest.param(True, id="off")])
def test_the_worker_passes_the_option_only_when_it_is_off(off):
    from ajslice.optimize import worker as WK
    seen: dict = {}

    class FakeC:
        @staticmethod
        def optimize(source, profile, *, intent, target_height_mm=None, max_width_mm=None, allow_removal=False,
                     progress=None, cancel=None, allow_loss=True):
            seen["allow_loss"] = allow_loss
            return []
    prm = {"intent": "preserve", "target_height_mm": 0.5, "max_width_mm": 8.0, "allow_removal": False}
    if off:
        prm["allow_loss"] = False
    try:
        WK.run_task(FakeC, object(), object(), prm, None)
    except Exception:                                        # (what follows the run needs a real result)
        pass
    assert seen["allow_loss"] is (not off)


def test_the_command_line_turns_it_off_by_name():
    from ajslice.cli import build_parser
    ap = build_parser()
    a = ap.parse_args(["optimize", "x.stl", "--intent", "preserve", "--out", "o"])
    assert a.allow_loss is True
    a = ap.parse_args(["optimize", "x.stl", "--intent", "preserve", "--out", "o", "--keep-every-element"])
    assert a.allow_loss is False
