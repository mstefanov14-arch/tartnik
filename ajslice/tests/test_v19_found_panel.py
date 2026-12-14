"""
1.9 (row D2): "What Tartnik found" — the list `ajslice.found` reads from a part, and its panel in the app.

* Synthetic parts built here (SYNTH, nothing third-party), at preset 300 and 300-LFP: two linked bodies (a closed loop
  through a ring) → pins apply; one body with four through-loops and no links → "No pins: one body, no links"; a
  bore (a narrow column with a hole through it, open at the top); a front opening (two legs under a lintel).
* Every line is one caption line (≤ 100 characters); the intent recomposes the adaptation lines without reading the
  part again; a slice of another size is not read; the bar-network slot shows a finder's row.
* The panel offscreen: on its own, in the model card after a load and again after a slice, and at the top of the
  optimizer sheet (the intent recomposing its lines).
* The maintainer's models (third-party, read only, never copied) are read only when AJSLICE_TEST_MODELS names their
  folder: the cat, the manta and the Benchy each give the list checked by eye against what is known of each model.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shapely  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from ajslice import found as F  # noqa: E402
from ajslice.model import ProcessProfile  # noqa: E402
from ajslice.optimize.contracts import SectionStack  # noqa: E402

PRESETS = [pytest.param(300, id="p300"), pytest.param("300-LFP", id="p300LFP")]


def _prof(preset):
    return ProcessProfile.from_nozzle(preset)


def _stack(secs, name: str, h: float = 0.002) -> SectionStack:
    return SectionStack(sections=list(secs), z_mm=[(k + 0.5) * h for k in range(len(secs))], layer_height_mm=h,
                        name=name)


def _ring(r0: float, r1: float, c=(0.0, 0.0)):
    return Point(c).buffer(r1, 64).difference(Point(c).buffer(r0, 64))


def _linked_pair() -> SectionStack:
    """SYNTH: a ring (layers 5–9) and a closed loop through its hole — a post inside, a post outside, a bar under and a
    bar over the ring: two bodies, one link, each held by the other."""
    ring = _ring(0.08, 0.15)
    post_in, post_out = box(-0.02, -0.02, 0.02, 0.02), box(0.23, -0.02, 0.27, 0.02)
    bar = box(-0.02, -0.02, 0.27, 0.02)
    secs = []
    for k in range(15):
        parts = [bar] if (k <= 2 or k >= 12) else [post_in, post_out]
        if 5 <= k <= 9:
            parts.append(ring)
        secs.append(shapely.union_all(parts))
    return _stack(secs, "SYNTH_found_link")


def _plate_mesh():
    """SYNTH: a 400 µm square plate 40 µm thick with four round holes through it (one body, four through-loops)."""
    import trimesh
    plate = box(0, 0, 0.4, 0.4)
    for x in (0.1, 0.3):
        for y in (0.1, 0.3):
            plate = plate.difference(Point(x, y).buffer(0.04, 32))
    return trimesh.creation.extrude_polygon(plate, 0.04)


def _bore() -> SectionStack:
    """SYNTH: a column 60 µm across with a 24 µm hole through it, 30 layers, open at the top."""
    return _stack([_ring(0.012, 0.03)] * 30, "SYNTH_found_bore")


def _arch() -> SectionStack:
    """SYNTH: two legs 100 µm apart under a lintel — one body with a front opening closed above."""
    legs = shapely.union_all([box(0, 0, 0.06, 0.06), box(0.16, 0, 0.22, 0.06)])
    return _stack([legs] * 30 + [box(0, 0, 0.22, 0.06)] * 15, "SYNTH_found_arch")


def _one_line(fd) -> None:
    for ln in fd.facts + fd.adaptations:
        assert ln.text and "\n" not in ln.text and len(ln.text) <= 100, ln.text
    assert len(fd.summary()) <= 100 and "\n" not in fd.summary()


# --------------------------------------------------------------------------- #
# the list (Qt-free)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_two_linked_bodies_get_pins(preset):
    fd = F.gather(_linked_pair(), _prof(preset))
    assert fd.fact("bodies").count == 2
    links = fd.fact("links")
    assert links.count == 1 and "held" in links.text, links.text
    pins = fd.adaptation("pins")
    assert pins.applies is True and pins.text.startswith("Pins: 1 link between 2 bodies"), pins.text
    assert fd.adaptation("solid").applies is True and fd.adaptation("solid").text.startswith("Solid body")
    assert fd.adaptation("support").applies is False                # a linked model: no support on its own
    for key in ("thicken", "coarser", "scallops"):                  # … and no pattern operator
        assert fd.adaptation(key).applies is False
    _one_line(fd)


@pytest.mark.parametrize("preset", PRESETS)
def test_one_body_with_loops_and_no_links_gets_no_pins(preset):
    prof = _prof(preset)
    st, m2 = F.stack_for(_plate_mesh(), prof, target_height_mm=0.04)
    fd = F.gather(st, prof, mesh=m2)
    assert fd.fact("bodies").text == "1 body · 4 through-loops"
    assert fd.readings.loops == 4
    assert fd.adaptation("pins").applies is False
    assert fd.adaptation("pins").text == "No pins: one body, no links"
    assert fd.adaptation("solid").text == "No solid design: one body, no links to bridge"
    assert fd.fact("holes").count == 4
    _one_line(fd)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_bore_is_found_against_the_width_it_needs(preset):
    fd = F.gather(_bore(), _prof(preset))
    b = fd.fact("bores")
    assert b.count == 1 and b.status == "warn", b.text
    assert b.text.startswith("1 bore 24 µm across") and "needs 34 µm" in b.text, b.text
    w = fd.adaptation("widen")
    assert w.applies is None and "1 bore under 34 µm" in w.text and "Slice" in w.text, w.text
    _one_line(fd)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_front_opening_is_found(preset):
    fd = F.gather(_arch(), _prof(preset))
    o = fd.fact("openings")
    assert o.count == 1 and o.text.startswith("1 front · 100 µm wide"), o.text
    assert fd.fact("bodies").count == 1
    assert fd.adaptation("pins").text == "No pins: one body, no links"
    _one_line(fd)


def test_the_intent_recomposes_the_lines_without_reading_again():
    fd = F.gather(_arch(), _prof(300))
    solid = F.compose(fd.readings, intent="solid")
    assert solid.readings is fd.readings
    assert solid.adaptation("lowpoly").text == "No low-poly: Maximize volume uses solid supports"
    assert solid.adaptation("solid").applies is True
    assert [ln.text for ln in solid.facts] == [ln.text for ln in fd.facts]


def test_a_slice_of_another_size_is_not_read():
    from ajslice.pipeline import slice_sections
    prof = _prof(300)
    small = _arch()
    res = slice_sections(small, prof, name="SYNTH_found_arch")
    tall = _stack(list(small.sections) + [small.sections[-1]] * 5, "SYNTH_found_arch_tall")
    fd = F.gather(tall, prof, result=res)
    assert not fd.sliced and any("another size" in n for n in fd.notes), fd.notes
    fd2 = F.gather(small, prof, result=res, readings=F.gather(small, prof).readings)
    assert fd2.sliced and fd2.readings.codes is not None
    assert fd2.adaptation("widen").applies is False                 # no bore, no hole: nothing to widen


def test_the_bar_network_slot_shows_a_finders_row():
    def finder(stack, profile, mesh=None, cancel=None):
        return {"network": True, "text": "A thin-bar network · 9 loops", "detail": "test", "source": "a test finder"}
    F.register_network_finder(finder)
    try:
        fd = F.gather(_arch(), _prof(300))
        nw = fd.fact("networks")
        assert nw is not None and nw.text == "A thin-bar network · 9 loops" and nw.count == 1
    finally:
        F._NETWORK_FINDERS.remove(finder)
    nw = F.gather(_arch(), _prof(300)).fact("networks")
    assert nw is None or nw.count == 0                              # no finder, or the optimizer's own: no network


def _network_finder() -> bool:
    """This build has the optimizer's thin-bar network finder (row D1d)."""
    try:
        from ajslice.optimize import networks
    except ImportError:
        return False
    return hasattr(networks, "find_bar_network")


# --------------------------------------------------------------------------- #
# the panel (offscreen)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_panel_shows_the_list(qapp):
    from ajslice.gui.found_panel import FoundPanel
    fd = F.gather(_linked_pair(), _prof(300))
    p = FoundPanel(expanded=True)
    p.set_found(fd)
    lines = p.plain_lines()
    assert "Pins: 1 link between 2 bodies, 2 held" in lines
    assert any(t.startswith("Not found: ") for t in lines)          # the facts found none of, in one line
    assert len(p.adapt_lines) == len(fd.adaptations) == 9
    assert p.summary.text() == fd.summary() and len(p.summary.text()) <= 100
    assert p.section.content.property("uiText") == "detail"
    assert all(w.toolTip() for w in p.adapt_lines)                  # the why behind each line
    p.set_busy()
    assert p.status.isVisibleTo(p) and p.plain_lines() == lines      # the last list stays while the next is read
    p.clear()
    assert p.isHidden() and p.lines() == []


def test_a_size_too_large_to_slice_without_asking_is_not_read(qapp):
    """The size as loaded can be thousands of layers (a file in millimetres): the part is not cut into them just to
    list what it holds — the panel says so in one line, and reads again at a size that slices without asking."""
    from ajslice.gui.found_panel import FoundPanel, FoundRunner, too_large, too_large_text
    from ajslice.progress import LAYER_CONFIRM
    assert too_large(LAYER_CONFIRM + 1) and not too_large(LAYER_CONFIRM) and not too_large(None)
    p = FoundPanel()
    r = FoundRunner(p)
    r.hold(too_large_text(62592))
    assert p.status.text() == "Not read at 62,592 layers: it is read at a size that slices without asking."
    assert len(p.status.text()) <= 100 and p.lines() == [] and not r.busy()
    r.request("SYNTH", _arch(), _prof(300), {})                      # a stack is read as it is (no size)
    assert r.wait(60)
    assert p.found is not None and p.found.fact("openings").count == 1
    r.bg.shutdown()


@pytest.mark.slow
def test_the_model_card_and_the_optimizer_sheet_show_the_list(qapp, tmp_path, monkeypatch):
    from ajslice.tests.test_gui_app import TILT30, _build_win, _close_win, load, pump, slice_and_wait
    w = _build_win(tmp_path, monkeypatch)
    try:
        load(w, TILT30)
        card = w.model_card
        assert card.wait_found(120)
        pump(0.1)
        assert card.found.isVisibleTo(w) and not card.found.section.expanded()      # folded in the inspector
        assert card.found.found is not None and not card.found.found.sliced
        assert "No pins: one body, no links" in card.found.plain_lines()
        assert card.found.summary.text().endswith("after a slice")
        card.found.section.set_expanded(True)                                # the app's text rules, unfolded
        pump(0.1)
        assert not _text_rule_failures(w, tmp_path, "found in the card")
        slice_and_wait(w)
        assert card.wait_found(120)
        pump(0.1)
        assert card.found.found.sliced                                       # read again with the slice
        assert card.found.found.adaptation("support").applies is True
        w.open_optimizer()
        pump(0.1)
        sh = w._opt_sheet
        assert sh.found_runner.wait(120)
        pump(0.1)
        lay = sh.pages.widget(0).layout()
        assert lay.indexOf(sh.found) < lay.indexOf(sh.intent)                # at the top of the setup page
        assert sh.found.isVisibleTo(sh) and sh.found.section.expanded()
        assert "No pins: one body, no links" in sh.found.plain_lines()
        sh.intent.set_current("solid", emit=True)
        pump(0.05)
        assert "No low-poly: Maximize volume uses solid supports" in sh.found.plain_lines()
        assert not _text_rule_failures(w, tmp_path, "found in the optimizer sheet")
    finally:
        _close_win(w)


def _text_rule_failures(w, tmp_path, label: str) -> list[str]:
    """The UI-text test's rules (`test_v13_ui_text.check`) on what the panel shows."""
    from ajslice.tests import test_v13_ui_text as UT
    seen = [it for r in UT.top_levels(w) for it in UT.walk(r) if "FoundPanel" in it.path and it.kind != "tip"]
    assert len(seen) >= 10, [it.path for it in seen]                # the panel's lines are walked
    return [d for d in UT.check(UT.top_levels(w), label, "dark", UT.user_names(tmp_path, w)) if "FoundPanel" in d]


# --------------------------------------------------------------------------- #
# the maintainer's models (third-party; read only when AJSLICE_TEST_MODELS names their folder)
# --------------------------------------------------------------------------- #
def _model(name: str) -> Path:
    root = os.environ.get("AJSLICE_TEST_MODELS", "")
    p = Path(root) / name if root else None
    if p is None or not p.is_file():
        pytest.skip(f"AJSLICE_TEST_MODELS does not hold {name}")
    return p


def _found(name: str, height_um: float, preset):
    import trimesh
    prof = _prof(preset)
    st, m2 = F.stack_for(trimesh.load(str(_model(name)), force="mesh"), prof, target_height_mm=height_um / 1000.0)
    fd = F.gather(st, prof, mesh=m2)
    _one_line(fd)
    return fd


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_cat(preset):
    """The Voronoi cat at 500 µm: one closed body with 282 through-loops, no links; its bar network once the finder
    is in this build."""
    fd = _found("cat.stl", 500.0, preset)
    assert fd.fact("bodies").text == "1 body · 282 through-loops"
    assert fd.adaptation("pins").text == "No pins: one body, no links"
    if _network_finder():                                           # the network: its row and its three designs
        nw = fd.fact("networks")
        assert nw is not None and nw.count == 1 and "282 through-loops" in nw.text, (nw, fd.notes)
        assert fd.adaptation("thicken").applies is True and fd.adaptation("thicken").text.startswith("Thickened")
        assert fd.adaptation("solid").later == "run" and fd.adaptation("coarser").later == "run"
    else:
        assert fd.fact("networks") is None and fd.adaptation("solid").applies is False


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_manta(preset):
    """The manta at 200 µm: six bodies, linked and all held — pins and the bridged Solid body, nothing else."""
    fd = _found("manta.stl", 200.0, preset)
    assert fd.fact("bodies").count == 6
    links = fd.fact("links")
    assert links.count >= 5 and links.text.endswith("all held together"), links.text
    assert fd.adaptation("pins").applies is True and fd.adaptation("solid").applies is True
    assert fd.adaptation("support").applies is False
    assert all(fd.adaptation(k).applies is False for k in ("thicken", "coarser", "scallops", "widen", "pointed"))


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_benchy(preset):
    """The Benchy at 500 µm: one body, a front and a side opening, the cabin (a room under a roof), the chimney's
    bore, the hull's lettering as shallow recesses; no links."""
    fd = _found("benchy.stl", 500.0, preset)
    assert fd.fact("bodies").count == 1
    assert fd.fact("openings").text.startswith("1 front and 1 side")
    assert fd.fact("rooms").count == 1 and fd.fact("bores").count == 1
    assert "shallow recesses" in fd.fact("holes").text
    assert fd.adaptation("pins").text == "No pins: one body, no links"
    assert fd.adaptation("pointed").applies is None                 # the slice tells whether the cabin's roof bridges
