"""
One height value on load (Tartnik 1.9, row B2).

* A model keeps its size as loaded (×1): the height box shows the file's own height, tagged "yours"; the program's
  height estimate (the minimum printable size) is one read-only line, "Tartnik estimate: H µm", and never fills the
  box by itself; there is no *Use the suggestion* on the card.
* The size row carries one tag: "yours" (as loaded, typed, a design's own size) or "estimate" (a height the program
  gave: the result's *Slice at H µm*, or a size from an earlier project or undo step that follows the estimate).
* Slice never offers another height: the large-slice confirm asks about the time only (Continue / Cancel).
* Undo and projects keep the size and its tag (`undo.size_state` / `apply_size_state`).

Offscreen, SYNTHETIC fixtures only; the window tests run at preset 300 and at preset 300-LFP.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

import trimesh  # noqa: E402

from ajslice.services import helpers as H  # noqa: E402

from .test_gui_app import load, pump, qapp, settle, type_into, wait, win  # noqa: E402,F401  (fixtures)

#: one window for this module, reset between tests (ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic"
#: 1,060 × 1,000 × 200 µm as loaded; its minimum printable size is larger than the file (×1.5 at preset 300)
PRISMS = FIX / "SYNTH_minscale_two_prisms.stl"
PRESETS = [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300lfp")]


def _preset(win, pid: str) -> None:
    n = next(o for o in H.nozzle_options() if str(o) == pid)
    win.settings.set_nozzle(n)
    pump(0.05)


def _card(qapp):
    from ajslice.gui.stl_panel import ModelSizeCard, memory_model
    card = ModelSizeCard()
    m = memory_model(trimesh.creation.box(extents=(2.0, 1.0, 0.25)), "SYNTH_box")      # 250 µm tall as loaded
    card.set_model(m)
    return card, m


def _profile(pid: str = "300"):
    from ajslice.model import ProcessProfile
    return ProcessProfile.from_nozzle(int(pid) if pid.isdigit() else pid)


SUG = {"scale": 1.6, "height_mm": 0.4, "n_layers": 200, "method": "min-printable-scale", "survive_fraction": 0.95,
       "notes": [], "source": "test"}


# --------------------------------------------------------------------------- #
# the card on its own
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_a_new_model_keeps_its_size_as_loaded_tagged_yours(qapp):
    card, _m = _card(qapp)
    assert card.size_src == "loaded" and card.mode.current() == "height"
    assert card.height.value() == pytest.approx(250.0) and card.scale.value() == pytest.approx(1.0)
    size = card.size_choice(_profile())
    assert size.scale == 1.0 and size.height_mm is None and not size.from_sugg       # exactly ×1, not a rounded height
    assert card.height_row.tag.text() == "yours" and card.scale_row.tag.text() == "yours"
    assert "as loaded" in card.height_row.tag.toolTip()
    req = card.size_request()
    assert req["mode"] == "height" and req["height_um"] == pytest.approx(250.0)


@pytest.mark.tier0
def test_the_estimate_is_a_read_only_line_and_never_fills_the_size(qapp):
    card, m = _card(qapp)
    card.prefill(m.sha, dict(SUG), _profile())
    assert card.size_src == "loaded" and card.height.value() == pytest.approx(250.0)       # the size stays
    assert card.estimate_line._text.text() == "<b>Tartnik estimate:</b> 400.0 µm"
    assert "Read only" in card.estimate_line.toolTip() and "×1.6" in card.estimate_line.toolTip()
    assert not hasattr(card, "use_sugg")                                               # no second way to take it
    assert card.size_choice(_profile()).scale == 1.0
    # the same estimate again (a profile edit that keeps its key) and a new one: the size still stays
    card.prefill(m.sha, dict(SUG, scale=1.7, height_mm=0.425, survive_fraction=0.9), _profile())
    assert card.size_src == "loaded" and card.height.value() == pytest.approx(250.0)
    # no estimate: said on the same line, the size unchanged
    card.prefill(m.sha, {"error": "no scale reaches the surviving fraction", "notes": []}, _profile())
    assert card.estimate_line._text.text().startswith("<b>Tartnik estimate:</b> none")


@pytest.mark.tier0
def test_the_tag_follows_where_the_size_came_from(qapp):
    card, m = _card(qapp)
    card.prefill(m.sha, dict(SUG), _profile())
    card.height.setValue(300.0)
    card._typed("height")
    assert card.size_src == "height" and card.height_row.tag.text() == "yours"
    card.use_height(410.0)                       # the result's *Slice at H µm*: a height the program gave
    assert card.size_src == "estimate" and card.height_row.tag.text() == "estimate"
    assert card.size_choice(_profile()).height_mm == pytest.approx(0.41)               # sliced as that height
    card.apply_suggestion(400.0)                 # (an earlier project's size that follows the estimate)
    assert card.from_suggestion() and card.height_row.tag.text() == "estimate"
    assert card.size_choice(_profile()).scale == pytest.approx(1.6)


@pytest.mark.tier0
def test_undo_and_projects_keep_the_size_and_its_tag(qapp):
    from ajslice.gui.undo import apply_size_state, size_state
    card, m = _card(qapp)
    card.prefill(m.sha, dict(SUG), _profile())
    st_loaded = size_state(card)
    assert st_loaded["size_src"] == "loaded" and st_loaded["height"] == pytest.approx(250.0)
    card.use_height(410.0)
    st_est = size_state(card)
    assert st_est["size_src"] == "estimate" and st_est["height"] == pytest.approx(410.0)
    assert apply_size_state(card, st_loaded)
    assert card.size_src == "loaded" and card.height_row.tag.text() == "yours"
    assert card.size_choice(_profile()).scale == 1.0
    assert apply_size_state(card, st_est)
    assert card.size_src == "estimate" and card.height_row.tag.text() == "estimate"
    assert card.height.value() == pytest.approx(410.0)
    # a size saved by an earlier version as "the suggestion" still follows the estimate, tagged so
    old = dict(st_loaded, size_src="suggestion")
    old.pop("height")
    old.pop("scale")
    assert apply_size_state(card, old)
    assert card.from_suggestion() and card.height_row.tag.text() == "estimate"
    assert card.height.value() == pytest.approx(400.0)


# --------------------------------------------------------------------------- #
# the window: load → Slice asks for a height at most once (here: never)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pid", PRESETS)
def test_load_then_slice_never_offers_another_height(win, pid):
    _preset(win, pid)
    load(win, PRISMS)
    mc = win.model_card
    sug = mc.suggestion()
    assert sug.get("scale") and float(sug["scale"]) > 1.0                      # the estimate is not the file's size
    assert mc.size_src == "loaded" and mc.height.value() == pytest.approx(200.0)     # the size stays as loaded
    assert mc.height_row.tag.text() == "yours"
    assert mc.estimate_line._text.text() == f"<b>Tartnik estimate:</b> {float(sug['height_mm']) * 1000.0:,.1f} µm"
    assert win.est is not None and win.est["scale"] == pytest.approx(1.0)
    req = win.current_request()
    assert req is not None and req["scale"] == 1.0 and req["height_mm"] is None
    # a large size of the user's own: the confirm asks about the time and offers no other height
    type_into(mc.height, "12000")
    settle(win)
    assert mc.size_src == "height" and mc.height_row.tag.text() == "yours"
    win.begin_slice()
    pump(0.1)
    act = win.inspector.action
    assert act.page() == "confirm"
    card = act.confirm
    assert not hasattr(card, "b_sug")
    texts = [card._text.text(), card.toolTip()]
    assert not any("suggest" in t.lower() for t in texts), texts
    assert "12,000.0 µm tall" in card._text.text()
    assert not win.bg.busy("estimate_sugg")                                    # no other size is being estimated
    win._confirm_cancel()
    assert mc.height.value() == pytest.approx(12000.0) and mc.size_src == "height"   # the size is still the user's
