"""
1.4 (2026-11-08) — the electrode options follow their prerequisites (docs/LATTICE.md §8, docs/USER_GUIDE.md).

The option was offered but unusable for node-based cells; with a strut lattice it appeared, opened the tab, then said
it needed the generated one first.  Options are enabled only after the steps they need, or done in parallel when
ticked.  Review R04 / R05 (the same cases, blind) and R11 / R16 (the lattice card).

* a node lattice (pillar-strut, the default cell) gets the battery check: its transport comes from the diffusion map;
  the score says where its numbers come from (one line, the reason in the tooltip) — before and after Generate alike,
  as the Echem tab says;
* *Battery check* on a lattice not yet generated generates it first (the app's own Generate, Cancel stops it) and
  the Echem tab waits for it (Run greyed); a generated one opens straight away;
* the Echem tab's unit-cell card says why a design has no 3D cell; with no design the battery card says what comes
  first; ticking *Show Echem tab* shows it, or says what comes first;
* the action bar shows the lattice's size and time above Generate (R11).
Synthetic inputs only.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ajslice import lattice as L  # noqa: E402
from ajslice.gui import echem_page as EP  # noqa: E402
from ajslice.gui import lattice_page as LP  # noqa: E402
from ajslice.model import ProcessProfile  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


def p40():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _battery_page(app_, family="pillar_strut", prof=None):
    page = LP.LatticePage()
    page.set_family(family)
    page.set_profile(prof or p40())
    page.hsa_box.setChecked(True)
    page.hsa_preset.setCurrentIndex(page.hsa_preset.findData("battery"))
    app_.processEvents()
    page._refresh_score()
    return page


@pytest.fixture(scope="module")
def node_plan():
    return L.lattice("pillar_strut", p40(), cell_um=400.0, nx=2, ny=2, cell="node")


# --------------------------------------------------------------------------- #
# the lattice card
# --------------------------------------------------------------------------- #
def test_the_preset_is_offered_once_the_box_is_ticked(qapp):
    page = LP.LatticePage()
    page.set_profile(p40())
    assert page.hsa_preset_row.isHidden()
    page.hsa_box.setChecked(True)
    assert not page.hsa_preset_row.isHidden() and page.hsa_preset.isEnabled()
    page.deleteLater()


def test_a_node_lattice_gets_the_battery_check_and_says_where_its_numbers_come_from(qapp, node_plan):
    page = _battery_page(qapp)
    assert page.values()["cell"] == "node"
    assert not page.battery_btn.isHidden() and page.battery_note.text() == LP.BATTERY_NEXT[False]
    from PySide6.QtWidgets import QLabel
    texts = [w.text() for w in page.score.findChildren(QLabel)]
    assert LP.NO_TABLE_TEXT in texts and "not available" not in " ".join(texts)
    row = next(w for w in page.score.findChildren(QLabel) if w.text() == LP.NO_TABLE_TEXT)
    assert "Pillars with node or pyramid struts" in row.toolTip()
    # the same rule before and after Generate, and the Echem tab's
    assert LP.hsa_metrics("pillar_strut", page._prof, page.values(), "battery") is None
    assert LP.hsa_metrics("pillar_strut", page._prof, page.values(), "battery", plan=node_plan) is None
    from ajslice.echem import design as ED
    assert ED.describe(node_plan, page._prof)["cell"] is None
    # once generated, the line says it opens the tab
    page.generated = {"plan": node_plan}
    page._refresh_score()
    assert page.battery_note.text() == LP.BATTERY_NEXT[True]
    for t in LP.BATTERY_NEXT.values():
        assert len(t) <= 100 and len(LP.NO_TABLE_TEXT.split()) <= 6
    page.deleteLater()


def test_every_family_offers_the_battery_check(qapp):
    for family, cell in (("pillar_strut", "pyramid"), ("pillar_strut", "x"), ("truss", "octet"), ("truss", "node"),
                         ("cellular", None)):
        page = _battery_page(qapp, family)
        if cell:
            page.form().set_value("cell", cell)
            page._refresh_score()
        assert not page.battery_btn.isHidden(), (family, cell)
        page.deleteLater()


def test_the_card_speaks_plain_words(qapp):
    """Review R16: the card's labels and placeholders in plain words, a tooltip on each."""
    page = LP.LatticePage()
    page.set_profile(p40())
    f = page.forms["pillar_strut"]
    labels = {n: r.label.text() for n, r in f.rows.items() if hasattr(r, "label")}
    assert labels["cell_um"] == "Pitch (pillar to pillar)" and labels["nz"] == "Tiers (cells stacked)"
    assert labels["trim_dia_um"] == "Trim to a disc" and labels["strut_angle_deg"] == "Strut angle, at least"
    assert f.fields["strut_angle_deg"].placeholderText() == "40 (preset)"
    assert "θ" not in " ".join(w.placeholderText() for w in f.fields.values() if hasattr(w, "placeholderText"))
    assert all(r.label.toolTip() for r in f.rows.values() if hasattr(r, "label"))
    page.deleteLater()


# --------------------------------------------------------------------------- #
# the Echem tab
# --------------------------------------------------------------------------- #
def test_the_tab_waits_for_a_lattice_on_its_way(qapp, node_plan):
    page = EP.EchemPage(gl=False)
    page.resize(1200, 900)
    page.show()
    page.set_pending()
    assert page.pending() and not page.busy_bar.isHidden()
    assert page.map_msg.text() == EP.PENDING_MAP and page.map_stack.currentIndex() == 1
    assert not page.battery.btn.isEnabled() and page.battery.status.text() == EP.PENDING_BATTERY
    page.set_design(node_plan, node_plan.profile)                          # the lattice arrives
    assert not page.pending() and page.busy_bar.isHidden()
    page.refresh()
    assert page.wait_idle(120)
    pump(0.2)
    st = page.state()
    assert st["map_shown"] and st["battery_ready"] and st["kind"] == "lattice"
    assert page.cell_msg.text() == "No 3D cell for struts on pillars"     # the reason, not a bare "no cell"
    page.shutdown()
    page.deleteLater()


def test_a_lattice_that_does_not_come_restores_the_tab(qapp):
    page = EP.EchemPage(gl=False)
    page.set_pending()
    page.set_pending(None)
    assert not page.pending() and page.busy_bar.isHidden()
    assert page.battery.status.text() == EP.NEEDS_DESIGN and not page.battery.btn.isEnabled()
    page.shutdown()
    page.deleteLater()


def test_each_design_says_why_it_has_no_3d_cell(node_plan):
    p = p40()
    assert EP.no_cell_text(node_plan)[0] == "No 3D cell for struts on pillars"
    octet = L.lattice("truss", p, cell_um=400.0, nx=1, ny=1, cell="octet", cell_shape="square")
    assert EP.no_cell_text(octet)[0] == "No 3D cell for octet cells"
    walls = L.lattice("cellular", p, cell_um=400.0, nx=2, ny=2, cell_shape="hex", layers=5)
    assert EP.no_cell_text(walls)[0].startswith("Walls: straight channels")
    assert EP.no_cell_text(None)[0] == EP.NO_CELL
    for d in (node_plan, octet, walls, None):
        line, tip = EP.no_cell_text(d)
        assert len(line) <= 100 and len(line.split()) <= 8 and tip


# --------------------------------------------------------------------------- #
# the window: Battery check generates first; the toggle shows the tab or says what comes first
# --------------------------------------------------------------------------- #
def _lattice_card(w, n=2):
    w.settings.set_values({"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0}, nozzle=300)
    w.settings.confirm.setChecked(True)
    pump(0.2)
    w.set_source("param")
    w.struct_card.kind.set_current("lattice", emit=True)
    pump(0.05)
    lp = w.struct_card.lattice
    lp.form().set_value("nx", n)
    lp.form().set_value("ny", n)
    lp.hsa_box.setChecked(True)
    lp.hsa_preset.setCurrentIndex(lp.hsa_preset.findData("battery"))
    pump(0.05)
    lp._refresh_score()
    return lp


def test_battery_check_generates_the_lattice_first_then_opens_echem(win):
    lp = _lattice_card(win)
    assert not lp.lattice_ready() and lp.battery_note.text() == LP.BATTERY_NEXT[False]
    lp.battery_btn.click()
    pump(0.1)
    page = win.ws.echem_page()
    assert win.settings.echem_tab() and win.ws.mode() == "echem"
    assert win.bg.busy("generate") and page.pending() and not page.battery.btn.isEnabled()
    settle(win, 240)
    assert wait(lambda: page.design is not None, 30)
    assert not page.pending() and lp.lattice_ready() and page.design is lp.generated["plan"]
    assert page.wait_idle(120)
    pump(0.2)
    assert page.state()["map_shown"] and page.battery.btn.isEnabled()      # the node lattice: from the cut
    assert lp.battery_note.text() == LP.BATTERY_NEXT[True]
    # a generated lattice opens straight away
    win.ws.set_mode("split")
    pump(0.05)
    lp.battery_btn.click()
    pump(0.05)
    assert win.ws.mode() == "echem" and not win.bg.busy("generate") and not page.pending()


def test_cancelling_the_generate_releases_the_tab(win):
    lp = _lattice_card(win, 10)
    lp.battery_btn.click()
    pump(0.3)
    page = win.ws.echem_page()
    assert page.pending()
    assert win.cancel_generate()
    pump(0.1)
    assert not page.pending() and page.battery.status.text() == EP.NEEDS_DESIGN


def test_ticking_show_echem_tab_shows_it_or_says_what_comes_first(win):
    win.settings.echem_row.box.setChecked(True)
    pump(0.1)
    msgs = [t.text.text() for t in win.toasts.toasts()]
    assert any(m.startswith("Echem tab on:") and len(m) <= 100 for m in msgs), msgs
    assert win.settings.echem_note.text() and len(win.settings.echem_note.text()) <= 100
    win.settings.echem_row.box.setChecked(False)
    lp = _lattice_card(win)
    lp.estimate_now()
    win.generate()
    settle(win, 240)
    assert win.ws.mode() != "echem"
    win.settings.echem_row.box.setChecked(True)                            # a design on screen: the tab opens
    pump(0.1)
    assert win.ws.mode() == "echem"


def test_the_estimate_sits_above_generate(win):
    lp = _lattice_card(win, 3)
    lp.estimate_now()
    win._update_action()
    bar = win.inspector.action
    txt = bar.estimate.text()
    assert txt.startswith("3 × 3 cells · ≈ ") and txt.endswith("(est.)") and bar.estimate.isVisibleTo(win)
    assert "What Generate will make" in bar.estimate.toolTip()
