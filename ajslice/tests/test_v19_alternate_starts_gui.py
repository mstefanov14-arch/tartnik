"""Tartnik 1.9: the app's two print-order switches — *Alternate path start ends* and *Lead-in on closed loops* — sit
right under *Print order within a layer*, off by default, each with a plain one-line tooltip and no command line; they
reach the settings state and the slice request's cache key (only when on).  The switches act on the print order
(`lisp.order`), not on the slice; both wait for a print [VERIFY by a print]."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

KEYS = ("alternate_starts", "lead_in")


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_switches_sit_under_the_print_order_off_with_a_plain_tooltip(app):
    from ajslice.gui import settings as S
    s = S.SettingsPanel()
    rows = s._group_rows["rules"]
    i = rows.index(s.segs()["print_order"])
    assert [getattr(r, "key", None) for r in rows[i + 1:i + 3]] == list(KEYS)
    for key in KEYS:
        row = s.toggles()[key]
        assert not row.box.isChecked() and S.TOGGLES[key][2] is False
        label = S.TOGGLES[key][1]
        assert len(label.split()) <= 6
        tip = row.box.toolTip()
        assert tip == S.HELP[key] and "\n" not in tip and tip.endswith("(not yet checked by a print).")
        assert "CLI" not in tip and "--" not in tip and "[" not in tip
    st = s.state()
    assert (st.alternate_starts, st.lead_in) == (False, False)
    s.toggles()["alternate_starts"].box.setChecked(True)
    assert (s.state().alternate_starts, s.state().lead_in) == (True, False)
    s.toggles()["lead_in"].box.setChecked(True)
    assert (s.state().alternate_starts, s.state().lead_in) == (True, True)


def test_the_slice_key_carries_the_switches_only_when_on(app):
    from ajslice.gui.stl_panel import request_key
    from ajslice.gui.undo import key_label
    model = SimpleNamespace(sha="abc")
    size = SimpleNamespace(height_mm=0.1, scale=None, z_scale=None)
    st = SimpleNamespace(passes=1, cal=None, square_fillets=True, outline_only=False, thin="widen", order="nearest",
                         growth="auto", edge="auto", alternate_starts=False, lead_in=False)
    off = request_key(model, st, "300", size, "Part")
    assert len(off) == 15 and off[-1] == "auto"                     # the key as before
    st.alternate_starts = True
    assert request_key(model, st, "300", size, "Part") == off + ("alternate_starts",)
    st.lead_in = True
    assert request_key(model, st, "300", size, "Part") == off + ("alternate_starts", "lead_in")
    assert key_label("settings.toggles.alternate_starts") == "Alternate path start ends"
    assert key_label("settings.toggles.lead_in") == "Lead-in on closed loops"
