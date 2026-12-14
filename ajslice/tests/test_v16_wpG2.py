"""
v1.6 WP-G2 — the live window's text rules hold when a layer also has a STRUT_DROP WARN (found at the WP-G merge: under
D1 the demo's leaning strut prints at its true width and every layer warns that its one drop covers half its section).

* one caption line (≤ 100 characters) in the layer panel; the rest of a two-reason sentence leads the Why dropdown;
* a check code with an underscore (STRUT_DROP, FILL_GAP, OPEN_MESH, STRUT_WIDTH, ONE_LINE) never shows as is — the
  app says its plain short name;
* no person's name or date in a flag's own message.

Every model here is SYNTHETIC (`fixtures/synthetic`); no third-party model is read.
"""
from __future__ import annotations

import os
import re
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from .test_v13_size import pump, qapp  # noqa: F401,E402  (fixtures)

REPO = Path(__file__).resolve().parents[2]
TILT30 = REPO / "fixtures" / "synthetic" / "SYNTH_cyl_tilt30_d60_h400.stl"
TWO = ("A column leans further than the ink can stack. A strut printed as one drop covers only 50 % of its section — "
       "slow the print speed well down at this layer.")
UNDERSCORE = ("STRUT_DROP", "FILL_GAP", "OPEN_MESH", "STRUT_WIDTH", "ONE_LINE")


@pytest.mark.parametrize("preset", [300, "300-LFP", "300-NMC"])
def test_a_strut_drop_flag_names_no_person_and_no_date(preset):
    from ajslice import pipeline
    from ajslice.model import ProcessProfile
    from ajslice.ui import _helpers as H
    prof = ProcessProfile.from_nozzle(preset)
    res = pipeline.slice_stl(TILT30, prof, scale=1.0)                  # as the demo: 400 µm tall, a Ø60 µm strut
    drops = [f for f in res.plan.flags if f.code == "STRUT_DROP"]
    assert drops                                     # (D1: the Ø60 µm strut at 30° prints one drop per layer)
    for f in drops:                                  # no name, no date; the WARN keeps what it says
        assert not re.search(r"\bMike\b|\d{4}-\d{2}-\d{2}", f.message), f.message
        assert "slow the print speed well down" in f.message and "[ASSUMED]" in f.message
    assert not re.search(r"\bMike\b|\d{4}-\d{2}-\d{2}", H.CODE_INFO["STRUT_DROP"][1])


def test_every_code_with_an_underscore_shows_by_its_short_name():
    from ajslice.gui import adapters as A
    from ajslice.ui import _helpers as H
    from ajslice.ui import plain as P
    codes = {c for c in set(H.CODE_INFO) | set(P.CODE_PLAIN) | set(P.INFO_CODES) | set(P.CODE_PRIORITY) if "_" in c}
    assert set(UNDERSCORE) <= codes
    for c in codes:
        short = H.code_short(c)
        assert short != c and "_" not in short, c
        assert c not in A.ui_marks(f"WARN {c} ×200 · {c}: meaning"), c
    assert A.ui_marks("FAIL ANGLE ×199 · OVERHANG ×1   WARN STRUT_DROP ×200") == \
        "FAIL ANGLE ×199 · OVERHANG ×1   WARN strut covered in part by one drop ×200"
    assert A.ui_marks("SYNTH_STRUT_DROP.stl") == "SYNTH_STRUT_DROP.stl"            # a file name stays whole
    assert A.ui_marks("because of STRUT_DROP: … at this layer (Mike 2026-11-04); the print") == \
        "because of strut covered in part by one drop: … at this layer; the print"


def test_a_layer_with_two_reasons_says_the_first_once():
    from ajslice.gui.adapters import LayerView, PlainLine, said_once
    lines = [PlainLine("fail", "Layers 1–199: a column leans further than the ink can stack.", k0=1)]
    lv = said_once(LayerView(k=41, n=200, header="", sentence=TWO), lines)
    assert lv.sentence.startswith("Part of layers 1–199 above. A strut printed as one drop")
    assert lv.sentence_tip == TWO
    other = said_once(LayerView(k=0, n=200, header="", sentence=TWO.replace("A column leans further than the ink can "
                                                                            "stack.", "The surface faces down.")),
                      lines)
    assert other.sentence.startswith("The surface faces down. A strut")


def test_the_layer_panel_shows_one_line_and_the_rest_in_its_why(qapp):
    from ajslice.gui.adapters import LayerView
    from ajslice.gui.inspector import LayerPanel
    from ajslice.ui import plain as P
    lp = LayerPanel()
    lp.resize(380, 700)
    lp.show()
    lv = LayerView(k=12, n=200, header="Layer 12 of 199", z_text="z = 25.0 µm", status="fail", sentence=TWO,
                   question="Why does layer 12 fail?", q_sev="fail", q_codes="ANGLE, STRUT_DROP",
                   text="It is WARN because of STRUT_DROP: strut P000 prints as one drop (Mike 2026-11-04).",
                   rationale=P.Rationale(heading="", rows=[("Checks", "ANGLE, STRUT_DROP")], bullets=["b1"]))
    lp.show_layer(lv)
    pump(0.05)
    shown = lp.sentence.text()
    assert shown == "A column leans further than the ink can stack." and len(shown) <= 100
    assert lp.sentence.toolTip() == TWO
    bullets = [w.text() for w in lp.why.bullets_w.findChildren(type(lp.sentence))]
    assert bullets and bullets[0].startswith("•  A strut printed as one drop covers only 50 %")
    texts = " ".join(w.text() for w in lp.findChildren(type(lp.sentence)) if w.isVisibleTo(lp)) + lp.text.text()
    assert "STRUT_DROP" not in texts and "Mike" not in texts and "2026-11-04" not in texts
    lp.close()
    lp.deleteLater()
    pump(0.05)


def test_the_navigator_readout_is_one_short_line(qapp):
    from ajslice.gui import navigator as N
    from ajslice.gui import viewdata as VD
    pd = types.SimpleNamespace(n=200, sev=["fail"] * 200, codes=[["ANGLE", "OVERHANG", "STRUT_DROP"]] * 200,
                               dz_um=2.0, z_um=lambda k: 1.0 + 2.0 * k, z_source=lambda: "slice plane",
                               play_stride=lambda: 1)
    nav = N.Navigator()
    nav.pd = pd
    nav.k = 199
    nav._readout()
    from PySide6.QtGui import QTextDocument
    d = QTextDocument()
    d.setHtml(nav.readout.text())
    plain = d.toPlainText().replace(" ", " ")
    assert len(plain) <= 100 and "column lean +2" in plain and "STRUT_DROP" not in plain
    assert "strut covered in part by one drop" in nav.readout.toolTip()
    assert VD.code_words(["STRUT_DROP"]) == ["strut covered in part by one drop"]
    nav.deleteLater()
    pump(0.05)
