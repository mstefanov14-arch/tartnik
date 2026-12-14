"""Tartnik 1.9: the app names the two values the droplet stood for — the arc diameter (the circle the toolpath
draws, preset key `arc_diameter_um`) and the bead width (what one trace prints, `line_width_um`; the table by layer count
`line_width_by_layers`).  The labels, the help texts and the one-line summaries of the profile, at preset 300-LFP and at
preset 300.  No window is opened: the tables the widgets are built from are read."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]


@pytest.mark.tier0
def test_settings_and_presets_pages_label_the_two_values():
    from ajslice.gui import presets_page as PP
    from ajslice.gui import settings as S
    assert S.NUM["arc_diameter_um"][1] == "Arc diameter" and S.NUM["line_width_um"][1] == "Bead width"
    assert "toolpath" in S.HELP["arc_diameter_um"] and S.HELP["line_width_um"].startswith("Bead width")
    assert "4 × arc diameter" in S.HELP["pillar_max_diam_um"] and "arc diameter" in S.HELP["confirm"]
    assert PP.LABELS["arc_diameter_um"] == "Arc diameter" and PP.LABELS["line_width_um"] == "Bead width"
    assert PP.LABELS["line_width_by_layers"] == "Bead width by layers"
    rows = {r[0]: r[1] for r in PP.PROCESS_VALUES}
    assert rows["arc_diameter_um"] == "Arc diameter" and rows["line_width_um"] == "Bead width"
    shown = [lab for _f, lab, _u in PP.SHOWN] + [lab for _f, lab, *_ in S.NUM.values()]
    assert not any("droplet" in lab.lower() or "line width" in lab.lower() for lab in shown), shown


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_profile_lines_say_arc_diameter(preset):
    from ajslice.gui import adapters as A
    from ajslice.gui import optimizer as O
    from ajslice.model import ProcessProfile
    from ajslice.services import helpers as H
    p = (ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
         if preset == "300" else ProcessProfile.from_nozzle(preset))
    assert H.FIELD_LABELS["arc_diameter_um"] == "arc diameter" and H.FIELD_LABELS["line_width_um"] == "bead width"
    assert A.confirm_values_line(p).startswith("Arc diameter 30 µm · layer height ")
    assert A.confirm_values_line(p, short=True).startswith("Arc Ø 30 µm · layer ")
    assert " · arc diameter 30 µm · " in O.profile_line(preset, p)
    labels = {r["label"] for r in A.provenance_rows(p)}
    assert {"Arc diameter", "Bead width"} <= labels and "Droplet" not in labels
    kind, text = H.field_provenance(p, "pillar_max_diam_um")
    assert "4 × arc diameter = 120 µm" in text
    q = ProcessProfile.from_nozzle(p.nozzle_um, deposit_from_bead_width=True,
                                   **({} if preset != "300" else {"arc_diameter_um": 30.0}))
    assert "4 × bead width" in H.field_provenance(q, "pillar_max_diam_um")[1]
