"""
1.4 (2026-11-08) — the Lattice page's simple builder (`gui/lattice_builder.py`, docs/LATTICE.md §8).

A design is made from the critical angle and the pillar diameter, with the height scaled; the lattice is built from
the unit cell, and a few sliders change its pitch while it updates — instead of an error when the numbers do not give
a viable geometry.

* the builder's numbers are the generator's (layers, the shallowest strut as built, the strut endpoints the preview
  draws), for every strut cell on both presets;
* every control snaps to the nearest buildable value and one line (≤ 100 characters) says what changed and why;
* whatever the builder shows builds (`lattice()` never refuses it), and an untouched builder leaves the full card
  exactly as it was (Generate makes the plan it made before for the same parameters);
* the page opens on the builder, the full card under Advanced (folded), a small 3 × 3 example.
Synthetic inputs only.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import os
import random

import pytest

from ajslice import lattice as L
from ajslice.gui import lattice_builder as B
from ajslice.model import ProcessProfile

STRUT_CELLS = [("pillar_strut", "node", "hex"), ("pillar_strut", "node", "square"), ("pillar_strut", "x", "square"),
               ("pillar_strut", "pyramid", "hex"), ("truss", "node", "square"), ("truss", "node", "hex"),
               ("truss", "diamond", "square"), ("truss", "octet", "square"), ("truss", "octet", "hex")]


@pytest.fixture(scope="module", params=["300", "300-LFP"])
def prof(request):
    if request.param == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle("300-LFP")                        # 55° [ASSUMED] in the preset table


def _kw(d, prof):
    v = B.to_values(d, prof)
    kw = {k: val for k, val in v.items() if not (k == "pillar_drops" and val is None)}
    return kw


def _build(kind, prof, kw):
    kw = dict(kw)
    a = kw.pop("cell_um")
    return L.lattice(kind, prof, cell_um=a, **kw)


# --------------------------------------------------------------------------- #
# the numbers are the generator's
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind,cell,shape", STRUT_CELLS)
def test_builder_numbers_are_the_generators(prof, kind, cell, shape):
    for pitch, height in ((400.0, None), (300.0, 900.0)):
        d, _notes = B.solve(B.Design(kind=kind, cell=cell, shape=shape, pitch_um=pitch, height_um=height, nx=1, ny=1),
                            prof)
        n = B.numbers(d, prof)
        plan = _build(kind, prof, _kw(d, prof))
        assert plan.n_layers == n["layers"], (kind, cell, pitch)
        assert n["built_deg"] == pytest.approx(min(plan.lattice_info["strut_angle_built_deg"]), abs=1e-9)
        assert n["built_deg"] >= float(prof.critical_angle_deg) - 1e-9            # struts at θc or more


@pytest.mark.parametrize("kind,cell,shape", STRUT_CELLS)
def test_preview_draws_the_generators_struts(prof, kind, cell, shape):
    """The preview's strut endpoints are the generator's own strut ends (`_build_struts`, c.ends) — 2 × 2 cells, the
    tiers as the generator splits a height."""
    dz = float(prof.layer_height_um)
    for pitch, height in ((400.0, None), (300.0, 900.0)):
        d, _ = B.solve(B.Design(kind=kind, cell=cell, shape=shape, pitch_um=pitch, height_um=height, nx=2, ny=2), prof)
        v = B.to_values(d, prof)
        ang, step, _src = L.strut_angle(prof, d.angle)
        hl = None if v["height_um"] is None else int(round(v["height_um"] / dz)) - 1
        res = L._build_struts(kind, cell, L._Grid(shape, pitch / 1000.0, 2, 2), k_base=0, nz=v["nz"],
                              height_layers=hl, step=step, dz=prof.layer_height_mm, r_strut=0.015, r_pillar=0.015,
                              node="plain", dz_um=dz)
        ends = {(round(ax * 1000, 2), round(ay * 1000, 2), round(ka * dz, 2), round(bx * 1000, 2),
                 round(by * 1000, 2), round(kb * dz, 2))
                for c in res["cols"] if c.role == "strut" for (ax, ay, ka), (bx, by, kb) in [c.ends]}
        geo = B.preview(d, prof, max_cells=2, max_tiers=99)
        assert {tuple(round(q, 2) for q in s) for s in geo["struts"]} == ends, (kind, cell, pitch)


def test_node_cell_height_follows_the_critical_angle(prof):
    """The square node cell: h ≥ √2 · tan θc · a, within one layer per strut level (docs/LATTICE.md §7)."""
    th = math.radians(float(prof.critical_angle_deg))
    for a in (150.0, 200.0, 400.0, 800.0):
        t = B.tier("truss", "node", "square", a, prof, None)
        need = math.sqrt(2.0) * math.tan(th) * a
        assert need - 1e-6 <= t["layers"] * float(prof.layer_height_um) <= need + 2 * float(prof.layer_height_um)


# --------------------------------------------------------------------------- #
# the snaps: the moved control takes the nearest buildable value, one line says why
# --------------------------------------------------------------------------- #
def _p40():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def test_an_angle_below_the_critical_angle_is_raised_and_said():
    p = _p40()
    d, notes = B.solve(B.Design(angle=35.0), p, "angle")
    assert d.angle is None and B.to_values(d, p)["strut_angle_deg"] is None
    assert notes and notes[0].startswith("Angle raised to 40°")
    d, notes = B.solve(B.Design(angle=95.0, height_um=20000.0, pitch_um=100.0), p, "angle")   # 89° fits 20 mm
    assert d.angle == B.ANGLE_MAX_DEG and "vertical strut is a pillar" in notes[0]
    d, notes = B.solve(B.Design(angle=95.0, height_um=20000.0, pitch_um=400.0), p, "angle")   # 89° needs 26 mm
    assert d.angle < B.ANGLE_MAX_DEG and notes[-1].startswith("Angle held at")


def test_a_pitch_below_the_clearance_is_raised_and_said():
    p = _p40()
    d, notes = B.solve(B.Design(pitch_um=50.0, drops=2, strut_drops=2), p, "pitch")
    assert d.pitch_um == 2 * 30.0 + 60.0                    # two 30 µm drops + the 60 µm clearance
    assert notes[0] == "Pitch raised to 120 µm so the pillars stand 60 µm apart."
    d, notes = B.solve(B.Design(kind="truss", cell="node", shape="square", pitch_um=10.0), p, "pitch")
    assert d.pitch_um == 90.0 and "nodes stand" in notes[0]


def test_a_pitch_too_wide_for_the_height_is_held_at_the_widest_that_fits():
    p = _p40()
    d, notes = B.solve(B.Design(pitch_um=700.0, height_um=390.0), p, "pitch")
    assert notes[0].startswith("Pitch held at") and "390 µm height" in notes[0]
    assert d.height_um == 390.0
    assert B._fits(d, p) and not B._fits(B.replace(d, pitch_um=d.pitch_um + 1.0), p)


def test_a_height_too_low_is_raised_to_one_cell():
    p = _p40()
    d, notes = B.solve(B.Design(pitch_um=400.0, height_um=60.0), p, "height")
    t = B.tier("pillar_strut", "node", "hex", 400.0, p, None)
    assert d.height_um == (t["layers"] + 1) * 2.0 == 390.0
    assert notes[0] == "Height raised to 390 µm: one node cell needs it at 40°."


def test_a_steeper_angle_than_the_height_allows_is_held():
    p = _p40()
    d, notes = B.solve(B.Design(pitch_um=400.0, height_um=500.0, angle=70.0), p, "angle")
    assert d.angle is not None and 40.0 < d.angle < 70.0 and notes[0].startswith("Angle held at")
    assert B._fits(d, p) and d.height_um == 500.0


def test_the_pillar_diameter_is_whole_drops():
    p = _p40()
    assert B.drops_for(30.0, p) == (1, None)
    n, line = B.drops_for(50.0, p)
    assert n == 2 and line == "Diameter set to 60 µm: whole drops of 30 µm."
    assert B.drops_for(5.0, p)[0] == 1 and "one drop" in B.drops_for(5.0, p)[1]
    assert B.drops_for(200.0, p)[0] == L.STRUT_DROPS_MAX
    d = B.set_drops(B.Design(), 2)
    v = B.to_values(d, p)
    assert v["strut_drops"] == 2 and v["pillar_drops"] is None      # the struts follow the pillars


def test_walls_snap_to_one_line_and_open_cells():
    p = _p40()
    d, notes = B.solve(B.Design(kind="cellular", cell="hex", shape="hex", wall_um=40.0, pitch_um=400.0,
                                height_um=40.0), p, "wall")
    assert d.wall_um is None and notes[0] == "Wall raised to 55 µm: one printed line."
    d, notes = B.solve(B.Design(kind="cellular", cell="triangle", shape="triangle", pitch_um=60.0, height_um=40.0),
                       p, "pitch")
    n = B.numbers(d, p)
    assert n["opening_um"] >= float(p.clearance_at_um(n["layers"])) - 1.0 and notes[0].startswith("Pitch raised to")


def test_the_width_mode_fills_the_width_with_whole_cells():
    p = _p40()
    d, notes = B.solve(B.Design(size="width", width_um=2000.0, pitch_um=400.0), p, "width")
    fp = B.footprint_um("pillar_strut", "hex", 400.0, d.nx, d.ny)
    assert max(fp) <= 2000.0 + 1e-6 and not notes
    assert max(B.footprint_um("pillar_strut", "hex", 400.0, d.nx + 1, d.ny)) > 2000.0
    d2, _ = B.solve(B.replace(d, pitch_um=200.0), p, "pitch")
    assert d2.nx > d.nx                                    # the same width holds more cells at a smaller pitch
    d3, notes = B.solve(B.Design(size="width", width_um=100.0), p, "width")
    assert d3.nx == d3.ny == 1 and notes[0].startswith("Width raised to")


def test_a_trimmed_wall_grid_gets_the_cells_that_cover_the_circle():
    p = _p40()
    d, notes = B.solve(B.Design(kind="cellular", cell="hex", shape="hex", pitch_um=300.0, height_um=40.0, nx=2, ny=2),
                       p, "cells", trim_um=1200.0)
    need = L.lattice_limits("cellular", p, cell_um=300.0, cell_shape="hex", trim_dia_um=1200.0)["trim_min_cells"]
    assert d.nx == d.ny == need and "trim circle" in notes[0]


def test_every_line_is_one_short_plain_sentence():
    p = _p40()
    cases = [(B.Design(angle=10.0), "angle"), (B.Design(angle=120.0, height_um=20000.0), "angle"),
             (B.Design(pitch_um=5.0), "pitch"), (B.Design(pitch_um=9000.0, height_um=20000.0), "pitch"),
             (B.Design(pitch_um=900.0, height_um=200.0), "pitch"), (B.Design(height_um=3.0), "height"),
             (B.Design(height_um=99999.0), "height"), (B.Design(height_um=401.0), "height"),
             (B.Design(nx=0, ny=999), "cells"), (B.Design(kind="truss", cell="diamond", shape="hex"), "cell"),
             (B.Design(size="width", width_um=10.0), "width")]
    seen = 0
    for d, touched in cases:
        _d, notes = B.solve(d, p, touched)
        for t in notes:
            seen += 1
            assert len(t) <= 100 and "\n" not in t and "(ours)" not in t and "Mike" not in t, t
    assert seen >= len(cases) - 1


# --------------------------------------------------------------------------- #
# whatever is shown builds; an untouched builder changes nothing
# --------------------------------------------------------------------------- #
def test_every_snapped_design_builds(prof):
    """A seeded sweep of unbuildable choices: each snaps to a design `lattice()` builds (it raises on a refusal or a
    FAIL), with its struts at the critical angle or more."""
    rnd = random.Random(14)
    for _ in range(12):
        kind, cell, shape = rnd.choice(STRUT_CELLS)
        d = B.Design(kind=kind, cell=cell, shape=shape, pitch_um=rnd.uniform(20.0, 900.0),
                     height_um=rnd.uniform(4.0, 900.0), angle=rnd.choice([None, rnd.uniform(20.0, 95.0)]),
                     drops=rnd.randint(1, 3), nx=1, ny=1)
        d.strut_drops = d.drops
        touched = rnd.choice(["pitch", "height", "angle", "drops", ""])
        d2, _ = B.solve(d, prof, touched)
        plan = _build(kind, prof, _kw(d2, prof))
        assert min(plan.lattice_info["strut_angle_built_deg"]) >= float(prof.critical_angle_deg) - 1e-6
    for shape in ("hex", "square", "triangle"):
        d2, _ = B.solve(B.Design(kind="cellular", cell=shape, shape=shape, pitch_um=rnd.uniform(10.0, 120.0),
                                 wall_um=rnd.uniform(10.0, 90.0), height_um=20.0, nx=2, ny=2), prof, "pitch")
        _build("cellular", prof, _kw(d2, prof))


def test_an_untouched_builder_leaves_the_card_as_it_was(prof):
    for kind in L.OFFERED_KINDS:
        defaults = {p["name"]: p["default"] for p in L.lattice_params(kind) if p["name"] != "name"}
        cases = [dict(defaults), dict(defaults, cell_um=250.0, nx=4, ny=2)]
        if kind != "cellular":
            cases.append(dict(defaults, height_um=1000.0, nz=1))           # fewer tiers than fit: kept
        for vals in cases:
            d = B.from_values(kind, vals, prof)
            d2, notes = B.solve(d, prof, "")
            assert not notes, (kind, notes)
            out = B.to_values(d2, prof)
            assert {k: vals.get(k) for k in out} == out, (kind, vals, out)


# --------------------------------------------------------------------------- #
# the page (offscreen)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def LP_body(page):
    from ajslice.gui import lattice_page as LP
    return LP.body_layers(page.kind(), page._prof, page.values())


def _page(app, prof=None):
    from ajslice.gui import lattice_page as LP
    page = LP.LatticePage()
    page.resize(420, 1600)
    page.show()
    page.set_profile(prof or _p40())
    app.processEvents()
    return page


def test_the_page_opens_on_the_builder_with_a_small_example(app):
    page = _page(app)
    assert page.builder.isVisibleTo(page) and not page.advanced.expanded()
    assert page.stack.parentWidget() is page.advanced.content                 # the full card: under Advanced
    v = page.values()
    assert (v["nx"], v["ny"]) == (3, 3)                                      # a small example
    assert page.builder.design.height_um is None and page.builder.note() == ""          # auto: one tier
    assert B.numbers(page.builder.design, page._prof)["height_um"] == 390.0
    assert page.invalid_reason() is None
    page.deleteLater()


def test_a_slider_snaps_writes_the_card_and_says_why(app):
    page = _page(app)
    b = page.builder
    b.pitch.slider.setValue(500)                                             # auto height: it follows the cell
    app.processEvents()
    assert b.note() == "" and b.design.height_um is None and page.values()["height_um"] is None
    assert B.numbers(b.design, page._prof)["height_um"] > 390.0
    b.pitch.slider.setValue(400)
    b.height.slider.setValue(200)                                            # 400 µm, set: the height holds
    # 2026-12-12 (1.9, row B8): the pitch slider ends at the widest pitch whose cell fits the held height, so no
    # position past it can be reached: the slider stops there and nothing is snapped back (was: "Pitch held at")
    top = b.pitch.slider.maximum()
    assert B._fits(B.replace(b.design, pitch_um=float(top)), page._prof)
    assert not B._fits(B.replace(b.design, pitch_um=float(top + 1)), page._prof)
    b.pitch.slider.setValue(700)
    app.processEvents()
    assert b.note() == "" and page.values()["cell_um"] == b.design.pitch_um == float(top) < 700.0
    assert b.pitch.slider.value() == int(b.design.pitch_um)
    assert page.invalid_reason() is None                                     # Generate builds what is shown
    b.height.slider.setValue(500)                                            # 1000 µm
    b.pitch.slider.setValue(200)
    app.processEvents()
    v = page.values()
    assert v["cell_um"] == 200.0 and v["height_um"] == 1000.0 and v["nz"] == B.numbers(b.design, page._prof)["nz"] > 1
    assert b.note() == "" and not b.line.isVisibleTo(page)
    # 2026-12-12 (1.9, row B8): the height slider starts at one cell, so 10 µm cannot be reached: the slider stops at
    # one cell and nothing is snapped back (was: "Height raised to")
    b.height.slider.setValue(5)                                              # 10 µm: below one cell
    app.processEvents()
    assert b.note() == "" and b.design.height_um == 198.0 and b.height.slider.minimum() * 2 == 198
    assert page.values()["height_um"] in (None, 198.0)                       # one tier: the card says "auto"
    assert LP_body(page) * 2.0 == 198.0 and page.invalid_reason() is None
    page.deleteLater()


def test_typing_waits_for_the_end_to_snap(app):
    page = _page(app)
    b = page.builder
    f = b.pitch.field
    f.setFocus()
    f.setText("3")
    f.textEdited.emit("3")                                                   # mid-typing: 3 µm would snap
    b.pitch._emit(False)
    assert b.design.pitch_um == 400.0                                        # not applied yet
    f.setText("300")
    f.textEdited.emit("300")
    b.pitch._emit(False)                                                     # a pause on a buildable value: live
    assert b.design.pitch_um == 300.0 and page.values()["cell_um"] == 300.0
    f.setText("30")
    f.textEdited.emit("30")
    f.editingFinished.emit()                                                 # Enter: snapped, said
    assert b.design.pitch_um == 90.0 and b.note().startswith("Pitch raised to 90 µm")
    page.deleteLater()


def test_generate_builds_what_the_builder_shows(app):
    from ajslice.gui import lattice_page as LP
    page = _page(app)
    b = page.builder
    b.cells.slider.setValue(2)
    b.height.slider.setValue(300)
    b.pitch.slider.setValue(250)
    app.processEvents()
    prm = page.params()
    g = LP.generate_lattice(prm["family"], prm["values"], page._prof, None, prm["name"])
    n = B.numbers(b.design, page._prof)
    assert g["plan"].n_layers == n["layers"] and g["plan"].lattice_info["nx"] == 2
    assert min(g["plan"].lattice_info["strut_angle_built_deg"]) == pytest.approx(n["built_deg"])
    page.deleteLater()


def test_a_preset_change_raises_the_angle_and_says_so(app):
    page = _page(app)
    b = page.builder
    b.angle.setText("45")
    b.angle.textEdited.emit("45")
    b.angle.editingFinished.emit()
    assert page.values()["strut_angle_deg"] == 45.0 and b.note() == ""      # the auto height follows
    page.set_profile(ProcessProfile.from_nozzle("300-LFP"))
    app.processEvents()
    assert page.values()["strut_angle_deg"] is None and b.note().startswith("Angle raised to 55°")
    assert page.invalid_reason() is None
    page.deleteLater()


def test_the_full_card_drives_the_builder_and_a_refused_value_is_in_sight(app):
    page = _page(app)
    f = page.form()
    f.set_value("cell_um", 300.0)
    assert page.builder.design.pitch_um == 300.0
    f.set_value("strut_angle_deg", 35.0)                                    # the card's own behaviour: no clamp
    app.processEvents()
    assert page.invalid_reason() and f.fields["strut_angle_deg"].value() == 35.0
    assert page.advanced.expanded()                                          # its field and message are in sight
    assert page.builder.note() == "" and page.builder.line.isVisibleTo(page)
    assert page.builder.line.text().startswith("Advanced holds a refused value")
    page.builder.angle.setText("42")                                        # moving a builder control fixes it
    page.builder.angle.textEdited.emit("42")
    page.builder.angle.editingFinished.emit()
    assert page.invalid_reason() is None and page.values()["strut_angle_deg"] == 42.0
    page.deleteLater()


def test_walls_and_truss_cells_in_the_builder(app):
    page = _page(app)
    page.set_family("cellular")
    b = page.builder
    assert not b.angle_row.isVisibleTo(page) and b.diam_row.label.text() == "Wall thickness"
    b.height.slider.setValue(50)                                             # 100 µm = 50 layers
    app.processEvents()
    assert page.values()["layers"] == 50 and page.invalid_reason() is None
    page.set_family("truss")
    b.cell.setCurrentIndex(b.cell.findData("diamond"))
    app.processEvents()
    assert page.values()["cell"] == "diamond" and page.values()["cell_shape"] == "square"
    assert [b.grid.itemData(i) for i in range(b.grid.count())] == ["square"]  # diamond: square grid only
    page.deleteLater()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_preview_paints_offscreen(app, theme):
    from ajslice.gui import style as S
    from PySide6.QtWidgets import QApplication
    S.apply(QApplication.instance(), theme)
    page = _page(app)
    pv = page.builder.preview
    assert pv.geo and pv.geo["struts"] and pv.geo["side"]["struts"]
    img = pv.grab().toImage()
    assert img.width() > 100 and img.height() >= 200
    colours = {img.pixelColor(x, y).name() for x in range(0, img.width(), 7) for y in range(0, img.height(), 7)}
    assert len(colours) > 8                                                  # the lattice is drawn, not a blank box
    page.deleteLater()


def test_builder_text_follows_the_rules(app):
    from PySide6.QtWidgets import QAbstractButton, QLabel
    page = _page(app)
    for w in page.builder.findChildren(QLabel):
        t = w.text()
        assert "(ours)" not in t and len(t) <= 100, t
        if w.property("role") == "label":
            assert len(t.split()) <= 6, t
    from PySide6.QtWidgets import QCheckBox
    for w in page.findChildren(QAbstractButton):
        if not isinstance(w, QCheckBox):                                     # a check box is a field (≤ 6 words)
            assert len(w.text().split()) <= 3, w.text()
    page.deleteLater()


def test_undo_of_a_builder_move_brings_the_builder_back(app):
    """Undo keeps the full card's values (`undo.lattice_state`); restoring them puts the builder back too."""
    from ajslice.gui import undo as U
    page = _page(app)
    before = U.lattice_state(page)
    page.builder.pitch.slider.setValue(250)
    page.builder.cells.slider.setValue(5)
    app.processEvents()
    assert page.values()["cell_um"] == 250.0 and page.builder.design.nx == 5
    U.apply_lattice_state(page, before)
    assert page.values()["cell_um"] == 400.0 and page.builder.design.pitch_um == 400.0
    assert page.builder.design.nx == 3 and page.builder.pitch.slider.value() == 400
    page.deleteLater()
