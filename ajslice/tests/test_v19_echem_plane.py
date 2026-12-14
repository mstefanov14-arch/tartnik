"""1.9 (rows E1, E4): the Echem tab's measurement plane in 3D, and the through-thickness plot turned for legibility.

* E1 — beside the diffusion map, the whole part (an STL design's mesh as sliced, else the plan's printed layers, else
  the footprint stood up) with the map's cut as a translucent plane; the plane sits where the map's label says and
  moves with the Cut buttons and the slider at once.  Checked on the data (the plane's corners in the part's frame,
  the part's triangles), not on pixels: this machine has no OpenGL, so the page shows the part from above with the cut
  as a line, and the 3D items are checked by their buffers.
* E4 — the through-thickness plot is a card across the page: the thickness on the horizontal axis (shared), the
  electrolyte concentration above the state of charge, each axis titled in words with its unit.

Geometry: the synthetic wall `SYNTH_wall_w100_l1000_h100` (an STL design) and a small node lattice (a parametric
design), at presets 300 and 300-LFP.  The profile shown in E4's test is a made-up display input (`SYNTH_PROFILE`), not a
model result.  The manta (third-party) runs only when AJSLICE_TEST_MODELS names its folder."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import os
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from ajslice.echem import diffusion as EDF
from ajslice.model import ProcessProfile

REPO = Path(__file__).resolve().parents[2]
WALL = REPO / "fixtures" / "synthetic" / "SYNTH_wall_w100_l1000_h100.stl"
PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]
#: preset 300 asks for the three user values: these are test inputs, not process values
VALUES = {"critical_angle_deg": 40.0, "arc_diameter_um": 30.0, "layer_height_um": 2.0}


def _profile(preset: str) -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, **VALUES) if preset == "300" else ProcessProfile.from_nozzle(preset)


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module", params=PRESETS)
def wall(request):
    """The wall sliced at the preset: (profile, SliceResult, layers)."""
    from ajslice import pipeline
    prof = _profile(request.param)
    res = pipeline.slice_stl(WALL, prof)
    return prof, res, EDF.design_layers(res.plan, prof)


def _lattice(prof):
    from ajslice import lattice as L
    return L.lattice("truss", prof, cell_um=200.0, nx=2, ny=2, nz=1, cell="node", cell_shape="square")


# --------------------------------------------------------------------------- #
# E1: the data
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_the_plane_sits_where_the_map_cuts(wall):
    from ajslice.gui import echem_inset as EI
    _prof, _res, lay = wall
    x0, y0, x1, y1 = (v * 1000.0 for v in lay["footprint"].bounds)
    top = float(lay["z_um"][-1])
    last = None
    for frac in (0.0, 0.25, 0.5, 0.8, 1.0):
        p = EI.plane_quad(lay, "x", frac)                        # the plane y = const, x across the map
        pos = EDF.cut_position(lay, "x", frac) * 1000.0
        c = p["corners"]
        assert p["pos_um"] == pytest.approx(pos) and np.allclose(c[:, 1], pos)
        assert c[:, 0].min() < x0 and c[:, 0].max() > x1          # it spans the footprint along the cut
        assert c[:, 2].min() == 0.0 and c[:, 2].max() > top        # from the collector to above the part
        assert np.allclose(p["line"][:, 1], pos)
        if last is not None:
            assert pos >= last                                     # the slider moves it one way
        last = pos
    q = EI.plane_quad(lay, "y", 0.3)                              # the plane x = const, y across the map
    assert np.allclose(q["corners"][:, 0], EDF.cut_position(lay, "y", 0.3) * 1000.0)
    assert q["corners"][:, 1].min() < y0 and q["corners"][:, 1].max() > y1 and q["normal"] == "x"
    pos6, n6 = EI.plane_triangles(q)
    assert pos6.shape == (6, 3) and np.allclose(n6, [1.0, 0.0, 0.0]) and EI.plane_outline(q).shape == (8, 3)
    with pytest.raises(ValueError):
        EI.plane_quad(lay, "z", 0.5)


@pytest.mark.tier0
def test_an_stl_design_has_the_inset_of_its_mesh(wall):
    from ajslice.gui import echem_inset as EI
    _prof, res, lay = wall
    d = EI.part_inset(res.plan, lay, res.mesh)
    assert d.kind == "mesh" and d.n_triangles == len(res.mesh.faces)
    v = np.asarray(res.mesh.vertices) * 1000.0
    assert np.allclose(d.lo[:2], v.min(axis=0)[:2], atol=1e-3) and np.allclose(d.hi[:2], v.max(axis=0)[:2], atol=1e-3)
    assert d.lo[2] == pytest.approx(0.0, abs=1e-3)
    assert d.hi[2] == pytest.approx(float(lay["z_um"][-1]), abs=float(res.plan.profile.layer_height_um))
    assert d.outline and "plane" in d.caption() and len(d.caption()) <= 100
    # a SliceResult carries its own mesh
    assert EI.part_inset(res, lay).kind == "mesh"


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_a_parametric_design_has_the_inset_of_its_printed_layers(preset):
    from ajslice.gui import echem_inset as EI
    prof = _profile(preset)
    plan = _lattice(prof)
    lay = EDF.design_layers(plan, prof)
    d = EI.part_inset(plan, lay)
    assert d.kind == "solid" and d.n_triangles > 0 and len(d.pos) <= EI.INSET_MAX_VERTICES
    x0, y0, x1, y1 = (v * 1000.0 for v in lay["footprint"].bounds)
    slack = 1000.0 * float(prof.line_width_mm)                     # the solid draws beads; the footprint is drawn sections
    assert d.lo[0] >= x0 - slack and d.hi[0] <= x1 + slack and d.lo[1] >= y0 - slack and d.hi[1] <= y1 + slack
    assert d.hi[2] == pytest.approx(float(lay["z_um"][-1]), rel=1e-6)


@pytest.mark.tier0
def test_a_design_without_a_plan_stands_its_footprint_up():
    import shapely
    from ajslice.gui import echem_inset as EI
    stack = types.SimpleNamespace(sections=[], z_mm=[0.002])          # an optimizer stack: no plan, no mesh
    lay = {"footprint": shapely.box(0.0, 0.0, 0.4, 0.2), "z_um": np.array([0.0, 50.0])}
    d = EI.part_inset(stack, lay)
    assert d.kind == "footprint"
    assert np.allclose(d.lo, [0.0, 0.0, 0.0]) and np.allclose(d.hi, [400.0, 200.0, 50.0])


@pytest.mark.tier0
def test_the_solid_stops_when_cancelled():
    from ajslice.gui import echem_inset as EI
    from ajslice.gui.buildup_solid import SolidCancelled
    from ajslice.gui.tasks import CancelToken
    prof = ProcessProfile.from_nozzle("300-LFP")
    plan = _lattice(prof)
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(SolidCancelled):
        EI.part_inset(plan, EDF.design_layers(plan, prof), cancel_token=tok)


# --------------------------------------------------------------------------- #
# E1: the page
# --------------------------------------------------------------------------- #
def test_the_inset_follows_the_slider_and_the_axis(qapp, wall):
    from ajslice.echem import diffusion as D
    from ajslice.gui.echem_page import EchemPage
    prof, res, _lay = wall
    page = EchemPage(gl=False)
    try:
        page.resize(1400, 900)
        page.set_design(res.plan, prof)
        page.set_part_mesh(res.mesh)
        page.refresh()
        assert page.wait_idle(120)
        st = page.inset.state()
        assert st["kind"] == "mesh" and st["shown"] and not page.inset.isHidden() and not st["gl"]
        part = page.inset.data
        # the slider: the plane moves at once (no solve waited for) to where the label says
        page.pos.setValue(50)
        st = page.inset.state()
        want = D.cut_position(page.layers, "x", 50 / page.pos.maximum()) * 1000.0
        assert st["axis"] == "x" and st["pos_um"] == pytest.approx(want)
        assert np.allclose(st["corners"][:, 1], want) and np.allclose(st["top_line"][:, 1], want)
        assert page.pos_lbl.text() == f"y = {want:,.0f} µm"
        # the axis: the plane turns to x = const, the label follows
        page.axis.set_current("y", emit=True)
        st = page.inset.state()
        want = D.cut_position(page.layers, "y", 50 / page.pos.maximum()) * 1000.0
        assert st["axis"] == "y" and np.allclose(st["corners"][:, 0], want)
        assert page.pos_lbl.text().startswith("x = ")
        # set_cut (the shell, tests) moves it too
        page.set_cut("x", 0.9)
        assert page.inset.state()["pos_um"] == pytest.approx(D.cut_position(page.layers, "x", 0.9) * 1000.0)
        assert page.wait_idle(60)
        # a new wall porosity re-solves, the part is not drawn again
        page.eps_wall.setValue(0.3)
        page._eps_changed()
        assert page.wait_idle(60) and page.inset.data is part
        # another design (a lattice, no mesh): its printed layers; the wall's mesh is not used for it
        page.set_design(_lattice(prof), prof)
        page.refresh()
        assert page.wait_idle(120)
        assert page.inset.state()["kind"] == "solid"
        # nothing on screen: the inset goes with the map
        page.set_design(None)
        assert page.inset.isHidden()
    finally:
        page.shutdown()


def test_the_3d_items_hold_the_part_and_the_plane(qapp, wall):
    """The 3D view's items (made with gl=True, never shown: no OpenGL here) hold the part and the plane; the camera is
    fitted once per part, not when the plane moves; a GL failure falls back to the view from above."""
    pytest.importorskip("OpenGL")
    from ajslice.gui import echem_inset as EI
    _prof, res, lay = wall
    w = EI.PlaneInset(gl=True)
    d = EI.part_inset(res.plan, lay, res.mesh)
    w.set_part(d)
    if w.gl_view is None:
        pytest.skip("no 3D widget on this machine")
    assert w._items["part"]._n == len(d.pos) and w.fits == 1
    for frac in (0.1, 0.5, 0.9):
        p = EI.plane_quad(lay, "x", frac)
        w.set_plane(p)
        assert w._items["plane"]._n == 6 and np.allclose(w._items["plane"]._pos.data, EI.plane_triangles(p)[0])
    assert w.fits == 1 and w.state()["gl"]
    w._gl_failed("test")
    assert not w.state()["gl"] and w.stack.currentWidget() is w.top and "above" in w.caption.text()


# --------------------------------------------------------------------------- #
# E4: the through-thickness plot
# --------------------------------------------------------------------------- #
def _synth_profile(L: float = 200.0, Ls: float = 25.0, n: int = 12) -> dict:
    """SYNTH_PROFILE: a made-up discharge in the battery model's profile format (display input only)."""
    z = np.linspace(0.0, L + Ls, 23)
    zs = np.linspace(0.0, L, 20)
    t = np.linspace(0.0, 600.0, n)
    ce = [1000.0 * (1.0 + 0.6 * (k / (n - 1)) * (z / (L + Ls) - 0.6)) for k in range(n)]
    soc = [np.clip(1.0 - (k / (n - 1)) * (1.0 - zs / L), 0.0, 1.0) for k in range(n)]
    return {"profiles": {1.0: {"t_s": t, "z_um": z, "c_e": ce, "c_e0": 1000.0, "soc": soc, "z_soc_um": zs,
                               "region": (z > L).astype(int), "thickness_um": L, "separator_um": Ls,
                               "voltage": np.linspace(3.4, 3.0, n), "utilization": np.linspace(0.0, 0.8, n)}}}


def test_the_thickness_runs_across_with_concentration_above_state_of_charge(qapp):
    from ajslice.gui.battery_panel import ProfileView
    v = ProfileView()
    v.resize(1200, 600)
    v.show()
    res = _synth_profile()
    v.set_result(res)
    v.set_frame(6)
    qapp.processEvents()
    p = res["profiles"][1.0]
    # the concentration plot above the state-of-charge plot, the same horizontal axis
    assert v.ce_plot.geometry().bottom() <= v.soc_plot.geometry().top()
    assert v.soc_plot.getViewBox().linkedView(0) is v.ce_plot.getViewBox()
    assert abs(v.ce_plot.width() - v.soc_plot.width()) <= 1
    # thickness on the horizontal axis: the curves' x is z, their y the value
    x, y = v._items["ce_now"].getData()
    assert np.allclose(x, p["z_um"]) and np.allclose(y, np.asarray(p["c_e"][6]) / p["c_e0"])
    x, y = v._items["soc_now"].getData()
    assert np.allclose(x, p["z_soc_um"]) and np.allclose(y, p["soc"][6])
    lo, hi = v.ce_plot.getViewBox().viewRange()[0]
    assert lo <= 0.0 and hi >= 225.0
    assert v._items["separator"].getRegion() == pytest.approx((200.0, 225.0))
    # titles in words, with units
    bottom = v.soc_plot.getAxis("bottom").labelText
    assert "Thickness" in bottom and "µm" in bottom
    assert "start" in v.ce_plot.getAxis("left").labelText and "0–1" in v.soc_plot.getAxis("left").labelText
    st = v.state()
    assert st["frame"] == 6 and st["frames"] == 12 and "V" in st["readout"]
    v.close()


def test_the_through_thickness_card_spans_the_page(qapp):
    from ajslice.gui.echem_page import EchemPage
    page = EchemPage(gl=False)
    try:
        page.resize(1400, 900)
        page.show()
        qapp.processEvents()
        assert page.profile_view.parent() is not None
        assert page.profile_card.isAncestorOf(page.profile_view)
        assert page.profile_card.width() == page.battery_card.width() > page.map_card.width()
    finally:
        page.shutdown()


# --------------------------------------------------------------------------- #
# the manta (third-party)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_manta_has_the_inset_of_its_mesh(preset):
    """The manta (a third-party model; only where AJSLICE_TEST_MODELS names its folder), 200 µm tall: the inset
    is its mesh in the plan's frame, and the plane at the middle of either axis crosses it."""
    folder = os.environ.get("AJSLICE_TEST_MODELS", "")
    stl = Path(folder) / "manta.stl" if folder else None
    if stl is None or not stl.is_file():
        pytest.skip("AJSLICE_TEST_MODELS does not name the folder of manta.stl")
    from ajslice import pipeline
    from ajslice.gui import echem_inset as EI
    prof = _profile(preset)
    res = pipeline.slice_stl(stl, prof, target_height_mm=0.2, workers=1)
    lay = EDF.design_layers(res.plan, prof)
    d = EI.part_inset(res.plan, lay, res.mesh)
    assert d.kind == "mesh" and 0 < d.n_triangles <= EI.INSET_MAX_FACES
    x0, y0, x1, y1 = (v * 1000.0 for v in lay["footprint"].bounds)
    tol = 1000.0 * float(prof.line_width_mm)
    assert d.lo[0] <= x0 + tol and d.hi[0] >= x1 - tol and d.lo[1] <= y0 + tol and d.hi[1] >= y1 - tol
    assert d.hi[2] == pytest.approx(float(lay["z_um"][-1]), abs=2.0 * float(prof.layer_height_um))
    for axis in ("x", "y"):
        p = EI.plane_quad(lay, axis, 0.5, z_top_um=float(d.hi[2]))
        k = 1 if axis == "x" else 0
        assert d.lo[k] < p["pos_um"] < d.hi[k]
