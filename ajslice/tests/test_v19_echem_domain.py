"""1.9 (E2 and E3): the Echem tab's diffusion domain is the cell, and the map card says what its
tortuosity factor measures.

* E2 — `diffusion.electrode_domain`: the cell ends at the last printed layer (no domain above the part's top; the
  separator is flat there).  Below it every unprinted pixel is electrolyte — gaps between bodies, the space above a
  lower feature — and the electrolyte moves down and sideways through it.  For a sliced model the cell runs from the
  outermost printed material on the left to the outermost on the right; beyond is outside the cell (out of the
  porosity and of the solve), and the cell's outer edges carry no flux.  Generated designs, and sliced models whose
  material spans the cut, give the numbers of the code before 1.9 (recorded here, ours).
* E3 — the card's line (`echem_page.tortuosity_text`): the electrolyte's flux from the separator side to the collector,
  down and sideways, the material does not react; the penetration mode named when the page offers it; no flow line
  outside the cell; the legend's "Outside the cell" shown only when the cut has some.

2026-12-13 (1.9): reworked for the cell — the first version ended each pixel column at the part's own top (headspace
above it, out of the solve, c = 1 on each column's top face); the domain now keeps the electrolyte beside and above
lower features and only leaves out what lies beyond the outermost material.

Geometry: phase images, two SYNTHETIC models built here (a staircase of three steps, one body; three separate prisms),
the synthetic wall and mushroom fixtures, generated designs; presets 300 and 300-LFP.  The maintainer's manta
(third-party) runs only when AJSLICE_TEST_MODELS names its folder."""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

from ajslice.echem import diffusion as D
from ajslice.echem.fv import harmonic
from ajslice.model import ProcessProfile

REPO = Path(__file__).resolve().parents[2]
PRESETS = ("300", "300-LFP")
EPS_WALL = 0.27
D_WALL = EPS_WALL ** 1.5


def _profile(preset: str) -> ProcessProfile:
    return ProcessProfile.from_nozzle(300 if preset == "300" else preset)


def _steps_stl(folder: Path) -> Path:
    """SYNTH_steps.stl: one body, three steps 0.3 / 0.2 / 0.1 mm tall and 0.4 mm wide along x, 0.6 mm deep in y."""
    import trimesh
    from shapely.geometry import Polygon
    prof = Polygon([(0, 0), (1.2, 0), (1.2, 0.1), (0.8, 0.1), (0.8, 0.2), (0.4, 0.2), (0.4, 0.3), (0, 0.3)])
    m = trimesh.creation.extrude_polygon(prof, 0.6)
    m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))   # the profile stands up
    m.apply_translation(-m.bounds[0])
    assert m.is_watertight
    path = folder / "SYNTH_steps.stl"
    m.export(path)
    return path


def _prisms_stl(folder: Path) -> Path:
    """SYNTH_three_prisms.stl: three separate boxes — A (x 0–0.3, y 0–0.6, 0.2 mm tall), B (x 0.5–0.8, y 0–0.6, 0.1 mm
    tall) and C (x 1.0–1.3, y 0.4–0.6, 0.1 mm tall).  A cut along x at y = 0.2 mm crosses A and B, not C, so the
    footprint (the hull of all three) reaches past B there."""
    import trimesh
    boxes = []
    for (x0, x1, y0, y1, h) in ((0.0, 0.3, 0.0, 0.6, 0.2), (0.5, 0.8, 0.0, 0.6, 0.1), (1.0, 1.3, 0.4, 0.6, 0.1)):
        b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, h))
        b.apply_translation(((x0 + x1) / 2.0, (y0 + y1) / 2.0, h / 2.0))
        boxes.append(b)
    m = trimesh.util.concatenate(boxes)
    path = folder / "SYNTH_three_prisms.stl"
    m.export(path)
    return path


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synth")
    return {"steps": _steps_stl(folder), "prisms": _prisms_stl(folder)}


def _sliced(path: Path, preset: str):
    from ajslice import pipeline
    prof = _profile(preset)
    plan = pipeline.slice_stl(path, prof, workers=1).plan
    return plan, prof, D.design_layers(plan, prof)


@pytest.fixture(scope="module", params=PRESETS, ids=PRESETS)
def steps(request, models):
    return _sliced(models["steps"], request.param)


@pytest.fixture(scope="module", params=PRESETS, ids=PRESETS)
def prisms(request, models):
    return _sliced(models["prisms"], request.param)


def _cell_mask(ph: np.ndarray) -> np.ndarray:
    return (ph == D.CHANNEL) | (ph == D.WALL)


# --------------------------------------------------------------------------- #
# the solve on a cell (phase images)
# --------------------------------------------------------------------------- #
def _two_columns() -> np.ndarray:
    """40 rows × 30 pixels: a tall column (pixels 0–9), a gap (10–14), a short column 20 rows tall (15–24) with
    electrolyte above it, then outside the cell (25–29)."""
    ph = np.full((40, 30), D.CHANNEL, dtype=np.uint8)
    ph[:, 0:10] = D.WALL
    ph[:20, 15:25] = D.WALL
    ph[:, 25:] = D.OUTSIDE
    return ph


def _side_flux(ph: np.ndarray, c: np.ndarray, d_wall: float, du: float, dz: float) -> float:
    """Total flux from the gap (pixel 14) into the short column (pixel 15) through its side, rows 0–19 (+ = into it)."""
    Dm = np.where(ph == D.CHANNEL, 1.0, np.where(ph == D.WALL, d_wall, 0.0))
    cz = np.nan_to_num(c)
    face = -harmonic(Dm[:20, 14], Dm[:20, 15]) * (cz[:20, 15] - cz[:20, 14]) / du
    return float(face.sum() * dz)


def test_the_gap_is_electrolyte_and_the_short_columns_side_carries_flux():
    ph = _two_columns()
    r = D.solve_cut(ph, 3.0, 2.0, d_wall=D_WALL, eps_wall=EPS_WALL)
    cell = _cell_mask(ph)
    assert np.isfinite(r["c"][cell]).all() and np.isnan(r["c"][~cell]).all()
    n_ch, n_w = int((ph == D.CHANNEL).sum()), int((ph == D.WALL).sum())
    assert r["eps"] == pytest.approx((n_ch + EPS_WALL * n_w) / cell.sum(), rel=1e-12)   # outside left out
    assert r["mismatch"] < 1e-9
    total = r["j_mean"] * 25 * 3.0
    # the short column and the gap exchange electrolyte sideways: more than 1 % of the cell's flux crosses its side
    assert abs(_side_flux(ph, r["c"], D_WALL, 3.0, 2.0)) > 0.01 * total


def test_no_flux_crosses_the_cells_outer_edges():
    ph = _two_columns()
    r = D.solve_cut(ph, 3.0, 2.0, d_wall=D_WALL, eps_wall=EPS_WALL)
    out = ph == D.OUTSIDE
    assert (r["ju"][out] == 0).all() and (r["jz"][out] == 0).all()
    # what enters at the top leaves at the collector: nothing is lost through the edges
    assert r["mismatch"] < 1e-9
    free = np.where(ph == D.OUTSIDE, D.OUTSIDE, D.CHANNEL).astype(np.uint8)
    rf = D.solve_cut(free, 3.0, 2.0, d_wall=0.0, eps_wall=0.0)
    assert rf["eps"] == pytest.approx(1.0) and rf["tau"] == pytest.approx(1.0, rel=1e-9)   # width = the cell's
    lines = D.flow_lines(r, 3.0, 2.0, n_lines=12)
    assert lines
    for ln in lines:
        iu = np.clip((ln[:, 0] / 3.0).astype(int), 0, 29)
        iz = np.clip((ln[:, 1] / 2.0).astype(int), 0, 39)
        assert not out[iz, iu].any()


def test_the_separator_is_the_top_row():
    ph = _two_columns()
    tf = D.top_faces(ph)
    assert tf[-1, :25].all() and not tf[-1, 25:].any() and tf.sum() == 25


# --------------------------------------------------------------------------- #
# the cell of a design
# --------------------------------------------------------------------------- #
def _box_layers(n_printed: int, n_empty: int, *, free_form: bool) -> dict:
    from shapely.geometry import box
    g = box(0.0, 0.0, 0.4, 0.2)
    geoms = [g] * n_printed + [None] * n_empty
    z = np.arange(n_printed + n_empty + 1, dtype=float) * 2.0
    return {"geoms": geoms, "z_um": z, "footprint": box(-0.2, 0.0, 0.6, 0.2), "free_form": free_form,
            "top_k": n_printed - 1}


@pytest.mark.parametrize("free_form", [pytest.param(False, id="footprint"), pytest.param(True, id="part")])
def test_the_cell_ends_at_the_last_printed_layer_and_the_outermost_material(free_form):
    lay = _box_layers(10, 5, free_form=free_form)
    dom = D.electrode_domain(lay, "x", 0.5)
    assert dom["phase"].shape[0] == 10 and dom["height_um"] == pytest.approx(20.0)
    assert dom["n_layers_design"] == 15 and dom["trimmed_layers"] == 5
    if free_form:                                       # the cell is the box, the footprint's margins are outside
        lo, hi = dom["cell_um"]
        assert abs(lo - 0.0) <= dom["du_um"] and abs(hi - 400.0) <= dom["du_um"]
        assert dom["outside_share"] == pytest.approx(0.5, abs=0.02) and dom["domain"] == "part"
        assert set(np.unique(dom["phase"])) == {D.WALL, D.OUTSIDE}
    else:                                               # a generated design keeps its footprint
        assert dom["n_outside"] == 0 and dom["domain"] == "footprint"
        assert np.array_equal(dom["phase"], D.rasterize({**lay, "geoms": lay["geoms"][:10],
                                                          "z_um": lay["z_um"][:11]}, "x", 0.5)["phase"])


def test_separate_bodies_the_gap_and_beyond(prisms):
    plan, prof, lay = prisms
    assert D.free_form(plan) and lay["free_form"]
    dom = D.electrode_domain(lay, "x", 1.0 / 3.0)
    ph, du = dom["phase"], dom["du_um"]
    x = dom["u_um"] - (dom["u_um"][0] - 0.5 * du)          # µm from the footprint's left edge
    assert dom["height_um"] == pytest.approx(200.0, abs=dom["dz_um"])        # the top of the tallest prism
    gap = (x > 300.0 + 2 * du) & (x < 500.0 - 2 * du)
    above_b = (x > 500.0 + 2 * du) & (x < 800.0 - 2 * du)
    beyond = x > 800.0 + 2 * du
    assert (ph[:, gap] == D.CHANNEL).all()                 # the gap between the bodies is electrolyte, top to bottom
    rows = (np.arange(ph.shape[0]) + 0.5) * dom["dz_um"]
    assert (ph[rows > 100.0 + dom["dz_um"]][:, above_b] == D.CHANNEL).all()   # above the lower prism: electrolyte
    # past B, toward C: outside the cell up to the footprint's edge (empty beyond it, as before)
    assert np.isin(ph[:, beyond], (D.OUTSIDE, D.EMPTY)).all() and (ph[:, beyond] == D.OUTSIDE).any()
    assert abs(dom["cell_um"][1] - (dom["u_um"][0] - 0.5 * du + 800.0)) <= 2 * du
    res = D.diffusion_map(plan, prof, layers=lay, frac=1.0 / 3.0)
    assert np.isfinite(res["c"][_cell_mask(res["phase"])]).all()
    assert np.isnan(res["c"][res["phase"] == D.OUTSIDE]).all()
    n_ch, n_w = int((res["phase"] == D.CHANNEL).sum()), int((res["phase"] == D.WALL).sum())
    assert res["eps"] == pytest.approx((n_ch + EPS_WALL * n_w) / (n_ch + n_w), rel=1e-12)


#: the staircase before 1.9 (ours): its material spans the cut, so the cell and the numbers stay
STEPS_BEFORE = (0.5133333333333333, 2.2613574507116825, 0.2270022959757113)


def test_the_staircase_keeps_the_electrolyte_above_its_lower_steps(steps):
    plan, prof, lay = steps
    dom = D.electrode_domain(lay, "x", 0.5)
    ph = dom["phase"]
    assert dom["n_outside"] == 0 and dom["height_um"] == pytest.approx(300.0, abs=dom["dz_um"])
    du, dz = dom["du_um"], dom["dz_um"]
    x = dom["u_um"] - (dom["u_um"][0] - 0.5 * du)
    z = (np.arange(ph.shape[0]) + 0.5) * dz
    low = (x > 800.0 + 2 * du)
    assert (ph[z > 100.0 + dz][:, low] == D.CHANNEL).all()          # above the lowest step: electrolyte
    r = D.diffusion_map(plan, prof, layers=lay)
    assert (r["eps"], r["tau"], r["deff_ratio"]) == pytest.approx(STEPS_BEFORE, rel=1e-9)
    # the tallest step's side faces the electrolyte above the middle step: flux crosses it
    j = int(np.flatnonzero(x < 400.0)[-1])
    Dm = np.where(ph == D.CHANNEL, 1.0, np.where(ph == D.WALL, D_WALL, 0.0))
    rows = z > 200.0 + dz
    cz = r["c"]
    face = -harmonic(Dm[rows, j], Dm[rows, j + 1]) * (cz[rows, j + 1] - cz[rows, j]) / du
    assert np.abs(face).sum() * dz > 0.01 * r["flux"]


#: the code before 1.9 (ours): (eps, tau, D_eff / D0) of the cut x at 0.5
BEFORE = {
    ("300-LFP", "lattice"): (0.9283798831481269, 1.0970188985126377, 0.8462751958118905),
    ("300-LFP", "wavy"): (0.6715, 1.0951942304219013, 0.6131332519358856),
    ("300-LFP", "pillars"): (0.6555056179775282, 1.1029932345218394, 0.5942970432286446),
    ("300-LFP", "wall"): (0.27, 1.9245008972986384, 0.1402961154130874),
    ("300-LFP", "mushroom"): (0.635, 1.986895911804258, 0.3195939939417209),
    ("300", "lattice"): (0.9300726503940034, 1.1220593425645278, 0.8288979157450547),
    ("300", "wavy"): (0.67515, 1.0934811445063084, 0.6174317713588202),
    ("300", "pillars"): (0.6659322033898305, 1.097854179103379, 0.6065761884093747),
    ("300", "wall"): (0.27, 1.9245008972986384, 0.1402961154130874),
    ("300", "mushroom"): (0.635, 1.986895911804258, 0.3195939939417209),
}


def _design(kind: str, prof: ProcessProfile):
    from ajslice import generators as G
    from ajslice import lattice as L
    from ajslice import pipeline
    if kind == "lattice":
        return L.lattice("truss", prof, cell_um=200.0, nx=2, ny=2, nz=1, cell="node", cell_shape="square")
    if kind == "wavy":
        return G.wavy_wall(1.0, 3, prof, trim=True)
    if kind == "pillars":
        return G.pillar_grid(prof, 6, 0.15, 3, col_angles_deg=[90.0, 90.0, 90.0])
    if kind == "wall":
        return pipeline.slice_stl(REPO / "fixtures" / "synthetic" / "SYNTH_wall_w100_l1000_h100.stl", prof,
                                  workers=1).plan
    return pipeline.slice_stl(REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_mushroom.stl", prof, workers=1,
                              target_height_mm=0.2).plan


@pytest.mark.parametrize("preset,kind", [pytest.param(p, k, id=f"{p}-{k}") for (p, k) in BEFORE])
def test_designs_whose_cell_is_unchanged_give_the_numbers_before(preset, kind):
    prof = _profile(preset)
    d = _design(kind, prof)
    lay = D.design_layers(d, prof)
    dom = D.electrode_domain(lay, "x", 0.5)
    assert dom["n_outside"] == 0 and np.array_equal(dom["phase"], D.rasterize(lay, "x", 0.5)["phase"])
    r = D.diffusion_map(d, prof, layers=lay)
    assert (r["eps"], r["tau"], r["deff_ratio"]) == pytest.approx(BEFORE[(preset, kind)], rel=1e-12)


# --------------------------------------------------------------------------- #
# E3: what the card says; the page
# --------------------------------------------------------------------------- #
COMMAND = re.compile(r"(?<![\w-])--[a-z]|\bCLI\b")


def test_the_card_says_what_the_tortuosity_factor_measures():
    from ajslice.gui.echem_page import OUT_TIP, tortuosity_text
    line, tip = tortuosity_text()
    assert len(line) <= 100 and not COMMAND.search(line + tip + OUT_TIP)
    for w in ("flux", "separator", "collector", "sideways", "does not react"):
        assert w in line, w
    assert "gaps between bodies" in tip and "edges carry no flux" in tip and "different heights" in tip
    assert "penetration" not in tip.lower() and "headspace" not in (line + tip + OUT_TIP).lower()
    _line2, tip2 = tortuosity_text(penetration=True)
    assert "penetration mode" in tip2 and tip2.startswith(tip)


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _page(app, plan, prof, frac: float = 0.5):
    from ajslice.gui.echem_page import EchemPage
    page = EchemPage(gl=False)
    page.resize(1300, 1000)
    page.set_design(plan, prof)
    page.refresh()
    assert page.wait_idle(120)
    page.set_cut("x", frac)
    assert page.wait_idle(120)
    app.processEvents()
    return page


def test_the_page_marks_outside_the_cell_and_says_what_tau_is(app, prisms):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel
    from ajslice.gui.echem_page import OUT_GREY, cut_rgba, tortuosity_text
    plan, prof, _lay = prisms
    page = _page(app, plan, prof, 1.0 / 3.0)
    try:
        st = page.state()
        assert st["kind"] == "stl" and st["map_shown"] and st["outside"] > 0
        assert page.map_what.text() == tortuosity_text()[0]
        assert all(not w.isHidden() for w in page.leg_out) and page.leg_out[1].text() == "Outside the cell"
        assert "% outside the cell" in page.map_status.text()
        rgba = cut_rgba(page.cut).transpose(1, 0, 2)              # back to [z, u]
        out = page.cut["phase"] == D.OUTSIDE
        assert (rgba[out][:, 3] < 255).all() and (rgba[out][:, :3] == OUT_GREY).all()
        for lb in page.findChildren(QLabel):
            if lb.textFormat() != Qt.TextFormat.RichText:
                assert len(lb.text()) <= 100, lb.text()
            assert not COMMAND.search(lb.text() + lb.toolTip()), lb.text()
            assert "headspace" not in (lb.text() + lb.toolTip()).lower(), lb.text()
        assert "penetration mode" in page.map_what.toolTip()       # the merged page offers the mode
        assert not page.grab().isNull()
    finally:
        page.shutdown()


def test_a_lattice_page_shows_no_outside_legend(app):
    from ajslice import lattice as L
    prof = _profile("300-LFP")
    plan = L.lattice("truss", prof, cell_um=200.0, nx=2, ny=2, nz=1, cell="node", cell_shape="square")
    page = _page(app, plan, prof)
    try:
        assert page.state()["outside"] == 0 and all(w.isHidden() for w in page.leg_out)
        assert "outside the cell" not in page.map_status.text()
    finally:
        page.shutdown()


# --------------------------------------------------------------------------- #
# the maintainer's manta (third-party, read from AJSLICE_TEST_MODELS only)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS, ids=PRESETS)
def test_the_manta_cell_ends_at_its_top_and_keeps_the_gaps(preset):
    root = os.environ.get("AJSLICE_TEST_MODELS", "")
    stl = Path(root) / "manta.stl" if root else None
    if stl is None or not stl.is_file():
        pytest.skip("AJSLICE_TEST_MODELS does not hold manta.stl")
    from ajslice import pipeline
    prof = _profile(preset)
    plan = pipeline.slice_stl(stl, prof, workers=1, target_height_mm=0.25).plan
    lay = D.design_layers(plan, prof)
    top_um = float(lay["z_um"][lay["top_k"] + 1] - lay["z_um"][0])
    for axis, frac in (("x", 0.5), ("y", 0.3)):
        r = D.diffusion_map(plan, prof, layers=lay, axis=axis, frac=frac)
        ph, c = r["phase"], r["c"]
        assert r["height_um"] == pytest.approx(top_um)            # nothing above the part's top, so no gradient there
        cell = _cell_mask(ph)
        cols = np.flatnonzero(cell.any(axis=0))
        walls = np.flatnonzero((ph == D.WALL).any(axis=0))
        assert cols[0] == walls[0] and cols[-1] == walls[-1]       # the cell ends at the outermost material
        assert cell[:, cols[0]:cols[-1] + 1].all() and (ph[:, :cols[0]] != D.CHANNEL).all()
        assert np.isfinite(c[cell]).all() and not np.isfinite(c[~cell]).any()
        if axis == "x":                 # the cut through the body and both wings: the gaps between them are solved
            row = ph[0, cols[0]:cols[-1] + 1]
            gap = np.flatnonzero(row == D.CHANNEL)
            assert gap.size > 0 and np.isfinite(c[0, cols[0] + gap]).all()
        n_ch, n_w = int((ph == D.CHANNEL).sum()), int((ph == D.WALL).sum())
        assert r["eps"] == pytest.approx((n_ch + EPS_WALL * n_w) / cell.sum(), rel=1e-12)
        for ln in r["lines"]:
            iz = np.clip((ln[:, 1] / r["dz_um"]).astype(int), 0, ph.shape[0] - 1)
            iu = np.clip(((ln[:, 0] - r["u_left_um"]) / r["du_um"]).astype(int), 0, ph.shape[1] - 1)
            assert not (ph[iz, iu] == D.OUTSIDE).any()
