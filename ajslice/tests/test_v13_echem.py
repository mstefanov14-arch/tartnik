"""
v1.3 item 4 (and holdover H4) — the Echem tab: the diffusion map of a design, a 3D unit cell checked against the
TauFactor table, the math panel, the battery check's c_e(z, t) profile, the Settings toggle and the workspace mode;
one lookup table.  Function tests on tiny SYNTHETIC inputs (seconds each), one measurable property each.

PyBaMM tests skip without PyBaMM (run them with the battery venv).
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ajslice.echem import diffusion as D
from ajslice.echem import design as ED
from ajslice.echem import mathpanel as EM
from ajslice.echem import unitcell as U
from ajslice.model import ProcessProfile

ROOT = Path(__file__).resolve().parents[2]
SYNTH = ROOT / "fixtures" / "synthetic"


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")


@pytest.fixture(scope="module")
def node_plan(lfp):
    from ajslice import lattice as L
    return L.lattice("truss", lfp, cell_um=200.0, nx=2, ny=2, nz=1, cell="node", cell_shape="square")


# --------------------------------------------------------------------------- #
# the solver on phase images
# --------------------------------------------------------------------------- #
def test_straight_channel_has_tau_one():
    ph = np.full((60, 30), D.WALL, dtype=np.uint8)
    ph[:, 10:20] = D.CHANNEL
    r = D.solve_cut(ph, 3.0, 2.0, d_wall=0.0, eps_wall=0.0)
    assert r["eps"] == pytest.approx(1.0 / 3.0)
    assert r["tau"] == pytest.approx(1.0, rel=0.02)


def test_uniform_porous_slab_gives_bruggeman():
    eps = 0.4
    ph = np.full((40, 25), D.WALL, dtype=np.uint8)
    r = D.solve_cut(ph, 3.0, 2.0, d_wall=eps ** 1.5, eps_wall=eps)
    assert r["deff_ratio"] == pytest.approx(eps ** 1.5, rel=0.02)
    assert r["eps"] == pytest.approx(eps)


def test_blocked_channel_pores_are_dead_ends():
    ph = np.full((50, 40), D.WALL, dtype=np.uint8)
    ph[:, 5:15] = D.CHANNEL                       # open top to bottom
    ph[10:, 25:35] = D.CHANNEL                    # open at the top, closed below row 10 by wall
    r = D.solve_cut(ph, 3.0, 2.0, d_wall=0.0, eps_wall=0.0)
    blocked = r["dead"][10:, 25:35]
    assert blocked.mean() > 0.95
    assert not r["dead"][:, 5:15].any()


def test_flow_lines_run_from_the_separator_to_the_collector():
    ph = np.full((40, 30), D.CHANNEL, dtype=np.uint8)
    r = D.solve_cut(ph, 2.0, 2.0, d_wall=0.0, eps_wall=0.0)
    lines = D.flow_lines(r, 2.0, 2.0, n_lines=6)
    assert len(lines) == 6
    for ln in lines:
        assert ln[0, 1] > 70.0 and ln[-1, 1] <= 2.0
        assert np.ptp(ln[:, 0]) < 1.0             # straight down in a uniform channel


# --------------------------------------------------------------------------- #
# the 3D unit cell against the TauFactor table
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cell,rho", [("node", 0.2), ("node", 0.3), ("diamond", 0.2), ("diamond", 0.3)])
def test_unit_cell_matches_the_taufactor_table(cell, rho):
    r = U.unit_cell(cell, rho, 55.0, walls=False, keep_field=False)
    assert abs(r["rho_real"] - rho) < 0.01
    assert abs(r["dev_tau"]) <= 0.05, (r["tau"], r["table"]["tau"])


def test_unit_cell_angle_is_never_below_the_asked_one():
    v = U.voxels("node", 0.2, 55.0, n=48)
    assert v["angle_real"] >= 55.0
    assert v["solid"].shape[1:] == (48, 48)


# --------------------------------------------------------------------------- #
# the cut of a design
# --------------------------------------------------------------------------- #
def _expected_share(layers, axis, frac, geom):
    from shapely.geometry import LineString
    fp = layers["footprint"]
    pos = D.cut_position(layers, axis, frac)
    x0, y0, x1, y1 = fp.bounds
    line = LineString([(x0 - 1, pos), (x1 + 1, pos)]) if axis == "x" else LineString([(pos, y0 - 1), (pos, y1 + 1)])
    inside = line.intersection(fp).length
    return line.intersection(fp).intersection(geom).length / inside


def test_cut_of_a_wavy_wall_has_the_geometry_wall_share(lfp):
    from ajslice import generators as G
    w = G.wavy_wall(1.0, 3, lfp, trim=True)
    lay = D.design_layers(w, lfp)
    assert len(lay["geoms"]) == 3                 # the copy passes stack as layers
    cut = D.rasterize(lay, "y", 0.5)
    want = _expected_share(lay, "y", 0.5, w.design[0])
    assert abs(cut["wall_share"] - want) < 0.03


def test_cut_of_a_pillar_grid_has_the_geometry_wall_share(lfp):
    from ajslice import generators as G
    import shapely
    from shapely.geometry import Point
    g = G.pillar_grid(lfp, 6, 0.15, 3, col_angles_deg=[90.0, 90.0, 90.0])
    lay = D.design_layers(g, lfp)
    cut = D.rasterize(lay, "x", 0.5)
    # v1.3 (item 4, 2026-11-06): a drop counts at its printed size, ArcR + droplet / 2 (electrode._sections)
    discs = shapely.union_all([Point(x, y).buffer(c.radius_mm + lfp.droplet_mm / 2.0, quad_segs=32)
                               for c in g.columns for (_k, x, y) in c.centers[:1]])
    want = _expected_share(lay, "x", 0.5, discs)
    assert want > 0.2
    assert abs(cut["wall_share"] - want) < 0.03


def test_diffusion_map_of_a_lattice_in_under_two_seconds(node_plan, lfp):
    lay = D.design_layers(node_plan, lfp)
    r = D.diffusion_map(node_plan, lfp, layers=lay)
    assert 1.0 <= r["tau"] < 2.0 and 0.0 < r["deff_ratio"] <= r["eps"] <= 1.0
    assert r["channels"]["tau"] >= 1.0 - 1e-6
    assert len(r["lines"]) > 0 and r["mismatch"] < 1e-6
    assert 2.0 <= r["du_um"] <= 5.0
    assert r["seconds"] < 2.0


# --------------------------------------------------------------------------- #
# the design, the math, the battery tiers
# --------------------------------------------------------------------------- #
def test_describe_a_lattice_gives_table_tiers_and_a_unit_cell(node_plan, lfp):
    info = ED.describe(node_plan, lfp)
    assert info["kind"] == "lattice" and info["cell"] == "node"
    assert info["unit_cell"]["cell"] == "node" and info["battery_design"]["cell"] == "node"
    assert info["metrics"] is not None and info["height_um"] > 0


def test_math_panel_puts_the_numbers_in_short_lines(node_plan, lfp):
    info = ED.describe(node_plan, lfp)
    cut = D.diffusion_map(node_plan, lfp)
    rows = EM.lines(info, cut)
    keys = [r["key"] for r in rows]
    for k in ("porosity", "transport", "cut", "deff", "hstar_1C", "grade"):
        assert k in keys
    eps = 1.0 - info["tiers"][0]["density"] * (1.0 - 0.27)
    assert f"{eps:.3f}" in rows[0]["html"]
    for r, line in zip(rows, EM.plain(rows)):
        assert len(line) - len(r["label"]) - 2 <= 100, line
        assert len(r["label"].split()) <= 6
        assert "(ours)" not in line and r["tip"]


def test_battery_tiers_of_an_stl_design_come_from_the_cut(lfp):
    from ajslice import pipeline
    res = pipeline.slice_stl(SYNTH / "SYNTH_wall_w100_l1000_h100.stl", lfp)
    info = ED.describe(res.plan, lfp)
    assert info["kind"] == "stl" and info["battery_design"] is None
    cut = D.diffusion_map(res.plan, lfp)
    tiers, src = ED.battery_tiers(info, cut)
    assert src == "cut" and tiers[0]["B"] <= tiers[0]["porosity"] + 1e-9
    assert tiers[0]["thickness_um"] == pytest.approx(info["height_um"])


# --------------------------------------------------------------------------- #
# H4: one lookup table; PyBaMM stays lazy
# --------------------------------------------------------------------------- #
def test_battery_reads_the_one_table():
    from ajslice import hsa
    from ajslice.battery import lookup
    assert lookup.load_lookup() is hsa.load_lookup()
    pkg = ROOT / "ajslice" / "battery"
    assert not (pkg / "data").exists()
    for f in pkg.glob("*.py"):
        assert "data/lookup.json" not in f.read_text(encoding="utf-8"), f.name


def test_importing_ajslice_and_echem_does_not_import_pybamm():
    code = ("import sys, ajslice, ajslice.battery, ajslice.battery.lookup, ajslice.battery.tiers, "
            "ajslice.echem.diffusion, ajslice.echem.design, ajslice.echem.unitcell; "
            "print('pybamm' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------- #
# the battery model's profiles (PyBaMM)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def profiles_result():
    pytest.importorskip("pybamm")
    from ajslice.battery import model, tiers
    return model.evaluate(tiers.uniform_tiers(200.0, 0.4, n=2), {"mesh_x": 20, "mesh_r": 10}, c_rates=(2.0,),
                          find_critical=False)


def test_ce_profile_conserves_salt(profiles_result):
    p = profiles_result["profiles"][2.0]
    assert p["salt_drift"] < 0.01
    w, eps = np.asarray(p["width_um"]), np.asarray(p["porosity"])
    tot = (np.asarray(p["c_e"]) * eps * w).sum(axis=1)
    assert np.ptp(tot) / tot[0] < 0.01


def test_ce_profile_is_monotonic_just_after_the_start(profiles_result):
    p = profiles_result["profiles"][2.0]
    cath = np.asarray(p["region"]) == 0
    z = np.asarray(p["z_um"])
    assert np.all(np.diff(z) > 0) and z[cath].max() < p["thickness_um"] < z[~cath].min()
    c1 = np.asarray(p["c_e"][1])[cath]
    assert np.all(np.diff(c1) >= -1e-9)           # lowest at the collector, rising toward the separator
    assert np.allclose(np.asarray(p["c_e"][0]), p["c_e0"], rtol=1e-6)
    soc = np.asarray(p["soc"])
    assert soc.min() >= 0.0 and soc.max() <= 1.0 and np.allclose(soc[0], 1.0)


def test_a_short_discharge_still_has_its_frames():
    pytest.importorskip("pybamm")
    from ajslice.battery import model, tiers
    r = model.evaluate(tiers.uniform_tiers(1600.0, 0.988), {"mesh_x": 20, "mesh_r": 10}, c_rates=(5.0,),
                       find_critical=False)
    p = r["profiles"][5.0]
    assert r["utilization"][0] < 0.05                 # it ends within seconds ...
    assert len(p["t_s"]) >= model.PROFILE_FRAMES // 2  # ... and is still animated


def test_profile_view_plays_the_discharge(profiles_result):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from ajslice.gui.battery_panel import ProfileView
    v = ProfileView()
    v.set_result(profiles_result)
    st = v.state()
    assert st["rate"] == 2.0 and st["frames"] > 10 and st["frame"] == 0
    v.set_frame(st["frames"] - 1)
    assert v.state()["frame"] == st["frames"] - 1 and "V" in v.state()["readout"]


# --------------------------------------------------------------------------- #
# the GUI: the toggle, the mode, the tab on a lattice and on an STL design
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_settings_toggle_is_off_by_default_and_says_so(app):
    from ajslice.gui.settings import SettingsPanel
    s = SettingsPanel()
    got = []
    s.echemToggled.connect(got.append)
    assert not s.echem_tab() and s.echem_row in s._group_rows["ink"]
    s.set_echem_tab(True, emit=False)
    assert s.echem_tab() and got == []
    s.set_echem_tab(False)
    assert got == [False]


def _workspace(app, plan):
    from ajslice.gui.workspace import Workspace
    from ajslice.ui import _helpers as H
    ws = Workspace(persist=False, gl=False)
    ws.resize(1400, 900)
    ws.show()
    st = H.plan_status_for(plan)["statuses"] if not getattr(plan, "layers", None) else \
        [None] * plan.n_layers
    ws.show_plan(plan, st)
    app.processEvents()
    return ws


def test_the_toggle_shows_and_hides_the_tab(app, node_plan):
    ws = _workspace(app, node_plan)
    assert ws.mode_btns["echem"].isHidden() and not ws.echem_enabled()
    ws.set_mode("echem")
    assert ws.mode() != "echem"
    ws.set_echem_enabled(True)
    assert not ws.mode_btns["echem"].isHidden()
    ws.set_mode("echem")
    app.processEvents()
    assert ws.mode() == "echem" and ws.echem_page().isVisible() and not ws.nav.isVisible()
    ws.set_echem_enabled(False)
    app.processEvents()
    assert ws.mode() != "echem" and ws.mode_btns["echem"].isHidden() and not ws.echem_page().isVisible()


def test_the_tab_fills_for_a_lattice(app, node_plan):
    ws = _workspace(app, node_plan)
    ws.set_echem_enabled(True)
    ws.set_mode("echem")
    page = ws.echem_page()
    assert page.wait_idle(120)
    st = page.state()
    assert st["kind"] == "lattice" and st["map_shown"] and st["lines"] > 0
    assert st["tau"] >= 1.0 and st["cell_tau"] is not None
    assert {"porosity", "cut", "cell", "hstar_1C"} <= set(st["math"])
    assert st["battery_ready"]
    assert len(ws.grab_png("echem")) > 1000


def test_the_tab_fills_for_an_stl_design(app, lfp):
    from ajslice import pipeline
    res = pipeline.slice_stl(SYNTH / "SYNTH_wall_w100_l1000_h100.stl", lfp)
    from ajslice.gui.echem_page import EchemPage
    page = EchemPage(gl=False)
    page.set_design(res.plan, lfp)
    page.refresh()
    assert page.wait_idle(120)
    st = page.state()
    assert st["kind"] == "stl" and st["map_shown"] and math.isfinite(st["tau"])
    assert st["cell_tau"] is None and st["battery_ready"]


def test_the_lattice_card_opens_the_tab(app):
    from ajslice.gui import lattice_page as LP
    page = LP.LatticePage()
    page.set_family("truss")
    page.set_profile(ProcessProfile.from_nozzle("300-LFP"))
    page.hsa_box.setChecked(True)
    page.hsa_preset.setCurrentIndex(page.hsa_preset.findData("battery"))
    app.processEvents()
    page._refresh_score()
    got = []
    page.echemRequested.connect(lambda d, p: got.append((d, p)))
    page.battery_btn.click()
    assert got and got[0][0]["tiers"] and got[0][1] is page._prof
    assert getattr(page, "_battery_dialog", None) is None
    assert len(page.battery_btn.text().split()) <= 3


def test_echem_page_text_follows_the_rules(app, node_plan, lfp):
    from PySide6.QtWidgets import QAbstractButton, QLabel
    from ajslice.gui.echem_page import EchemPage
    page = EchemPage(gl=False)
    page.set_design(node_plan, lfp)
    page.refresh()
    page.wait_idle(120)
    for b in page.findChildren(QAbstractButton):
        assert len(b.text().split()) <= 3, b.text()
    for lb in page.findChildren(QLabel):
        t = lb.text()
        assert "(ours)" not in t
        from PySide6.QtCore import Qt
        if lb.textFormat() != Qt.TextFormat.RichText:
            assert len(t) <= 100, t


def test_the_window_remembers_the_toggle_and_the_card_opens_the_tab(app, tmp_path, monkeypatch):
    """The shell's hunk (window.py): Settings › Show Echem tab ↔ the Echem mode, kept in the user's Prefs; the
    lattice card's Battery check switches the tab on and opens it with the card's design."""
    from PySide6.QtCore import QSettings
    from ajslice.gui import window as W
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    prefs = W.Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))

    def make():
        return W.MainWindow(theme="dark", prefs=prefs, workspace_factory=lambda: W.make_workspace(
            W.workspace_class(), persist=False, theme="dark"))

    w = make()
    try:
        assert not w.settings.echem_tab() and not w.ws.echem_enabled()
        w.settings.echem_row.box.setChecked(True)
        assert w.ws.echem_enabled() and prefs.get("view/echem_tab") == "true"
        w.settings.echem_row.box.setChecked(False)
        assert not w.ws.echem_enabled()
        lat = w.struct_card.lattice
        lat.set_family("truss")
        lat.set_profile(ProcessProfile.from_nozzle("300-LFP"))
        lat.hsa_box.setChecked(True)
        lat.hsa_preset.setCurrentIndex(lat.hsa_preset.findData("battery"))
        app.processEvents()
        lat._refresh_score()
        lat.battery_btn.click()
        # v1.4 (item 3, 2026-11-08): Battery check generates the lattice first (in the background) and the tab waits
        # for it — Run is enabled once the lattice is there. Was: assert … and w.ws.echem_page().battery.btn.isEnabled()
        # right after the click (the card's design, before anything was generated).
        assert w.settings.echem_tab() and w.ws.mode() == "echem" and w.ws.echem_page().pending()
        import time
        from PySide6.QtCore import QCoreApplication
        t0 = time.monotonic()
        while (w.bg.busy("generate") or w.ws.echem_page().design is None) and time.monotonic() - t0 < 240:
            QCoreApplication.processEvents()
            time.sleep(0.02)
        assert w.ws.echem_page().wait_idle(120)
        assert w.ws.mode() == "echem" and w.ws.echem_page().battery.btn.isEnabled()
    finally:
        w.close()
    w2 = make()
    try:
        assert w2.settings.echem_tab() and w2.ws.echem_enabled()
    finally:
        w2.close()
