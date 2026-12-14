"""
1.9 (row E3m) — the Echem tab's penetration mode: the printed material takes ions at the rate a C-rate asks for, so
contacts at different heights matter (`ajslice.echem.penetration`, `fv.solve_sink`, the page's mode).

* a planar slab with a uniform first-order sink against its closed form, at two grid sizes;
* two columns of different heights: different utilisation per height;
* the tortuosity mode's numbers unchanged on one design (the values the code before this row gave);
* the page: the mode is a choice, the tortuosity mode stays as it was.

Every input is SYNTHETIC (phase images and generated pillar arrays); every number is the software's own.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from ajslice.battery import params as BP
from ajslice.echem import diffusion as D
from ajslice.echem import penetration as P
from ajslice.model import ProcessProfile


def _p(**over):
    """The parameters as the page holds them by default (ε_wall 0.27, α 1.5, the battery check's D0 and c0)."""
    vals = BP.values(over or None)
    return P.params_from_page(0.27, 1.5, vals)


def _profile(name: str) -> ProcessProfile:
    if name == "300-LFP":
        return ProcessProfile.from_nozzle("300-LFP")
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param("300", id="300")]


def _slab_cut(nz: int, L_um: float, nu: int = 6, du_um: float = 5.0) -> dict:
    return {"phase": np.full((nz, nu), D.WALL, dtype=np.uint8), "du_um": du_um, "dz_um": L_um / nz,
            "u_um": (np.arange(nu) + 0.5) * du_um, "axis": "x"}


# --------------------------------------------------------------------------- #
# the slab against its closed form
# --------------------------------------------------------------------------- #
SLAB_L_UM = 300.0
SLAB_RATE = 5.0
# stated tolerances (ours; the error falls as the square of the pixel: about 0.12 (dz / λ)² for c / c0)
SLAB_GRIDS = [pytest.param(60, 1.5e-3, 5e-4, 0.1, id="nz60-dz5um"),
              pytest.param(240, 1.0e-4, 5e-5, 0.01, id="nz240-dz1.25um")]


@pytest.mark.tier0
@pytest.mark.parametrize("nz,tol_c,tol_util,tol_depth_um", SLAB_GRIDS)
def test_slab_matches_the_closed_form(nz, tol_c, tol_util, tol_depth_um):
    p = _p()
    lam, _ = P.decay_lengths_um(SLAB_RATE, p)
    assert lam == pytest.approx(math.sqrt(p["d0"] * p["eps_wall"] ** p["alpha"] * p["c0"]
                                          / P.sink_rate(SLAB_RATE, p)) * 1e6)
    r = P.penetration_map(_slab_cut(nz, SLAB_L_UM), c_rate=SLAB_RATE, p=p)
    ex = P.slab_exact(SLAB_L_UM, lam, r["z_um"])
    assert np.all(np.isfinite(r["c"]))
    assert np.ptp(r["c"], axis=1).max() < 1e-12                # uniform across: a planar problem
    assert np.max(np.abs(r["c"][:, 0] - ex["c"])) <= tol_c
    assert abs(r["util"] - ex["util"]) <= tol_util
    assert ex["depth_um"] is not None and abs(r["depth_um"] - ex["depth_um"]) <= tol_depth_um
    assert r["mismatch"] < 1e-9                                 # what enters at the top is what the slab takes


@pytest.mark.tier0
def test_slab_error_falls_as_the_square_of_the_pixel():
    p = _p()
    lam, _ = P.decay_lengths_um(SLAB_RATE, p)
    errs = []
    for nz in (60, 240):
        r = P.solve_phase(_slab_cut(nz, SLAB_L_UM)["phase"], 5.0, SLAB_L_UM / nz, c_rate=SLAB_RATE, p=p)
        errs.append(np.max(np.abs(r["c"][:, 0] - P.slab_exact(SLAB_L_UM, lam, r["z_um"])["c"])))
    assert errs[0] / errs[1] > 12.0                             # 16 for second order at 4× finer pixels


@pytest.mark.tier0
def test_a_thin_slab_is_reached_to_the_collector():
    p = _p()
    lam, _ = P.decay_lengths_um(1.0, p)
    L = 60.0
    r = P.penetration_map(_slab_cut(120, L), c_rate=1.0, p=p)
    ex = P.slab_exact(L, lam)
    assert ex["depth_um"] is None and r["depth_um"] is None and r["reaches_collector"]
    assert r["util"] == pytest.approx(math.tanh(L / lam) * lam / L, abs=1e-4)


@pytest.mark.tier0
def test_the_sink_follows_the_c_rate_and_the_page_parameters():
    p = _p()
    s1 = P.sink_rate(1.0, p)
    assert P.sink_rate(5.0, p) == pytest.approx(5.0 * s1)
    from ajslice.battery import model as BM
    assert s1 == pytest.approx(BM.CMAX * BM.F_AM * (1.0 - 0.27) / 3600.0)
    assert p["d0"] == BP.values()["d0_panel"] and p["c0"] == BP.values()["c_e0"]
    assert _p(c_e0=600.0)["c0"] == 600.0
    lam_a, _ = P.decay_lengths_um(1.0, p)
    lam_b, _ = P.decay_lengths_um(1.0, _p(c_e0=600.0))
    assert lam_b == pytest.approx(lam_a / math.sqrt(2.0))
    with pytest.raises(ValueError):
        P.solve_phase(np.full((4, 4), D.WALL, np.uint8), 1.0, 1.0, c_rate=0.0, p=p)


# --------------------------------------------------------------------------- #
# two columns of different heights
# --------------------------------------------------------------------------- #
def _two_heights(prof, n_tall: int = 150, n_short: int = 75, gap_mm: float = 0.15):
    from ajslice import generators as G
    g = G.pillar_grid(prof, n_tall, gap_mm, 1, col_angles_deg=[90.0, 90.0], name="SYNTH_TWO_HEIGHTS")
    g.columns[1].centers = g.columns[1].centers[:n_short]
    return g


@pytest.mark.parametrize("preset", PRESETS)
def test_two_columns_of_different_heights_differ_per_height(preset):
    prof = _profile(preset)
    g = _two_heights(prof)
    cut = D.rasterize(D.design_layers(g, prof), "x", 0.5)
    r = P.penetration_map(cut, c_rate=5.0, p=_p())
    ph, c = r["phase"], r["c"]
    wall = ph == D.WALL
    mid = ph.shape[1] // 2
    tall, short = wall.copy(), wall.copy()
    tall[:, mid:] = False
    short[:, :mid] = False

    def per_row(m):
        n = m.sum(axis=1)
        return np.where(n > 0, np.where(m, c, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)

    ut, us = per_row(tall), per_row(short)
    rows_t, rows_s = np.flatnonzero(tall.any(axis=1)), np.flatnonzero(short.any(axis=1))
    assert rows_t.max() == ph.shape[0] - 1 and rows_s.max() < 0.6 * ph.shape[0]   # the heights are different
    k = rows_s.max()
    # the short column's top touches the electrolyte above it: at that height it is used more than the tall one
    assert us[k] > ut[k] + 0.05
    # each column is used less the deeper its material sits
    assert np.all(np.diff(ut[rows_t]) >= -1e-9) and np.all(np.diff(us[rows_s]) >= -1e-9)
    # the short column's material sits deeper: as a whole it is used less
    assert np.nanmean(np.where(short, c, np.nan)) < np.nanmean(np.where(tall, c, np.nan)) - 0.02
    # the cut's own profile steps where the short column ends
    assert r["util_z"][k] - r["util_z"][k + 1] > 0.02
    # conservation, and the flow lines end in the material, not at the collector
    assert r["mismatch"] < 1e-9
    assert r["lines"] and min(ln[-1, 1] for ln in r["lines"]) > 0.0


# --------------------------------------------------------------------------- #
# the tortuosity mode unchanged (one design; the values the code before this row gave, both presets)
# --------------------------------------------------------------------------- #
BASE_TAU = {   # (τ, ε, D_eff / D0, channels τ, mean flux, dead share, lines, Σ c, finite pixels, shape)
    "300-LFP": (1.0867066020304204, 0.7507317073170732, 0.6908320110638821, 1.037229123269357,
                0.0023027733702129403, 0.0, 24, 25825.54454558086, 49200, (150, 328)),
    "300": (1.0819912570124788, 0.7588990825688073, 0.7013911412410376, 1.0342667875031413,
            0.0023379704708034587, 0.0, 24, 25693.288352598138, 49050, (150, 327)),
}


def _pillar_array(prof):
    from ajslice import generators as G
    g = G.pillar_grid(prof, 150, 0.15, 3, col_angles_deg=[90.0] * 5, name="SYNTH_PILLAR_ARRAY")
    for ci in (1, 3):
        for col in g.columns:
            if col.id.startswith(f"C{ci}R"):
                col.centers = col.centers[:75]
    return g


@pytest.mark.parametrize("preset", PRESETS)
def test_the_tortuosity_mode_is_unchanged_on_a_pillar_array(preset):
    prof = _profile(preset)
    g = _pillar_array(prof)
    r = D.diffusion_map(g, prof, axis="x", frac=0.5)
    tau, eps, deff, ch_tau, jm, dead, n_lines, csum, nfin, shape = BASE_TAU[preset]
    assert r["phase"].shape == shape and int(np.isfinite(r["c"]).sum()) == nfin
    for got, want in ((r["tau"], tau), (r["eps"], eps), (r["deff_ratio"], deff), (r["channels"]["tau"], ch_tau),
                      (r["j_mean"], jm), (float(np.nansum(r["c"])), csum)):
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)
    assert r["dead_share"] == dead and len(r["lines"]) == n_lines


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_page_offers_the_mode_and_keeps_the_old_one(app):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QAbstractButton, QLabel
    from ajslice.gui.echem_page import EchemPage
    prof = _profile("300-LFP")
    page = EchemPage(gl=False)
    page.resize(1400, 1100)
    page.show()
    try:
        page.set_design(_pillar_array(prof), prof)
        page.refresh()
        assert page.wait_idle(120)
        st0 = page.state()
        assert st0["mode"] == "tau" and st0["pen_util"] is None and not page.height_box.isVisible()
        assert not page.mode_line.isVisible() and not page.rate_box.isVisible()
        page.set_mode("pen")
        assert page.wait_idle(120)
        st1 = page.state()
        assert st1["c_rate"] == P.DEFAULT_C_RATE and 0.0 < st1["pen_util"] <= 1.0
        assert st1["pen_rows"] == page.pen["phase"].shape[0]
        assert page.height_box.isVisible() and page.mode_line.text() == P.ANSWERS
        assert {"pen_model", "pen_sink", "pen_length", "pen_depth"} <= set(st1["math"])
        assert st1["tau"] == st0["tau"]                         # the cut's tortuosity is the same cut's
        page.set_c_rate(5.0)
        assert page.wait_idle(120)
        st5 = page.state()
        assert st5["c_rate"] == 5.0 and st5["pen_util"] < st1["pen_util"]
        # an edit in the battery check's parameter table (c0) reaches the mode
        row = next(i for i in range(page.battery.ptable.rowCount())
                   if page.battery.ptable.item(i, 1).data(Qt.ItemDataRole.UserRole) == "c_e0")
        page.battery.ptable.item(row, 1).setText("600")
        assert page.wait_idle(120)
        assert page.pen["params"]["c0"] == 600.0 and page.state()["pen_util"] < st5["pen_util"]
        for b in page.findChildren(QAbstractButton):
            assert len(b.text().split()) <= 3, b.text()
        for lb in page.findChildren(QLabel):
            if lb.textFormat() != Qt.TextFormat.RichText:
                assert len(lb.text()) <= 100, lb.text()
        assert not page.grab().isNull()
        page.set_mode("tau")
        assert page.wait_idle(60)
        st2 = page.state()
        assert st2["mode"] == "tau" and st2["tau"] == st0["tau"] and not page.height_box.isVisible()
        assert page.t_tau.value_text() == f"{st0['tau']:.3f}"
        assert not any(r["key"].startswith("pen_") for r in page._math_rows)
    finally:
        page.shutdown()


# 2026-12-13 (1.9): rewritten for the cell — was `test_the_mode_uses_the_trimmed_domain_and_leaves_headspace_out`,
# written for the first domain (headspace above each column's own top, c0 on each column's top face); the domain now
# ends at the part's top with a flat separator, keeps the electrolyte beside and above a short column, and leaves out
# only what lies beyond the outermost material, so a short column takes ions through its side too.
def test_the_mode_uses_the_cell_and_feeds_a_short_column_through_its_side():
    """1.9 (E2 + E3m): the penetration mode solves on the cell (`penetration.domain`, `diffusion.top_faces`): c0 on the
    top row, nothing solved outside the cell and no flow line there, and a short column beside a tall one takes ions
    through its side as well as its top."""
    from ajslice.echem.fv import harmonic
    W, C, O = D.WALL, D.CHANNEL, D.OUTSIDE
    phase = np.full((40, 14), C, dtype=np.int8)
    phase[:, 0:3] = O                       # outside the cell, left
    phase[:, 3:6] = W                       # a tall column
    phase[:20, 8:11] = W                    # a short column, electrolyte beside and above it
    phase[:, 11:] = O                       # outside the cell, right
    cut = {"phase": phase, "du_um": 5.0, "dz_um": 5.0, "u_left_um": 0.0}
    ph, top = P.domain(cut)
    assert np.array_equal(top, D.top_faces(phase))
    assert top[39, 3:11].all() and top.sum() == 8 and not top[19].any()
    res = P.penetration_map(cut, c_rate=5.0, p=_p())
    c = np.asarray(res["c"])
    assert np.isnan(c[phase == O]).all()
    assert np.isfinite(c[(phase == W) | (phase == C)]).all()
    p = _p()
    d_wall = p["eps_wall"] ** p["alpha"]
    Dm = np.where(phase == C, 1.0, np.where(phase == W, d_wall, 0.0))
    side = -harmonic(Dm[:20, 7], Dm[:20, 8]) * (c[:20, 8] - c[:20, 7]) / 5.0          # from the gap into its side
    top_in = -harmonic(Dm[20, 8:11], Dm[19, 8:11]) * (c[19, 8:11] - c[20, 8:11]) / 5.0  # down into its top
    # below its top corner the side takes ions all the way down, in all about as much as the top face does
    assert (side[:16] > 0).all() and side.sum() * 5.0 > 0.1 * top_in.sum() * 5.0 > 0
    for ln in res["lines"]:
        iu = np.clip((ln[:, 0] / 5.0).astype(int), 0, 13)
        iz = np.clip((ln[:, 1] / 5.0).astype(int), 0, 39)
        assert not (phase[iz, iu] == O).any()
