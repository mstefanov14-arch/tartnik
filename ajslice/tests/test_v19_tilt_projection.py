"""
Heights and leans from tilt views (1.9): the view solved from the design's grid of bases, every column's rise and
lean with a spread, picked and detected points, the `tilt` source, the command line.

SYNTHETIC points and images made in the tests (`_camera`: an orthographic camera at a known tilt β, azimuth, roll and
scale; `_render`: columns drawn as a shaft, a foot disc and a dim reflection on a dark substrate).  The last tests
read the evidence of a printed sweep from the folder named by `AJSLICE_PRINT_EVIDENCE` and skip without it: the
independent check's picked points on three tilt views of a 7 × 5 sweep on a 500 µm grid.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from ajslice import calibration as C
from ajslice import calib_images as ci
from ajslice.calib_images import tilt as T
from ajslice.calib_images import tilt_detect as TD
from ajslice.calib_images.types import DesignFeature, FeatureMap, Measurement
from ajslice.model import ProcessProfile

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]


# --------------------------------------------------------------------------- #
# a synthetic orthographic camera and a synthetic grid of columns
# --------------------------------------------------------------------------- #
def _camera(beta_deg, az_deg, s_px_per_um, roll_deg=0.0, t=(400.0, 500.0)):
    """(M 2 × 3 px per µm, t): a camera looking down at β from the normal, along azimuth az (° from design +x), its
    image rolled by `roll_deg`; image x right, y down; the vertical shows image-up."""
    b, a = math.radians(beta_deg), math.radians(az_deg)
    r3 = np.array([math.sin(b) * math.cos(a), math.sin(b) * math.sin(a), -math.cos(b)])
    r1 = np.cross(r3, [0.0, 0.0, 1.0])
    r1 = r1 / np.linalg.norm(r1)
    r2 = np.cross(r3, r1)
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    r1, r2 = c * r1 - s * r2, s * r1 + c * r2
    return s_px_per_um * np.vstack([r1, r2]), np.asarray(t, float)


def _img_pt(M, t, xyz):
    return M @ np.asarray(xyz, float) + t


def _grid_map(n_cols=5, n_rows=4, pitch_mm=0.5, leans=None, layers=100, lh=2.0) -> FeatureMap:
    """A design of drop columns C<i>R<j> on a grid; column i leans toward +x by leans[i] mm per layer."""
    leans = leans or [0.0] * n_cols
    feats = []
    for i in range(n_cols):
        for j in range(n_rows):
            x0, y0 = i * pitch_mm, j * pitch_mm
            feats.append(DesignFeature(f"C{i}R{j}", "column", layers, (x0, y0),
                                       [[(x0, y0), (x0 + leans[i] * layers, y0)]], radius_mm=0.0075,
                                       lean_dx_mm=leans[i], design="synthetic column"))
    return FeatureMap("SYNTH_grid", "synthetic", feats, kind="columns", layer_height_um=lh)


def _truth_column(theta_deg, h_um, u=(1.0, 0.0)):
    """The tip offset (µm) of a column of rise h leaning θ from the substrate along u."""
    d = h_um / math.tan(math.radians(theta_deg)) if abs(theta_deg - 90.0) > 1e-9 else 0.0
    return np.array([d * u[0], d * u[1], h_um]), d


def _picks(fm, M, t, cols, *, noise_px=0.0, seed=0):
    """Picks for every feature of the map: base at its design position; tip from cols[column] = (θ, H)."""
    rng = np.random.default_rng(seed)
    out = []
    for f in fm.features:
        x, y = f.xy_mm[0] * 1000.0, f.xy_mm[1] * 1000.0
        b = _img_pt(M, t, (x, y, 0.0))
        col = T.column_of(fm, f.id)
        tip = None
        if col in cols:
            th, h = cols[col]
            off, _ = _truth_column(th, h)
            tip = _img_pt(M, t, (x + off[0], y + off[1], off[2])) + rng.normal(0, noise_px, 2)
        out.append(T.TiltPick(f.id, tuple(b + rng.normal(0, noise_px, 2)), None if tip is None else tuple(tip)))
    return out


# --------------------------------------------------------------------------- #
# the projection
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("beta,az,roll", [pytest.param(61.5, 72.0, 0.0, id="b61-az72"),
                                          pytest.param(45.0, -30.0, 4.0, id="b45-az-30-roll4"),
                                          pytest.param(30.0, 110.0, -2.0, id="b30-az110-roll-2")])
def test_an_exact_view_is_solved_back_exactly(beta, az, roll):
    M, t = _camera(beta, az, 0.3, roll)
    D = np.array([(x, y) for x in (0, 500, 1000, 1500) for y in (0, 500, 1000)], float)
    P = np.array([_img_pt(M, t, (x, y, 0.0)) for x, y in D])
    pr = T.solve_projection(D, P)
    assert pr.beta_deg == pytest.approx(beta, abs=1e-6) and pr.scale_px_per_um == pytest.approx(0.3, rel=1e-9)
    assert pr.rms_px < 1e-8 and not pr.mirrored
    assert np.allclose(pr.c, M[:, 2], atol=1e-9)                     # the image of the vertical, sign included
    assert pr.azimuth_deg == pytest.approx(az, abs=1e-6)
    assert np.allclose(pr.to_image(700.0, 300.0, 250.0), _img_pt(M, t, (700.0, 300.0, 250.0)), atol=1e-6)


@pytest.mark.tier0
@pytest.mark.parametrize("beta", [pytest.param(61.5, id="b61"), pytest.param(40.0, id="b40")])
def test_noisy_points_are_solved_back_within_tolerance_and_columns_spread_covers_the_truth(beta):
    M, t = _camera(beta, 70.0, 0.29, 1.5)
    cols = {"C0": (90.0, 400.0), "C1": (84.0, 390.0), "C2": (72.0, 380.0), "C3": (64.0, 340.0), "C4": (53.0, 250.0)}
    fm = _grid_map()
    picks = _picks(fm, M, t, cols, noise_px=1.0, seed=3)
    res = T.measure_tilt(picks, fm, n_boot=200, seed=0)
    pr = res.projection
    assert abs(pr.beta_deg - beta) < 0.6 and abs(pr.scale_px_per_um / 0.29 - 1) < 0.01
    assert 0.5 < pr.rms_px < 2.0 and pr.vertical_from.startswith("the tips")
    assert len(res.features) == 20 and res.beta_sd_deg > 0
    inside = []
    for f in res.features:                      # the spread is about one standard deviation: every truth within 3,
        th, h = cols[f.column]                  # most within 1
        assert f.lean_deg.covers(th, k=3.0), (f.feature_id, f.lean_deg, th)
        assert f.rise_um.covers(h, k=3.0), (f.feature_id, f.rise_um, h)
        inside += [f.lean_deg.covers(th), f.rise_um.covers(h)]
        assert f.lean_deg.lo > 0 and f.rise_um.hi > 0 and f.points == "picked"
    assert sum(inside) >= 0.65 * len(inside), sum(inside)
    for c in res.columns():
        th, h = cols[c["column"]]
        assert abs(c["lean_mean_deg"] - th) < 1.5 and abs(c["rise_mean_um"] / h - 1) < 0.03
    # the same points give the same spread (fixed seed)
    again = T.measure_tilt(picks, fm, n_boot=200, seed=0)
    assert [f.rise_um.lo for f in again.features] == [f.rise_um.lo for f in res.features]


@pytest.mark.tier0
def test_the_spread_names_its_parts_and_the_tilt_band_moves_the_rise():
    M, t = _camera(61.5, 72.0, 0.29)
    fm = _grid_map(4, 3)
    picks = _picks(fm, M, t, {"C2": (70.0, 300.0)}, noise_px=0.5, seed=1)
    res = T.measure_tilt(picks, fm, beta_band_deg=3.0, aspect_pct=1.0, n_boot=100)
    f = next(x for x in res.features if x.feature_id == "C2R1")
    lo_b, hi_b = f.rise_um.beta
    assert lo_b > 0 > hi_b                     # a smaller tilt shows a height shorter: the same picture means taller
    assert abs(lo_b) == pytest.approx(300 * (math.sin(math.radians(61.5)) / math.sin(math.radians(58.5)) - 1), rel=0.1)
    assert all(math.isfinite(v) for v in f.rise_um.aspect) and f.rise_um.sd_random > 0
    assert res.settings["beta_band_deg"] == 3.0 and res.settings["aspect_pct"] == 1.0
    wide = T.measure_tilt(picks, fm, beta_band_deg=6.0, n_boot=100)
    assert next(x for x in wide.features if x.feature_id == "C2R1").rise_um.lo > f.rise_um.lo


@pytest.mark.tier0
def test_the_vertical_follows_the_tips_and_a_view_from_above_or_three_points_say_so():
    M, t = _camera(61.5, 72.0, 0.29)
    fm = _grid_map(3, 3)
    picks = _picks(fm, M, t, {"C0": (90.0, 300.0)})
    flipped = [T.TiltPick(p.feature_id, (p.base_px[0], -p.base_px[1]),
                          None if p.tip_px is None else (p.tip_px[0], -p.tip_px[1])) for p in picks]
    res = T.measure_tilt(flipped, fm, n_boot=20)              # an image upside down: the columns stand "down"
    assert res.projection.c[1] > 0 and all(f.rise_um.value > 0 for f in res.features)
    assert res.projection.vertical_from == "the tips (columns stand up)"
    with pytest.raises(ValueError, match="at least 3"):
        T.solve_projection([(0, 0), (500, 0)], [(0, 0), (100, 0)])
    with pytest.raises(ValueError, match="one line"):
        T.solve_projection([(0, 0), (500, 0), (1000, 0)], [(0, 0), (100, 5), (200, 10)])
    three = T.solve_projection([(0, 0), (500, 0), (0, 500)], [(0, 0), (150, 0), (-40, -70)])
    assert any("three bases" in n for n in three.notes) and three.rms_px == 0.0
    top = T.solve_projection([(0, 0), (500, 0), (0, 500), (500, 500)], [(0, 0), (150, 0), (0, -150), (150, -150)])
    assert top.beta_deg < 1.0 and any("straight above" in n for n in top.notes)


@pytest.mark.tier0
def test_a_column_along_the_line_of_sight_is_not_auto_accepted():
    # the camera looks along +x: a column leaning along x moves along the image of the vertical
    M, t = _camera(61.5, 0.0, 0.29)
    fm = _grid_map(3, 3, leans=[0.0, 0.002, 0.0])
    picks = _picks(fm, M, t, {"C1": (60.0, 300.0)})
    res = T.measure_tilt(picks, fm, n_boot=20)
    f = next(x for x in res.features if x.feature_id == "C1R1")
    assert f.axis_angle_deg < T.TILT_MIN_AXIS_ANGLE_DEG and f.confidence < 0.5
    ms = T.to_measurements(res, fm)
    assert not next(m for m in ms if (m.feature_id, m.measure) == ("C1R1", "height")).is_accepted


# --------------------------------------------------------------------------- #
# points: picks, the design
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_picks_are_read_in_either_layout_and_rows_marked_no_are_skipped(tmp_path):
    a = T.read_picks(text="feature_id,base_x,base_y,tip_x,tip_y\nC0R0,10,20,11,-80\nC1R0,150,15,,\n")
    assert [(p.feature_id, p.base_px, p.tip_px) for p in a] == [("C0R0", (10.0, 20.0), (11.0, -80.0)),
                                                              ("C1R0", (150.0, 15.0), None)]
    b = T.read_picks(text="image,column,row,base_px,tip_px,use\nv1.jpg,C0,R2,358.1;996.6,362.1;864.7,yes\n"
                          "v2.jpg,C1,R2,533.4;971.9,550.5;843.8,no\nv2.jpg,C2,R2,710.9;945.0,741.6;817.3,\n")
    assert [p.feature_id for p in b] == ["C0R2", "C2R2"] and b[0].tip_px == (362.1, 864.7)
    assert [p.feature_id for p in T.picks_for_image(b, "v2.jpg")] == ["C2R2"]
    assert len(T.picks_for_image(a, "anything.png")) == 2          # rows naming no image apply to every image
    with pytest.raises(ValueError, match="no base column"):
        T.read_picks(text="feature_id,x,y\nC0R0,1,2\n")
    with pytest.raises(ValueError, match="line 2"):
        T.read_picks(text="feature_id,base_px\nC0R0,abc\n")


@pytest.mark.tier0
def test_unknown_or_repeated_features_are_named_and_left_out():
    M, t = _camera(61.5, 72.0, 0.29)
    fm = _grid_map(3, 3)
    picks = _picks(fm, M, t, {"C1": (80.0, 300.0)})
    res = T.measure_tilt(picks + [T.TiltPick("Z9", (1.0, 2.0), (3.0, 4.0)), picks[0]], fm, n_boot=10)
    assert any("Z9: not a feature" in n for n in res.notes) and any("given twice" in n for n in res.notes)
    assert res.projection.n_points == 9


@pytest.mark.parametrize("pre", PRESETS)
def test_any_lsp_with_drop_columns_gives_its_columns_with_their_lean(tmp_path, pre):
    from ajslice.generators import pillar_grid
    from ajslice.lisp.emit import emit_lisp
    prof = ProcessProfile.from_nozzle(pre)
    plan = pillar_grid(prof, 12, 0.5, 3, col_angles_deg=[90.0, 70.0, 50.0], name="SYNTH_tiltgrid")
    emit_lisp(plan, tmp_path, name="SYNTH_tiltgrid")
    lsp = next(Path(tmp_path).glob("SYNTH_tiltgrid*.lsp"))
    fm = T.tilt_feature_map(lsp)
    assert fm.kind == "columns" and len(fm.features) == 9
    assert sorted(fm.ids()) == sorted(f"C{i}R{j}" for i in range(3) for j in range(3))
    lh = prof.layer_height_um
    for i, ang in enumerate((90.0, 70.0, 50.0)):
        f = fm.get(f"C{i}R1")
        step = 0.0 if ang == 90.0 else lh / math.tan(math.radians(ang)) / 1000.0
        assert f.n_layers == 12 and abs(abs(f.lean_dx_mm) - step) < 2e-6
        assert f.value == pytest.approx(ang, abs=0.05)
        assert T.lean_axis_of(f)[1] == ("assumed" if ang == 90.0 else "design")
    assert T.column_of(fm, "C2R1") == "C2"
    # a calibration coupon goes through its own parser
    cfm = T.tilt_feature_map("auto", prof)
    assert cfm.kind == "coupon" and any(f.group == "angle" for f in cfm.features)


# --------------------------------------------------------------------------- #
# the tilt source in the sheet and the fit
# --------------------------------------------------------------------------- #
def _coupon_tilt(pre, noise_px=0.6):
    """A synthetic tilt view of the coupon's pillar ladder and angle sweep: (feature map, picks, truth {id: (θ, H)})."""
    prof = ProcessProfile.from_nozzle(pre)
    full = ci.coupon_map(prof)
    keep = [f for f in full.features if f.group in ("pillar", "angle") and not C.v16_row(f.id, f.group)]
    ids = {f.id for f in keep}
    fm = FeatureMap("SYNTH_coupon_tilt", "synthetic subset of " + full.source, keep, full.kind, full.layer_height_um,
                    full.line_width_um, [], [r for r in full.sheet_rows if r["feature_id"] in ids])
    M, t = _camera(58.0, 80.0, 0.31, 1.0, t=(300.0, 900.0))
    rng = np.random.default_rng(5)
    truth, picks = {}, []
    growth = 1.8                                      # µm per layer as drawn (synthetic)
    for f in keep:
        x, y = f.xy_mm[0] * 1000.0, f.xy_mm[1] * 1000.0
        h = growth * f.n_layers
        th = 90.0 if f.group == "pillar" else float(f.value or 90.0)
        if f.group == "angle" and th < 50.0:
            h *= 0.4                                  # the shallow columns did not stand
        off, _ = _truth_column(th, h, (1.0, 0.0))
        b = _img_pt(M, t, (x, y, 0.0)) + rng.normal(0, noise_px, 2)
        tp = _img_pt(M, t, (x + off[0], y + off[1], off[2])) + rng.normal(0, noise_px, 2)
        picks.append(T.TiltPick(f.id, tuple(b), tuple(tp)))
        truth[f.id] = (th, h)
    return fm, picks, truth


@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
def test_coupon_heights_and_leans_from_a_tilt_view_enter_the_sheet_as_tilt_and_the_fit_uses_them(pre):
    fm, picks, truth = _coupon_tilt(pre)
    res = T.measure_tilt(picks, fm, n_boot=60)
    ms = T.to_measurements(res, fm)
    assert {m.source for m in ms} == {"tilt"} and all(m.view == "tilt" for m in ms)
    rows = ci.review_table(ms, feature_map=fm)
    by = {(r["feature_id"], r["measure"]): r for r in rows}
    ft = {f.feature_id: f for f in res.features}
    for fid, (th, h) in truth.items():
        g = fm.get(fid).group
        if g == "pillar":                       # the sheet holds the value; the truth lies within its spread
            r = by[(fid, "height")]
            assert r["source"] == "tilt" and float(r["measured"]) == pytest.approx(ft[fid].rise_um.value, abs=0.06)
            assert ft[fid].rise_um.covers(h, k=3.0), (fid, ft[fid].rise_um, h)
        else:
            r = by[(fid, "lean")]
            assert r["source"] == "tilt" and float(r["measured"]) == pytest.approx(ft[fid].lean_deg.value, abs=0.06)
            assert ft[fid].lean_deg.covers(th, k=3.0), (fid, ft[fid].lean_deg, th)
            assert by[(fid, "stands")]["measured"] == ("yes" if th >= 50.0 else "no")
    fit = C.fit(rows)
    assert set(fit.height_sources.values()) == {"tilt"} and fit.pillar.n_points >= 3
    tallest = max((f for f in fm.features if f.group == "pillar"), key=lambda f: f.n_layers)
    assert fit.pillar_rate.n_layers == tallest.n_layers
    assert abs(fit.pillar_rate.height_um / (1.8 * tallest.n_layers) - 1) < 0.03
    assert fit.critical_angle_basis == "printed lean" and fit.critical_angle_deg is not None


@pytest.mark.tier0
def test_a_tilt_lean_outranks_a_side_view_lean_in_the_sheet_and_the_fit():
    fm = FeatureMap("x", "test", [DesignFeature("A60", "angle", 100, (0.0, 0.0), [], value=60.0)], sheet_rows=[
        {"feature_id": "A60", "group": "angle", "n_layers": 100, "design": "lean 60°", "measure": "lean", "unit": "°",
         "measured": "", "notes": ""}])
    side = Measurement("A60", "lean", 55.0, "°", 0.95, "side read", "a.png", view="side", source="side")
    tilt = Measurement("A60", "lean", 58.4, "°", 0.7, "tilt read", "b.png", view="tilt", source="tilt")
    r = next(x for x in ci.review_table([side, tilt], feature_map=fm) if x["measure"] == "lean")
    assert r["measured"] == "58.4" and r["source"] == "tilt" and "also a.png (side): 55.0 °" in r["notes"]
    row = lambda v, src: {"feature_id": "A60", "group": "angle", "n_layers": "100", "design": "lean 60°",
                          "measure": "lean", "unit": "°", "measured": v, "notes": "", "source": src}
    kept, notes, _ = C._rank_sources([row("55.0", "side"), row("58.4", "tilt")])
    assert [r["source"] for r in kept] == ["tilt"] and notes == [
        "A60 lean: tilt used (58.4°); not used: side 55° (a better-ranked source measured it)"]


# --------------------------------------------------------------------------- #
# a synthetic tilt image: the route, the detection, the command line
# --------------------------------------------------------------------------- #
def _render(fm, M, t, cols, size=(760, 1000), shaft_um=70.0, foot_um=230.0, seed=2):
    """A tilt view (uint8 RGB) of the map's columns: a shaft from base to tip (its apex at the tip), a foot disc on the
    substrate, a dim reflection under the base; blurred, with noise.  Returns (pixels, truth {id: (base, tip)})."""
    from scipy import ndimage as ndi
    H, W = size
    Y, X = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.full((H, W), 0.08)
    s = float(np.linalg.norm(M[:, 0]) ** 2 + np.linalg.norm(M[:, 1]) ** 2 + np.linalg.norm(M[:, 2]) ** 2) / 2.0
    s = math.sqrt(s)
    A = M[:, :2]
    Ai = np.linalg.inv(A)
    truth = {}

    def capsule(p0, p1, r, val):
        d = p1 - p0
        L2 = float(d @ d) or 1e-9
        u = np.clip(((X - p0[0]) * d[0] + (Y - p0[1]) * d[1]) / L2, 0, 1)
        dist = np.hypot(X - (p0[0] + u * d[0]), Y - (p0[1] + u * d[1]))
        np.maximum(img, np.where(dist <= r, val, 0.0), out=img)
    for f in fm.features:
        col = T.column_of(fm, f.id)
        if col not in cols:
            continue
        th, h = cols[col]
        x, y = f.xy_mm[0] * 1000.0, f.xy_mm[1] * 1000.0
        off, _ = _truth_column(th, h)
        b = _img_pt(M, t, (x, y, 0.0))
        tp = _img_pt(M, t, (x + off[0], y + off[1], off[2]))
        refl = _img_pt(M, t, (x + off[0], y + off[1], -off[2]))
        r = 0.5 * shaft_um * s
        v = (tp - b) / np.linalg.norm(tp - b)
        capsule(b, refl - r * (refl - b) / np.linalg.norm(refl - b), r * 0.8, 0.22)
        q = Ai @ np.vstack([X.ravel() - b[0], Y.ravel() - b[1]])
        disc = (np.hypot(q[0], q[1]) <= 0.5 * foot_um).reshape(H, W)
        np.maximum(img, np.where(disc, 0.45, 0.0), out=img)
        capsule(b, tp - r * v, r, 0.70)
        truth[f.id] = (tuple(b), tuple(tp))
    img = ndi.gaussian_filter(img, 1.2) + np.random.default_rng(seed).normal(0, 0.01, (H, W))
    px = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return np.repeat(px[..., None], 3, axis=2), truth


_COLS = {"C0": (90.0, 360.0), "C1": (80.0, 350.0), "C2": (68.0, 330.0), "C3": (58.0, 280.0)}


def _scene():
    fm = _grid_map(4, 3, leans=[0.0, 0.001, 0.002, 0.003])
    M, t = _camera(61.5, 72.0, 0.29, 0.5, t=(260.0, 640.0))
    px, truth = _render(fm, M, t, _COLS)
    return fm, M, t, px, truth


@pytest.mark.tier0
def test_bases_and_tips_are_found_on_a_synthetic_tilt_view_from_three_anchors():
    fm, M, t, px, truth = _scene()
    img = ci.image_from_array(px, "SYNTH_tilt.png")
    seeds = [T.TiltPick(fid, tuple(np.asarray(truth[fid][0]) + (1.0, -1.0)), None, "", "anchor")
             for fid in ("C0R0", "C3R0", "C0R2")]
    found, notes = TD.detect_tilt_points(img, fm, seeds)
    assert len(found) == 12, notes
    for p in found:
        b, tp = truth[p.feature_id]
        assert math.dist(p.base_px, b) < 2.0 and math.dist(p.tip_px, tp) < 2.0, (p.feature_id, p.base_px, b,
                                                                                  p.tip_px, tp, p.notes)
        assert p.points == "detected" and p.confidence < 0.5          # shown for review, not auto-accepted
    res = T.measure_tilt(found, fm, n_boot=50)
    assert abs(res.projection.beta_deg - 61.5) < 0.5
    for f in res.features:
        th, h = _COLS[f.column]
        assert abs(f.lean_deg.value - th) < 1.5 and abs(f.rise_um.value / h - 1) < 0.03
    with pytest.raises(ValueError, match="three features"):
        TD.detect_tilt_points(img, fm, seeds[:2])


@pytest.mark.tier0
def test_a_tilt_view_goes_through_the_image_route_and_writes_its_tables(tmp_path):
    from PIL import Image as PILImage
    fm, M, t, px, truth = _scene()
    raw = tmp_path / "raw"
    raw.mkdir()
    p = raw / "SYNTH_tilt.png"
    PILImage.fromarray(px).save(p)
    picks = [{"id": fid, "base": list(b), "tip": list(tp)} for fid, (b, tp) in truth.items()]
    spec = {"view": "tilt", "picks": picks, "bootstrap": 40}
    r = ci.analyze_image(ci.load_image(p), fm, spec)
    assert r.view == "tilt" and r.tilt is not None and r.registration is None
    assert {m.source for m in r.measurements} == {"tilt"} and all(m.is_accepted for m in r.measurements)
    out = ci.calibrate_images([p], fm, {p.name: spec}, tmp_path / "proc")
    assert Path(out["tilt_features"]).is_file() and Path(out["tilt_projection"]).is_file()
    rows = list(csv.DictReader(io.StringIO(Path(out["tilt_features"]).read_text(encoding="utf-8"))))
    assert len(rows) == 12 and rows[0]["points"] == "picked" and float(rows[0]["rise_hi_um"]) > 0
    js = json.loads(Path(out["tilt_projection"]).read_text(encoding="utf-8"))
    assert abs(js["images"][0]["projection"]["beta_from_normal_deg"] - 61.5) < 0.3
    assert {c["column"] for c in js["columns_all_images"]} == set(_COLS)
    prov = json.loads(Path(out["provenance"]).read_text(encoding="utf-8"))
    assert "tilt" in prov["images"][0] and Path(out["overlays"][0]).is_file()
    sheet = list(csv.DictReader(io.StringIO(Path(out["csv"]).read_text(encoding="utf-8"))))
    assert {r["source"] for r in sheet} == {"tilt"}


def test_the_command_line_takes_tilt_images_a_design_and_picks(tmp_path, capsys):
    from PIL import Image as PILImage
    from ajslice.cli import main
    from ajslice.generators import pillar_grid
    from ajslice.lisp.emit import emit_lisp
    prof = ProcessProfile.from_nozzle("300-LFP")
    plan = pillar_grid(prof, 100, 0.5, 3, col_dx_mm=[0.0, 0.001, 0.002, 0.003], name="SYNTH_tiltcli")
    d = tmp_path / "design"
    d.mkdir()
    emit_lisp(plan, d, name="SYNTH_tiltcli")
    lsp = next(d.glob("SYNTH_tiltcli*.lsp"))
    fm = T.tilt_feature_map(lsp)
    M, t = _camera(61.5, 72.0, 0.29, 0.5, t=(260.0, 640.0))
    px, truth = _render(fm, M, t, _COLS)
    raw = tmp_path / "raw"
    raw.mkdir()
    PILImage.fromarray(px).save(raw / "SYNTH_tilt.png")
    pk = tmp_path / "picks.csv"
    pk.write_text("image,feature_id,base_x,base_y,tip_x,tip_y\n" + "".join(
        f"SYNTH_tilt.png,{fid},{b[0]:.2f},{b[1]:.2f},{tp[0]:.2f},{tp[1]:.2f}\n" for fid, (b, tp) in truth.items()))
    out = tmp_path / "proc"
    rc = main(["calibrate-images", str(raw / "SYNTH_tilt.png"), "--tilt", "--coupon", str(lsp), "--picks", str(pk),
               "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0 and "tilt_features.csv" in text and "not input to calibrate-fit" in text
    rows = list(csv.DictReader(io.StringIO((out / "tilt_features.csv").read_text(encoding="utf-8"))))
    assert len(rows) == 12
    for r in rows:
        th, h = _COLS[r["column"]]
        assert abs(float(r["lean_deg"]) - th) < 1.0 and abs(float(r["rise_um"]) / h - 1) < 0.02
    assert main(["calibrate-images", str(raw / "SYNTH_tilt.png"), "--picks", str(pk), "--out", str(tmp_path / "x")]) == 2
    assert "--picks and --detect go with --tilt" in capsys.readouterr().err


@pytest.mark.tier0
def test_the_tilt_settings_are_registered():
    from ajslice import assumptions
    names = {a.name for a in assumptions.all_assumptions()}
    for n in ("TILT_BETA_BAND_DEG", "TILT_PIXEL_ASPECT_PCT", "TILT_PICKED_CONFIDENCE", "TILT_MIN_AXIS_ANGLE_DEG",
              "TILT_FAN_DEG", "TILT_FOOT_WIDEN", "TILT_BASE_TOL_PX", "TILT_DETECT_CONFIDENCE", "TILT_MAX_RISE_X",
              "TILT_SUBSTRATE_PCT", "SOURCE_RANKED_MEASURES"):
        assert n in names, n


# --------------------------------------------------------------------------- #
# the printed sweep (evidence outside the repository; skipped without it)
# --------------------------------------------------------------------------- #
def _evidence(*names):
    root = os.environ.get("AJSLICE_PRINT_EVIDENCE")
    if not root:
        pytest.skip("AJSLICE_PRINT_EVIDENCE is not set (evidence of printed parts, kept outside the repository)")
    paths = [Path(root) / "tilt_2026-12-07" / n for n in names]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        pytest.skip(f"evidence missing: {', '.join(missing)}")
    return paths


def _sweep():
    pk, lsp = _evidence("picks.csv", "design.lsp")
    rows = list(csv.DictReader(io.StringIO(pk.read_text(encoding="utf-8"))))
    picks = T.read_picks(pk)
    fm = T.tilt_feature_map(lsp)
    return rows, picks, fm


#: the independent check's image names start with the view's number (images 2, 4 and 7)
_VIEWS = ("2", "4", "7")


@pytest.mark.parametrize("view", [pytest.param(v, id=f"img{v}") for v in _VIEWS])
def test_the_printed_sweep_views_solve_to_the_hand_solved_tilt(view):
    rows, picks, fm = _sweep()
    mine = [p for p in picks if p.image.startswith(view + "_")]
    c04 = [f.id for f in fm.features if T.column_of(fm, f.id) in ("C0", "C1", "C2", "C3", "C4")]
    for grid in (None, c04):                        # every picked base, and the bases the check fitted (C0–C4)
        res = T.measure_tilt(mine, fm, fit_ids=grid, n_boot=50)
        assert abs(res.projection.beta_deg - 61.5) <= 1.0, (view, grid is None, res.projection.beta_deg)
        assert res.projection.rms_px < 3.0 and res.projection.vertical_from.startswith("the tips")
        # the "Tilt 60" label: 60° from the normal agrees within 2°, 60° above the plane (30° from it) does not
        assert abs(res.projection.beta_deg - 60.0) < 2.0 and abs(res.projection.beta_deg - 30.0) > 20.0


def test_the_printed_sweep_columns_fall_within_the_check_spread():
    rows, picks, fm = _sweep()
    focus = {(r["image"].split("_")[0], f"{r['column']}{r['row']}") for r in rows if "IN FOCUS" in r["notes"]}
    check: dict = {}
    for r in rows:
        if "IN FOCUS" in r["notes"]:
            check.setdefault(r["column"], []).append((float(r["theta_deg"]), float(r["H_um"])))
    c04 = [f.id for f in fm.features if T.column_of(fm, f.id) in ("C0", "C1", "C2", "C3", "C4")]
    for grid in (c04, None):
        ours: dict = {}
        for v in _VIEWS:
            res = T.measure_tilt([p for p in picks if p.image.startswith(v + "_")], fm, fit_ids=grid, n_boot=50)
            for f in res.features:
                if (v, f.feature_id) in focus:
                    ours.setdefault(f.column, []).append((f.lean_deg.value, f.rise_um.value))
        for col in ("C0", "C1", "C2", "C3", "C4", "C5"):
            c, o = np.array(check[col]), np.array(ours[col])
            assert len(o) == len(c)
            assert abs(o[:, 0].mean() - c[:, 0].mean()) <= c[:, 0].std(ddof=1), (col, o[:, 0].mean(), c[:, 0].mean())
            assert abs(o[:, 1].mean() - c[:, 1].mean()) <= c[:, 1].std(ddof=1), (col, o[:, 1].mean(), c[:, 1].mean())


@pytest.mark.parametrize("view", [pytest.param(v, id=f"img{v}") for v in _VIEWS])
def test_detection_on_the_printed_sweep_from_three_anchors(view):
    img_p, = _evidence(f"img{view}.jpg")
    rows, picks, fm = _sweep()
    mine = [p for p in picks if p.image.startswith(view + "_")]
    anchors = {"2": ("C0R2", "C4R2", "C0R4")}.get(view, ("C0R0", "C4R0", "C0R4"))
    seeds = [p for p in mine if p.feature_id in anchors]
    found, notes = TD.detect_tilt_points(ci.load_image(img_p), fm, seeds)
    cmp = TD.compare_points(mine, found)
    assert len(cmp) >= 0.9 * len(mine), notes
    base = sorted(r["base_offset_px"] for r in cmp)
    tip = sorted(r["tip_offset_px"] for r in cmp if "tip_offset_px" in r)
    assert base[len(base) // 2] <= 3.0 and tip[len(tip) // 2] <= 2.5, (base, tip)
    res = T.measure_tilt(found, fm, n_boot=30)
    assert abs(res.projection.beta_deg - 61.5) <= 1.0
