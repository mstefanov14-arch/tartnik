"""
Calibration from images (1.9): pointed tops on height maps, the design pitch as the image scale, and the source of
every measured value.

SYNTHETIC images only, made in the tests (`calib_images.synth`: a coupon screenshot drawn from the coupon's own
layout with KNOWN heights, some pillars drawn as cones; the three parallel lines with a scale bar drawn 4 % off; the
row of pillar footprints).  No test reads a real image or anything outside the repository.

- Pointed tops: every height read on a height map also reports the feature's maximum and 99th percentile; a top
  whose upper band is narrow (`measure_more.pointed_top`) and was read on a screenshot is flagged "tip under-read",
  is not auto-accepted and stays out of the fit, with a note naming the feature; the same top in exported height data
  is used.  Flat-topped features are measured and fitted as before.
- The scale: with three or more features registered against the design, their design pitch is the scale in every
  mode, and a scale bar is the cross-check, printed with its difference (a warning past the tolerance).
- Sources: `native` > `tilt` > `side` > `screenshot` for heights; the sheet's `source` column; the fitted preset's
  calibration record names the source of every height it used; a sheet without the column fits exactly as before.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ajslice import calibration as C
from ajslice import calib_images as ci
from ajslice.calib_images import synth
from ajslice.calib_images import measure_more as MM
from ajslice.calib_images import pipeline as PL
from ajslice.calib_images.types import TIP_UNDER_READ, FeatureMap, Measurement
from ajslice.model import ProcessProfile

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]

_RUNS: dict = {}


def _profile(pre):
    return ProcessProfile.from_nozzle(pre)


def _ladder_map(pre) -> FeatureMap:
    """The coupon's own pillar and wall ladders and its corner mark (the layout of `coupon_map`, a subset: a small
    image, measured in a few seconds)."""
    full = ci.coupon_map(_profile(pre))
    keep = [f for f in full.features if f.group in ("pillar", "wall", "mark") and not C.v16_row(f.id, f.group)]
    ids = {f.id for f in keep}
    return FeatureMap("SYNTH_ladders", "synthetic subset of " + full.source, keep, full.kind, full.layer_height_um,
                      full.line_width_um, [], [r for r in full.sheet_rows if r["feature_id"] in ids])


def _run(tmp_path_factory, pre, cones=(), *, native=False):
    """One whole-image calibration of the ladders' screenshot (cached): (result, truth, feature map)."""
    k = (str(pre), tuple(cones), native)
    if k not in _RUNS:
        from PIL import Image as PILImage
        fm = _ladder_map(pre)
        px, _, tr = synth.whole_coupon_image(_profile(pre), um_per_px=5.0, fm=fm, cones=cones)
        raw = tmp_path_factory.mktemp("raw")
        p = raw / "SYNTH_ladders.png"
        PILImage.fromarray(px).save(p)
        data = None
        if native:
            data = tmp_path_factory.mktemp("export") / "SYNTH_height.csv"
            synth.write_height_csv(data, tr["z_um"], header_lines=1)
        out = tmp_path_factory.mktemp("proc")
        res = ci.calibrate_one_image(p, _profile(pre), z_range_um=None if native else tr["z_range_um"],
                                     height_data=str(data) if data else None, out_dir=out, feature_map=fm)
        _RUNS[k] = (res, tr, fm)
    return _RUNS[k]


def _m(res, fid, kind="height"):
    return next(m for m in res["measurements"] if (m.feature_id, m.measure) == (fid, kind))


def _sheet(res) -> list:
    return list(csv.DictReader(io.StringIO(Path(res["csv"]).read_text(encoding="utf-8"))))


# --------------------------------------------------------------------------- #
# the pointed test itself
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_the_pointed_test_tells_a_cone_from_a_flat_top_and_a_rounded_cap():
    from scipy import ndimage as ndi
    yy, xx = np.mgrid[-50:51, -50:51].astype(float)
    r = np.hypot(xx, yy) / 30.0
    inside = r <= 1.0

    def judge(z):
        return MM.pointed_top(ndi.median_filter(z, size=3)[inside] * 100.0)

    cone, flat, cap = np.clip(1 - r, 0, 1), np.clip((1 - r) * 20.0, 0, 1), np.sqrt(np.clip(1 - r ** 2, 0, 1))
    p, ratio, peak = judge(cone)
    assert p is True and ratio < MM.POINTED_AREA_RATIO and peak > 90.0
    assert judge(flat)[0] is False and judge(flat)[1] > 0.7
    assert judge(cap)[0] is False and MM.POINTED_AREA_RATIO < judge(cap)[1] < 0.6
    # too few pixels to judge, or nothing above the substrate: not called pointed
    assert MM.pointed_top(np.linspace(0.0, 10.0, MM.POINTED_MIN_PX - 1))[0] is None
    assert MM.pointed_top(np.zeros(500))[0] is None
    # the thresholds are registered as assumptions
    from ajslice import assumptions as AS
    for name in ("POINTED_LEVELS", "POINTED_AREA_RATIO", "POINTED_MIN_PX"):
        a = AS.find(name, "ajslice.calib_images.measure_more")
        assert a is not None and "[ASSUMED]" in a.source


# --------------------------------------------------------------------------- #
# A3a: a cone on a screenshot is flagged and left out of the fit; flat tops fit as before
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_a_cone_on_a_screenshot_is_flagged_tip_under_read_and_left_out_of_the_fit(tmp_path_factory, pre):
    res, tr, _ = _run(tmp_path_factory, pre, cones=("P200",))
    cone = _m(res, "P200")
    assert cone.value is not None and cone.source == "screenshot"
    assert TIP_UNDER_READ in cone.flags and not cone.is_accepted and cone.confidence >= ci.ACCEPT_CONFIDENCE
    assert cone.alternates["pointed"] is True and cone.alternates["pointed_area_ratio"] < MM.POINTED_AREA_RATIO
    mx, p99 = cone.alternates["height_max_um"], cone.alternates["height_p99_um"]
    assert mx >= p99 and mx >= cone.value - 1.0
    assert cone.value < tr["heights_um"]["P200"]                       # the screenshot reads the tip low
    note = next(n for n in cone.notes if n.startswith(TIP_UNDER_READ))
    assert "P200" in note and f"{cone.value:.1f} µm as read" in note and f"p99 {p99:.1f}" in note \
        and f"max {mx:.1f}" in note and "left out of the fit" in note
    # the flat-topped pillars and walls: as before (accepted, no flag, no new note), with the two new numbers
    for fid in ("P25", "P50", "P100", "W25", "W50", "W100"):
        m = _m(res, fid)
        assert m.is_accepted and not m.flags and m.alternates["pointed"] is False, fid
        assert m.alternates["height_max_um"] >= m.alternates["height_p99_um"] > 0.0
        assert not any(TIP_UNDER_READ in n or "pointed" in n for n in m.notes)
        assert abs(m.value / tr["heights_um"][fid] - 1.0) <= 0.05, (fid, m.value)
    # the sheet: the cone's row keeps its reading in the notes, not in `measured`
    rows = {(r["feature_id"], r["measure"]): r for r in _sheet(res)}
    row = rows[("P200", "height")]
    assert row["measured"] == "" and row["source"] == "screenshot"
    assert row["notes"].startswith(f"LEFT OUT OF THE FIT ({TIP_UNDER_READ})") and row["auto_value"] != ""
    assert rows[("P100", "height")]["measured"] != "" and rows[("P100", "height")]["source"] == "screenshot"
    # the fit: the pillar rate comes from the tallest pillar that was used (P100), and the fit says why P200 is not
    fit = C.fit(res["csv"])
    assert fit.pillar_rate.n_layers == 100
    assert fit.heights_left_out == {"P200": f"screenshot: {TIP_UNDER_READ}"}
    assert any(n.startswith("P200 height: left out of the fit") for n in fit.notes)
    assert "P200" not in fit.height_sources and fit.height_sources["P100"] == "screenshot"
    # the low-confidence list points at a tilt view or height data for it
    low = {(r["feature_id"], r["measure"]): r for r in res["low_confidence"]}
    assert "tilt view" in low[("P200", "height")]["zoom"]


@pytest.mark.parametrize("pre", PRESETS)
def test_the_same_cone_in_exported_height_data_is_used(tmp_path_factory, pre):
    res, tr, _ = _run(tmp_path_factory, pre, cones=("P200",), native=True)
    cone = _m(res, "P200")
    assert cone.source == "native" and not cone.flags and cone.is_accepted
    assert cone.alternates["pointed"] is True
    assert any(n.startswith("pointed top") and "used" in n for n in cone.notes)
    # the value is read as for any pillar (the 9 highest pixels after the 3 × 3 median), from the export's own z:
    # higher than the screenshot's reading of the same cone, the maximum and p99 beside it
    shot = _m(_run(tmp_path_factory, pre, cones=("P200",))[0], "P200")
    assert shot.value < cone.value < tr["heights_um"]["P200"] and cone.alternates["height_max_um"] >= cone.value
    fit = C.fit(res["csv"])
    assert fit.pillar_rate.n_layers == 200 and fit.height_sources["P200"] == "native" and not fit.heights_left_out


@pytest.mark.parametrize("pre", PRESETS)
def test_flat_topped_features_fit_as_an_old_sheet_does(tmp_path_factory, pre):
    """No cone: nothing flagged; the sheet with its source column fits to the same numbers as the same sheet without
    it (an old sheet), and the preset differs only by the calibration record's list of sources."""
    res, tr, _ = _run(tmp_path_factory, pre)
    assert not any(m.flags for m in res["measurements"])
    rows = _sheet(res)
    old = [{k: v for k, v in r.items() if k != "source"} for r in rows]
    blank = [dict(r, source="") for r in rows]
    new_fit, old_fit, blank_fit = C.fit(copy.deepcopy(rows)), C.fit(old), C.fit(blank)
    assert new_fit.pillar_rate == old_fit.pillar_rate and new_fit.wall_rate == old_fit.wall_rate
    assert new_fit.pillar == old_fit.pillar and new_fit.wall == old_fit.wall
    assert [ln for ln in new_fit.lines() if not ln.startswith("heights used, by source: ")] == old_fit.lines()
    assert vars(blank_fit) == vars(old_fit) and not old_fit.height_sources
    assert new_fit.pillar_rate.n_layers == 200
    assert set(new_fit.height_sources) == {"P25", "P50", "P100", "P200", "W10", "W25", "W50", "W100"}
    when = "2026-12-12"
    t_new = C.preset_table(new_fit, pre, preset_id="X", when=when)["presets"]["X"]
    t_old = C.preset_table(old_fit, pre, preset_id="X", when=when)["presets"]["X"]
    cal_new = dict(t_new.pop("calibration"))
    cal_old = t_old.pop("calibration")
    assert t_new == t_old
    assert cal_new.pop("height_sources") == {k: "screenshot" for k in new_fit.height_sources}
    assert cal_new == cal_old


# --------------------------------------------------------------------------- #
# A3d: sources ranked; the sheet records them; the preset's record names them
# --------------------------------------------------------------------------- #
def _row(fid, group, n, measure, measured, source, notes=""):
    return {"feature_id": fid, "group": group, "n_layers": str(n), "design": "", "measure": measure, "unit": "µm",
            "measured": measured, "notes": notes, "source": source}


@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
def test_two_sources_of_one_height_the_better_ranked_is_used_and_the_record_names_every_source(pre):
    rows = [_row("P25", "pillar", 25, "height", "40", "screenshot"),
            _row("P50", "pillar", 50, "height", "70", "screenshot"),          # read low on the screenshot …
            _row("P50", "pillar", 50, "height", "80", "tilt"),                # … the tilt view wins
            _row("P100", "pillar", 100, "height", "150", "tilt"),
            _row("P100", "pillar", 100, "height", "160", "native"),           # exported data beats the tilt view
            _row("P200", "pillar", 200, "height", "", "screenshot",
                 f"LEFT OUT OF THE FIT ({TIP_UNDER_READ}) — from x.png"),
            _row("W50", "wall", 50, "height", "90", "side"),
            _row("W50", "wall", 50, "width", "70", "optical"),
            _row("D8", "pad", 8, "thickness", "12", "")]
    fit = C.fit(rows)
    assert fit.height_sources == {"P25": "screenshot", "P50": "tilt", "P100": "native", "W50": "side",
                                  "D8": "not recorded"}
    assert fit.heights_left_out == {"P200": f"screenshot: {TIP_UNDER_READ}"}
    assert fit.pillar_rate.n_layers == 100 and fit.pillar_rate.height_um == 160.0
    assert fit.pillar.n_points == 3                                   # P25, P50 (tilt), P100 (native)
    assert any(n.startswith("P50 height: tilt used (80 µm); not used: screenshot 70 µm") for n in fit.notes)
    assert any(n.startswith("P100 height: native used (160 µm); not used: tilt 150 µm") for n in fit.notes)
    assert any(n.startswith("P200 height: left out of the fit") for n in fit.notes)
    assert any(ln.startswith("heights used, by source: ") for ln in fit.lines())
    cal = C.preset_table(fit, pre, preset_id="X", when="2026-12-12")["presets"]["X"]["calibration"]
    assert cal["height_sources"] == dict(sorted(fit.height_sources.items()))
    assert cal["heights_left_out"] == {"P200": f"screenshot: {TIP_UNDER_READ}"}
    # a flagged reading ticked in the review is used, and the fit says so
    ticked = [dict(r) for r in rows]
    ticked[5]["measured"] = "270"
    ticked[5]["notes"] = f"from x.png (…); {TIP_UNDER_READ}: P200 has a pointed top"
    fit2 = C.fit(ticked)
    assert fit2.pillar_rate.n_layers == 200 and fit2.height_sources["P200"] == "screenshot"
    assert not fit2.heights_left_out and any("used as ticked in the review" in n for n in fit2.notes)


@pytest.mark.tier0
def test_a_sheet_without_the_source_column_or_with_it_blank_fits_exactly_as_before():
    rows = [_row("P25", "pillar", 25, "height", "40", ""), _row("P50", "pillar", 50, "height", "70", ""),
            _row("P50", "pillar", 50, "height", "80", ""), _row("W50", "wall", 50, "width", "70", ""),
            _row("L1", "line", 1, "width", "55", "")]
    old = [{k: v for k, v in r.items() if k != "source"} for r in rows]
    a, b = C.fit(rows), C.fit(old)
    assert vars(a) == vars(b) and a.pillar.n_points == 3 and not a.height_sources and not a.heights_left_out
    t_a = C.preset_table(a, 300, preset_id="X", when="2026-12-12")
    t_b = C.preset_table(b, 300, preset_id="X", when="2026-12-12")
    assert json.dumps(t_a, sort_keys=True) == json.dumps(t_b, sort_keys=True)
    # the blank sheet the coupon writes has the column at its end; the older columns keep their places
    assert C.SHEET_COLUMNS[-1] == "source" and C.SHEET_COLUMNS[:8] == ["feature_id", "group", "n_layers", "design",
                                                                        "measure", "unit", "measured", "notes"]


@pytest.mark.tier0
def test_review_table_takes_the_better_ranked_height_and_keeps_the_other_in_the_notes():
    fm = FeatureMap("x", "test", [ci.DesignFeature("P100", "pillar", 100, (0.0, 0.0), [])], sheet_rows=[
        {"feature_id": "P100", "group": "pillar", "n_layers": 100, "design": "", "measure": "height", "unit": "µm",
         "measured": "", "notes": ""}])
    shot = Measurement("P100", "height", 150.0, "µm", 0.95, "screenshot read", "a.png", view="height_map",
                       source="screenshot")
    tilt = Measurement("P100", "height", 161.0, "µm", 0.6, "tilt read", "b.png", view="side", source="tilt")
    rows = ci.review_table([shot, tilt], feature_map=fm)
    r = next(x for x in rows if x["measure"] == "height")
    assert r["measured"] == "161.0" and r["source"] == "tilt" and r["source_image"] == "b.png"
    assert "also a.png (screenshot): 150.0 µm" in r["notes"]
    # widths keep the confidence order (no ranking between optical and SEM)
    w1 = Measurement("P100", "diameter", 50.0, "µm", 0.9, "", "c.png", view="side", source="optical")
    w2 = Measurement("P100", "diameter", 52.0, "µm", 0.7, "", "d.tif", view="side", source="sem")
    assert ci.review_table([w2, w1], feature_map=fm, include_blank=False)[0]["measured"] == "50.0"


@pytest.mark.tier0
def test_every_measure_says_its_source():
    from ajslice.calib_images.measure import source_of
    img = ci.image_from_array(np.zeros((8, 8, 3), np.uint8))
    sem = ci.image_from_array(np.zeros((8, 8, 3), np.uint8), metadata={"pixel_size_m": 2.5e-8})
    top = ci.Registration("top", 500.0, 0.0, (0.0, 0.0))
    side = ci.Registration("side", 500.0, 0.0, (0.0, 0.0))
    hm_shot = ci.HeightMap(np.zeros((2, 2), np.float32), np.ones((2, 2), bool), (0, 0, 1, 1), (0, 0, 0, 0), (0, 1),
                           np.zeros((2, 3)), np.zeros(2), np.zeros((2, 2), np.float32))
    hm_native = copy.copy(hm_shot)
    hm_native.source = "native"
    assert hm_shot.source == "screenshot"
    assert source_of(img, top, "height", hm_shot) == "screenshot" and source_of(img, top, "fwhm", hm_native) == "native"
    assert source_of(img, side, "height") == "side" and source_of(img, side, "height", tilt_deg=60.0) == "tilt"
    assert source_of(img, side, "lean", tilt_deg=60.0) == "tilt" and source_of(img, side, "diameter") == "optical"
    assert source_of(img, top, "width") == "optical" and source_of(sem, top, "width") == "sem"


# --------------------------------------------------------------------------- #
# A3b: the design pitch is the scale; a bar 4 % off is reported and not used
# --------------------------------------------------------------------------- #
def _lines_with_bar(error, widths_um=(54.0, 58.0, 62.0)):
    """The lines at a known 1.75 µm/px with a scale bar drawn `error` off: typed as 250 µm, the bar reads
    (1 + error) × the true µm/px.  (One anchor places the design: with one anchor the registration takes its size
    from the image's scale, so a bar's error reaches every width unless the pitch replaces it.)"""
    px, fm, tr = synth.lines_image(um_per_px=1.75, size=(560, 1100), widths_um=widths_um, bar_um=250.0 / (1.0 + error))
    return ci.image_from_array(px, "SYNTH_lines_bar.png"), fm, tr


def _one_anchor(tr):
    return [{"img": list(tr["anchors"]["L1:start"]), "design": "L1:start"}]


@pytest.mark.parametrize("mode", [pytest.param("bar", id="bar"), pytest.param("auto", id="auto"),
                                  pytest.param("meta", id="meta-without-metadata")])
def test_a_bar_4_percent_off_is_reported_and_not_used(mode):
    img, fm, tr = _lines_with_bar(-0.04)
    res = ci.analyze_image(img, fm, {"view": "top", "scale": {"bar": {"length_um": 250.0}}, "anchors": _one_anchor(tr)},
                           scale_mode=mode)
    assert res.scale.source == "pitch" and res.scale.um_per_px == pytest.approx(tr["um_per_px"], rel=0.005)
    chk = res.scale_check
    assert chk is not None and chk["check"] == "bar" and chk["n_features"] >= PL.PITCH_SCALE_MIN_FEATURES
    assert chk["diff_pct"] == pytest.approx(-4.0, abs=0.8) and chk["warn"] is True
    assert chk["check_um_per_px"] == pytest.approx(0.96 * tr["um_per_px"], rel=0.008)
    note = next(n for n in res.notes if n.startswith("scale: the design pitch"))
    assert "the scale bar" in note and f"{chk['diff_pct']:+.1f} %" in note and "check the bar" in note
    # the widths are measured at the pitch's scale, not the bar's
    w = {m.feature_id: m.value for m in res.measurements if m.measure == "width"}
    for fid, truth in zip(("L1", "L2", "L3"), tr["widths_um"]):
        assert abs(w[fid] - truth) <= 2.0, (fid, w[fid], truth)


def test_a_bar_that_agrees_is_reported_without_a_warning_and_fewer_than_three_features_keep_the_bar():
    img, fm, tr = _lines_with_bar(0.0)
    res = ci.analyze_image(img, fm, {"view": "top", "scale": {"bar": {"length_um": 250.0}}, "anchors": _one_anchor(tr)},
                           scale_mode="bar")
    assert res.scale.source == "pitch" and res.scale_check["warn"] is False
    assert abs(res.scale_check["diff_pct"]) <= PL.SCALE_CROSSCHECK_WARN_PCT
    assert not any("apart" in n for n in res.notes)
    # two lines only: two features register, fewer than three — the bar is the scale, as before, and no cross-check
    img2, fm2, tr2 = _lines_with_bar(-0.04, widths_um=(54.0, 58.0))
    res2 = ci.analyze_image(img2, fm2, {"view": "top", "scale": {"bar": {"length_um": 250.0}},
                                        "anchors": _one_anchor(tr2)}, scale_mode="bar")
    assert res2.scale.source == "bar" and res2.scale_check is None
    assert res2.scale.um_per_px == pytest.approx(0.96 * 1.75, rel=0.008)


def test_with_two_anchors_the_pitch_is_the_scale_and_the_bar_its_cross_check():
    px, fm, tr = synth.discs_image(size=(400, 1400), pitch_um=450.0, bar_um=200.0 / 1.04)
    img = ci.image_from_array(px, "SYNTH_discs_bar.png")
    res = ci.analyze_image(img, fm, {"view": "top", "scale": {"bar": {"length_um": 200.0}},
                                     "anchors": [{"img": list(tr["centres_px"][0]), "design": "P25"},
                                                 {"img": list(tr["centres_px"][2]), "design": "P100"}]})
    assert res.scale.source == "pitch" and res.scale.um_per_px == pytest.approx(1.0, rel=0.01)
    assert res.scale_check["diff_pct"] == pytest.approx(4.0, abs=0.8) and res.scale_check["warn"] is True
    got = {m.feature_id: m.value for m in res.measurements if m.measure == "footprint"}
    for fid, d in zip(("P25", "P50", "P100"), tr["diameters_um"]):
        assert abs(got[fid] - d) <= 2.0, (fid, got[fid], d)


@pytest.mark.tier0
def test_the_scale_rule_and_its_tolerance_are_registered():
    from ajslice import assumptions as AS
    assert PL.PITCH_SCALE_MIN_FEATURES == 3
    for name, mod in (("SCALE_CROSSCHECK_WARN_PCT", "ajslice.calib_images.pipeline"),
                      ("PITCH_SCALE_MIN_FEATURES", "ajslice.calib_images.pipeline"),
                      ("HEIGHT_SOURCE_RANK", "ajslice.calibration")):
        assert AS.find(name, mod) is not None, name
    assert C.HEIGHT_SOURCE_RANK["native"] < C.HEIGHT_SOURCE_RANK["tilt"] < C.HEIGHT_SOURCE_RANK["screenshot"]


# --------------------------------------------------------------------------- #
# the app: the source per row, the flag, and the scale cross-check
# --------------------------------------------------------------------------- #
pytest.importorskip("PySide6")
from .test_gui_app import pump, qapp, win  # noqa: E402,F401  (the offscreen window fixture)

SHARED_WINDOW = True


def test_the_calibration_page_shows_the_source_the_flag_and_the_scale_check(win, tmp_path, tmp_path_factory):
    from PIL import Image as PILImage
    from PySide6.QtCore import Qt
    from ajslice.gui import calib_page as CP
    sh = win.open_calib_images()
    sh.set_design("auto")
    # one whole image (the ladders, P200 a cone): the table's Source column and the flag's tag
    res, _, _ = _run(tmp_path_factory, "300-LFP", cones=("P200",))
    sh.one_result = res
    sh._one_fill()
    heads = [sh.one_table.horizontalHeaderItem(i).text() for i in range(sh.one_table.columnCount())]
    assert heads == list(CP.ONE_COLS) and heads[-1] == "Source"
    rows = {(sh.one_table.item(r, 2).text(), sh.one_table.item(r, 3).text().split(" — ")[0]): r
            for r in range(sh.one_table.rowCount())}
    r = rows[("P200", "height")]
    assert sh.one_table.item(r, 6).text() == "screenshot" and "tip under-read" in sh.one_table.item(r, 5).text()
    assert sh.one_table.item(r, 0).checkState() == Qt.CheckState.Unchecked
    r = rows[("P100", "height")]
    assert sh.one_table.item(r, 6).text() == "screenshot" and "use" in sh.one_table.item(r, 5).text()
    r = rows[("W50", "width")]
    assert sh.one_table.item(r, 6).text() == "optical"
    # Advanced: a top view with a bar 4 % off — the design pitch is used and the bar shown as its cross-check
    sh.set_mode("advanced")
    img, fm, tr = _lines_with_bar(-0.04)
    raw = tmp_path / "raw"
    raw.mkdir()
    p = raw / "SYNTH_lines_bar.png"
    PILImage.fromarray(np.asarray(img.pixels)).save(p)
    sh.set_design("file", fm=fm, label_text="synthetic lines")
    sh.add_images([p])
    e = sh.entry(p.name)
    sh.select(e)
    e.view, e.scale_mode, e.bar = "top", "bar", {"length_um": 250.0}
    sh.add_anchor(e, "L1:start", tr["anchors"]["L1:start"])
    sh.measure(e, wait=True)
    pump(0.05)
    assert e.result is not None and e.result.scale.source == "pitch" and e.result.scale_check["warn"]
    sh.select(e)
    sh._scale_text()
    txt = sh.scale_line.text() + " " + sh.scale_line.toolTip()
    assert "design pitch" in txt and "bar" in txt and f"{e.result.scale_check['diff_pct']:+.1f} %" in txt
    sh.refresh_table()
    heads = [sh.table.horizontalHeaderItem(i).text() for i in range(sh.table.columnCount())]
    assert heads == list(CP.COLS) and heads[-1] == "Source"
    assert {sh.table.item(i, 8).text() for i in range(sh.table.rowCount())} == {"optical"}
