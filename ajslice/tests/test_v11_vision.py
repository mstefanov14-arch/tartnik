"""
v1.1 Phase 2 (builder V): calibration from photos — ajslice.calib_images.

SYNTHETIC images only (fixtures/synthetic/images/SYNTH_*.png + MANIFEST.json, rendered by
ajslice/calib_images/synth.py, or rendered here on the fly): known lines / discs / gap pairs / columns / a height
map, with blur, noise and a scale bar.  No test reads any real image or any path outside the repository.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from ajslice import calib_images as ci
from ajslice.calib_images import synth
from ajslice.calib_images.types import Anchor, Measurement

IMG_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic" / "images"
MANIFEST = json.loads((IMG_DIR / "MANIFEST.json").read_text(encoding="utf-8"))


def _fixture(name):
    """(Image, FeatureMap, truth) of a committed fixture; the feature map is re-rendered from the same generator."""
    px, fm, _ = synth.FIXTURES[name]()
    img = ci.load_image(IMG_DIR / name)
    assert np.array_equal(np.asarray(img.pixels), px), f"{name} differs from its generator — re-run synth.py"
    return img, fm, MANIFEST["files"][name]["truth"]


# --------------------------------------------------------------------------- #
# fixtures and loading
# --------------------------------------------------------------------------- #
def test_fixtures_are_synthetic_and_match_their_hashes():
    assert MANIFEST["is_synthetic"] is True
    assert set(MANIFEST["files"]) == set(synth.FIXTURES)
    for name, rec in MANIFEST["files"].items():
        assert name.startswith("SYNTH_")
        assert hashlib.sha256((IMG_DIR / name).read_bytes()).hexdigest() == rec["sha256"]


def test_load_image_never_modifies_the_file(tmp_path):
    src = tmp_path / "copy.png"
    shutil.copy(IMG_DIR / "SYNTH_lines_1p75um.png", src)
    before = (hashlib.sha256(src.read_bytes()).hexdigest(), src.stat().st_mtime_ns)
    img = ci.load_image(src)
    assert img.sha256 == before[0] and img.width == 1100 and img.height == 560
    with pytest.raises(ValueError):
        img.pixels[0, 0, 0] = 1                       # read-only pixels
    _, fm, tr = synth.FIXTURES["SYNTH_lines_1p75um.png"]()
    ci.analyze_image(img, fm, {"view": "top", "scale": {"bar": {"length_um": tr["bar_um"]}}})
    assert (hashlib.sha256(src.read_bytes()).hexdigest(), src.stat().st_mtime_ns) == before


def test_tescan_pixel_size_from_tiff_metadata(tmp_path):
    from PIL import Image as PILImage, TiffImagePlugin
    p = tmp_path / "sem.tif"
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[50431] = "[MAIN]\r\nDevice=MIRA3\r\nPixelSizeX=2.5e-008\r\nPixelSizeY=2.5e-008\r\n"
    PILImage.fromarray((np.random.default_rng(0).random((64, 80)) * 255).astype(np.uint8)).save(p, tiffinfo=info)
    s = ci.scale_from_metadata(ci.load_image(p))
    assert s is not None and s.source == "meta" and s.um_per_px == pytest.approx(0.025)
    assert ci.scale_from_metadata(ci.load_image(IMG_DIR / "SYNTH_lines_1p75um.png")) is None


# --------------------------------------------------------------------------- #
# scale
# --------------------------------------------------------------------------- #
def test_scale_bar_found_and_two_click_scale():
    img, fm, tr = _fixture("SYNTH_lines_1p75um.png")
    bar = ci.find_scale_bar(img)
    assert bar is not None and abs((bar[1][0] - bar[0][0]) - tr["bar_px"]) <= 1.0
    # two rough clicks (3 px off) snap to the bar's ends
    s = ci.scale_from_bar(img, (bar[0][0] + 3, bar[0][1] + 2), (bar[1][0] - 3, bar[1][1] - 2), tr["bar_um"])
    assert s.source == "bar" and s.um_per_px == pytest.approx(tr["um_per_px"], rel=0.01)
    with pytest.raises(ValueError):
        ci.scale_from_bar(img, bar[0], bar[1], 0)


def test_scale_from_pitch_recovers_the_design_spacing():
    pts = [(100.0 + 3.0 * i, 200.0 + 142.857 * i) for i in range(3)]
    s = ci.scale_from_pitch(None, pts, 250.0)
    assert s.um_per_px == pytest.approx(250.0 / math.hypot(3.0, 142.857), rel=1e-6)
    s2 = ci.scale_from_pitch(None, [pts[0], (float("nan"), float("nan")), pts[2]], 250.0)    # a missing one
    assert s2.um_per_px == pytest.approx(s.um_per_px, rel=1e-6)
    with pytest.raises(ValueError):
        ci.scale_from_pitch(None, pts[:1], 250.0)


# --------------------------------------------------------------------------- #
# registration
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("s,th,t,n", [(571.4, 2.0, (550.0, 280.0), 2), (1234.5, -7.5, (-40.0, 900.0), 3),
                                      (88.0, 31.0, (10.0, 10.0), 5)])
def test_register_recovers_a_known_similarity(s, th, t, n):
    rng = np.random.default_rng(int(s))
    fm = ci.FeatureMap("x", "test", [ci.DesignFeature("F", "pillar", 1, (0.0, 0.0), [])])
    reg0 = ci.Registration("top", s, th, t, True)
    D = rng.uniform(-1.5, 1.5, size=(n, 2))
    I = reg0.to_image(D)
    reg = ci.register(None, fm, [(tuple(i), tuple(d)) for i, d in zip(I, D)])
    assert reg.scale_px_per_mm == pytest.approx(s, rel=1e-9)
    assert reg.rotation_deg == pytest.approx(th, abs=1e-9)
    assert np.allclose(reg.translation_px, t, atol=1e-6)
    assert (reg.rms_px is None) if n == 2 else reg.rms_px < 1e-6
    assert np.allclose(reg.to_design(reg.to_image(D)), D, atol=1e-9)


def test_register_rejects_degenerate_anchors_and_resolves_feature_ids():
    _, fm, tr = synth.FIXTURES["SYNTH_lines_1p75um.png"]()
    with pytest.raises(ValueError):
        ci.register(None, fm, [((10, 10), (0.0, 0.0)), ((10.5, 10.2), (1.0, 0.0))])       # same image point
    with pytest.raises(ValueError):
        ci.register(None, fm, [((10, 10), (0.0, 0.0)), ((200, 10), (0.0, 0.0))])          # same design point
    reg = ci.register(None, fm, [{"img": tr["anchors"]["L1:start"], "design": "L1:start"},
                                 {"img": tr["anchors"]["L3:end"], "design": "L3:end"}])
    assert reg.um_per_px == pytest.approx(tr["um_per_px"], rel=1e-6)
    assert reg.rotation_deg == pytest.approx(tr["angle_deg"], abs=1e-6)


def test_side_view_registration_recovers_the_base_line():
    fm = ci.FeatureMap("x", "test", [ci.DesignFeature(f"P{i}", "pillar", 10, (0.5 * i, 2.0), []) for i in range(3)])
    reg0 = ci.Registration("side", 555.6, 0.0, (400.0, 1000.0), True, base_slope=-0.06)
    an = [Anchor(tuple(reg0.to_image((0.5 * i, 0.0))), (0.5 * i, 0.0), f"P{i}:base") for i in range(3)]
    reg = ci.register(None, fm, an, view="side")
    assert reg.scale_px_per_mm == pytest.approx(555.6, rel=1e-9) and reg.base_slope == pytest.approx(-0.06, abs=1e-9)
    up = reg.to_image((0.5, 0.1)) - reg.to_image((0.5, 0.0))
    assert up[0] == pytest.approx(0.0, abs=1e-9) and up[1] == pytest.approx(-55.56, rel=1e-6)   # "up" = image up


def test_auto_register_and_pitch_scale_on_lines():
    img, fm, tr = _fixture("SYNTH_lines_1p75um.png")
    res = ci.analyze_image(img, fm, {"view": "top", "scale": {"bar": {"length_um": tr["bar_um"]},
                                                              "pitch": {"features": ["L1", "L2", "L3"],
                                                                        "pitch_um": tr["pitch_um"]}}})
    assert res.registration is not None and res.registration.method.startswith("auto")
    assert res.scale.source == "pitch" and res.scale.um_per_px == pytest.approx(tr["um_per_px"], rel=0.005)
    assert res.registration.rotation_deg == pytest.approx(tr["angle_deg"], abs=0.3)
    det = {d.feature_id: d for d in res.detected}
    assert all(det[f].confidence >= 0.5 for f in ("L1", "L2", "L3"))


# --------------------------------------------------------------------------- #
# measures (truth within 2 µm)
# --------------------------------------------------------------------------- #
def test_line_widths_and_lengths():
    img, fm, tr = _fixture("SYNTH_lines_1p75um.png")
    reg = ci.register(img, fm, [{"img": tr["anchors"]["L1:start"], "design": "L1:start"},
                                {"img": tr["anchors"]["L3:end"], "design": "L3:end"}])
    reg = ci.refine_registration(img, reg)
    for fid, w in zip(("L1", "L2", "L3"), tr["widths_um"]):
        m = ci.measure(img, reg, fid, "width")
        assert abs(m.value - w) <= 2.0, (fid, m.value, w)
        assert m.confidence >= 0.5 and m.is_accepted and m.overlay.lines and "half-depth" in m.method
        e = ci.measure(img, reg, fid, "edge_width")
        assert abs(e.value - w) <= 3.0
        L = ci.measure(img, reg, fid, "length")
        assert abs(L.value - tr["length_um"]) <= 10.0


def test_disc_footprints():
    img, fm, tr = _fixture("SYNTH_discs_1p0um.png")
    res = ci.analyze_image(img, fm, {"view": "top", "scale": {"bar": {"length_um": tr["bar_um"]}},
                                     "anchors": [{"img": list(tr["centres_px"][0]), "design": "P25"},
                                                 {"img": list(tr["centres_px"][2]), "design": "P100"}]})
    got = {m.feature_id: m for m in res.measurements if m.measure == "footprint"}
    for fid, d in zip(("P25", "P50", "P100"), tr["diameters_um"]):
        assert abs(got[fid].value - d) <= 2.0, (fid, got[fid].value, d)
        assert got[fid].overlay.circles
    # a top view sees the footprint, not the shaft: "diameter" is shown but never auto-accepted there
    reg = res.registration
    assert not ci.measure(img, reg, "P50", "diameter").is_accepted


@pytest.mark.parametrize("name", ["SYNTH_pair_open30.png", "SYNTH_pair_merged.png"])
def test_gap_pair_open_opening_and_line_width(name):
    img, fm, tr = _fixture(name)
    res = ci.analyze_image(img, fm, {"view": "top", "scale": {"bar": {"length_um": tr["bar_um"]}},
                                     "anchors": [{"img": "auto", "design": tr["feature"]}]})
    m = {x.measure: x for x in res.measurements}
    if tr["opening_um"] > 0:
        assert m["open"].value is True and m["open"].is_accepted
        assert abs(m["opening"].value - tr["opening_um"]) <= 2.0
        assert abs(m["width"].value - tr["line_um"]) <= 2.0
    else:
        assert m["open"].value is False and m["open"].is_accepted
        assert m["opening"].value == 0.0 and m["width"].value is None
        assert abs(m["open"].alternates["total_width_um"] - tr["total_um"]) <= 3.0


def test_side_view_heights_and_shaft():
    img, fm, tr = _fixture("SYNTH_side_pillars.png")
    an = [{"img": list(tr["bases_px"][0]), "design": "P25:base"}, {"img": list(tr["bases_px"][2]),
                                                                    "design": "P100:base"}]
    res = ci.analyze_image(img, fm, {"view": "side", "anchors": an})
    assert res.scale.um_per_px == pytest.approx(tr["um_per_px"], rel=1e-6)
    h = {m.feature_id: m for m in res.measurements if m.measure == "height"}
    for fid, z in zip(("P25", "P50", "P100"), tr["heights_um"]):
        assert abs(h[fid].value - z) <= max(3.0, 0.02 * z), (fid, h[fid].value, z)
        assert any("viewing-angle" in n for n in h[fid].notes)
    d = [m for m in res.measurements if m.measure == "diameter"]
    assert all(abs(m.value - tr["shaft_um"]) <= 2.0 for m in d)


def test_height_map_reader_inverts_the_colour_bar():
    img, fm, tr = _fixture("SYNTH_heightmap_pad10.png")
    assert ci.find_colorbar(img) == pytest.approx(tuple(tr["colorbar_box"]), abs=1.0)
    hm = ci.read_height_map(img, None, tr["z_range_um"])
    x0, y0, x1, y1 = [int(v) for v in hm.map_box_px]
    mb = tr["map_box"]
    Y, X = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    z_true = tr["tilt_um"][1] + (tr["tilt_um"][0] - tr["tilt_um"][1]) * (Y - mb[1]) / float(mb[3] - mb[1] + 1)
    pc = tr["pad_centre_px"]
    z_true = z_true + (np.hypot(X - pc[0], Y - pc[1]) <= tr["pad_r_px"]) * tr["pad_um"]
    ok = hm.valid & (np.abs(np.hypot(X - pc[0], Y - pc[1]) - tr["pad_r_px"]) > 4)       # off the blurred edge
    err = hm.z_um[ok] - z_true[ok]
    assert hm.valid.mean() > 0.95 and abs(float(np.median(err))) < 0.2 and np.percentile(np.abs(err), 95) < 1.0
    res = ci.analyze_image(img, fm, {"view": "height_map", "height_map": {"z_range_um": tr["z_range_um"]},
                                     "anchors": [{"img": pc, "design": "D8"}]})
    th = [m for m in res.measurements if m.measure == "thickness"][0]
    assert abs(th.value - tr["pad_um"]) <= 0.5 and th.is_accepted
    with pytest.raises(ValueError):
        ci.read_height_map(img, None, (10.0, 5.0))


def test_out_of_frame_and_wrong_view_give_no_value():
    img, fm, tr = _fixture("SYNTH_lines_1p75um.png")
    reg = ci.Registration("top", 1000.0 / tr["um_per_px"], 0.0, (5000.0, 5000.0), True, feature_map=fm)
    m = ci.measure(img, reg, "L1", "width")
    assert m.value is None and m.confidence == 0.0 and "outside the frame" in m.method
    m2 = ci.measure(img, reg, "L1", "lean")
    assert m2.value is None and m2.confidence == 0.0
    with pytest.raises(ValueError):
        ci.measure(img, reg, "L1", "no-such-measure")


# --------------------------------------------------------------------------- #
# review table → the measurement sheet → calibrate-fit unchanged
# --------------------------------------------------------------------------- #
def _m(fid, kind, value, conf, unit="µm", view="top", image="SYNTH_x.png"):
    return Measurement(fid, kind, value, unit, conf, "synthetic method line", image, "0" * 64, view)


def test_review_table_fills_the_sheet_and_calibrate_fit_reads_it(tmp_path):
    from ajslice.calibration import SHEET_COLUMNS, fit
    fm = ci.coupon_map()
    ms = [_m("L1", "width", 55.0, 0.9), _m("L2", "width", 57.0, 0.8), _m("L3", "width", 99.0, 0.3),
          _m("L2", "width", 60.0, 0.6, image="SYNTH_y.png"),
          _m("P100", "height", 350.0, 0.9, view="side"), _m("P50", "height", 180.0, 0.8, view="height_map"),
          _m("W50", "height", 130.0, 0.85, view="height_map"), _m("W25", "height", 60.0, 0.7, view="side"),
          _m("G60", "open", False, 0.9, "yes/no"), _m("G70", "open", True, 0.9, "yes/no"),
          _m("G80", "open", True, 0.95, "yes/no"), _m("G90", "open", True, 0.95, "yes/no"),
          _m("G105", "open", True, 0.95, "yes/no"), _m("G120", "open", True, 0.95, "yes/no"),
          _m("G70", "width", 104.0, 0.9), _m("G70", "opening", 12.0, 0.8),
          _m("A80", "stands", True, 0.9, "yes/no", "side"), _m("A80", "lean", 81.0, 0.8, "°", "side"),
          _m("A70", "stands", True, 0.9, "yes/no", "side"), _m("A70", "lean", 72.0, 0.8, "°", "side"),
          _m("A60", "stands", False, 0.9, "yes/no", "side"), _m("P25", "footprint", 160.0, 0.7)]
    rows = ci.review_table(ms, feature_map=fm)
    by = {(r["feature_id"], r["measure"]): r for r in rows}
    assert by[("L1", "width")]["measured"] == "55.0" and by[("L1", "width")]["accepted"] == "yes"
    assert by[("L2", "width")]["measured"] == "60.0" or by[("L2", "width")]["measured"] == "57.0"
    assert by[("L2", "width")]["source_image"] == "SYNTH_x.png"               # the higher confidence wins
    assert "also SYNTH_y.png" in by[("L2", "width")]["notes"]
    assert by[("L3", "width")]["measured"] == "" and "NOT ACCEPTED" in by[("L3", "width")]["notes"]
    assert by[("G60", "open")]["measured"] == "no" and by[("G70", "width")]["measured"] == "104.0"
    assert ("G70", "opening") in by and ("P25", "footprint") in by                # extra rows
    assert by[("W10", "height")]["measured"] == ""                              # blank sheet rows stay
    out = ci.write_outputs(rows, {"SYNTH_x_overlay": b"\x89PNG"}, tmp_path / "run",
                           provenance={"images": [{"file": "SYNTH_x.png"}]})
    with open(out["csv"], encoding="utf-8") as fh:
        hdr = next(csv.reader(fh))
    assert hdr[:len(SHEET_COLUMNS)] == SHEET_COLUMNS and hdr[len(SHEET_COLUMNS):] == ci.EXTRA_COLUMNS
    res = fit(Path(out["csv"]))                                                  # calibrate-fit, unchanged
    assert res.line_width_um == pytest.approx(56.0)                             # L3 (not accepted) left out
    assert res.clearance_um == 70.0 and res.critical_angle_deg == pytest.approx(72.0)
    assert res.pillar_rate.per_layer_um == pytest.approx(3.5)
    assert json.loads(Path(out["provenance"]).read_text(encoding="utf-8"))["images"][0]["file"] == "SYNTH_x.png"
    with pytest.raises(FileExistsError):
        ci.write_outputs(rows, {}, tmp_path / "run")


def test_measurement_acceptance_rules():
    m = _m("L1", "width", 50.0, 0.49)
    assert not m.auto_accepted and not m.is_accepted
    m.accepted = True
    assert m.is_accepted
    m2 = _m("L1", "width", 50.0, 0.9)
    m2.edited_value = 52.0
    assert m2.final_value == 52.0
    assert not _m("L1", "width", None, 0.9).auto_accepted


def test_joint_sheet_rows_keep_the_joint_columns():
    from ajslice.joint_coupon import SHEET_COLUMNS
    from ajslice.calibration import is_joint_sheet
    fm = ci.joint_map()
    rows = ci.review_table([_m("C60", "open", True, 0.9, "yes/no")], feature_map=fm, sheet="joint")
    assert list(rows[0])[:len(SHEET_COLUMNS)] == SHEET_COLUMNS and is_joint_sheet(rows)
    by = {(r["feature_id"], r["measure"]): r for r in rows}
    assert by[("C60", "gap_open")]["measured"] == "yes"


# --------------------------------------------------------------------------- #
# the coupon feature map
# --------------------------------------------------------------------------- #
def test_parse_lsp_matches_the_coupon_layout(tmp_path):
    from ajslice.cli import main
    assert main(["gen", "coupon", "--out", str(tmp_path / "c"), "--name", "SYNTH_Coupon"]) == 0
    a = ci.parse_lsp(tmp_path / "c" / "SYNTH_Coupon.lsp")
    b = ci.coupon_map()
    da, db = {f.id: f for f in a.features}, {f.id: f for f in b.features}
    assert set(da) == set(db)
    for k in da:
        assert da[k].n_layers == db[k].n_layers and math.dist(da[k].xy_mm, db[k].xy_mm) < 1e-3, k
    assert len(a.sheet_rows) == len(b.sheet_rows) and a.layer_height_um == 2.0
    d = ci.design.feature_map_from_dict(json.loads(json.dumps(ci.design.feature_map_to_dict(a))))
    assert [f.id for f in d.features] == [f.id for f in a.features]


# --------------------------------------------------------------------------- #
# the CLI block and the sorting helper
# --------------------------------------------------------------------------- #
def test_cli_calibrate_images_then_calibrate_fit(tmp_path, capsys):
    from ajslice.cli import main
    from ajslice.calib_images.design import _with_sheet, feature_map_to_dict
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    shutil.copy(IMG_DIR / "SYNTH_lines_1p75um.png", imgs / "SYNTH_lines_1p75um.png")
    _, fm, tr = synth.FIXTURES["SYNTH_lines_1p75um.png"]()
    _with_sheet(fm)
    (tmp_path / "fm.json").write_text(json.dumps(feature_map_to_dict(fm)), encoding="utf-8")
    spec = {"SYNTH_lines_1p75um.png": {"view": "top", "scale": {"pitch": {"features": ["L1", "L2", "L3"],
                                                                           "pitch_um": 250}}}}
    (tmp_path / "anchors.json").write_text(json.dumps(spec), encoding="utf-8")
    # the image folder is raw data: refused as the output
    assert main(["calibrate-images", str(imgs), "--coupon", str(tmp_path / "fm.json"), "--out", str(imgs / "x")]) == 2
    rc = main(["calibrate-images", str(imgs), "--coupon", str(tmp_path / "fm.json"), "--anchors",
               str(tmp_path / "anchors.json"), "--bar-um", "250", "--out", str(tmp_path / "out")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "calibrate-fit" in out and (tmp_path / "out" / "measurements.csv").is_file()
    assert (tmp_path / "out" / "overlays" / "SYNTH_lines_1p75um_overlay.png").is_file()
    prov = json.loads((tmp_path / "out" / "provenance.json").read_text(encoding="utf-8"))
    assert prov["images"][0]["sha256"] == hashlib.sha256((imgs / "SYNTH_lines_1p75um.png").read_bytes()).hexdigest()
    assert prov["images"][0]["scale"]["source"] == "pitch"
    assert main(["calibrate-fit", str(tmp_path / "out" / "measurements.csv")]) == 0
    fitted = capsys.readouterr().out
    assert "printed line width (single lines): 5" in fitted                  # ≈ 58 µm, the mean of 54 / 58 / 62
    assert main(["calibrate-images", str(imgs), "--coupon", str(tmp_path / "fm.json"), "--out",
                 str(tmp_path / "out")]) == 2                                   # exists → needs --overwrite


def test_classify_synthetic_views():
    img, fm, _ = _fixture("SYNTH_heightmap_pad10.png")
    assert ci.classify_image(img).view == "height_map"
    img, fm, _ = _fixture("SYNTH_lines_1p75um.png")
    c = ci.classify_image(img)
    assert c.view == "top" and "L" in c.rows and c.scale_bar_px is not None
    img, fm, _ = _fixture("SYNTH_side_pillars.png")
    assert ci.classify_image(img).view == "side"
    rows = ci.mapping_rows([c])
    assert rows[0]["file"] == img.name or rows[0]["view"] == "top"


def test_no_real_data_paths_in_this_test_file():
    text = Path(__file__).read_text(encoding="utf-8")
    assert ("/mnt/" + "user-data") not in text and ("battery-" + "printing") not in text
