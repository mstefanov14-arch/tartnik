"""
v1.2 item 7 (builder D): calibration from ONE whole-coupon Keyence colour-map image.

SYNTHETIC images only (`calib_images.synth.whole_coupon_image`: the 300-LFP coupon layout drawn with KNOWN printed
widths / heights, coloured with the bar over a grey optical layer, blur, noise, a small rotation, an optional mirror,
rendered at 3, 5 and 8 µm/px).  No test reads any real image or anything outside the repository.  Function tests
first; the whole-image runs are cached per (µm/px, mirror, rotation) so each is rendered and measured once.
"""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ajslice import calib_images as ci
from ajslice.calib_images import synth
from ajslice.calib_images.heightdata import height_map_from_grid, read_height_grid
from ajslice.calib_images.layout import register_layout
from ajslice.model import ProcessProfile

_PROFILE = None
_RENDER: dict = {}
_RUN: dict = {}


def _profile():
    global _PROFILE
    if _PROFILE is None:
        _PROFILE = ProcessProfile.from_nozzle("300-LFP")
    return _PROFILE


def _render(um, mirror=False, rot=3.0):
    k = (um, mirror, rot)
    if k not in _RENDER:
        _RENDER[k] = synth.whole_coupon_image(_profile(), um_per_px=um, rotation_deg=rot, mirror=mirror)
    return _RENDER[k]


def _png(tmp_path_factory, um, mirror=False, rot=3.0) -> Path:
    from PIL import Image as PILImage
    px, _, _ = _render(um, mirror, rot)
    d = tmp_path_factory.mktemp("raw")
    p = d / f"WHOLE_{um:g}_{int(mirror)}_{rot:g}.png"
    PILImage.fromarray(px).save(p)
    return p


def _run(tmp_path_factory, um, mirror=False, rot=3.0, *, z=True, data=None):
    k = (um, mirror, rot, z, data)
    if k not in _RUN:
        _, _, tr = _render(um, mirror, rot)
        p = _png(tmp_path_factory, um, mirror, rot)
        out = tmp_path_factory.mktemp("proc")
        _RUN[k] = ci.calibrate_one_image(p, _profile(), z_range_um=tr["z_range_um"] if z else None,
                                         height_data=data, out_dir=out)
        _RUN[k]["_out"] = out
        _RUN[k]["_raw"] = p
    return _RUN[k]


def _val(res, fid, kind):
    for m in res["measurements"]:
        if m.feature_id == fid and m.measure == kind:
            return m
    return None


# --------------------------------------------------------------------------- #
# the synthetic renderer (its own properties)
# --------------------------------------------------------------------------- #
def test_renderer_draws_the_layout_with_known_values():
    px, fm, tr = _render(5.0, False, 3.0)
    assert px.dtype == np.uint8 and px.shape[:2] == tuple(tr["shape"])
    assert tr["widths_um"]["L2"] == 60.0 and tr["heights_um"]["W100"] == pytest.approx(180.0)
    assert tr["z_range_um"] == [0.0, 340.0]
    x0, y0, x1, y1 = tr["colorbar_box"]
    assert (y1 - y0) >= 80 and (x1 - x0) >= 6                      # a bar the reader can find
    z = tr["z_um"]
    assert z.shape == (tr["map_box"][3] - tr["map_box"][1] + 1, tr["map_box"][2] - tr["map_box"][0] + 1)
    assert float(np.nanmax(z)) == pytest.approx(320.0 + 17.0, abs=8.0)      # the tallest pillar on the tilt
    # the opening is the design spacing minus the printed line
    f = fm.get("G60")
    assert tr["openings_um"]["G60"] == pytest.approx(1000 * math.dist(f.paths_mm[0][0], f.paths_mm[1][0]) - 60.0)


def test_renderer_mirror_flips_the_map_only():
    a = _render(8.0, False, 0.0)[0]
    b = _render(8.0, True, 0.0)[0]
    tr = _render(8.0, False, 0.0)[2]
    x0, y0, x1, y1 = tr["map_box"]
    assert np.array_equal(a[:, :x0], b[:, :x0])                      # the frame and the bar are not mirrored
    ma, mb = a[y0:y1 + 1, x0:x1 + 1].astype(int), b[y0:y1 + 1, x0:x1 + 1].astype(int)
    assert float(np.abs(ma - mb).mean()) > 2.0                       # the map content differs ...
    # ... and the layout is mirrored about the map's vertical axis: the coupon's dark mass sits on the other side
    da, db = ma.max(axis=2) < 90, mb.max(axis=2) < 90
    cxa, cxb = np.nonzero(da)[1].mean(), np.nonzero(db)[1].mean()
    assert abs((cxa + cxb) / 2.0 - ma.shape[1] / 2.0) < 0.06 * ma.shape[1] and abs(cxa - cxb) > 5


# --------------------------------------------------------------------------- #
# registration of the whole coupon from its own layout: rotation, mirror, scale
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("um,mirror,rot", [(5.0, False, -4.0), (5.0, True, 4.0), (8.0, False, 3.0), (8.0, True, -5.0),
                                           (3.0, False, 4.0), (3.0, True, -6.0)])
def test_layout_registration_rotation_mirror_scale(um, mirror, rot):
    px, fm, tr = _render(um, mirror, rot)
    opt = ci.image_from_array(np.repeat(px.max(axis=2)[..., None], 3, axis=2))
    fit = register_layout(opt, fm)
    assert fit.registration is not None and fit.n_matched >= 14
    assert fit.mirrored is mirror
    assert fit.registration.um_per_px == pytest.approx(um, rel=0.01)
    assert fit.registration.rotation_deg == pytest.approx(rot, abs=0.5)
    assert fit.n_matched - fit.runner_up >= 3 and not fit.ambiguous
    assert fit.scale.source == "layout"


def test_layout_registration_with_a_given_scale_stays_near_it():
    px, fm, tr = _render(5.0, False, -4.0)
    opt = ci.image_from_array(np.repeat(px.max(axis=2)[..., None], 3, axis=2))
    fit = register_layout(opt, fm, um_per_px=5.1)                     # 2 % off: the fit corrects within its ±6 %
    assert fit.registration.um_per_px == pytest.approx(5.0, rel=0.01)


def test_layout_registration_refuses_an_empty_image():
    blank = ci.image_from_array(np.full((600, 800, 3), 160, np.uint8))
    fit = register_layout(blank, ci.coupon_map(_profile()))
    assert fit.registration is None and fit.notes


# --------------------------------------------------------------------------- #
# the whole pipeline: widths, heights, confidences
# --------------------------------------------------------------------------- #
def _check_values(res, tr, *, w_tol=0.05, h_tol=0.10, min_widths=14, min_heights=14):
    n_w = n_h = 0
    for m in res["measurements"]:
        if not m.is_accepted or m.value is None or isinstance(m.value, bool):
            continue
        t = None
        if m.measure == "width":
            t, tol = tr["widths_um"].get(m.feature_id), w_tol
            n_w += t is not None
        elif m.measure == "opening":
            t, tol = tr["openings_um"].get(m.feature_id), w_tol * 1.5
        elif m.measure in ("footprint", "pad_diameter"):
            t, tol = tr["diameters_um"].get(m.feature_id), w_tol
        elif m.measure in ("height", "thickness") and m.feature_id[0] in "WPDA":
            t, tol = tr["heights_um"].get(m.feature_id), h_tol
            n_h += t is not None
        if t is not None and tol:
            assert abs(m.value / t - 1.0) <= tol, f"{m.feature_id} {m.measure}: {m.value} vs drawn {t} ({m.confidence})"
    assert n_w >= min_widths, f"only {n_w} accepted widths"
    assert n_h >= min_heights, f"only {n_h} accepted heights"


def test_whole_image_5um_widths_heights_and_scale(tmp_path_factory):
    res = _run(tmp_path_factory, 5.0, False, 3.0)
    tr = _render(5.0, False, 3.0)[2]
    assert res["scale_source"] == "layout" and res["scale"].um_per_px == pytest.approx(5.0, rel=0.01)
    assert res["rotation_deg"] == pytest.approx(3.0, abs=0.5) and res["mirrored"] is False
    _check_values(res, tr)
    # the widths asked for in the brief are really there: lines, walls, a comb line, a pad and a pillar footprint
    for fid, kind in (("L2", "width"), ("W50", "width"), ("G60", "width"), ("G60", "opening"), ("D8", "pad_diameter"),
                      ("P100", "footprint"), ("W100", "height"), ("P200", "height"), ("D16", "thickness")):
        m = _val(res, fid, kind)
        assert m is not None and m.value is not None and m.is_accepted, (fid, kind)
    assert res["heights_from"].startswith("colour bar 0–340")
    assert res["csv"] and Path(res["csv"]).is_file()
    assert not any(n for n in res["notes"] if "ambiguous" in n or "not decisive" in n)


@pytest.mark.slow
def test_whole_image_3um_mirrored_widths_heights(tmp_path_factory):
    res = _run(tmp_path_factory, 3.0, True, -6.0)
    tr = _render(3.0, True, -6.0)[2]
    assert res["mirrored"] is True and res["scale"].um_per_px == pytest.approx(3.0, rel=0.01)
    assert res["rotation_deg"] == pytest.approx(-6.0, abs=0.5)
    _check_values(res, tr)
    assert any("MIRROR" in n for n in res["notes"])
    # a gap pair is open at 3 µm/px, with a confident opening
    assert _val(res, "G45", "open").value is True and _val(res, "G45", "open").is_accepted


def test_whole_image_8um_narrow_gaps_are_low_confidence_not_wrong(tmp_path_factory):
    res = _run(tmp_path_factory, 8.0, False, 3.0)
    tr = _render(8.0, False, 3.0)[2]
    g30 = _val(res, "G30", "opening")
    assert g30 is not None and not g30.is_accepted                    # 26 µm = 3 px: low confidence ...
    if g30.value is not None:                                         # ... and its number is shown, not hidden
        assert g30.confidence < 0.5
    rows = {(r["feature_id"], r["measure"]): r for r in res["rows"]}
    # nothing accepted is wrong: every accepted opening / width is within 10 % at 8 µm/px
    for m in res["measurements"]:
        if m.is_accepted and m.value is not None and m.measure in ("opening", "width") and m.feature_id in tr["openings_um"]:
            t = tr["openings_um"][m.feature_id] if m.measure == "opening" else tr["widths_um"][m.feature_id]
            assert abs(m.value / t - 1) <= 0.10, (m.feature_id, m.measure, m.value, t)
    low = {(r["feature_id"], r["measure"]) for r in res["low_confidence"]}
    assert ("G30", "opening") in low                                  # listed for an optional zoom image
    assert all(r["zoom"] for r in res["low_confidence"])


def test_a_given_scale_is_kept_and_cross_checked_against_the_layout(tmp_path_factory):
    tr = _render(8.0, False, 3.0)[2]
    p = _png(tmp_path_factory, 8.0, False, 3.0)
    res = ci.calibrate_one_image(p, _profile(), z_range_um=tr["z_range_um"], um_per_px=8.32)     # 4 % too big
    assert res["scale_source"] == "given" and res["scale"].um_per_px == pytest.approx(8.32)
    cross = [n for n in res["notes"] if n.startswith("scale cross-check")]
    assert cross and "+4." in cross[0] and "more than 3 % apart" in cross[0]
    w = _val(res, "W50", "width")                                      # measured at the GIVEN scale: ~4 % wide
    free = ci.calibrate_one_image(p, _profile(), z_range_um=tr["z_range_um"])                   # the layout's own scale
    w0 = _val(free, "W50", "width")
    # (parent, v1.2: the given scale must be the one used — the same wall reads 4 % wider than at the layout scale;
    #  compared with itself so the optical half-depth halo bias of this wall, ≈ +7 % at 8 µm/px, cancels)
    assert w.value is not None and w0.value is not None
    assert w.value / w0.value == pytest.approx(8.32 / free["scale"].um_per_px, rel=0.01)


def test_without_a_z_range_heights_need_the_bar(tmp_path_factory):
    res = _run(tmp_path_factory, 5.0, False, 3.0, z=False)
    hs = [m for m in res["measurements"] if m.measure in ("height", "thickness")]
    assert hs and all(m.value is None and m.confidence == 0.0 for m in hs)
    assert all("needs the colour bar's range" in " ".join(m.notes) for m in hs)
    assert not any(m.measure == "stands" for m in res["measurements"])
    assert res["heights_from"] is None
    assert any("needs the colour bar's range" in n for n in res["notes"])
    # widths are still measured: the optical layer does not need the bar
    assert _val(res, "W50", "width").is_accepted
    # and the table says so in words, not as a number
    tags = {r["tag"] for r in res["table"] if r["measure"] in ("height", "thickness")}
    assert tags == {"needs the colour bar's range"}
    # no height reaches the sheet's `measured` column
    for r in res["rows"]:
        if r["measure"] in ("height", "thickness") and r["group"] in ("wall", "pillar", "pad", "pitch"):
            assert r["measured"] == ""


def test_the_raw_image_is_never_modified(tmp_path_factory):
    import hashlib
    res = _run(tmp_path_factory, 5.0, False, 3.0)
    raw = res["_raw"]
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == res["image"].sha256
    assert Path(res["_out"]).resolve() != raw.parent.resolve()
    prov = json.loads(Path(res["provenance"]).read_text(encoding="utf-8"))
    assert prov["image"]["sha256"] == res["image"].sha256 and prov["scale"]["source"] == "layout"


def test_out_dir_inside_the_image_folder_is_refused(tmp_path_factory):
    p = _png(tmp_path_factory, 8.0, False, 3.0)
    with pytest.raises(ValueError, match="inside the image"):
        ci.calibrate_one_image(p, _profile(), z_range_um=(0, 340), out_dir=p.parent / "proc")


# --------------------------------------------------------------------------- #
# height data (a Keyence export replaces the colours)
# --------------------------------------------------------------------------- #
def test_read_height_grid_csv_with_header_and_blanks(tmp_path):
    z = np.arange(12 * 16, dtype=float).reshape(12, 16) / 10.0
    p = tmp_path / "h.csv"
    synth.write_height_csv(p, z, header_lines=3)
    text = p.read_text().replace("0.500", "").replace("1.100", "-", 1)    # blank / dash cells → invalid, not 0
    p.write_text(text)
    g, info = read_height_grid(p)
    assert g.shape == (12, 16) and info["rows"] == 12 and info["cols"] == 16
    assert info["n_invalid"] == 2 and np.isnan(g[0, 5]) and g[0, 4] == pytest.approx(0.4)
    assert "µm" in info["unit_note"] and info["header"]


def test_read_height_grid_semicolon_decimal_comma_and_units(tmp_path):
    z = np.linspace(0, 5, 10 * 10).reshape(10, 10)
    p = tmp_path / "h.csv"
    p.write_text("Height data;unit mm\n" + "\n".join(";".join(f"{v:.4f}".replace(".", ",") for v in r) for r in z))
    g, info = read_height_grid(p)
    assert g.shape == (10, 10) and info["unit_scale_to_um"] == 1e3 and g[0, 1] == pytest.approx(z[0, 1], abs=1e-4)


def test_read_height_grid_xlsx(tmp_path):
    import openpyxl
    z = np.random.default_rng(1).normal(10, 2, (14, 20))
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Keyence export", "unit", "µm"])
    for r in z:
        ws.append([float(v) for v in r])
    p = tmp_path / "h.xlsx"
    wb.save(p)
    g, info = read_height_grid(p)
    assert g.shape == (14, 20) and np.allclose(g, z)


def test_read_height_grid_rejects_text(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b,c\nhello,world,x\n")
    with pytest.raises(ValueError, match="no grid"):
        read_height_grid(p)


def test_height_map_from_grid_same_size_and_resampled_and_mismatch():
    box = (100, 50, 179, 109)                                           # 80 × 60 px
    g = np.tile(np.linspace(0, 8, 80), (60, 1))
    info = {"file": "h.csv", "unit_scale_to_um": 1.0, "unit_note": "µm"}
    hm = height_map_from_grid(g, info, box, 5.0)
    assert hm.z_um.shape == (60, 80) and np.allclose(hm.z_um, g, atol=1e-5)
    assert "one sample per pixel" in hm.notes[0] and "pitch 5 µm" in hm.notes[0]
    half = g[::2, ::2]                                                  # 40 × 30 samples: pitch 10 µm
    hm2 = height_map_from_grid(half, info, box, 5.0)
    assert hm2.z_um.shape == (60, 80) and "resampled" in hm2.notes[0] and "pitch 10 µm" in hm2.notes[0]
    assert abs(float(np.nanmean(hm2.z_um)) - float(g.mean())) < 0.2
    with pytest.raises(ValueError, match="not the same field of view"):
        height_map_from_grid(g[:, :50], info, box, 5.0)
    hm3 = height_map_from_grid(g, info, box, 5.0, flip_x=True)
    assert np.allclose(hm3.z_um, g[:, ::-1], atol=1e-5)


def test_whole_image_with_height_data_is_within_3_percent(tmp_path_factory):
    um = 5.0
    tr = _render(um, False, 3.0)[2]
    d = tmp_path_factory.mktemp("export")
    csvp = d / "keyence_height.csv"
    synth.write_height_csv(csvp, tr["z_um"], header_lines=2)
    res = _run(tmp_path_factory, um, False, 3.0, z=False, data=str(csvp))
    assert res["heights_from"].startswith("height data keyence_height.csv")
    assert any("one sample per pixel" in n for n in res["notes"])
    n = 0
    for m in res["measurements"]:
        if m.measure in ("height", "thickness") and m.value is not None and m.is_accepted:
            t = tr["heights_um"].get(m.feature_id)
            if t is not None and t >= 5.0:
                assert abs(m.value / t - 1) <= 0.03, (m.feature_id, m.measure, m.value, t)
                n += 1
    assert n >= 14, n
    # the thin features the colours cannot separate from the substrate are readable from the export
    q = _val(res, "Q40x4", "thickness")
    assert q is not None and q.value is not None and abs(q.value / 6.0 - 1) <= 0.05


# --------------------------------------------------------------------------- #
# the sheet is the same one calibrate-fit reads
# --------------------------------------------------------------------------- #
def test_measurements_csv_is_accepted_by_calibrate_fit(tmp_path_factory, tmp_path):
    from ajslice.cli import main
    res = _run(tmp_path_factory, 5.0, False, 3.0)
    rows = list(csv.DictReader(io.StringIO(Path(res["csv"]).read_text(encoding="utf-8"))))
    assert rows and {"feature_id", "group", "measure", "measured", "confidence", "source_image"} <= set(rows[0])
    out = tmp_path / "preset.json"
    rc = main(["calibrate-fit", res["csv"], "--base", "300", "--id", "300-ONE-IMG", "--out", str(out)])
    assert rc == 0
    tab = json.loads(out.read_text(encoding="utf-8"))["presets"]
    e = tab["300-ONE-IMG"]
    assert e["line_width_um"] == pytest.approx(60.0, rel=0.06)
    assert e["layer_height_um"] == pytest.approx(1.6, rel=0.10)          # pillar height per drop (drawn 1.6 µm)
    # the clearance comes from the gap pairs' `open` rows, which a whole-coupon image does fill in
    assert any(r["measure"] == "open" and r["measured"] == "yes" for r in rows)


def test_cli_one_image(tmp_path_factory, tmp_path, capsys):
    from ajslice.cli import main
    p = _png(tmp_path_factory, 8.0, False, 3.0)
    out = tmp_path / "proc"
    rc = main(["calibrate-images", "--one", str(p), "--z-range", "0,340", "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0 and (out / "measurements.csv").is_file() and (out / "overlays").is_dir()
    assert "µm/px (layout)" in text and "low-confidence" in text and "calibrate-fit" in text


def test_cli_one_image_needs_the_range(tmp_path_factory, tmp_path):
    from ajslice.cli import CliError, main
    p = _png(tmp_path_factory, 8.0, False, 3.0)
    def bad(argv):
        try:
            return main(argv) != 0
        except (CliError, SystemExit):
            return True
    assert bad(["calibrate-images", "--one", str(p), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "measurements.csv").exists()
    assert bad(["calibrate-images", "--one", str(p), "--z-range", "5,1", "--out", str(tmp_path / "o")])


def test_overlay_is_a_png_with_boxes(tmp_path_factory):
    res = _run(tmp_path_factory, 5.0, False, 3.0)
    png = res["overlay_png"]
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and 0 < res["overlay_k"] <= 1.0
    boxes = [r["box"] for r in res["table"] if r["box"] is not None]
    assert len(boxes) >= 25


def test_stands_is_derived_from_heights_and_marked(tmp_path_factory):
    res = _run(tmp_path_factory, 5.0, False, 3.0)
    s = _val(res, "A60", "stands")
    assert s is not None and s.value is True and "[ASSUMED]" in s.method
    assert any("VERIFY" in n for n in s.notes)


# --------------------------------------------------------------------------- #
# the GUI flow (offscreen Qt): load → colour bar range → measure → table → use these values
# --------------------------------------------------------------------------- #
pytest.importorskip("PySide6")
from .test_gui_app import pump, qapp, win  # noqa: E402,F401  (the offscreen window fixture)

#: work-package (2026-11-14; brief work-package, T-d, maintainer "Keep the plan" recorded date): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


def test_gui_one_image_flow(win, tmp_path):
    from PIL import Image as PILImage
    from PySide6.QtCore import Qt
    sh = win.open_calib_images()
    sh.set_design("auto")
    assert sh.mode.current() == "one" and sh.one_box.isVisibleTo(sh) and not sh.adv_box.isVisibleTo(sh)
    assert not sh.b_write.isVisibleTo(sh)                         # the v1.1 footer belongs to Advanced
    px, fm, tr = synth.whole_coupon_image(None, um_per_px=8.0, rotation_deg=-3.0, fm=sh.fm, seed=11)
    raw = tmp_path / "raw"
    raw.mkdir()
    PILImage.fromarray(px).save(raw / "coupon_whole.png")
    assert sh.one_load_image(raw / "coupon_whole.png") and "coupon_whole.png" in sh.one_name.text()
    # no range yet: Measure says what is missing and measures nothing
    sh.one_measure_now(wait=True)
    assert sh.one_result is None and "colour bar" in sh.one_error and sh.one_table.rowCount() == 0
    sh.one_set_range(tr["z_range_um"][0], tr["z_range_um"][1])
    sh.one_measure_now(wait=True)
    pump(0.05)
    res = sh.one_result
    assert res is not None and res["scale"].um_per_px == pytest.approx(8.0, rel=0.02)
    assert sh.one_table.rowCount() == len(res["measurements"]) >= 80
    # the table: a thumbnail, a value with its unit, a confidence with its word
    texts = {sh.one_table.item(r, 2).text() + "/" + sh.one_table.item(r, 3).text().split(" — ")[0]: r
             for r in range(sh.one_table.rowCount())}
    r = texts["W100/height"]
    assert "µm" in sh.one_table.item(r, 4).text() and "use" in sh.one_table.item(r, 5).text()
    assert not sh.one_table.item(r, 1).icon().isNull()
    assert sh.one_table.item(r, 0).checkState() == Qt.CheckState.Checked
    assert "scale" in sh.one_status.text().lower() and "layout" in sh.one_status.text()
    # untick one value: it is left out of the sheet
    sh.one_table.item(r, 0).setCheckState(Qt.CheckState.Unchecked)
    wall = next(m for m in res["measurements"] if (m.feature_id, m.measure) == ("W100", "height"))
    assert wall.accepted is False
    assert sh.one_use.isEnabled()
    # Use these values → the sheet is written (never into the image folder) and the existing fit runs
    assert sh.one_use_values(raw / "sub") is None and "inside the image" in sh.one_banner._text.text()
    assert not (raw / "sub").exists()
    out = tmp_path / "processed"
    got = sh.one_use_values(out)
    assert got is not None and (out / "measurements.csv").is_file() and (out / "overlays").is_dir()
    rows = list(csv.DictReader(io.StringIO((out / "measurements.csv").read_text(encoding="utf-8"))))
    by = {(x["feature_id"], x["measure"]): x for x in rows}
    assert by[("W100", "height")]["measured"] == "" and by[("W50", "height")]["measured"] != ""
    assert sh.one_open_fit.isVisibleTo(sh) and sh.one_fit_lines.count() >= 3
    assert sh.written is not None                                    # the same hand-off as the Advanced page
    assert not any(p.suffix == ".csv" for p in raw.rglob("*"))       # nothing written beside the raw image
    # Advanced stays reachable and unchanged
    sh.set_mode("advanced")
    assert sh.adv_box.isVisibleTo(sh) and not sh.one_box.isVisibleTo(sh) and sh.b_write.isVisibleTo(sh)
    assert sh.mode.current() == "advanced"
