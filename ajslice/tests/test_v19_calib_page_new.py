"""
1.9: the calibration page's new inputs and the Compare print page, in the app (offscreen).

* A tilt view in the several-images flow, from a picks file: the projection (tilt, scale, grid rms) and one row per
  column, the values in the review and in the sheet with source "tilt", the solved grid on the image; a picks file
  written for another image name is used once its rows are chosen; from three base anchors placed by clicking, the
  bases and tips are found on the image and left unticked; Cancel drops a run.
* A height export on its own: with a pitch in its header it loads with its own scale and is measured (source
  "native"); without one it waits for the pitch typed (nothing is measured), in both flows.
* Compare print: a top view with one feature left out lists it as missing, the ambiguity first; the results are saved,
  never into the image's folder; two clicks on a scale bar give the scale it is checked against; opened from the
  menu with the plan on screen, nothing is sliced or generated again.
* Every new label and tooltip follows the app's text rules (`test_v13_ui_text`) and shows no command line.

SYNTHETIC images and exports made in the tests (the tilt camera and columns of `test_v19_tilt_projection`, the top
views of `test_v19_overlay`, the height grids of `test_v19_native_heights`).  One test reads a real print image, only
when `AJSLICE_PRINT_EVIDENCE` names the evidence folder (skipped otherwise): the overview's two copies register.
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402

from .test_gui_app import pump, qapp, win  # noqa: E402,F401  (the offscreen application and window fixtures)

#: one window for this module, reset between tests (test_gui_app.win)
SHARED_WINDOW = True
PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]


# --------------------------------------------------------------------------- #
# hosts and synthetic inputs
# --------------------------------------------------------------------------- #
@pytest.fixture
def host(qapp):
    """A 1600 × 1000 host with the app's worker; closed afterwards."""
    from PySide6.QtWidgets import QWidget
    from ajslice.gui.tasks import Background
    h = QWidget()
    h.resize(1600, 1000)
    h.show()
    bg = Background(h)
    h.bg = bg
    yield h
    bg.wait_idle(120)
    bg.shutdown()
    h.close()
    h.deleteLater()
    pump(0.05)


def _calib(host):
    from ajslice.gui.calib_page import CalibImagesSheet
    sh = CalibImagesSheet(host, bg=host.bg, toast=lambda *a, **k: None, ask=lambda *a, **k: "cancel")
    sh.open_sheet()
    pump(0.02)
    return sh


def _idle(sh, timeout_s=120.0):
    assert sh.bg.wait_idle(timeout_s)
    pump(0.05)


def _tilt_files(tmp_path, image_name="SYNTH_tilt.png", picks_image=""):
    """The tilt scene of test_v19_tilt_projection (12 columns, β 61.5°), saved as an image, and its picks file."""
    from PIL import Image as PILImage
    from .test_v19_tilt_projection import _COLS, _scene
    fm, _M, _t, px, truth = _scene()
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    p = raw / image_name
    PILImage.fromarray(px).save(p)
    picks = tmp_path / "SYNTH_picks.csv"
    rows = ["image,feature_id,base_x,base_y,tip_x,tip_y"]
    rows += [f"{picks_image},{fid},{b[0]:.2f},{b[1]:.2f},{tp[0]:.2f},{tp[1]:.2f}" for fid, (b, tp) in truth.items()]
    picks.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return fm, p, picks, truth, _COLS


def _export(tmp_path, preset, *, header=True):
    """A height export of the coupon's pillar and wall ladders at 5 µm per sample (synthetic), with its pitch in the
    header or without one."""
    from ajslice.calib_images import synth
    from .test_v19_native_heights import _ladders, _write
    prof, fm = _ladders(preset)
    _, _, tr = synth.whole_coupon_image(prof, um_per_px=5.0, fm=fm)
    d = tmp_path / "raw_export"
    d.mkdir(exist_ok=True)
    head = '"XY calibration","5000","nm"\n"Unit","nm"\n' if header else '"Unit","nm"\n'
    p = _write(d / ("SYNTH_height_export.csv" if header else "SYNTH_no_pitch.csv"), head, tr["z_um"] * 1000.0)
    return fm, p, tr


def _sheet_rows(path) -> list:
    return list(csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8"))))


# --------------------------------------------------------------------------- #
# a tilt view
# --------------------------------------------------------------------------- #
def test_a_tilt_view_from_picks_gives_the_projection_the_table_and_the_sheet(host, tmp_path):
    from ajslice.gui import calib_page as CP
    fm, p, picks, truth, cols = _tilt_files(tmp_path)
    sh = _calib(host)
    sh.set_design("synthetic", fm=fm, label_text="SYNTHETIC grid of columns")
    sh.add_images([p])
    e = sh.entry(p.name)
    sh.assign(e, view="tilt")
    sh.select(e)
    assert sh.mode.current() == "advanced" and e.view == "tilt"
    assert sh.sec_tilt.isVisibleTo(sh) and sh.sec_anchor.isVisibleTo(sh) and not sh.sec_scale.isVisibleTo(sh)
    assert sh.anchor_pt.findData("C0R0:base") >= 0                   # anchors on a tilt view are the bases
    assert sh.tilt_set_picks(e, picks)
    assert sh.picks_line.text().startswith("SYNTH_picks.csv: 12 bases for this image, 12 with a tip")
    assert not sh.rows_for_row.isVisibleTo(sh)                       # the file names no image: its rows are this one's
    # Measure: in the background, with Cancel offered while it runs
    sh.measure(e)
    assert id(e) in sh._busy and sh.b_cancel_measure.isVisibleTo(sh)
    _idle(sh)
    assert e.error is None and e.result is not None and e.result.tilt is not None
    pr = e.result.tilt.projection
    assert abs(pr.beta_deg - 61.5) < 0.3 and pr.n_points == 12
    assert not sh.b_cancel_measure.isVisibleTo(sh)
    # the result: the tilt (°, ±), the scale, the grid rms, and a row per column
    assert sh.tilt_box.isVisibleTo(sh)
    line = sh.tilt_line.text()
    assert line.startswith(f"Tilt {pr.beta_deg:.1f}° ± ") and "µm/px" in line and "grid rms" in line, line
    assert "orthographic" in sh.tilt_line.toolTip().lower()
    heads = [sh.tilt_table.horizontalHeaderItem(i).text() for i in range(sh.tilt_table.columnCount())]
    assert heads == list(CP.TILT_COLS)
    assert sh.tilt_table.rowCount() == 12
    for r in range(12):
        col = sh.tilt_table.item(r, 2).text()
        th, h = cols[col]
        rise = float(sh.tilt_table.item(r, 3).text().split()[0])
        lean = float(sh.tilt_table.item(r, 4).text().rstrip("°"))
        assert abs(rise / h - 1) < 0.03 and abs(lean - th) < 1.5, (col, rise, lean)
        assert "µm" in sh.tilt_table.item(r, 5).text() and "°" in sh.tilt_table.item(r, 5).text()
        assert sh.tilt_table.item(r, 6).text() == "picked" and sh.tilt_table.item(r, 8).text() == "tilt view"
        assert sh.tilt_table.item(r, 0).checkState() == Qt.CheckState.Checked
    # the solved grid on the image (a ring per design base), the columns' base → tip lines
    assert any(ov.circles for ov in sh.canvas.overlays) and any(ov.lines for ov in sh.canvas.overlays)
    # the review: every value with source "tilt"
    srcs = {sh.table.item(i, 8).text() for i in range(sh.table.rowCount())}
    assert srcs == {"tilt view"} and sh.table.rowCount() == 24
    # untick a column in the tilt table: its rise and lean leave the sheet
    fid = sh.tilt_table.item(0, 1).text()
    sh.tilt_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    assert all(m.accepted is False for m in e.result.measurements if m.feature_id == fid)
    out = tmp_path / "proc"
    res = sh.write_to(out)
    assert res is not None and Path(res["tilt_features"]).is_file() and Path(res["tilt_projection"]).is_file()
    rows = _sheet_rows(res["csv"])
    assert {r["source"] for r in rows if r["measured"]} == {"tilt"}
    by = {(r["feature_id"], r["measure"]): r for r in rows}
    assert by[(fid, "height")]["measured"] == "" and by[("C0R0" if fid != "C0R0" else "C1R0", "height")]["measured"]
    prov = json.loads(Path(res["provenance"]).read_text(encoding="utf-8"))
    img = prov["images"][0]
    assert img["spec"]["picks"] == str(picks) and img["tilt"]["projection"]["n_points"] == 12
    assert len(_sheet_rows(res["tilt_features"])) == 12
    assert "solved from 12 bases" in sh.result_line._text.text()
    # the state is the image's: another image, then back — the picks file and the result are still there
    other = p.with_name("SYNTH_tilt_b.png")
    other.write_bytes(p.read_bytes())
    sh.add_images([other])
    e2 = sh.entry(other.name)
    sh.assign(e2, view="tilt")
    sh.select(e2)
    assert sh.picks_line.text().startswith("No picks file") and not sh.tilt_box.isVisibleTo(sh)
    sh.select(e)
    assert sh.picks_line.text().startswith("SYNTH_picks.csv") and sh.tilt_table.rowCount() == 12


def test_picks_for_another_image_name_and_three_anchors_with_detection(host, tmp_path):
    fm, p, picks, truth, cols = _tilt_files(tmp_path, picks_image="7_front_half.jpg")
    sh = _calib(host)
    sh.set_design("synthetic", fm=fm, label_text="SYNTHETIC grid of columns")
    sh.add_images([p])
    e = sh.entry(p.name)
    sh.assign(e, view="tilt")
    sh.select(e)
    sh.tilt_set_picks(e, picks)
    # the file names another image: nothing is used until its rows are chosen
    assert "no rows name this image" in sh.picks_line.text() and sh.rows_for_row.isVisibleTo(sh)
    assert [sh.rows_for.itemText(i) for i in range(sh.rows_for.count())][1:] == ["7_front_half.jpg"]
    sh.tilt_set_rows_for(e, "7_front_half.jpg")
    assert sh.picks_line.text().endswith("12 bases for this image, 12 with a tip")
    assert sh.rows_for.currentData() == "7_front_half.jpg"
    # three bases placed with the page's anchor clicks, no picks: the points are found on the image, unticked
    sh.tilt_set_picks(e, None)
    for fid in ("C0R0", "C3R0", "C0R2"):
        sh.anchor_pt.setCurrentIndex(sh.anchor_pt.findData(f"{fid}:base"))
        sh.b_anchor.setChecked(True)
        sh._canvas_clicked(*truth[fid][0])
    assert [a["design"] for a in e.anchors] == ["C0R0:base", "C3R0:base", "C0R2:base"]
    sh.measure(e, wait=True)
    pump(0.05)
    assert e.error is None and e.result.tilt is not None, e.error
    assert abs(e.result.tilt.projection.beta_deg - 61.5) < 0.5
    assert sh.tilt_table.rowCount() == 12
    for r in range(12):
        assert sh.tilt_table.item(r, 6).text() == "found on the image"
        assert sh.tilt_table.item(r, 0).checkState() == Qt.CheckState.Unchecked      # review-only until ticked
        assert float(sh.tilt_table.item(r, 7).text()) < 0.5
    assert all(not m.is_accepted for m in e.result.measurements)
    # ticked in the tilt table: into the sheet
    sh.tilt_table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    fid = sh.tilt_table.item(0, 1).text()
    assert all(m.is_accepted for m in e.result.measurements if m.feature_id == fid and m.measure in ("height", "lean"))
    # Cancel: the run is dropped, the entry says so and keeps no result
    sh.measure(e)
    assert sh.b_cancel_measure.isVisibleTo(sh)
    sh.cancel_measure(e)
    assert e.result is None and e.error.startswith("Cancelled") and not sh.b_cancel_measure.isVisibleTo(sh)
    _idle(sh)
    assert e.result is None


# --------------------------------------------------------------------------- #
# a height export on its own
# --------------------------------------------------------------------------- #
def test_a_height_export_with_its_pitch_loads_with_its_own_scale_and_is_measured(host, tmp_path):
    from ajslice.gui import calib_extra as CX
    fm, p, tr = _export(tmp_path, "300-LFP")
    sh = _calib(host)
    sh.set_design("synthetic", fm=fm, label_text="SYNTHETIC ladders")
    sh.set_mode("advanced")
    e = sh.add_height_data(p)                                 # read in the background
    assert e is None
    _idle(sh)
    e = sh.entry(p.name)
    assert e.view == CX.EXPORT_VIEW and e.state() == "confirmed" and e.export["pitch_um"] == (5.0, 5.0)
    assert sh.current is e and sh.sec_hd.isVisibleTo(sh) and not sh.sec_what.isVisibleTo(sh)
    assert sh.hd_line.text() == f"{e.export['samples'][0]} × {e.export['samples'][1]} samples, 5 µm per sample (the " \
                                "file's own)"
    assert not sh.hd_pitch_row.isVisibleTo(sh) and "not supported yet" in sh.hd_note.text()
    assert sh.b_measure.isEnabled() and not sh.sec_anchor.isVisibleTo(sh)
    sh.measure(e, wait=True)
    pump(0.05)
    res = e.result
    assert e.error is None and res is not None and res.registration is not None
    assert res.scale.source == "native" and res.registration.um_per_px == pytest.approx(5.0)
    hs = [m for m in res.measurements if m.measure == "height" and m.value is not None]
    assert hs and {m.source for m in res.measurements} == {"native"}
    n = 0
    for m in hs:
        t = tr["heights_um"].get(m.feature_id)
        if t is not None and t >= 5.0 and m.is_accepted:
            assert abs(m.value / t - 1) <= 0.03, (m.feature_id, m.value, t)
            n += 1
    assert n >= 6
    texts = [sh.table.item(r, 2).text() for r in range(sh.table.rowCount())]
    assert f"height — {CX.HEIGHT_BASIS_NATIVE}" in texts
    notes = sh.result_notes.text() + sh.result_notes.toolTip()
    assert CX.HEIGHT_BASIS_NATIVE in notes and "colour map" not in notes
    assert sh.write_to(p.parent / "sub") is None                    # never into the export's folder
    out = tmp_path / "proc"
    got = sh.write_to(out)
    assert got is not None
    rows = _sheet_rows(got["csv"])
    assert {r["source"] for r in rows if r["measured"] and r["measure"] == "height"} == {"native"}
    prov = json.loads(Path(got["provenance"]).read_text(encoding="utf-8"))
    assert prov["images"][0]["height_data"]["pitch_um"] == [5.0, 5.0]
    assert prov["images"][0]["spec"]["height_data"]["file"] == p.name


@pytest.mark.slow
def test_a_height_export_without_a_pitch_waits_for_it_in_both_flows(host, tmp_path):
    from ajslice.gui import calib_extra as CX
    fm, bare, tr = _export(tmp_path, 300, header=False)
    sh = _calib(host)
    sh.set_design("synthetic", fm=fm, label_text="SYNTHETIC ladders")
    # the simple flow, no image: the export on its own
    assert sh.mode.current() == "one"
    sh.one_set_data(bare, wait=True)
    assert sh.one_export_box.isVisibleTo(sh) and sh.one_pitch_row.isVisibleTo(sh)
    assert sh.one_instrument.isVisibleTo(sh) and sh.one_instrument.text() == CX.INSTRUMENT_NOTE
    assert "the file gives no pitch" in sh.one_export_line.text()
    sh.one_measure_now(wait=True)
    assert sh.one_result is None and "Type the sample pitch first" in sh.one_error
    sh.one_set_pitch(5.0)
    assert "5 µm per sample (typed)" in sh.one_export_line.text()
    sh.one_measure_now(wait=True)
    pump(0.05)
    res = sh.one_result
    assert res is not None and res["registration"] is not None and res["scale"].um_per_px == pytest.approx(5.0)
    assert sh.one_table.rowCount() == len(res["measurements"]) > 0
    assert "typed pitch" in sh.one_status.text()
    r = next(i for i in range(sh.one_table.rowCount()) if sh.one_table.item(i, 3).text().startswith("height"))
    assert sh.one_table.item(r, 6).text() == "height data"
    assert not sh.one_table.item(r, 1).icon().isNull()                # where it was read, on the drawn export
    assert sh.one_use_values(bare.parent / "sub") is None             # never into the export's folder
    out = tmp_path / "one"
    assert sh.one_use_values(out) is not None and (out / "measurements.csv").is_file()
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["height_data"]["pitch"] == "typed" and prov["height_data"]["pitch_um"] == [5.0, 5.0]
    # the several-images flow: the same file waits for the pitch, then measures
    sh.set_mode("advanced")
    e = sh.add_height_data(bare, wait=True)
    assert e is not None and sh.hd_pitch_row.isVisibleTo(sh) and "type it" in sh.hd_line.text()
    assert not sh.b_measure.isEnabled()
    sh.measure(e, wait=True)
    assert e.result is None and "Type the sample pitch first" in e.error
    sh.export_set_pitch(e, 5.0)
    assert sh.b_measure.isEnabled() and "5 µm per sample (typed)" in sh.hd_line.text()
    sh.measure(e, wait=True)
    assert e.result is not None and e.result.registration.um_per_px == pytest.approx(5.0)
    assert sh.write_to(tmp_path / "adv") is not None


# --------------------------------------------------------------------------- #
# Compare print
# --------------------------------------------------------------------------- #
def _top_view(tmp_path, preset, *, um=6.0, rot=17.0, bar_px=None):
    """A synthetic top view of test_v19_overlay's pillar grid (4 × 3 columns and a wall) with one column left out."""
    from PIL import Image as PILImage
    from ajslice.calib_images import overlay as OV
    from ajslice.calib_images import synth
    from .test_v19_overlay import MISSING, _centred, _plan, _render
    plan = _plan(preset)
    fm = OV.plan_map(plan)
    n = int(2.0 * 1000.0 / um + 120)
    size = (n, n + 40)
    px, _truth = _render(fm, um_per_px=um, rotation_deg=rot, offset_px=_centred(um, rot, size), size=size,
                         skip=(MISSING,))
    px = np.array(px)
    bar = None
    if bar_px:
        H, W = px.shape[:2]
        x1 = int(W * 0.97)
        x0, y = x1 - int(bar_px), int(H * 0.96)
        px[y - 3:y + 4, x0:x1] = synth.BAR_RGB
        bar = ([x0 + 2.0, float(y)], [x1 - 2.0, float(y)])
    raw = tmp_path / "raw_top"
    raw.mkdir(exist_ok=True)
    p = raw / "SYNTH_top.png"
    PILImage.fromarray(px).save(p)
    return plan, fm, p, MISSING, bar


def _compare(host, plan):
    from ajslice.gui.compare_page import ComparePrintSheet
    sh = ComparePrintSheet(host, bg=host.bg, toast=lambda *a, **k: None, ask=lambda *a, **k: "cancel",
                           plan=lambda: plan)
    sh.open_sheet()
    pump(0.02)
    return sh


@pytest.mark.parametrize("preset", PRESETS)
def test_compare_print_lists_a_removed_feature_as_missing_and_saves_beside_the_image(host, tmp_path, preset):
    from ajslice.calib_images.overlay import STATUS_COLOURS
    from ajslice.gui import compare_page as CMP
    plan, fm, p, missing, _ = _top_view(tmp_path, preset)
    sh = _compare(host, plan)
    assert sh.design_mode == "plan" and plan.name in sh.design_name.text() and "not sliced again" in \
        sh.design_name.text()
    assert not sh.b_compare.isEnabled() and sh.missing() == "Pick the top view first."
    assert sh.set_image(p) and "SYNTH_top.png" in sh.image_name.text()
    sh.set_um_per_px(6.0 * 1.02)                                      # a typed scale, 2 % off: the cross-check
    assert sh.scale_mode == "given" and sh.um_row.isVisibleTo(sh) and sh.b_compare.isEnabled()
    assert sh.compare()                                               # the background job, with Cancel
    assert sh.busy() and sh.b_cancel.isVisibleTo(sh) and not sh.b_compare.isEnabled()
    _idle(sh)
    res = sh.result
    assert res is not None and res.registered and len(res.copies) == 1 and not sh.busy()
    heads = [sh.table.horizontalHeaderItem(i).text() for i in range(sh.table.columnCount())]
    assert heads == list(CMP.COLS)
    status = {sh.table.item(r, 1).text(): sh.table.item(r, 2).text() for r in range(sh.table.rowCount())}
    assert status[missing] == "missing"
    assert all(v == "found" for k, v in status.items() if k != missing and k in {f.id for f in fm.features})
    # the plan drawn over the image in status colours, the legend, and the ambiguity first
    cols = {c for ov in sh.canvas.overlays for _pts, c, _l in ov.polylines}
    assert STATUS_COLOURS["missing"] in cols and STATUS_COLOURS["found"] in cols
    assert sh.amb_box.isVisibleTo(sh)                                 # identical rows: mirror image not told apart
    amb_y = sh.amb_box.mapTo(sh.card, QPoint(0, 0)).y()
    assert amb_y < sh.canvas.mapTo(sh.card, QPoint(0, 0)).y() < sh.table.mapTo(sh.card, QPoint(0, 0)).y()
    assert "mirror image" in sh.amb_lines.itemAt(0).widget()._text.text() + sh.amb_lines.itemAt(0).widget()._text.toolTip()
    assert any("Copy 1:" in sh.copy_box.itemAt(i).widget()._text.text() for i in range(sh.copy_box.count()))
    assert "cross-check" in sh.notes_line.text() + sh.notes_line.toolTip()
    # saved: never into the image's folder (or one inside it); the files beside it are refused, a new folder works
    for bad in (p.parent, p.parent / "sub"):
        assert sh.save_to(bad) is None and "image's folder" in html.unescape(sh.out_banner._text.text())
    assert sorted(x.name for x in p.parent.iterdir()) == ["SYNTH_top.png"]
    out = tmp_path / "compared"
    paths = sh.save_to(out)
    assert paths is not None and {Path(v).name for v in paths.values()} == {"overlay.png", "differences.csv",
                                                                             "summary.txt", "provenance.json"}
    diff = {(r["kind"], r["feature_id"]): r for r in _sheet_rows(paths["csv"])}
    assert diff[("feature", missing)]["status"] == "missing"
    assert sh.save_to(out) is None                                   # an existing listing: asked (here: kept)
    # the inputs stay on the page: closed and opened again, the same image, scale and result
    sh.close_sheet()
    sh.open_sheet()
    assert sh.image_path == p and sh.um_per_px == pytest.approx(6.12) and sh.result is res
    # a new input clears the result; Cancel stops a run and shows nothing
    sh.set_copies(2)
    assert sh.result is None and sh.copies == 2
    assert sh.compare()
    sh.cancel()
    assert not sh.busy() and sh.result is None and "Cancelled" in sh.status.text()
    _idle(sh)
    assert sh.result is None


def test_compare_print_takes_the_scale_from_two_clicks_on_the_bar(host, tmp_path):
    plan, fm, p, missing, bar = _top_view(tmp_path, "300-LFP", um=6.0, rot=-9.0, bar_px=150)
    sh = _compare(host, plan)
    sh.set_image(p)
    sh.set_scale_mode("bar")
    assert sh.bar_w.isVisibleTo(sh) and sh.missing().startswith("Click the scale bar")
    sh.b_bar.setChecked(True)
    assert sh.canvas.mode == "bar"
    sh._canvas_clicked(*bar[0])
    sh._canvas_clicked(*bar[1])
    assert sh.canvas.mode is None and sh.bar["p0"][0] < sh.bar["p1"][0]
    assert "type its label" in sh.scale_line.text()
    sh.bar_len._on_edit(f"{150 * 6.0:g}")                            # the bar's label, typed
    assert sh.bar["length_um"] == pytest.approx(900.0) and sh.b_compare.isEnabled()
    assert any(k == "line" for k, *_ in sh.canvas.marks)
    sh.compare(wait=True)
    res = sh.result
    assert res.registered and res.scale_given is not None and res.scale_given.source == "bar"
    assert any("the scale bar" in n and "cross-check" in n for n in res.notes), res.notes
    assert abs(res.copies[0].registration.um_per_px / 6.0 - 1) < 0.01


def test_compare_print_opens_from_the_menu_with_the_plan_on_screen_and_slices_nothing(win, monkeypatch):
    from .test_gui_app_param import generate
    generate(win, "pad")
    ps = win.ps
    assert ps is not None and ps.plan is not None
    calls = []
    for name in ("generate", "begin_slice", "start_job"):
        monkeypatch.setattr(win, name, lambda *a, _n=name, **k: calls.append(_n))
    from ajslice import pipeline as PL
    for name in ("slice_stl", "slice_mesh_obj"):
        monkeypatch.setattr(PL, name, lambda *a, _n=name, **k: calls.append(_n))
    acts = [a for a in win.menu.actions() if a.text() == "Compare print…"]
    assert len(acts) == 1 and acts[0] in win.header.tools_menu.actions()
    i = win.menu.actions().index(acts[0])
    assert win.menu.actions()[i - 2:i] == [win.a_calib_images, win.a_batch]   # with Calibrate from images…
    acts[0].trigger()
    pump(0.05)
    sh = win._compare_sheet
    assert sh is not None and sh.isVisible() and sh.design() is ps.plan     # the plan as it is, not a new one
    assert ps.plan.name in sh.design_name.text()
    assert win.ps is ps and calls == []
    sh.close_sheet()


# --------------------------------------------------------------------------- #
# the app's text rules on the new views
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_the_new_views_follow_the_text_rules_and_show_no_command_line(host, tmp_path):
    from PySide6.QtWidgets import QWidget
    from .test_v13_ui_text import violations, walk
    from .test_v19_app_text import COMMAND
    fm, p, picks, truth, _cols = _tilt_files(tmp_path)
    sh = _calib(host)
    sh.set_design("synthetic", fm=fm, label_text="SYNTHETIC grid of columns")
    sh.add_images([p])
    e = sh.entry(p.name)
    sh.assign(e, view="tilt")
    sh.select(e)
    sh.tilt_set_picks(e, picks)
    sh.measure(e, wait=True)
    pump(0.05)
    own = {"SYNTH_tilt.png", "SYNTH_picks.csv", "SYNTH_no_pitch.csv", "SYNTH_top.png", "SYNTH_grid", "SYNTH_overlay",
           "SYNTH_height_export.csv", "SYNTH_ladders"}
    bad = []
    #: the new controls of the calibration page (its older ones are checked where they are covered); the Compare print
    #: page is new as a whole
    new = [sh.sec_tilt, sh.sec_hd, sh.tilt_box, sh.b_add_data, sh.b_cancel_measure, sh.one_export_box,
           sh.one_instrument, sh.one_data_btn, sh.view, sh.result_line]

    def mine(w):
        from ajslice.gui.compare_page import ComparePrintSheet
        while w is not None:
            if any(w is n for n in new) or isinstance(w, ComparePrintSheet):
                return True
            w = w.parentWidget()
        return False

    def check(where):
        items = list(walk(host))
        bad.extend(f"[{where}] {why}: {it.path}: {it.text[:160]!r}" for why, it in violations(items, own)
                   if mine(it.widget))
        bad.extend(f"[{where}] command line: {it.text[:160]!r}" for it in items if COMMAND.search(it.text)
                   and mine(it.widget))
        return [it for it in items if mine(it.widget)]
    seen = check("tilt view")
    assert any(it.text == "Tilt view" for it in seen) and any(it.text.startswith("Tilt ") and "grid rms" in it.text
                                                               for it in seen)
    efm, bare, _tr = _export(tmp_path, "300-LFP", header=False)
    sh.add_height_data(bare, wait=True)
    seen = check("height data, several images")
    assert any(it.text == "Load height data…" for it in seen) and any("not supported yet" in it.text for it in seen)
    sh.set_mode("one")
    sh.set_design("synthetic", fm=efm, label_text="SYNTHETIC ladders")
    sh.one_set_data(bare, wait=True)
    seen = check("height data, simple flow")
    assert any("the file gives no pitch" in it.text for it in seen) and any(it.text == "Sample pitch" for it in seen)
    sh.close_sheet()
    plan, _fm, top, _missing, _bar = _top_view(tmp_path, 300)
    cmp_ = _compare(host, plan)
    check("compare print, empty")
    cmp_.set_image(top)
    cmp_.set_um_per_px(6.0)
    cmp_.compare(wait=True)
    pump(0.05)
    seen = check("compare print, compared")
    assert any(it.kind == "tip" for it in seen) and any(it.text == "■ joined" for it in seen)
    cmp_.set_scale_mode("bar")
    check("compare print, scale bar")
    assert not bad, "\n".join(bad)
    assert isinstance(host, QWidget)


# --------------------------------------------------------------------------- #
# a real print image (only with the evidence folder)
# --------------------------------------------------------------------------- #
def _evidence(*parts) -> Path:
    root = os.environ.get("AJSLICE_PRINT_EVIDENCE")
    if not root:
        pytest.skip("AJSLICE_PRINT_EVIDENCE is not set (real print images stay outside the repository)")
    q = Path(root, *parts)
    if not q.is_file():
        pytest.skip(f"{q.name} is not in the evidence folder")
    return q


@pytest.mark.slow
def test_the_real_overview_registers_its_two_copies_in_the_compare_page(host):
    from ajslice.calib_images.scale import find_scale_bar
    img = _evidence("top_2026-12-08", "overview.jpg")
    lsp = _evidence("top_2026-12-08", "design.lsp")
    sh = _compare(host, None)
    assert "No plan on screen" in sh.design_name.text()
    sh.set_design_file(lsp)
    assert sh.set_image(img)
    ends = find_scale_bar(sh.image)                                 # where the user would click the bar's two ends
    assert ends is not None
    sh.set_bar(ends[0], ends[1], 2000.0)                            # and its label, typed
    sh.compare(wait=True)
    res = sh.result
    assert res is not None and len(res.copies) == 2, res.notes if res is not None else sh.error
    copies = {sh.table.item(r, 0).text() for r in range(sh.table.rowCount())}
    assert {"1", "2"} <= copies
    for cf in res.copies:
        assert cf.n_features == 45 and cf.n_registered >= 40
