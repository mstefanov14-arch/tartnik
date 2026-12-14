"""
Tests of the desktop application shell, part 2 (v0.8): parametric structures (pad, wavy wall, pillar grid)
and the calibration coupon reach the workspace with the same plan the generators make; the coupon's sheet / map and
the fit (= calibration.sheet_csv / map_png / fit / preset_table); library save creates v01 then v02 and browses /
verifies it; the entry point (`python -m ajslice.gui --screenshot …`), its exit codes and its console-less logging.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import sys

import pytest

pytest.importorskip("PySide6")

from ajslice import calibration as CAL  # noqa: E402
from ajslice.generators import pad_2d, pillar_grid, wavy_wall  # noqa: E402
from ajslice.rules.constraints import run_all_checks  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401  (fixtures)

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True


def generate(win, kind: str = "pad") -> None:
    win.set_source("param")
    win.struct_card.kind.set_current(kind, emit=True)
    pump(0.02)
    win.generate()
    settle(win)


def _same_plan(gui_plan, ref_plan) -> None:
    assert H.plan_to_json(gui_plan) == H.plan_to_json(ref_plan)


# --------------------------------------------------------------------------- #
# parametric
# --------------------------------------------------------------------------- #
def test_pad_reaches_the_workspace_as_the_generator_makes_it(win):
    # v1.0 (B1): the app's pad follows the CLI default pitch "auto" (dense) — compared with the
    # generator at that default explicitly (v0.8: pitch_mm=0.1, the Python API's reference default)
    generate(win, "pad")
    ps = win.ps
    assert ps is not None and ps.kind == "param" and ps.plan.name == "Pad_2D_4mm_x1"
    prof = win.settings.state().prof
    ref = pad_2d(4.0, 1, prof, pitch="auto", name="Pad_2D_4mm_x1")
    ref.cal_box_mm = None
    run_all_checks(ref)
    _same_plan(ps.plan, ref)
    s_ref, _ = H.plan_summary_for(ref)
    assert ps.summary["predicted_features"] == s_ref["predicted_features"]
    assert ps.key[0] == "param" and ps.key[1] == "2D pad (spiral)"
    assert win._ws_has_plan and win.ws.mode() != "model"                     # contract: show_plan left the model view
    # not confirmed → the verdict says so (the gate is for slicing STL only)
    assert any("not confirmed by you" in html for _s, html in
               [(w._sev, w.text()) for w in win.inspector.verdict.findChildren(type(win.inspector.layer.empty_note))])


def test_passes_and_cal_box_reach_the_structures(win):
    s = win.settings
    s.rows()["passes"].field.setText("2")
    s.rows()["passes"].field.textEdited.emit("2")
    s.toggles()["cal_box"].box.setChecked(True)
    pump(0.05)
    win.set_source("param")
    assert win.struct_card.params()["name"] == "Pad_2D_4mm_x2"
    # v1.0 (B1): the app's wavy wall trims its arcs at the circle by default, as the CLI (cut at the
    # circle, like AutoCAD's trim) — compared with the generator at trim=True explicitly
    generate(win, "wavy")
    assert win.ps.plan.name == "WavyWall_4mm_x2" and win.ps.plan.passes == 2 and win.ps.plan.cal_box_mm == 10.0
    ref = wavy_wall(4.0, 2, win.settings.state().prof, y_spacing_mm=0.175, x_step_mm=0.1, name="WavyWall_4mm_x2",
                    trim=True)
    ref.cal_box_mm = 10.0
    run_all_checks(ref)
    _same_plan(win.ps.plan, ref)


def test_pillar_grid_angles(win):
    generate(win, "grid")
    prof = win.settings.state().prof
    ref = pillar_grid(prof, 100, 0.5, 4, col_angles_deg=[90, 80, 70, 60, 50], name="CriticalAngle_Sweep")
    run_all_checks(ref)
    _same_plan(win.ps.plan, ref)
    assert len(win.ps.plan.columns) == 20 and win.inspector.lean.model.rowCount() == 20


def test_bad_name_is_one_inline_line_and_no_plan(win):
    win.set_source("param")
    e = win.struct_card._names["pad"]
    e.setText("1 bad name")
    e.textEdited.emit("1 bad name")
    win.generate()
    settle(win)
    assert win.ps is None
    assert win.struct_card.error.isVisible() and "must not start with a digit" in win.struct_card.error._text.text()


# --------------------------------------------------------------------------- #
# the calibration coupon
# --------------------------------------------------------------------------- #
def _filled_csv(feats) -> str:
    rows = CAL.sheet_rows(feats)
    for r in rows:
        n, g, m = int(r["n_layers"]), r["group"], r["measure"]
        r["measured"] = {("line", "width"): "52", ("wall", "width"): "58", ("pillar", "diameter"): "62",
                         ("wall", "height"): f"{1.5 + 2.4 * n}", ("pillar", "height"): f"{1.8 * n}",
                         ("pad", "thickness"): f"{3.1 * n}"}.get((g, m), "")
        if g == "gap":
            r["measured"] = "yes" if float(r["feature_id"][1:]) >= 60 else "no"
        if g == "angle" and m == "stands":
            r["measured"] = "yes" if float(r["feature_id"][1:]) >= 50 else "no"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CAL.SHEET_COLUMNS)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def test_coupon_generates_with_its_sheet_and_map(win):
    generate(win, "coupon")
    ps = win.ps
    assert ps.plan.name == "Calibration_Coupon" and ps.struct_kind == "coupon" and ps.coupon
    prof = win.settings.state().prof
    plan, feats = CAL.coupon(prof, name="Calibration_Coupon")
    run_all_checks(plan)
    _same_plan(ps.plan, plan)
    assert win.inspector.verdict.info_banner.isVisible()                 # "Expected on the coupon: …"
    card = win.struct_card
    card.b_sheet.click()
    assert win.dialogs.saved[-1].name == "Calibration_Coupon_measurements.csv"
    assert win.dialogs.saved[-1].read_bytes() == CAL.sheet_csv(feats).encode("utf-8")
    card.b_map.click()
    assert win.dialogs.saved[-1].read_bytes() == CAL.map_png(plan, feats)


def test_coupon_fit_and_the_preset_table(win, tmp_path):
    prof = win.settings.state().prof
    _plan, feats = CAL.coupon(prof)
    sheet = tmp_path / "filled.csv"
    sheet.write_text(_filled_csv(feats), encoding="utf-8")
    win.set_source("param")
    card = win.struct_card
    card.kind.set_current("coupon", emit=True)
    assert not card.b_fit.isEnabled()
    win.dialogs.opens.append(str(sheet))
    card.b_load.click()
    assert card.b_fit.isEnabled()
    card.pid.setText("300-TEST-INK")
    card.ink.setText("TEST-INK")
    card.b_fit.click()
    res = CAL.fit(sheet.read_text(encoding="utf-8"))
    lines, table_json, pid = card.fit_result()
    assert lines == res.lines() and pid == "300-TEST-INK"
    # 2026-12-14 (1.9): the app writes a preset table as 1.9 saves one, every entry with the arc diameter under its
    # earlier key droplet_um alone (and its note), so that 1.8.3 opens it: the pin is the table in that form, every
    # value the same (`model.saved_preset_table`)
    from ajslice.model import saved_preset_table
    ref = saved_preset_table(CAL.preset_table(res, win.settings.nozzle(), preset_id="300-TEST-INK", ink="TEST-INK",
                                              layer_from="pillars"))
    assert "droplet_um" in ref["presets"]["300-TEST-INK"] and "arc_diameter_um" not in ref["presets"]["300-TEST-INK"]
    assert json.loads(table_json) == ref
    card.b_preset.click()
    assert json.loads(win.dialogs.saved[-1].read_text(encoding="utf-8")) == ref
    # a sheet fit() cannot read (an empty file): one clean line, as in the Streamlit app
    bad = tmp_path / "bad.csv"
    bad.write_text("", encoding="utf-8")
    win.dialogs.opens.append(str(bad))
    card.b_load.click()
    card.b_fit.click()
    assert card.fit_error.isVisible() and "Not a measurement sheet" in card.fit_error._text.text()


# --------------------------------------------------------------------------- #
# library
# --------------------------------------------------------------------------- #
def test_library_save_creates_v01_then_v02(win, tmp_path):
    root = tmp_path / "library_root"
    win.library.set_root(str(root))
    generate(win, "pad")
    name = win.ps.plan.name
    win.set_source("lib")
    form = win.library.save_form
    assert form.save.isVisible() and form.save.text() == "Save as v01"
    assert form.cat.currentText() == H.default_category(win.ps.plan)
    form.save.click()
    settle(win)
    vdir = root / "pads" / name / "v01"
    assert vdir.is_dir() and (vdir / "SHA256SUMS.txt").is_file() and (vdir / "preview.png").is_file()
    rows = win.library.model.rows()
    assert [(r["category"], r["name"], r["version"]) for r in rows] == [("pads", name, 1)]
    assert win.library.d_verify.property("status") == "ok"
    assert form.save.text() == "Save as v02"
    win.open_save_sheet()                                                  # Ctrl+Shift+S
    win._save_sheet.form.save.click()
    settle(win)
    assert (root / "pads" / name / "v02").is_dir()
    assert not win._save_sheet.isVisible()
    # browse: search, a version's files
    win.library.search.setText("nothing-matches-this")
    win.library.refresh()
    assert win.library.model.rowCount() == 0 and win.library.empty.isVisible()
    win.library.search.setText("")
    win.library.refresh()
    assert win.library.model.rowCount() == 2


# --------------------------------------------------------------------------- #
# the entry point
# --------------------------------------------------------------------------- #
@pytest.fixture
def clean_logging(monkeypatch, tmp_path):
    monkeypatch.setenv("AJSLICE_LOG", str(tmp_path / "logs" / "ajslice_gui.log"))
    monkeypatch.setenv("AJSLICE_GUI_DEV_WORKSPACE", "1")
    root = logging.getLogger()
    before = list(root.handlers)
    hooks = (sys.excepthook, __import__("threading").excepthook)
    yield tmp_path / "logs" / "ajslice_gui.log"
    for h in list(root.handlers):
        if h not in before:
            root.removeHandler(h)
            h.close()
    sys.excepthook, __import__("threading").excepthook = hooks


def test_main_renders_a_screenshot(qapp, tmp_path, clean_logging):
    from ajslice.gui.app import main
    out = tmp_path / "shot.png"
    assert main(["--screenshot", str(out), "--size", "1280x800", "--demo", "empty", "--theme", "light"]) == 0
    from PySide6.QtGui import QImage
    img = QImage(str(out))
    assert (img.width(), img.height()) == (1280, 800)
    assert clean_logging.is_file()


def test_main_startup_failure_is_exit_code_2(qapp, monkeypatch, clean_logging):
    from ajslice.gui import app as APP
    from ajslice.gui import window as W

    def boom(*a, **k):
        raise RuntimeError("the workspace is missing (test)")
    monkeypatch.setattr(W, "MainWindow", boom)
    assert APP.main(["--screenshot", "x.png"]) == 2
    assert "startup failed" in clean_logging.read_text(encoding="utf-8")


def test_no_console_logs_to_the_file(monkeypatch, clean_logging):
    from ajslice.gui import app as APP
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    path, console = APP.setup_logging()
    assert not console and path == clean_logging
    assert sys.stdout is not None and sys.stderr is not None             # os.devnull: no print can fail
    print("a stray print")
    logging.getLogger("ajslice.gui").info("hello from the test")
    for h in logging.getLogger().handlers:
        h.flush()
    assert "hello from the test" in path.read_text(encoding="utf-8")
