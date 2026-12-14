"""
The app's reference set and print runs (Tartnik 1.9, rows A3g and A2f in the app).

* Settings › Rules › *Reference pillar and wall* (off by default) reaches the export (the same `refset.attach` the
  command line's export calls, after the checks), the counts and the time shown, the 2-D and 3-D views (their own
  colour and a legend entry) and the flag lists (a REFSET FAIL in plain words); off, every export is as before.
* Print records › Runs: runs added through the sheet's own functions, listed, filtered, fitted to a preset whose range
  spans them (off the GUI thread), refused across inks unless pooled, and saved in the user presets.

Every run value here is made in the test and marked synthetic (`SYNTH_` ids, `is_synthetic`); no number is a print
result.  Offscreen, small; each test runs at preset 300 and at preset 300-LFP where a preset matters.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from ajslice import refset  # noqa: E402
from ajslice.generators import pillar_grid  # noqa: E402
from ajslice.rules.constraints import run_all_checks  # noqa: E402
from ajslice.services import helpers as H  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401  (fixtures)

#: one window for this module, reset between tests (ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True

PRESETS = [pytest.param("300", id="p300"), pytest.param("300-LFP", id="p300lfp")]
#: the app's default pillar grid (the struct card's defaults; test_gui_app_param.test_pillar_grid_angles)
GRID = dict(n_layers=100, gap_mm=0.5, rows=4, angles=[90, 80, 70, 60, 50], name="CriticalAngle_Sweep")
#: words of the command line that the app never shows
CLI_WORDS = re.compile(r"(?<![\w-])--[a-z]|\bajslice\s+(runs|slice|gen|records)\b|\bcli\b", re.IGNORECASE)


def _preset(win, pid: str) -> None:
    n = next(o for o in H.nozzle_options() if str(o) == pid)
    win.settings.set_nozzle(n)
    pump(0.05)


def _toggle(win, on: bool) -> None:
    win.settings.toggles()["reference_set"].box.setChecked(on)
    pump(0.05)


def _generate(win, kind: str = "grid") -> None:
    win.set_source("param")
    win.struct_card.kind.set_current(kind, emit=True)
    pump(0.02)
    win.generate()
    settle(win)


def _grid(prof):
    g = GRID
    p = pillar_grid(prof, g["n_layers"], g["gap_mm"], g["rows"], col_angles_deg=g["angles"], name=g["name"])
    run_all_checks(p)
    return p


def _members(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def _ref_headers(lsp: bytes) -> int:
    return lsp.decode("utf-8", "replace").count(f"REFERENCE SET on layer {refset.REF_LAYER}")


# --------------------------------------------------------------------------- #
# The toggle, the export, the counts, the views, the flags
# --------------------------------------------------------------------------- #
def test_the_toggle_sits_beside_the_calibration_square_off_by_default(win):
    s = win.settings
    keys = list(s.toggles())
    assert keys.index("reference_set") == keys.index("cal_box") + 1
    row = s.toggles()["reference_set"]
    assert not row.box.isChecked() and s.state().reference_set is False
    assert row.text.text() == "Reference pillar and wall" and len(row.text.text().split()) <= 6
    tip = row.box.toolTip()
    assert tip and "\n" not in tip and "pillar" in tip and "growth" in tip and "bead width" in tip
    assert not CLI_WORDS.search(tip) and not CLI_WORDS.search(row.text.text())
    row.box.setChecked(True)
    pump(0.02)
    assert s.state().reference_set is True
    # saved like its neighbours: in the settings state undo and projects keep
    from ajslice.gui.undo import apply_settings_state, settings_state
    d = settings_state(s)
    assert d["toggles"]["reference_set"] is True
    row.box.setChecked(False)
    apply_settings_state(s, d)
    assert s.toggles()["reference_set"].box.isChecked() and s.state().reference_set is True


@pytest.mark.parametrize("pid", PRESETS)
def test_off_the_export_is_as_before_on_it_carries_one_set_per_file(win, pid):
    _preset(win, pid)
    prof = win.settings.state().prof
    # off: the generator's plan, exported as before (no set anywhere)
    _generate(win, "grid")
    off = win.ps
    assert getattr(off.plan, "reference_set", None) is None
    base = _grid(prof)
    b_off = H.build_exports(off.plan, off.summary)
    assert b_off.lsp == H.build_exports(base, H.plan_summary_for(base)[0]).lsp
    assert _ref_headers(b_off.lsp) == 0 and "reference_set" not in json.loads(b_off.summary_json)
    # on: the generator's plan + the command line's attach (after the checks)
    _toggle(win, True)
    _generate(win, "grid")
    on = win.ps
    assert on.key != off.key and on.plan.reference_set is not None
    want = _grid(prof)
    refset.attach(want)
    b_want = H.build_exports(want, H.plan_summary_for(want)[0])
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None and sh.bands is not None, 90)
    b = sh.bundle
    assert b.lsp == b_want.lsp and _ref_headers(b.lsp) == 1
    n = on.plan.n_layers * max(1, on.plan.passes)
    assert b.predicted_features == off.summary["predicted_features"] + 2 * n
    # the counts shown include the set: the export's title, the summary, the tile and its tooltip
    assert f"{b.predicted_features:,} features" in sh.r_lsp.title.text()
    assert "reference set" in sh.r_lsp.title.toolTip()
    assert on.summary["predicted_features"] == b.predicted_features
    assert on.summary["print_time"]["path_length_mm"] > off.summary["print_time"]["path_length_mm"]
    tile = next(t for t in win.inspector.verdict.tiles if "features" in t._label.text().lower())
    assert tile.value_text().replace(",", "").startswith(str(b.predicted_features))
    assert f"{2 * n:,} features" in tile.toolTip()
    # the measurement sheet beside the export: P_REF / W_REF, height and width each
    assert sh.r_ref is not None and sh.ref_name == f"{on.plan.name}_reference.csv"
    rows = list(csv.DictReader(io.StringIO(sh.ref_csv.decode("utf-8"))))
    assert {r["feature_id"] for r in rows} == {refset.REF_PILLAR_ID, refset.REF_WALL_ID}
    assert all(r["measured"] == "" and r["source"] == "" for r in rows)
    summ = json.loads(sh.summary_json())
    assert summ["reference_set"]["files"][0]["predicted_features"] == 2 * n and sh.ref_name in summ["files"]
    sh.b_all.click()
    folder = win.dialogs.folder_path
    assert (folder / sh.ref_name).read_bytes() == sh.ref_csv
    rec = json.loads((folder / f"{on.plan.name}.print_record.json").read_text(encoding="utf-8"))
    assert rec["reference_set"]["ids"] == [refset.REF_PILLAR_ID, refset.REF_WALL_ID]
    # one set per band file, each in its own slot, and the bands' sheet in the zip
    zm = _members(sh.bands.zip_bytes)
    lsps = sorted(k for k in zm if re.search(r"_B\d+\.lsp$", k))
    assert len(lsps) == len(sh.bands.rows) >= 2
    for i, name in enumerate(lsps, 1):
        txt = re.sub(r"\n;\s+", " ", zm[name].decode("utf-8", "replace"))          # the header's lines joined
        assert _ref_headers(zm[name]) == 1 and f"slot {i} (one set per file" in txt
    assert sum(int(r["predicted_features"]) for r in sh.bands.rows) == b.predicted_features
    band_rows = list(csv.DictReader(io.StringIO(zm[sh.ref_name].decode("utf-8"))))
    assert {r["feature_id"] for r in band_rows} >= {f"{refset.REF_PILLAR_ID}_B1", f"{refset.REF_WALL_ID}_B1"}
    # off again: as before
    _toggle(win, False)
    _generate(win, "grid")
    assert getattr(win.ps.plan, "reference_set", None) is None
    assert H.build_exports(win.ps.plan, win.ps.summary).lsp == b_off.lsp


@pytest.mark.parametrize("pid", PRESETS)
def test_the_views_draw_the_set_in_its_own_colour_with_a_legend_entry(win, pid):
    _preset(win, pid)
    _toggle(win, True)
    _generate(win, "grid")
    pd = win.ws.pd
    assert pd is not None and pd.ref is not None
    g = pd.layer(0)
    assert len(g.ref) == 2 and g.ref_discs and g.ref_wall_w > 0
    x0, x1, y0, y1 = pd.bounds_um
    bx = pd.ref["box_um"]
    assert x0 <= bx[0] and bx[1] <= x1 and y0 <= bx[2] and bx[3] <= y1          # the window holds the set
    lv = win.ws.layer_view
    lv.set_layer(0)
    pump(0.02)
    col = lv.colors["ref_set"]
    assert col not in {lv.colors[k] for k in ("ok", "warn", "fail", "cal_box", "travel", "deposit", "wall")}
    assert ("ring", col, "reference set") in [tuple(e[:3]) for e in lv.legend.entries]
    assert any("reference set" in line for line in lv.caption.plain_lines())
    # the 3-D build-up: its lines of layers 0 … k (and, with a GL context, its legend entry)
    v, offs = pd.ref_gl()
    assert len(offs) == pd.n + 1 and offs[-1] == len(v) > 0 and offs[1] > 0
    bv = getattr(win.ws, "build_view", None)
    if bv is not None and hasattr(bv, "refset"):
        bv.set_plan(pd)
        bv.set_layer(pd.n - 1, force=True)
        assert bv.refset.drawn() == len(v)
        assert ("line", bv.colors["ref_set"], "reference set") in [tuple(e[:3]) for e in bv.legend.entries]
    # off: nothing of it
    _toggle(win, False)
    _generate(win, "grid")
    assert win.ws.pd.ref is None and not win.ws.pd.layer(0).ref and win.ws.pd.ref_gl() is None
    assert not any(e[2] == "reference set" for e in win.ws.layer_view.legend.entries)


@pytest.mark.parametrize("pid", PRESETS)
def test_a_refset_fail_reads_in_plain_words(win, pid, monkeypatch):
    from ajslice.gui import adapters as A
    _preset(win, pid)
    monkeypatch.setattr(refset, "REF_GAP_CLEARANCES", 0.25)          # placed too close on purpose: the check fails
    _toggle(win, True)
    _generate(win, "grid")
    fails = [f for f in win.ps.plan.flags if f.code == refset.REF_FLAG]
    assert fails and all(f.severity.value == "fail" for f in fails)
    rows = [r for r in win.inspector.flags.model.rows() if r["code"] == refset.REF_FLAG]
    assert rows and rows[0]["what"] == "Reference set too close"
    assert rows[0]["sentence"].startswith("The reference pillar and wall sit too close to the part")
    assert "REFSET" not in rows[0]["what"] + rows[0]["sentence"]
    assert A.code_legend_words([refset.REF_FLAG])[0].startswith("Reference set too close — ")


# --------------------------------------------------------------------------- #
# items 2 and 3 — Print records › Runs: add, list, filter, fit, pool, save
# --------------------------------------------------------------------------- #
#: SYNTH: (pillar height, pillar diameter, wall height, wall width) µm typed into each run's sheet — made up here
RUN_A = (64.0, 70.0, 58.0, 66.0)
RUN_B = (86.0, 74.0, 80.0, 71.0)
RUN_C = (70.0, 72.0, 61.0, 68.0)
LAYERS = 20


def _blank_sheet(tmp: Path, prof) -> Path:
    """The reference set's measurement sheet of a small grid (the export's own rows), blank."""
    p = pillar_grid(prof, LAYERS, 0.5, 1, col_angles_deg=[90], name="SYNTH_GRID")
    run_all_checks(p)
    refset.attach(p)
    out = tmp / "SYNTH_GRID_reference.csv"
    out.write_text(refset.sheet_csv(refset.sheet_rows(p)), encoding="utf-8")
    return out


def _filled(sheet: Path, dest: Path, vals) -> Path:
    """SYNTH: the sheet with `vals` typed in (heights from a height export, widths optical)."""
    rows = list(csv.DictReader(io.StringIO(sheet.read_text(encoding="utf-8"))))
    order = {("P_REF", "height"): 0, ("P_REF", "diameter"): 1, ("W_REF", "height"): 2, ("W_REF", "width"): 3}
    for r in rows:
        r["measured"] = f"{vals[order[(r['feature_id'], r['measure'])]]:g}"
        r["source"] = "native" if r["measure"] == "height" else "optical"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    dest.write_text(buf.getvalue(), encoding="utf-8")
    return dest


def _runs_tab(win, tmp: Path):
    reg = tmp / "registry"
    reg.mkdir(exist_ok=True)
    win.records_settings.set_folder(str(reg))
    sh = win.open_runs()
    pump(0.05)
    assert sh.tabs.currentWidget() is sh.runs and sh.runs.isVisible()
    return sh, sh.runs, reg


@pytest.mark.parametrize("pid", PRESETS)
def test_runs_added_listed_fitted_off_the_gui_thread_and_saved(win, tmp_path, pid, monkeypatch):
    import threading
    from ajslice.gui import runs_page as RP
    _preset(win, pid)
    sh, tab, reg = _runs_tab(win, tmp_path)
    assert tab.folder() == reg / "runs"                                  # the records folder's runs subfolder
    blank = _blank_sheet(tmp_path, win.settings.state().prof)
    assert tab.set_sheet(str(blank)) and not tab.file_combo.isVisible()  # one file: nothing to pick
    # the form's own path: Add run reads the fields
    tab.set_sheet(str(_filled(blank, tmp_path / "SYNTH_A.csv", RUN_A)))
    tab.date_edit.setText("2026-12-01")
    tab.ink_combo.setCurrentIndex(tab.ink_combo.findData(pid))
    tab.speed.setValue(0.25)
    tab.name_edit.setText("SYNTH_run_A")
    tab.notes_edit.setText("synthetic values")
    pa = tab.add_clicked()
    pb = tab.add_run(str(_filled(blank, tmp_path / "SYNTH_B.csv", RUN_B)), date="2026-12-05", ink=pid, speed=0.25,
                     name="SYNTH_run_B")
    assert pa == reg / "runs" / "SYNTH_run_A.run.json" and pb.is_file()
    assert not (reg / "prints.csv").exists() and sorted(p.name for p in reg.iterdir()) == ["runs"]
    assert "read from this folder" in tab.folder_banner._text.text()     # noqa: SLF001 (the first run made it)
    ra = json.loads(pa.read_text(encoding="utf-8"))
    assert ra["is_synthetic"] and ra["date"] == "2026-12-01" and ra["ink_id"] == pid
    assert ra["stage_speed_mm_s"] == 0.25 and ra["notes"] == "synthetic values" and ra["layers"] == LAYERS
    # the same name again is refused, the stored run kept
    assert tab.add_run(str(tmp_path / "SYNTH_A.csv"), date="2026-12-01", ink=pid, name="SYNTH_run_A") is None
    assert json.loads(pa.read_text(encoding="utf-8")) == ra
    # listed: date, ink, speed, design, growth per type, bead width
    rows = tab.runs_model.rows()
    assert [r["run_id"] for r in rows] == ["SYNTH_run_A", "SYNTH_run_B"]
    assert rows[0]["date"] == "2026-12-01" and rows[0]["ink"] == pid and rows[0]["speed"] == "0.25"
    assert rows[0]["design"] == "SYNTH_GRID.lsp" and rows[0]["pillar"] == f"{RUN_A[0] / LAYERS:g}"
    assert rows[1]["wall"] == f"{RUN_B[2] / LAYERS:g}" and rows[1]["bead"] == f"{RUN_B[3]:g} at {LAYERS}"
    assert "synthetic" in rows[0]["kind"]
    # filters by ink and by speed
    tab.f_ink.setCurrentIndex(tab.f_ink.findData(pid))
    assert len(tab.shown_runs) == 2
    tab.f_speed.setCurrentIndex(tab.f_speed.findText("0.25 mm/s"))
    assert len(tab.shown_runs) == 2 and tab.count_lbl.text() == "2 of 2 runs shown"
    # Fit preset over both, off the GUI thread (the window's background pool)
    seen = {}
    real = RP.fit_runs

    def spy(*a, **k):
        seen["thread"] = threading.get_ident()
        return real(*a, **k)
    monkeypatch.setattr(RP, "fit_runs", spy)
    tab.select_runs(["SYNTH_run_A", "SYNTH_run_B"])
    assert [r["run_id"] for r in tab.selected_runs()] == ["SYNTH_run_A", "SYNTH_run_B"]
    assert tab.fit_clicked() and tab.busy()
    assert wait(lambda: not tab.busy(), 60) and tab.fit is not None, tab.fit_error
    assert seen["thread"] != threading.get_ident()
    pil = next(r for r in tab.fit["rows"] if r["type"] == "Pillars")
    wal = next(r for r in tab.fit["rows"] if r["type"] == "Walls")
    assert pil["low"] == pytest.approx(RUN_A[0] / LAYERS) and pil["high"] == pytest.approx(RUN_B[0] / LAYERS)
    assert pil["typical"] == pytest.approx((RUN_A[0] + RUN_B[0]) / (2 * LAYERS), abs=1e-3)
    assert wal["low"] == pytest.approx(RUN_A[2] / LAYERS) and wal["high"] == pytest.approx(RUN_B[2] / LAYERS)
    assert pil["runs"] == "SYNTH_run_A, SYNTH_run_B" and tab.fit_table.isVisible()
    assert "SYNTH_run_A" in tab.fit_text.toPlainText() and "SYNTHETIC" in tab.fit_text.toPlainText()
    assert tab.fit_banner.isVisible() and not tab.b_pool.isVisible()
    # Save preset: the preset library's own save, a new version of the typed name; its calibration records the runs
    assert not tab.b_save.isEnabled()
    tab.preset_name.setText("SYNTH-runs")
    assert tab.b_save.isEnabled()
    info = tab.save_clicked()
    assert info is not None and info.id == "SYNTH-runs_v01" and info.doc["origin"] == "print runs fit"
    assert info.doc["source"]["kind"] == "print runs" and info.doc["source"]["runs"] == ["SYNTH_run_A", "SYNTH_run_B"]
    e = win.presets.get("SYNTH-runs_v01").entry
    cal = e["calibration"]
    assert [r["run_id"] for r in cal["runs"]] == ["SYNTH_run_A", "SYNTH_run_B"]
    assert all(r["is_synthetic"] for r in cal["runs"])
    g = cal["growth_range_um"]["pillar"]
    assert g["low"] == pytest.approx(RUN_A[0] / LAYERS) and g["high"] == pytest.approx(RUN_B[0] / LAYERS)
    assert e["pillar_drop_um"] == pytest.approx(pil["typical"], abs=1e-3)
    assert cal["date"] == "2026-12-05"                                   # the runs' latest date, not the clock
    assert "SYNTH-runs_v01" in [str(o) for o in H.nozzle_options()]      # offered in the header from now on
    assert tab.base_combo.findText("SYNTH-runs_v01") >= 0
    # the same runs saved again: the same values, no second version
    again = tab.save_clicked()
    assert again is not None and again.id == "SYNTH-runs_v01"
    assert sorted(p.name for p in win.presets.dir.glob("SYNTH-runs_*.json")) == ["SYNTH-runs_v01.json"]
    sh.close_sheet()


@pytest.mark.parametrize("pid", PRESETS)
def test_runs_of_different_inks_are_refused_unless_pooled(win, tmp_path, pid):
    _preset(win, pid)
    sh, tab, reg = _runs_tab(win, tmp_path)
    blank = _blank_sheet(tmp_path, win.settings.state().prof)
    other = "300-NMC" if pid != "300-NMC" else "300"
    tab.add_run(str(_filled(blank, tmp_path / "SYNTH_A.csv", RUN_A)), date="2026-12-01", ink=pid, speed=0.25,
                name="SYNTH_run_A")
    tab.add_run(str(_filled(blank, tmp_path / "SYNTH_C.csv", RUN_C)), date="2026-12-03", ink=other, speed=0.25,
                name="SYNTH_run_C")
    tab.select_runs(["SYNTH_run_A", "SYNTH_run_C"])
    assert tab.fit_clicked() is False and tab.fit is None and not tab.busy()
    assert tab.refusal == {**tab.refusal, "inks": True, "speeds": False}
    assert tab.fit_banner.isVisible() and tab.b_pool.isVisible() and not tab.b_save.isEnabled()
    line = tab.fit_banner._text.text()                                    # noqa: SLF001
    assert "not of one recorded ink" in line and "pooled" in line and not CLI_WORDS.search(line)
    assert "SYNTH_run_C: ink " + other in tab.fit_banner.toolTip()
    # Pool anyway: fitted together, and the preset says which were pooled
    assert tab.pool_clicked()
    assert wait(lambda: not tab.busy(), 60) and tab.fit is not None, tab.fit_error
    assert tab.fit["notes"] and tab.fit["notes"][0].startswith("inks pooled")
    assert tab.fit["entry"]["calibration"]["across_runs"]["pooled"] == tab.fit["notes"]
    assert "pooled" in tab.fit_banner._text.text() and not tab.b_pool.isVisible()   # noqa: SLF001
    # a filter to one ink fits that ink's run alone, without asking
    tab.select_runs([])
    tab.f_ink.setCurrentIndex(tab.f_ink.findData(other))
    assert [r["run_id"] for r in tab.runs_to_fit()] == ["SYNTH_run_C"]
    assert tab.fit_clicked() and wait(lambda: not tab.busy(), 60) and tab.fit is not None
    assert tab.fit["notes"] == [] and tab.fit["ids"] == ["SYNTH_run_C"]
    sh.close_sheet()


def test_no_command_line_words_in_the_new_controls(win, tmp_path):
    """Every label, button, placeholder and tooltip of the Runs tab, the toggle and the export's sheet row: plain
    words, no flag and no command; and the Runs tab after a fit follows the app's text rules."""
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QLineEdit, QWidget
    from ajslice.tests.test_v13_ui_text import check, user_names
    sh, tab, reg = _runs_tab(win, tmp_path)
    blank = _blank_sheet(tmp_path, win.settings.state().prof)
    for nm, vals, day in (("SYNTH_run_A", RUN_A, "2026-12-01"), ("SYNTH_run_B", RUN_B, "2026-12-05")):
        tab.add_run(str(_filled(blank, tmp_path / f"{nm}.csv", vals)), date=day, ink="300", speed=0.25, name=nm)
    assert tab.fit_clicked(wait=True) and tab.fit is not None
    texts = []
    roots = [tab, win.settings.toggles()["reference_set"]]
    for root in roots:
        for w in [root] + root.findChildren(QWidget):
            texts.append(w.toolTip())
            if isinstance(w, (QLabel, QAbstractButton)):
                texts.append(w.text())
            if isinstance(w, QLineEdit):
                texts.append(w.placeholderText())
            if isinstance(w, QComboBox):
                texts += [w.itemText(i) for i in range(w.count())]
    texts += [h for _k, h, _kind in tab.RUN_COLUMNS + tab.FIT_COLUMNS]
    bad = [t for t in texts if t and CLI_WORDS.search(t)]
    assert not bad, bad
    for b in tab.findChildren(QAbstractButton):
        assert len(b.text().split()) <= 3, b.text()
    found = check([tab], "runs tab after a fit", "dark", user_names(tmp_path, win))
    assert not found, "\n".join(found)
    sh.close_sheet()
