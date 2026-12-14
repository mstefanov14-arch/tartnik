"""
v1.1 Phases 3-4: the preset + ink library (D4), the PDF print report (D5), the user guide + in-app help
(D6) and the print-records GUI (E) on `ajslice.records`.

* D4 — a user preset round-trips (export → import); a built-in is never written; Diff lists only the differing values;
  an import is refused naming the field (nothing written); a fit makes `_v02` and leaves `_v01` (the coupon page and
  the library); an ink's values persist in the app's data and reach `electrode_metrics`; inks.csv is never written.
* D5 — the PDF is written (page count plausible); its text holds the design name, the profile line and the hashes; no
  ink → [MISSING].
* D6 — every anchor a panel / sheet links to is a heading of docs/USER_GUIDE.md; F1 opens the section of what is on
  screen; the guide's pictures exist; the guide PDF.
* E — the pending record at Export (GUI and `cli.write_outputs`); the Log form's row is the row appended; the old bytes
  are unchanged; empty stays empty; the focusing ratio is not a column (shown, computed); a header mismatch and a lock
  are said, nothing written; the Prints tab lists the row; its CSV export never goes into the registry.

SYNTHETIC only: generated pads / coupons, the committed fixtures, temporary registries with the prints.csv header
and TEST inks — never the files or models.  Every window uses a temporary app-data folder (a temporary Prefs).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from ajslice import model  # noqa: E402
from ajslice import records as R  # noqa: E402
from ajslice.gui import help as HP  # noqa: E402
from ajslice.gui import presets_page as PG  # noqa: E402
from ajslice.gui import records_page as RP  # noqa: E402
from ajslice.gui import report as RPT  # noqa: E402
from ajslice.model import ProcessProfile  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401

#: (2026-11-14): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True

REPO = Path(__file__).resolve().parents[2]
HEADER_TEXT = ",".join(R.PRINTS_HEADER)
INKS_HEADER = ("ink_id,lab_name,prep_date,made_by,active_material,composition_wt,conductive_additive,binder,solvent,"
               "solids_loading_wt_pct,dispersant,mixing_protocol,viscosity_mPa_s,viscosity_shear_rate_1_s,"
               "particle_d50_um,notes")
TEST_INK = "TEST-INK-1-2026-11-02"
UNKNOWN = ("operator", "area", "purpose", "atomizer", "sheath_flow_sccm", "atomizer_flow_sccm", "exhaust_flow_sccm",
           "standoff_mm", "stage_speed_mm_s", "platen_temp_C", "ink_bath_temp_C", "ua_drive", "printer_program",
           "post_process", "sample_ids")


@pytest.fixture(autouse=True)
def clean_table():
    """User presets registered by a test leave the in-memory preset table afterwards."""
    keys = set(model.NOZZLE_PRESETS)
    yield
    for k in set(model.NOZZLE_PRESETS) - keys:
        model.NOZZLE_PRESETS.pop(k, None)


def p40():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture
def registry(tmp_path):
    reg = tmp_path / "registry"
    reg.mkdir()
    (reg / "prints.csv").write_bytes((HEADER_TEXT + "\n").encode())
    (reg / "inks.csv").write_text(INKS_HEADER + "\n" + f"{TEST_INK},TEST ink (made-up),2026-11-02,test,TEST,90:5:5,,,,"
                                  "42,,,,,,SYNTHETIC test row\nTEST-INK-2-2026-11-02,TEST ink 2,,,,,,,,,,,,,,\n",
                                  encoding="utf-8")
    return reg


def _filled_csv(feats, wall=2.4, pillar=1.8) -> str:
    from ajslice import calibration as CAL
    rows = CAL.sheet_rows(feats)
    for r in rows:
        n, g, m = int(r["n_layers"]), r["group"], r["measure"]
        r["measured"] = {("line", "width"): "52", ("wall", "width"): "58", ("pillar", "diameter"): "62",
                         ("wall", "height"): f"{1.5 + wall * n}", ("pillar", "height"): f"{pillar * n}",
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


def _pad_export(tmp_path, name="TEST_Pad"):
    from ajslice.cli import write_pending_record
    from ajslice.generators import pad_2d
    from ajslice.lisp.emit import emit_lisp
    out = tmp_path / "export"
    out.mkdir(exist_ok=True)
    plan = pad_2d(0.4, None, p40(), layers=4)
    plan.name = name
    lsp = emit_lisp(plan, out).path
    return plan, lsp, write_pending_record(plan, p40(), [lsp], lsp)


def _generate_pad(win):
    win.set_source("param")
    win.struct_card.kind.set_current("pad", emit=True)
    pump(0.02)
    win.generate()
    settle(win)
    assert win.ps is not None


def _export_all(win, report=False):
    win.open_export()
    sh = win._export_sheet
    assert wait(lambda: sh.bundle is not None, 120)
    sh.report_box.setChecked(report)
    sh.b_all.click()
    pump(0.2)
    return sh


# =========================================================================== #
# D4 — presets
# =========================================================================== #
def test_user_preset_round_trip_and_use_in_a_profile(tmp_path):
    lib = PG.PresetLibrary(tmp_path / "a")
    info = lib.duplicate(300, {"arc_diameter_um": 32.0, "critical_angle_deg": 40.0}, family="300-mine")
    assert info.id == "300-mine_v01" and info.path.is_file() and info.path.parent == tmp_path / "a" / "presets"
    assert set(info.user_fields) == {"arc_diameter_um", "critical_angle_deg"}
    assert PG.provenance(info.entry, "arc_diameter_um", info.user_fields)[0] == "yours"
    assert "was 30" in PG.provenance(info.entry, "arc_diameter_um", info.user_fields)[1]
    prof = ProcessProfile.from_nozzle("300-mine_v01")                 # registered: the loader takes it
    assert prof.arc_diameter_um == 32.0 and prof.critical_angle_deg == 40.0 and prof.preset_label == info.label
    out = lib.export_preset(info.id, tmp_path / "exported.json")
    lib.unregister()
    lib2 = PG.PresetLibrary(tmp_path / "b")
    got = lib2.import_file(out)
    assert [g.id for g in got] == ["300-mine_v01"]
    assert PG.entry_hash(got[0].entry) == PG.entry_hash(info.entry) and got[0].entry == info.entry
    assert got[0].user_fields == info.user_fields
    assert lib2.import_file(out)[0].id == "300-mine_v01"            # the same values again: not a second copy
    assert len(list((tmp_path / "b" / "presets").glob("*.json"))) == 1
    lib2.unregister()
    assert "300-mine_v01" not in model.NOZZLE_PRESETS


def test_a_builtin_preset_is_never_written(tmp_path, monkeypatch):
    from ajslice.model import _DEFAULT_PRESET_FILE
    before = Path(_DEFAULT_PRESET_FILE).read_bytes()
    mtime = Path(_DEFAULT_PRESET_FILE).stat().st_mtime_ns
    lib = PG.PresetLibrary(tmp_path)
    assert {i.id for i in lib.all() if i.kind == "built-in"} == {300, 150, "300-LFP"}
    lib.duplicate(300, {"arc_diameter_um": 31.0}, family="300-x")
    table = tmp_path / "my_nozzles.json"
    t = PG.packaged_table()
    t["presets"]["300"]["arc_diameter_um"] = 29.0                         # a CHANGED copy of a built-in id
    table.write_text(json.dumps(t), encoding="utf-8")
    got = lib.import_file(table)
    assert [g.id for g in got] == ["300-imported_v01"]               # imported as its own preset, never over 300
    with pytest.raises(PG.PresetError):
        PG.check_id("300")                                           # a bare number is a built-in nozzle id
    assert Path(_DEFAULT_PRESET_FILE).read_bytes() == before and Path(_DEFAULT_PRESET_FILE).stat().st_mtime_ns == mtime
    assert model.NOZZLE_PRESETS[300]["arc_diameter_um"] == 30.0           # the built-in in memory is unchanged too
    names = sorted(p.name for p in (tmp_path / "presets").iterdir())
    assert names == ["300-imported_v01.json", "300-x_v01.json"]


def test_diff_lists_only_the_values_that_differ(tmp_path, qapp):
    lib = PG.PresetLibrary(tmp_path)
    rows = lib.diff(300, "300-LFP")
    a, b = lib.get(300).entry, lib.get("300-LFP").entry
    differ = {f for f in set(a) | set(b) if f != "notes" and PG._canon(a.get(f)) != PG._canon(b.get(f))}
    assert {r["field"] for r in rows} == differ and differ
    assert "arc_diameter_um" not in differ and "critical_angle_deg" in differ and "clearance_um" in differ
    clr = next(r for r in rows if r["field"] == "clearance_um")
    assert clr["a"] == "60 µm" and clr["b"] == "75 µm" and clr["tag_a"] in ("preset", "assumed") and clr["tag_b"] in ("borrowed", "assumed")
    assert lib.diff(300, 300) == []
    # the sheet: a diff open shows the same rows
    from PySide6.QtWidgets import QWidget
    host = QWidget()
    host.resize(1400, 900)
    sh = PG.PresetsSheet(host, presets=lib, inks=PG.InkLibrary(tmp_path), inks_csv=lambda: None,
                         current=lambda: 300, open_path=lambda *a: None, save_path=lambda *a: None,
                         toast=lambda *a, **k: None)
    sh.refresh(select="300-LFP")
    shown = sh.show_diff(300)
    assert [r["field"] for r in shown] == [r["field"] for r in lib.diff("300-LFP", 300)]
    assert sh.diff_table.isVisibleTo(sh) and "differ" in sh.diff_title.text()


@pytest.mark.parametrize("entry,field", [
    ({"label": "x", "arc_diameter_um": "abc", "min_trace_um": 30, "layer_height_um": 2, "clearance_um": 60}, "arc_diameter_um"),
    ({"label": "x", "dropplet_um": 30, "arc_diameter_um": 30, "min_trace_um": 30, "layer_height_um": 2,
      "clearance_um": 60}, "dropplet_um"),
    ({"arc_diameter_um": 30, "min_trace_um": 30, "layer_height_um": 2, "clearance_um": 60}, "label"),
    ({"label": "x", "arc_diameter_um": 30, "min_trace_um": 30, "layer_height_um": 2, "clearance_um": 60,
      "line_width_by_layers": {"ten": 104}}, "line_width_by_layers"),
    ({"label": "x", "arc_diameter_um": 30, "min_trace_um": 30, "layer_height_um": 2, "clearance_um": 60,
      "critical_angle_deg": 120}, "critical_angle_deg"),
    ({"label": "x", "arc_diameter_um": 30, "min_trace_um": 30, "layer_height_um": -2, "clearance_um": 60},
     "layer_height_um"),
])
def test_an_import_is_refused_naming_the_field(tmp_path, entry, field):
    lib = PG.PresetLibrary(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"presets": {"x-1": entry}}), encoding="utf-8")
    with pytest.raises(PG.PresetError) as e:
        lib.import_file(bad)
    assert f"› {field}" in str(e.value) and "x-1" in str(e.value)
    assert not (tmp_path / "presets").exists() or not list((tmp_path / "presets").iterdir())   # nothing written
    nj = tmp_path / "notjson.json"
    nj.write_text("{not json", encoding="utf-8")
    with pytest.raises(PG.PresetError, match="not JSON"):
        lib.import_file(nj)


def test_a_fit_makes_v02_and_leaves_v01(tmp_path):
    from ajslice import calibration as CAL
    lib = PG.PresetLibrary(tmp_path)
    _plan, feats = CAL.coupon(p40())
    res1 = CAL.fit(_filled_csv(feats))
    res2 = CAL.fit(_filled_csv(feats, wall=2.6, pillar=2.0))
    i1, c1 = lib.fit_version(lambda pid, tp: CAL.preset_table(res1, 300, preset_id=pid, table_path=tp), 300,
                             family="300-measured", origin="coupon fit", source={"sha256": "a"})
    v1 = i1.path.read_bytes()
    again, c_again = lib.fit_version(lambda pid, tp: CAL.preset_table(res1, 300, preset_id=pid, table_path=tp), 300,
                                     family="300-measured", origin="coupon fit", source={"sha256": "a"})
    assert c1 and not c_again and again.id == i1.id == "300-measured_v01"     # the same fit: no duplicate
    i2, c2 = lib.fit_version(lambda pid, tp: CAL.preset_table(res2, "300-measured_v01", preset_id=pid,
                                                              table_path=tp), "300-measured_v01",
                             family="300-measured_v01", origin="coupon fit", source={"sha256": "b"})
    assert c2 and i2.id == "300-measured_v02" and i1.path.read_bytes() == v1   # v01 left as it was
    assert i2.entry["layer_height_um"] == pytest.approx(2.0) and i1.entry["layer_height_um"] == pytest.approx(1.8)
    assert PG.provenance(i2.entry, "layer_height_um")[0] == "measured"
    assert i2.doc["based_on"] == "300-measured_v01"                   # a user preset base works (merged table)


def test_the_coupon_page_fit_saves_the_next_version(win, tmp_path):
    from ajslice import calibration as CAL
    _plan, feats = CAL.coupon(win.settings.state().prof)
    card = win.struct_card
    win.set_source("param")
    card.kind.set_current("coupon", emit=True)
    paths = []
    for i, (wall, pil) in enumerate(((2.4, 1.8), (2.6, 2.0))):
        sheet = tmp_path / f"filled{i}.csv"
        sheet.write_text(_filled_csv(feats, wall, pil), encoding="utf-8")
        win.dialogs.opens.append(str(sheet))
        card.b_load.click()
        card.pid.setText("300-TEST")
        card.b_fit.click()
        pump(0.1)
        paths.append(sorted((win.presets.dir).glob("*.json")))
    assert [p.name for p in paths[0]] == ["300-TEST_v01.json"]
    assert [p.name for p in paths[1]] == ["300-TEST_v01.json", "300-TEST_v02.json"]
    assert "300-TEST_v02" in model.NOZZLE_PRESETS and win.settings.preset_combo.findData("300-TEST_v02") >= 0
    v2 = win.presets.get("300-TEST_v02")
    assert v2.doc["origin"] == "coupon fit" and v2.doc["source"]["sha256"]
    win.settings.set_nozzle("300-TEST_v02")                           # Use: the header's profile
    assert win.settings.state().prof.layer_height_um == pytest.approx(2.0)


def test_presets_sheet_use_duplicate_and_import_refusal(win, tmp_path):
    sh = win.open_presets()
    sh.refresh(select="300-LFP")
    sh.b_use.click()
    assert win.settings.nozzle() == "300-LFP"
    sh.start_edit()
    sh.ed_family.setText("LFP-mine")
    sh.ed_fields["critical_angle_deg"].setValue(65.0)
    info = sh.save_edit()
    assert info is not None and info.id == "LFP-mine_v01" and info.user_fields == ["critical_angle_deg"]
    assert win.presets.get("300-LFP").entry["critical_angle_deg"] == 55.0    # the built-in is not edited
    rows = {r["field"]: r for r in sh.vals_model.rows()}
    assert rows["critical_angle_deg"]["tag"] == "yours" and rows["arc_diameter_um"]["tag"] in ("preset", "assumed")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": PG.PRESET_SCHEMA, "id": "b", "entry": {"label": "b", "arc_diameter_um": 30,
                                                                               "min_trace_um": 30,
                                                                               "layer_height_um": "two",
                                                                               "clearance_um": 60}}))
    assert sh.import_path(bad) == []
    assert sh.load_banner.isVisible() and "layer_height_um" in sh.load_banner._text.text()
    assert sorted(p.name for p in win.presets.dir.glob("*.json")) == ["LFP-mine_v01.json"]


# =========================================================================== #
# D4 — inks
# =========================================================================== #
def test_ink_values_persist_and_reach_electrode_metrics(win, registry, tmp_path):
    inks_before = (registry / "inks.csv").read_bytes()
    win.records_settings.set_folder(str(registry))
    # v1.1 fix round 2 (F4: just a table the user fills in): the header offers the rows of the ink
    # TABLE; inks.csv's ids are only suggested in its ink_id cell (was: the header listed inks.csv)
    assert win._g4_ink_ids() == []
    sh = win.open_presets("inks")
    assert sh.ink_suggestions() == [TEST_INK, "TEST-INK-2-2026-11-02"]
    for i in (TEST_INK, "TEST-INK-2-2026-11-02"):
        sh.add_ink(i)
    sh.close_sheet()
    assert win._g4_ink_ids() == [TEST_INK, "TEST-INK-2-2026-11-02"]
    win.select_ink(TEST_INK)
    assert win.ink_btn.text() == TEST_INK
    assert win.settings.ink() == {"name": TEST_INK}                    # no value yet: [MISSING], never a typical one
    assert win.inks.values(TEST_INK) == {"dried_density_g_cm3": None, "solids_fraction": None,
                                         "active_fraction": None}
    _generate_pad(win)
    from ajslice.gui.electrode_card import MISSING_TEXT
    card = win.inspector.electrode
    assert wait(lambda: card.metrics is not None, 60)
    assert dict(card.texts())["Areal loading"] == MISSING_TEXT
    # the values typed in Settings › Ink go to the app's ink library for THIS ink
    flds = win.settings._ink_fields
    flds["dried_density_g_cm3"].setValue(2.0)
    flds["dried_density_g_cm3"].valueEdited.emit(2.0)
    flds["solids_fraction"].setValue(0.5)
    flds["solids_fraction"].valueEdited.emit(0.5)
    pump(0.1)
    assert win.inks.values(TEST_INK)["dried_density_g_cm3"] == 2.0
    again = PG.InkLibrary(win.inks.root)                                  # persisted (a new reader)
    assert again.values(TEST_INK) == {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "active_fraction": None}
    assert again.selected == TEST_INK                                     # (F4: a plain table — no per-value history)
    ink = win.settings.ink()
    assert ink["dried_density_g_cm3"] == 2.0 and ink["solids_fraction"] == 0.5
    from ajslice.electrode import electrode_metrics
    ref = electrode_metrics(win.ps.plan, win.ps.plan.profile, ink=ink)
    assert wait(lambda: card.metrics is not None and card.metrics.get("areal_loading_mg_cm2") is not None, 60)
    assert card.metrics["areal_loading_mg_cm2"] == pytest.approx(ref["areal_loading_mg_cm2"])
    # the Inks tab shows the values; editing a cell there writes the app data only
    sh = win.open_presets("inks")
    assert sh.edit_cell("TEST-INK-2-2026-11-02", "solids_fraction", "0.6")
    assert PG.InkLibrary(win.inks.root).values("TEST-INK-2-2026-11-02")["solids_fraction"] == 0.6
    assert (registry / "inks.csv").read_bytes() == inks_before          # inks.csv: never written
    assert not any("ink" in k.lower() for k in win.prefs.s.allKeys())   # the ink lives in the app data, not QSettings
    assert not list(registry.glob("*.json")) and sorted(p.name for p in registry.iterdir()) == ["inks.csv",
                                                                                                "prints.csv"]


def test_inks_csv_is_never_written(win, registry, tmp_path):
    before = {p.name: p.read_bytes() for p in registry.iterdir()}
    win.records_settings.set_folder(str(registry))
    win.select_ink(TEST_INK)
    win.inks.set_values(TEST_INK, {"dried_density_g_cm3": 3.0})
    sh = win.open_presets("inks")
    sh.refresh_inks()
    assert sh.edit_cell(TEST_INK, "notes", "TEST note")                 # (F4: a cell of the ink table)
    _plan, _lsp, pend = _pad_export(tmp_path)
    rs = win.open_log(str(pend))
    rs.fields["date"].setText("2026-11-05")
    assert rs.check_clicked() is not None and rs.append_clicked() is not None
    after = {p.name: p.read_bytes() for p in registry.iterdir()}
    assert after["inks.csv"] == before["inks.csv"]
    assert after["prints.csv"].startswith(before["prints.csv"])        # only prints.csv grew, by one row
    with pytest.raises(PG.PresetError):
        win.inks.set_values(TEST_INK, {"solids_fraction": 1.5})        # out of range: refused, nothing stored


# =========================================================================== #
# D5 — the report
# =========================================================================== #
def _pdf_text(path: Path) -> str:
    try:
        import pypdf
    except ImportError:                                                # pragma: no cover
        return ""
    t = "\n".join(p.extract_text() or "" for p in pypdf.PdfReader(str(path)).pages)
    t = t.replace("\ufb01", "fi").replace("\ufb02", "fl")                # the fonts' ligatures
    return re.sub(r"[ \t]+", " ", t)


def test_the_report_pdf_holds_the_name_profile_and_hashes(win, tmp_path):
    win.settings.confirm.setChecked(True)
    _generate_pad(win)
    sh = _export_all(win, report=True)
    name = win.ps.plan.name
    folder = win.dialogs.folder_path
    pdf = folder / f"{name}_report.pdf"
    assert wait(lambda: pdf.is_file() and getattr(win, "_g4_last_report", None) is not None, 120)
    r = win._g4_last_report
    assert 1 <= r.pages <= 12 and r.pages == RPT.count_pages(pdf)
    lsp_sha = hashlib.sha256((folder / f"{name}.lsp").read_bytes()).hexdigest()
    line = RPT.profile_line(win.ps.plan.profile)
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert line == "Process profile: 300 · arc diameter 30 µm · layer 2 µm · critical 40°"
    for t in (name, line, lsp_sha, f"{name}.lsp", "not logged yet", "(ours)"):
        assert t in r.text, t                                         # the document the PDF was printed from
    txt = _pdf_text(pdf)
    if txt:                                                           # pypdf: the PDF's own text
        flat = re.sub(r"\s+", "", txt)
        assert name in txt and lsp_sha in flat and "Processprofile:300" in flat
        assert "droplet30" in flat and "critical40" in flat
    assert sh.pending_path is not None and sh.pending_path.name in r.text


def test_a_report_without_an_ink_says_missing(tmp_path, qapp):
    from ajslice.generators import pad_2d
    from ajslice.rules.constraints import run_all_checks
    from ajslice.ui import _helpers as H
    from ajslice.gui.electrode_card import MISSING_TEXT, compute
    plan = pad_2d(0.4, None, p40(), layers=4)
    run_all_checks(plan)
    summary, _ = H.plan_summary_for(plan)
    inp = RPT.ReportInput(plan=plan, summary=summary, kind="param", electrode=compute(plan, plan.profile, {}), ink={})
    r = RPT.write_report(tmp_path / "r.pdf", inp)
    assert r.pages >= 1 and "[MISSING]" in r.text and MISSING_TEXT in r.text
    assert "Print record: not logged yet" in r.text and "Not exported yet" in r.text
    txt = _pdf_text(tmp_path / "r.pdf")
    if txt:
        assert "[MISSING]" in txt and plan.name in txt


# =========================================================================== #
# D6 — the guide and the help
# =========================================================================== #
def test_every_linked_anchor_is_a_heading_of_the_guide():
    heads = HP.sections()
    slugs = {s for _l, _t, s in heads}
    assert set(HP.SECTIONS.values()) <= slugs, set(HP.SECTIONS.values()) - slugs
    assert set(HP.SHEET_SECTIONS.values()) <= set(HP.SECTIONS)
    titles = [t for lv, t, _s in heads if lv == 2]
    assert titles[:11] == ["1. Quick start", "2. Sizes and the active profile", "3. Optimize for AJ",
                           "4. Watch it print and Save as video", "5. Parametric shapes",
                           "6. Calibration from images", "7. Presets and inks", "8. Projects and undo", "9. Batch",
                           "10. Print records", "11. Troubleshooting"]
    md = HP.GUIDE.read_text(encoding="utf-8")
    for link in re.findall(r"\]\(#([^)]+)\)", md):                    # the guide's own links
        assert link in slugs, link
    for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md):             # its pictures are committed
        assert (HP.DOCS / img).is_file(), img


def test_f1_opens_the_section_of_what_is_on_screen(win):
    assert [s.toString() for s in win.a_help.shortcuts()] == ["F1"]
    assert [s.toString() for s in win.a_keys.shortcuts()] == ["Ctrl+/"]
    win.a_help.trigger()
    v = win._help
    assert v is not None and v.isVisible() and v.current_section() == HP.SECTIONS["quick-start"]
    win.set_source("param")
    win.a_help.trigger()
    assert v.current_section() == HP.SECTIONS["parametric"]
    win.set_source("stl")
    sh = win.open_presets()
    pump(0.1)
    win.a_help.trigger()
    assert v.current_section() == HP.SECTIONS["presets"]
    btn = sh._help_btn                                                 # the sheet's ⓘ
    v.open_at("quick-start")
    btn.click()
    assert v.current_section() == HP.SECTIONS["presets"]
    sh.close_sheet()
    win.settings.search.setFocus()
    pump(0.05)
    win.a_help.trigger()
    assert v.current_section() == HP.SECTIONS["profile"]
    # the heading is at the top of the page shown
    b = v._block_for(HP.SECTIONS["profile"])
    assert b is not None and b.text() == "2. Sizes and the active profile"
    assert v.text.textCursor().block().text() == b.text()
    for key in HP.SECTIONS:
        assert v.open_at(key), key
    assert not v.open_at("no-such-section")
    v.close()


def test_the_guide_as_a_pdf(tmp_path, qapp):
    n = HP.guide_pdf(tmp_path / "USER_GUIDE.pdf")
    assert n >= 3 and RPT.count_pages(tmp_path / "USER_GUIDE.pdf") == n
    txt = _pdf_text(tmp_path / "USER_GUIDE.pdf")
    if txt:
        assert "Quick start" in txt and "Print records" in txt
    # every picture is embedded at its own size, not Qt's 16 px placeholder (v1.1 follow-up)
    pypdf = pytest.importorskip("pypdf")
    sizes = [im.image.size for pg in pypdf.PdfReader(str(tmp_path / "USER_GUIDE.pdf")).pages for im in pg.images]
    assert len(sizes) == 11 and all(w >= 600 for w, h in sizes), sizes


# =========================================================================== #
# E — print records
# =========================================================================== #
def test_the_pending_record_is_written_at_export_by_the_app(win, registry):
    win.records_settings.set_folder(str(registry))
    win.select_ink(TEST_INK)
    _generate_pad(win)
    sh = _export_all(win)
    name = win.ps.plan.name
    p = win.dialogs.folder_path / f"{name}.print_record.json"
    assert p.is_file() and sh.pending_path == p and sh.record_banner.isVisibleTo(sh)
    rec = R.load_pending(p)
    row = rec["row"]
    assert row["lab_name"] == name and row["nozzle_diameter_um"] == "300" and row["lisp_script"].endswith(".lsp")
    assert row["ink_id"] == TEST_INK                                   # the ink picked in the header
    for f in UNKNOWN:
        assert row[f] == "", f
    lsp = win.dialogs.folder_path / f"{name}.lsp"
    assert R.sha256_file(lsp) in " ".join(rec["app_notes"])
    assert {f["file"] for f in rec["export"]["files"]} >= {f"{name}.lsp"}
    # without an ink the ink_id stays empty
    win.select_ink(None)
    win.dialogs.folder_path = win.dialogs.tmp / "folder2"
    _export_all(win)
    assert R.load_pending(win.dialogs.folder_path / f"{name}.print_record.json")["row"]["ink_id"] == ""


def test_the_pending_record_is_written_by_cli_write_outputs(tmp_path):
    from ajslice.cli import main
    out = tmp_path / "out"
    assert main(["gen", "pad", "--dia", "0.4", "--droplet", "30", "--layer", "2", "--crit", "40",
                 "--out", str(out), "--name", "TEST_Pad"]) == 0
    p = out / "TEST_Pad.print_record.json"
    rec = R.load_pending(p)
    assert rec["row"]["lab_name"] == "TEST_Pad" and rec["row"]["lisp_script"] == str(out / "TEST_Pad.lsp")
    for f in UNKNOWN + ("ink_id",):
        assert rec["row"][f] == "", f
    # a re-export replaces it and keeps the earlier record's logged print_ids
    reg = tmp_path / "registry"
    reg.mkdir()
    (reg / "prints.csv").write_bytes((HEADER_TEXT + "\n").encode())
    r = R.append_print(reg / "prints.csv", R.apply_sets(R.load_pending(p), ["date=2026-11-05"]),
                       confirm=lambda _p: True)
    R.mark_logged(R.load_pending(p), r)
    assert main(["gen", "pad", "--dia", "0.4", "--droplet", "30", "--layer", "2", "--crit", "40", "--layers", "2",
                 "--out", str(out), "--name", "TEST_Pad", "--overwrite"]) == 0
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["logged"] == [] and d["previous_exports"][0]["logged"][0]["print_id"] == "P-2026-11-05-01"


def _fill_and_log(win, registry, tmp_path, **vals):
    win.records_settings.set_folder(str(registry))
    _plan, _lsp, pend = _pad_export(tmp_path)
    sh = win.open_log(str(pend))
    for k, v in vals.items():
        w = sh.fields[k]
        w.setCurrentText(v) if hasattr(w, "setCurrentText") else w.setText(v)
    return sh


def test_the_log_form_row_is_the_row_appended_and_old_bytes_stay(win, registry, tmp_path):
    pc = registry / "prints.csv"
    old_row = ("P-2026-10-01-01,WavyWall,2026-10-01,A. User,battery-printing,,,PA,40,16,,300,3,0.25,,,,20,"
               "tools/autolisp/x.lsp,,none,,,hand-written")
    pc.write_bytes((HEADER_TEXT + "\r\n" + old_row + "\r\n").encode())     # CRLF, as Excel writes it
    old = pc.read_bytes()
    sh = _fill_and_log(win, registry, tmp_path, date="2026-11-05", operator="TEST", ink_id=TEST_INK,
                       atomizer="PA", sheath_flow_sccm="40", atomizer_flow_sccm="16", standoff_mm="3")
    assert "2.50" in sh.fr.text() and "never stored" in sh.fr.text()  # computed, shown
    sh.add_outcome_row("layers 0–1", "pass")
    sh.add_outcome_row("layers 2–3", "fail")
    sh.set_images([str(tmp_path / "img_001.jpg")])
    prep = sh.check_clicked()
    assert prep is not None and sh.confirm_box.isVisibleTo(sh) and "Append this row" in sh.confirm_title.text()
    shown = dict(prep.row)
    assert sh.row_text.toPlainText().splitlines()[:len(R.PRINTS_HEADER)] == R.row_lines(shown)
    res = sh.append_clicked()
    assert res is not None and res.print_id == "P-2026-11-05-01"
    new = pc.read_bytes()
    assert new.startswith(old) and new.count(b"\r\n") == old.count(b"\r\n") + 1       # one row, old bytes kept
    rows = R.read_prints(pc)
    assert len(rows) == 2 and rows[0]["notes"] == "hand-written"
    assert [rows[1][k] for k in R.PRINTS_HEADER] == [shown[k] for k in R.PRINTS_HEADER]   # = the row shown
    assert rows[1]["ink_id"] == TEST_INK and rows[1]["sheath_flow_sccm"] == "40"
    side = res.outcome_path
    assert side is not None and side.name == "P-2026-11-05-01.outcome.json"
    oc = json.loads(side.read_text(encoding="utf-8"))
    assert oc["features"] == [{"feature": "layers 0–1", "result": "pass"}, {"feature": "layers 2–3", "result": "fail"}]
    assert oc["images"] == [str(tmp_path / "img_001.jpg")] and not (tmp_path / "img_001.jpg").exists()  # linked only
    assert "1/2 features pass (fail: layers 2–3)" in rows[1]["notes"]
    assert sh.result_banner.isVisibleTo(sh) and "P-2026-11-05-01" in sh.result_banner._text.text()


def test_empty_stays_empty_and_the_focusing_ratio_is_not_a_column(win, registry, tmp_path):
    sh = _fill_and_log(win, registry, tmp_path, date="2026-11-06", sheath_flow_sccm="45", atomizer_flow_sccm="15")
    assert "3.00" in sh.fr.text()
    prep = sh.check_clicked()
    res = sh.append_clicked()
    assert res is not None
    with open(registry / "prints.csv", encoding="utf-8", newline="") as fh:
        rd = list(csv.reader(fh))
    assert rd[0] == list(R.PRINTS_HEADER) and not any("focus" in c.lower() for c in rd[0])
    row = dict(zip(rd[0], rd[-1]))
    for f in UNKNOWN:
        if f not in ("sheath_flow_sccm", "atomizer_flow_sccm"):
            assert row[f] == "", f                                    # never typed: empty, never a typical value
    assert row["ink_id"] == ""                                       # no ink picked: empty
    # v1.3 (2026-11-07, dated edit): the notes name the app's version ("ajslice 1.3.0"), so the focus value 3.0 is
    # looked for as a number of its own.  Was: "3.0" not in row["notes"].
    assert not re.search(r"(?<![\d.])3\.0", row["notes"]) and "focus" not in row["notes"].lower()
    assert prep.row == {k: row[k] for k in R.PRINTS_HEADER}


def test_a_header_mismatch_or_a_lock_is_said_and_nothing_written(win, registry, tmp_path):
    pc = registry / "prints.csv"
    pc.write_bytes(b"print_id,lab_name,date\n")
    before = pc.read_bytes()
    sh = _fill_and_log(win, registry, tmp_path, date="2026-11-05")
    assert sh.check_clicked() is None
    assert sh.result_banner.isVisibleTo(sh) and "header" in sh.result_banner._title.text()
    assert "Nothing was written" in sh.result_banner._text.text() and pc.read_bytes() == before
    pc.write_bytes((HEADER_TEXT + "\n").encode())
    before = pc.read_bytes()
    prep = sh.check_clicked()
    assert prep is not None
    lock = pc.with_name(pc.name + R.LOCK_SUFFIX)
    lock.write_text("another ajslice")
    assert sh.append_clicked() is None
    assert "another ajslice" in sh.result_banner._text.text() and pc.read_bytes() == before
    assert not list(tmp_path.rglob("*.outcome.json"))
    lock.unlink()
    pc.write_bytes(before + b"P-2026-11-05-01,x,2026-11-05" + b"," * 21 + b"\n")   # someone else logged meanwhile
    sh.check_clicked()
    pc.write_bytes(before)                                            # …and the file changes after the row is shown
    assert sh.append_clicked() is None and pc.read_bytes() == before


def test_the_prints_tab_lists_the_row_filters_and_exports(win, registry, tmp_path):
    for d, ink in (("2026-11-04", TEST_INK), ("2026-11-05", "TEST-INK-2-2026-11-02")):
        sh = _fill_and_log(win, registry, tmp_path, date=d, ink_id=ink, sheath_flow_sccm="40",
                           atomizer_flow_sccm="20")
        sh.check_clicked()
        assert sh.append_clicked() is not None
    ps = win.open_prints()
    assert ps.tabs.currentIndex() == 1
    rows = ps.shown_rows
    assert [r["print_id"] for r in rows] == ["P-2026-11-05-01", "P-2026-11-04-01"]   # newest first
    assert rows[0]["fr"] == "2.00"                                    # computed for display
    ps.f_ink.setCurrentIndex(ps.f_ink.findData(TEST_INK))
    assert [r["print_id"] for r in ps.shown_rows] == ["P-2026-11-04-01"]
    ps.f_ink.setCurrentIndex(0)
    ps.f_from.setText("2026-11-05")
    assert [r["print_id"] for r in ps.shown_rows] == ["P-2026-11-05-01"]
    ps.f_from.setText("")
    ps.f_lab.setText("nothing like it")
    assert ps.shown_rows == []
    ps.f_lab.setText("TEST_Pad")
    out = ps.export_csv(tmp_path / "analysis.csv")
    got = list(csv.DictReader(io.StringIO(out.read_text(encoding="utf-8"))))
    assert [g["print_id"] for g in got] == ["P-2026-11-05-01", "P-2026-11-04-01"] and list(got[0]) == list(
        R.PRINTS_HEADER)
    before = (registry / "prints.csv").read_bytes()
    assert ps.export_csv(registry / "prints.csv") is None and ps.export_csv(registry / "copy.csv") is None
    assert (registry / "prints.csv").read_bytes() == before and not (registry / "copy.csv").exists()
    ps.prints_table.selectRow(0)
    ps.reveal_clicked()
    assert win.dialogs.revealed and win.dialogs.revealed[-1] == tmp_path / "export"


def test_settings_records_and_the_menu(win, registry):
    assert win.records_settings is not None and "records" in win.settings.groups()
    sev, text = RP.registry_status(None)
    assert sev == "info" and "[MISSING]" in text
    win.records_settings.set_folder(str(registry / "prints.csv"))     # a prints.csv path → its folder
    assert win.records_settings.folder() == str(registry) and win.prefs.get(RP.K_REGISTRY) == str(registry)
    assert "header OK" in win.records_settings.status.text() and "2 ink(s)" in win.records_settings.status.text()
    texts = [a.text() for a in win.menu.actions()]
    for t in ("Presets && inks…", "Report…", "Log this print…", "Prints…", "User guide"):
        assert t in texts, t
    for a in (win.a_presets, win.a_report, win.a_log, win.a_prints, win.a_help):
        assert a.receivers("2triggered(bool)") > 0 or a.receivers("2triggered()") > 0


def test_the_photo_pages_fit_saves_a_new_version_naming_the_images(win, tmp_path):
    """Calibrate from images › Fit this sheet (its fitDone signal, wired when the sheet is shown) → the next version
    of <base>-measured, its measured notes naming the image sheet and its SHA-256."""
    from ajslice import calibration as CAL
    _plan, feats = CAL.coupon(win.settings.state().prof)
    out = tmp_path / "calib_out"
    out.mkdir()
    csv_p = out / "measurements.csv"
    csv_p.write_text(_filled_csv(feats), encoding="utf-8")
    sh = win.open_calib_images()
    pump(0.1)
    sh.fitDone.emit(str(csv_p), "coupon")
    pump(0.1)
    info = win.presets.get("300-measured_v01")
    assert info is not None and info.doc["origin"] == "photo fit" and info.doc["source"]["kind"] == "photos"
    sha = hashlib.sha256(csv_p.read_bytes()).hexdigest()
    assert info.doc["source"]["sha256"] == sha
    note = info.entry["notes"]["layer_height_um"]
    assert note.startswith("measured") and "from images: measurements.csv" in note and sha[:12] in note
    sh.fitDone.emit(str(csv_p), "coupon")                              # the same sheet again: no second version
    pump(0.1)
    assert [p.name for p in win.presets.dir.glob("*.json")] == ["300-measured_v01.json"]
    sh.close_sheet()


def test_report_from_the_menu_writes_where_you_pick(win):
    _generate_pad(win)
    win.open_report()
    p = win.dialogs.saved[-1]
    assert p.name == f"{win.ps.plan.name}_report.pdf"
    assert wait(lambda: p.is_file() and getattr(win, "_g4_last_report", None) is not None, 120)
    r = win._g4_last_report
    assert r.pages >= 1 and "Not exported yet" in r.text and "Print record: not logged yet" in r.text


def test_use_and_an_ink_pick_are_one_undo_step_and_the_ink_travels_with_a_project(win, registry, tmp_path):
    """The undo: *Use* a preset and picking an ink are ONE step each; undo brings the previous ink back
    without writing its values into the other one.  G3's project keeps the ink by its id (Settings › Ink); the
    registry folder and the preset library are app-wide (QSettings / the app data)."""
    win.records_settings.set_folder(str(registry))
    win.inks.set_values(TEST_INK, {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5})
    win.pick_ink(TEST_INK)
    assert win.undo.stack.undo_text().startswith("Ink")
    win.pick_ink("TEST-INK-2-2026-11-02")
    assert win.current_ink_id() == "TEST-INK-2-2026-11-02" and win.settings.ink() == {"name": "TEST-INK-2-2026-11-02"}
    win.do_undo()
    assert win.current_ink_id() == TEST_INK and win.ink_btn.text() == TEST_INK
    assert win.settings.ink()["dried_density_g_cm3"] == 2.0
    assert win.inks.values("TEST-INK-2-2026-11-02") == {"dried_density_g_cm3": None, "solids_fraction": None,
                                                         "active_fraction": None}      # never another ink's values
    # Use a preset: one step; undo restores the header's preset
    sh = win.open_presets()
    sh.refresh(select="300-LFP")
    n0 = len(win.undo.stack.done)
    sh.b_use.click()
    pump(0.1)
    assert win.settings.nozzle() == "300-LFP" and len(win.undo.stack.done) == n0 + 1
    assert win.undo.stack.undo_text() == "Preset 300 → 300-LFP"
    sh.close_sheet()
    win.do_undo()
    assert win.settings.nozzle() == 300
    # the project keeps the ink by its id
    win.save_project_as()
    proj = win.project_path
    assert proj is not None and proj.is_file()
    win.pick_ink(None)
    assert win.current_ink_id() is None
    win.open_project(str(proj))
    settle(win)
    assert wait(lambda: win.current_ink_id() == TEST_INK, 30)
    assert win.ink_btn.text() == TEST_INK and win.settings.ink()["solids_fraction"] == 0.5
    assert win.records_settings.folder() == str(registry)              # app-wide, untouched by the project
