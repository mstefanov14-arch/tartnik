"""
v1.1 Phases 3-4: print records (E core), batch runs (F), About / What's new / the opt-in update check and
the Windows per-user installer (D2).

* records — a temp prints.csv with the exact header: append + print_id numbering on one date (next free = highest
  + 1), a header mismatch refused (the difference named), the old rows' bytes unchanged (LF, CRLF, BOM, no final
  newline), an empty field stays empty, the focusing ratio is never a column (nor typed), confirmation required (y/N
  on stdin; no --yes), the outcome sidecar, a re-logged export does not inherit the last print's values;
* batch — slice and optimize modes on SYNTHETIC fixtures, a file that fails to load is reported (not fatal), resume
  skips finished files (--force / a changed file / a cancelled job run again), the csv / html contents, --export off
  writes nothing per file, the input folder is never written to, the per-job timeout, ONE active profile (optimize
  refuses a value it would not use);
* D2 — the feed parser and the check (file:// and a local http.server; silent on failure, 5 s timeout), What's new
  from docs/CHANGELOG.md, licences read from the installed metadata and from an ffmpeg executable's own strings, the
  NSIS script compiled on a small stand-in bundle (makensis; 7z lists it), the signing hook skipped without its
  settings; GUI (xvfb): About, What's new, Settings › App, the menu entries, the Batch sheet (run, cancel).

SYNTHETIC inputs only: the committed fixtures/synthetic + fixtures/optimizer/synthetic meshes, files made here.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import csv
import http.server
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ajslice import appinfo as AI
from ajslice import batch as B
from ajslice import cli
from ajslice import records as R
from ajslice.generators import pad_2d
from ajslice.model import ProcessProfile

REPO = Path(__file__).resolve().parents[2]
SYNTH = REPO / "fixtures" / "synthetic"
OPT_SYNTH = REPO / "fixtures" / "optimizer" / "synthetic"
PKG_WIN = REPO / "packaging" / "windows"
#: v1.2 (2026-11-05): the installer shows the Tartnik icon from the bundle (MUI_ICON) — the stand-in has it
ICO_BYTES = (REPO / "ajslice" / "gui" / "icons" / "app" / "tartnik.ico").read_bytes()
#: The registry/prints.csv header as the brief gives it (2026-11-02)
HEADER_TEXT = ("print_id,lab_name,date,operator,area,purpose,ink_id,atomizer,sheath_flow_sccm,atomizer_flow_sccm,"
               "exhaust_flow_sccm,nozzle_diameter_um,standoff_mm,stage_speed_mm_s,platen_temp_C,ink_bath_temp_C,"
               "ua_drive,layers,lisp_script,printer_program,compensation,post_process,sample_ids,notes")
UNKNOWN_FIELDS = ("operator", "area", "purpose", "ink_id", "atomizer", "sheath_flow_sccm", "atomizer_flow_sccm",
                  "exhaust_flow_sccm", "standoff_mm", "stage_speed_mm_s", "platen_temp_C", "ink_bath_temp_C",
                  "ua_drive", "printer_program", "post_process", "sample_ids")


def p40():
    """The app profile: preset 300 with his values (droplet 30 µm, layer 2 µm, critical 40°)."""
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def yes(_prep) -> bool:
    return True


# --------------------------------------------------------------------------- #
# E — print records
# --------------------------------------------------------------------------- #
@pytest.fixture
def prints_csv(tmp_path):
    p = tmp_path / "registry" / "prints.csv"
    p.parent.mkdir()
    p.write_bytes((HEADER_TEXT + "\n").encode())
    return p


@pytest.fixture
def export(tmp_path):
    """A real (synthetic) export: a 4-layer pad .lsp + its pending record."""
    from ajslice.lisp.emit import emit_lisp
    out = tmp_path / "export"
    out.mkdir()
    plan = pad_2d(0.4, None, p40(), layers=4)
    lsp = emit_lisp(plan, out).path
    rec = R.pending_record(plan, p40(), [lsp], when=__import__("datetime").datetime(2026, 11, 5, 14, 0).astimezone())
    path = R.write_pending(rec)
    return {"plan": plan, "lsp": lsp, "record": rec, "path": path, "dir": out}


def test_header_constant_is_the_registry_header():
    assert ",".join(R.PRINTS_HEADER) == HEADER_TEXT
    assert not any(c in R.PRINTS_HEADER for c in R.NEVER_STORED)          # the focusing ratio is not a column


def test_pending_record_prefills_only_what_the_app_knows(export):
    rec = R.load_pending(export["path"])
    row = rec["row"]
    assert export["path"].name == export["lsp"].stem + ".print_record.json"
    assert export["path"].parent == export["lsp"].parent
    assert row["lab_name"] == export["plan"].name and row["date"] == "2026-11-05"
    assert row["nozzle_diameter_um"] == "300" and row["layers"] == "4" and row["compensation"] == "none"
    assert row["lisp_script"] == str(export["lsp"])
    assert row["print_id"] == ""
    for f in UNKNOWN_FIELDS:                                              # never a guess
        assert row[f] == "", f
    notes = " ".join(rec["app_notes"])
    assert R.sha256_file(export["lsp"]) in notes and export["lsp"].name in notes
    assert "profile 300" in notes and "droplet 30 um (yours)" in notes and "critical angle 40 deg (yours)" in notes
    assert "focus" not in notes.lower()
    assert "focus_ratio" not in (rec["profile"] or {})


def test_nozzle_diameter_from_the_preset_label():
    assert R.nozzle_diameter_um(ProcessProfile.from_nozzle("300-LFP")) == 300.0
    assert R.nozzle_diameter_um(ProcessProfile.from_nozzle(150)) == 150.0
    assert R.nozzle_diameter_um({"nozzle_um": "X", "preset_label": "no size here"}) is None


def test_append_and_print_id_numbering_on_one_date(prints_csv, export):
    rec = R.load_pending(export["path"])
    ids = []
    for _ in range(2):
        r = R.append_print(prints_csv, json.loads(json.dumps(rec)), confirm=yes)
        ids.append(r.print_id)
    assert ids == ["P-2026-11-05-01", "P-2026-11-05-02"]
    other = json.loads(json.dumps(rec))
    R.apply_sets(other, ["date=2026-11-06"])
    assert R.append_print(prints_csv, other, confirm=yes).print_id == "P-2026-11-06-01"
    # a hand-written row with a gap: the next free number is one more than the highest (numbers are never reused)
    with open(prints_csv, "ab") as fh:
        fh.write(b"P-2026-11-05-07,hand,2026-11-05" + b"," * 21 + b"\n")
    assert R.append_print(prints_csv, json.loads(json.dumps(rec)), confirm=yes).print_id == "P-2026-11-05-08"
    rows = R.read_prints(prints_csv)
    assert [r["print_id"] for r in rows] == ["P-2026-11-05-01", "P-2026-11-05-02", "P-2026-11-06-01",
                                             "P-2026-11-05-07", "P-2026-11-05-08"]
    assert R.next_print_id([], "2026-12-01") == "P-2026-12-01-01"
    with pytest.raises(R.RecordError):
        R.next_print_id([], "05/11/2026")


@pytest.mark.parametrize("bad, word", [
    (HEADER_TEXT.replace(",ua_drive", ""), "missing ua_drive"),
    (HEADER_TEXT + ",focusing_ratio", "not expected 'focusing_ratio'"),
    (HEADER_TEXT.replace("print_id,lab_name", "lab_name,print_id"), "different order"),
    (HEADER_TEXT.replace("notes", "Notes"), "missing notes"),
# 2026-12-11 (1.9): explicit ids, the ones the tier list names, so that the fast tier selects these tests on any
# machine (pytest does not build the same ids from these long strings everywhere)
], ids=["bad0-missing ua_drive", "bad1-not expected 'focusing_ratio'", "bad2-different order", "bad3-missing notes"])
def test_header_mismatch_is_refused_and_named(tmp_path, export, bad, word):
    p = tmp_path / "prints.csv"
    p.write_bytes((bad + "\n").encode())
    before = p.read_bytes()
    with pytest.raises(R.HeaderMismatch) as ei:
        R.append_print(p, R.load_pending(export["path"]), confirm=yes)
    assert word in str(ei.value) and "nothing written" in str(ei.value)
    assert p.read_bytes() == before
    assert not list(tmp_path.glob(".prints.csv.*")) and not (tmp_path / ("prints.csv" + R.LOCK_SUFFIX)).exists()


@pytest.mark.parametrize("newline, bom, final", [("\n", False, True), ("\r\n", False, True), ("\r\n", True, True),
                                                 ("\n", False, False)])
def test_old_rows_bytes_unchanged(tmp_path, export, newline, bom, final):
    p = tmp_path / "prints.csv"
    old_rows = [HEADER_TEXT,
                'P-2026-10-01-01,WavyWall,2026-10-01,A. User,battery-printing,"test, with comma",,PA,40,16,,300,3,0.25,'
                '60,,,20,tools/autolisp/WavyWall.lsp,,none,"dried 1 h, 80 °C",,"said ""ok"""']
    text = newline.join(old_rows) + (newline if final else "")
    old = (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")
    p.write_bytes(old)
    res = R.append_print(p, R.load_pending(export["path"]), confirm=yes)
    new = p.read_bytes()
    assert new.startswith(old)                                            # the old bytes, exactly
    tail = new[len(old):]
    if not final:
        assert tail.startswith(newline.encode())
    assert tail.endswith(newline.encode()) and tail.count(b"\n") == (2 if not final else 1)
    rows = R.read_prints(p)
    assert len(rows) == 2 and rows[0]["notes"] == 'said "ok"' and rows[0]["purpose"] == "test, with comma"
    assert rows[1]["print_id"] == res.print_id == "P-2026-11-05-01"


def test_an_empty_field_stays_empty_and_typed_values_land(prints_csv, export):
    rec = R.load_pending(export["path"])
    R.apply_sets(rec, ["sheath_flow_sccm=40", "atomizer_flow_sccm=16", "ink_id=LFP-INK-8-2026-09-20",
                       "notes=first try, light overspray"])
    R.append_print(prints_csv, rec, confirm=yes)
    with open(prints_csv, newline="", encoding="utf-8") as fh:
        row = list(csv.DictReader(fh))[0]
    assert row["sheath_flow_sccm"] == "40" and row["atomizer_flow_sccm"] == "16"
    for f in ("operator", "exhaust_flow_sccm", "standoff_mm", "stage_speed_mm_s", "platen_temp_C",
              "ink_bath_temp_C", "atomizer", "ua_drive", "sample_ids", "post_process", "printer_program"):
        assert row[f] == "", f
    assert row["notes"].startswith("first try, light overspray | ajslice: lsp ")
    assert R.focusing_ratio(row) == pytest.approx(2.5)                    # computed for display, never stored


def test_focusing_ratio_is_never_written_or_typed(prints_csv, export):
    rec = R.load_pending(export["path"])
    for s in ("focusing_ratio=2.5", "focus_ratio=2.5"):
        with pytest.raises(R.RecordError, match="computed from the flows"):
            R.apply_sets(rec, [s])
    with pytest.raises(R.RecordError, match="not a prints.csv column"):
        R.apply_sets(rec, ["colour=red"])
    with pytest.raises(R.RecordError, match="print_id is assigned"):
        R.apply_sets(rec, ["print_id=P-2026-11-05-99"])
    with pytest.raises(R.RecordError, match="must be a number"):
        R.apply_sets(rec, ["sheath_flow_sccm=forty"])
    R.append_print(prints_csv, rec, confirm=yes)
    text = prints_csv.read_text(encoding="utf-8")
    assert text.splitlines()[0] == HEADER_TEXT                             # still the 24 columns
    row = R.read_prints(prints_csv)[0]
    assert len(row) == 24 and "focus" not in row["notes"].lower()          # not even the preset's intended value


def test_confirmation_is_required(prints_csv, export):
    rec = R.load_pending(export["path"])
    before = prints_csv.read_bytes()
    with pytest.raises(R.RecordError, match="only after the user confirms"):
        R.append_print(prints_csv, rec, confirm=False)
    assert R.append_print(prints_csv, rec, confirm=lambda prep: False) is None
    assert prints_csv.read_bytes() == before


def test_cli_records_log_asks_y_n_on_stdin(prints_csv, export, monkeypatch, capsys):
    argv = ["records", "log", "--csv", str(prints_csv), "--from", str(export["path"]), "--set", "sheath_flow_sccm=40"]
    before = prints_csv.read_bytes()
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))                  # Enter = No
    assert cli.main(argv) == 1
    assert prints_csv.read_bytes() == before
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))                    # EOF = No
    assert cli.main(argv) == 1
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "Append this row to prints.csv? [y/N]" in out and "logged P-2026-11-05-01" in out
    assert "stage_speed_mm_s    (empty)" in out
    assert len(R.read_prints(prints_csv)) == 1
    # the pending record notes the print but keeps no typed value for the next print of the same export
    rec = json.loads(export["path"].read_text(encoding="utf-8"))
    assert rec["logged"][0]["print_id"] == "P-2026-11-05-01" and rec["row"]["sheath_flow_sccm"] == ""
    assert cli.main(["records", "list", "--csv", str(prints_csv)]) == 0
    assert "P-2026-11-05-01" in capsys.readouterr().out
    with pytest.raises(SystemExit):                                       # there is no --yes
        cli.main(argv + ["--yes"])


def test_outcome_sidecar_is_written_next_to_the_export_and_referenced(prints_csv, export, tmp_path):
    rec = R.load_pending(export["path"])
    outcome = {"features": [{"feature": "pad", "result": "pass"}, {"feature": "outline", "result": "fail"}],
               "images": [str(tmp_path / "raw" / "img1.jpg")], "photo_calibration": {"csv": "measurements.csv"},
               "notes": "outline lifted"}
    res = R.append_print(prints_csv, rec, confirm=yes, outcome=outcome)
    side = export["dir"] / f"{res.print_id}.outcome.json"
    assert res.outcome_path == side and side.is_file()
    d = json.loads(side.read_text(encoding="utf-8"))
    assert d["print_id"] == res.print_id and d["features"][1]["result"] == "fail"
    note = R.read_prints(prints_csv)[0]["notes"]
    assert "outcome: 1/2 features pass (fail: outline); 1 image(s); photo calibration measurements.csv" in note
    assert side.name in note
    # a failed append leaves no sidecar behind
    bad = tmp_path / "bad.csv"
    bad.write_text("print_id,notes\n", encoding="utf-8")
    with pytest.raises(R.HeaderMismatch):
        R.append_print(bad, rec, confirm=yes, outcome=outcome)
    assert sorted(p.name for p in export["dir"].glob("*.outcome.json")) == [side.name]


def test_two_writers_are_kept_apart(prints_csv, export):
    lock = prints_csv.with_name(prints_csv.name + R.LOCK_SUFFIX)
    lock.write_text("other")
    before = prints_csv.read_bytes()
    with pytest.raises(R.RecordError, match="another ajslice is logging"):
        R.append_print(prints_csv, R.load_pending(export["path"]), confirm=yes)
    assert prints_csv.read_bytes() == before
    lock.unlink()
    # the file changing while the user confirms → nothing written
    def sneaky(prep):
        with open(prints_csv, "ab") as fh:
            fh.write(b"P-2026-11-05-01,x,2026-11-05" + b"," * 21 + b"\n")
        return True
    with pytest.raises(R.RecordError, match="changed while"):
        R.append_print(prints_csv, R.load_pending(export["path"]), confirm=sneaky)
    assert len(R.read_prints(prints_csv)) == 1


# --------------------------------------------------------------------------- #
# F — batch runs
# --------------------------------------------------------------------------- #
@pytest.fixture
def batch_in(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    for n in ("SYNTH_cyl_vertical_d60_h400.stl", "SYNTH_cyl_tilt30_d60_h400.stl"):
        shutil.copy(SYNTH / n, d / n)
    shutil.copy(SYNTH / "SYNTH_tiny_cyl_d6_h40.stl", d / "part & co.stl")       # a name that needs escaping
    (d / "broken.stl").write_bytes(b"solid nothing\nendsolid\n")
    return d


def _listing(d: Path) -> dict:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def _batch(args, capsys=None) -> int:
    return cli.main(["batch", *map(str, args)])


SLICE_ARGS = ["--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40", "--max-height", "100"]


def test_batch_slice_reports_a_bad_file_and_writes_nothing_per_file(batch_in, tmp_path, capsys):
    before = _listing(batch_in)
    out = tmp_path / "out"
    t0 = time.monotonic()
    rc = _batch([batch_in, *SLICE_ARGS, "--out", out])
    dt_s = time.monotonic() - t0
    assert rc == 1                                                        # a file did not run / a FAIL verdict
    assert _listing(batch_in) == before                                   # the input folder is never written to
    assert sorted(p.name for p in out.iterdir()) == [B.STATE_NAME, B.SUMMARY_CSV, B.SUMMARY_HTML]
    st = json.loads((out / B.STATE_NAME).read_text(encoding="utf-8"))
    jobs = {Path(j["input"]).name: j for j in st["jobs"].values()}
    assert jobs["broken.stl"]["status"] == "error" and "broken.stl" in jobs["broken.stl"]["reason"]
    v = jobs["SYNTH_cyl_vertical_d60_h400.stl"]["result"]
    assert jobs["SYNTH_cyl_vertical_d60_h400.stl"]["status"] == "done" and v["verdict"] == "OK"
    assert v["fail_layers"] == 0 and v["ok_layers"] == v["layers"] == 50 and v["features"] == 50
    t = jobs["SYNTH_cyl_tilt30_d60_h400.stl"]["result"]
    assert t["verdict"] == "FAIL" and t["fail_layers"] > 0
    for j in st["jobs"].values():                                         # one active profile for every job
        if j.get("argv"):
            assert j["argv"][0] == "slice" and "--yes" not in j["argv"]
            assert j["argv"][j["argv"].index("--crit") + 1] == "40.0" and "--nozzle" in j["argv"]
    print(f"batch slice of 4 files: {dt_s:.1f} s")


def test_batch_summary_csv_and_html(batch_in, tmp_path):
    out = tmp_path / "out"
    _batch([batch_in, *SLICE_ARGS, "--out", out])
    rows = list(csv.DictReader(io.StringIO((out / B.SUMMARY_CSV).read_text(encoding="utf-8"))))
    assert list(rows[0]) == list(B.CSV_COLUMNS)
    by = {Path(r["file"]).name: r for r in rows}
    assert set(by) == {"broken.stl", "part & co.stl", "SYNTH_cyl_tilt30_d60_h400.stl",
                       "SYNTH_cyl_vertical_d60_h400.stl"}
    ok = by["SYNTH_cyl_vertical_d60_h400.stl"]
    assert ok["status"] == "done" and ok["verdict"] == "OK" and ok["fail_layers"] == "0" and ok["ok_layers"] == "50"
    assert float(ok["print_time_ours_s"]) > 0 and float(ok["seconds"]) > 0 and ok["features"] == "50"
    assert by["broken.stl"]["status"] == "error" and by["broken.stl"]["reason"]
    h = (out / B.SUMMARY_HTML).read_text(encoding="utf-8")
    assert h.startswith("<!doctype html>") and "<table>" in h and "<script" not in h
    assert "src=" not in h and "href=" not in h and "@import" not in h       # self-contained
    assert "part &amp; co.stl" in h and "part & co.stl" not in h
    assert "Print time (ours)" in h and 'class="OK"' in h and 'class="FAIL"' in h


def test_batch_resume_skips_finished_files(batch_in, tmp_path, capsys):
    out = tmp_path / "out"
    _batch([batch_in, *SLICE_ARGS, "--out", out])
    st1 = json.loads((out / B.STATE_NAME).read_text(encoding="utf-8"))
    capsys.readouterr()
    _batch([batch_in, *SLICE_ARGS, "--out", out])
    st2 = json.loads((out / B.STATE_NAME).read_text(encoding="utf-8"))
    assert all(st2["jobs"][k].get("started") == st1["jobs"][k].get("started") for k in st1["jobs"])
    assert capsys.readouterr().out.count("finished earlier") == 4
    # a cancelled job and a changed file run again; the rest stay
    k_cancel = next(k for k, j in st2["jobs"].items() if j["input"].endswith("tilt30_d60_h400.stl"))
    st2["jobs"][k_cancel]["status"] = "cancelled"
    (out / B.STATE_NAME).write_text(json.dumps(st2), encoding="utf-8")
    shutil.copy(SYNTH / "SYNTH_cyl_tilt60_d60_h400.stl", batch_in / "SYNTH_cyl_vertical_d60_h400.stl")
    _batch([batch_in, *SLICE_ARGS, "--out", out])
    st3 = json.loads((out / B.STATE_NAME).read_text(encoding="utf-8"))
    rerun = sorted(Path(j["input"]).name for k, j in st3["jobs"].items()
                   if j.get("started") != st1["jobs"][k].get("started"))
    assert rerun == ["SYNTH_cyl_tilt30_d60_h400.stl", "SYNTH_cyl_vertical_d60_h400.stl"]
    # other settings in the same folder are refused; --force runs everything again
    assert _batch([batch_in, *SLICE_ARGS[:-1], "120", "--out", out]) == 2
    assert "other settings" in capsys.readouterr().err
    _batch([batch_in, *SLICE_ARGS, "--out", out, "--force"])
    st4 = json.loads((out / B.STATE_NAME).read_text(encoding="utf-8"))
    assert all(st4["jobs"][k].get("started") != st3["jobs"][k].get("started") for k in st3["jobs"]
               if st3["jobs"][k].get("started"))


def test_batch_out_inside_an_input_folder_is_refused(batch_in, capsys):
    before = _listing(batch_in)
    assert _batch([batch_in, *SLICE_ARGS, "--out", batch_in / "results"]) == 2
    assert "never written to" in capsys.readouterr().err
    assert _listing(batch_in) == before and not (batch_in / "results").exists()


def test_batch_per_job_timeout(tmp_path, monkeypatch):
    import tempfile
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))              # the jobs' private folders go here
    d = tmp_path / "m"
    d.mkdir()
    shutil.copy(SYNTH / "SYNTH_cyl_vertical_d60_h400.stl", d / "a.stl")
    spec = B.BatchSpec(mode="slice", profile={"nozzle": 300, "droplet": 30.0, "layer": 2.0, "crit": 40.0},
                       size={"max_height": 100.0}, timeout_s=0.3)
    inputs, _ = B.collect_inputs([d])
    t0 = time.monotonic()
    rep = B.run_batch(spec, inputs, tmp_path / "out", given=[d])
    assert time.monotonic() - t0 < 10
    j = next(iter(rep.state["jobs"].values()))
    assert j["status"] == "timeout" and "0.3 s" in j["reason"]
    assert list(scratch.iterdir()) == []                                 # the job's temporary folder is gone


def test_batch_cancel_marks_jobs_and_they_run_again(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    for i in range(3):
        shutil.copy(SYNTH / "SYNTH_cyl_vertical_d60_h400.stl", d / f"c{i}.stl")
    spec = B.BatchSpec(mode="slice", profile={"nozzle": 300, "droplet": 30.0, "layer": 2.0, "crit": 40.0},
                       size={"max_height": 100.0})
    inputs, _ = B.collect_inputs([d])
    ev = threading.Event()
    seen = []

    def prog(e):
        seen.append(e["kind"])
        if e["kind"] == "job_start":
            ev.set()
    rep = B.run_batch(spec, inputs, tmp_path / "out", given=[d], progress=prog, cancel=ev)
    assert rep.cancelled and seen[-1] == "done"
    st = sorted(j["status"] for j in rep.state["jobs"].values())
    assert st == ["cancelled", "cancelled", "cancelled"]
    rep2 = B.run_batch(spec, inputs, tmp_path / "out", given=[d])
    assert sorted(j["status"] for j in rep2.state["jobs"].values()) == ["done", "done", "done"]


def test_batch_optimize_with_export_keeps_outputs_and_pending_records(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    shutil.copy(OPT_SYNTH / "SYNTH_mushroom.stl", d / "SYNTH_mushroom.stl")
    shutil.copy(SYNTH / "SYNTH_cyl_vertical_d60_h400.stl", d / "pillar.stl")
    out = tmp_path / "out"
    rc = _batch([d, "--mode", "optimize", "--intent", "solid", *SLICE_ARGS, "--max-width", "800", "--export",
                 "--out", out])
    assert rc == 0
    st = json.loads((out / B.STATE_NAME).read_text(encoding="utf-8"))
    jobs = {Path(j["input"]).name: j for j in st["jobs"].values()}
    m = jobs["SYNTH_mushroom.stl"]
    assert m["status"] == "done" and m["argv"][0] == "optimize"
    a = m["argv"]
    assert a[a.index("--preset") + 1] == "300" and a[a.index("--crit") + 1] == "40.0"   # the active profile
    assert a[a.index("--height") + 1] == "100.0" and a[a.index("--max-width") + 1] == "800.0"
    r = m["result"]
    # parent (PLAN §4), pinned result changed: the mushroom's best candidate has 7 layers
    # where its stem prints as one drop that covers < 75 % (WARN STRUT_DROP, ours) — before: "OK", every layer ok
    assert r["verdict"] in ("OK", "WARN") and r["fail_layers"] == 0 and r["best"] and r["candidates"] >= 1
    assert 0 < r["volume_match_pct"] <= 100 and r["material_ratio"] > 0
    assert r["ok_layers"] + r["warn_layers"] == r["layers"]
    p = jobs["pillar.stl"]["result"]
    why = json.loads((out / "pillar" / "optimize_summary.json").read_text(encoding="utf-8")).get("why")
    assert p["candidates"] == 0 and why and p["reason"] == why            # the optimizer's own sentence (v1.1)
    assert r["profile"]["droplet_um"] == 30.0 and r["profile"]["critical_angle_deg"] == 40.0   # the run's own profile
    assert "[VERIFY]" not in r["reason"]
    lsps = sorted((out / "SYNTH_mushroom").rglob("*.lsp"))
    assert lsps and all(R.pending_path_for(x).is_file() for x in lsps)
    rec = R.load_pending(R.pending_path_for(lsps[0]))
    assert rec["row"]["nozzle_diameter_um"] == "300" and rec["row"]["sheath_flow_sccm"] == ""
    assert "batch optimize --intent solid of SYNTH_mushroom.stl" in " ".join(rec["app_notes"])
    row = next(x for x in csv.DictReader(io.StringIO((out / B.SUMMARY_CSV).read_text(encoding="utf-8")))
               if x["file"].endswith("SYNTH_mushroom.stl"))
    assert row["best_candidate"] == r["best"] and row["output_folder"] == "SYNTH_mushroom"


def test_batch_one_profile_optimize_refuses_a_value_it_would_not_use(tmp_path):
    spec = B.BatchSpec(mode="optimize", intent="solid", profile={"nozzle": 300, "clearance": 80.0})
    with pytest.raises(B.BatchError, match="would not use this value"):  # optimize takes no --clearance
        B.check_spec(spec)
    B.check_spec(B.BatchSpec(mode="optimize", intent="solid", profile={"nozzle": 300, "clearance": 60.0}))  # preset's
    same = B.BatchSpec(mode="optimize", intent="solid", profile={"nozzle": 300, "droplet": 25.0, "crit": 40.0})
    B.check_spec(same)                                                   # The optimize takes --droplet
    with pytest.raises(B.BatchError, match="--intent"):
        B.check_spec(B.BatchSpec(mode="optimize", intent=None, profile={"nozzle": 300}))
    none = B.BatchSpec(mode="slice", profile={})
    B.check_spec(none)
    assert none.profile["nozzle"] == cli.default_nozzle()                # both modes run the same preset
    argv = B.job_argv(same, Path("m.stl"), Path("o"))
    assert "--preset" in argv and "--yes" not in argv and argv[argv.index("--droplet") + 1] == "25.0"


def test_batch_articulated_model_lists_both_candidates(tmp_path):
    """(v1.1 A7): an articulated model always gets two candidates, Jointed and Solid body — both listed."""
    d = tmp_path / "m"
    d.mkdir()
    # 2026-11-13 (separate, not articulated): the batch's two candidates are tested on
    # SYNTH_pin_hinge (the original holds 2 of 2); SYNTH_link_pair's original holds neither part, so it is one design
    # of separate parts (was SYNTH_link_pair)
    shutil.copy(OPT_SYNTH / "SYNTH_pin_hinge.stl", d / "SYNTH_pin_hinge.stl")
    out = tmp_path / "out"
    t0 = time.monotonic()
    rc = _batch([d, "--mode", "optimize", "--intent", "preserve", *SLICE_ARGS, "--max-width", "2000", "--out", out])
    print(f"articulated link pair (100 µm x 2000 µm): {time.monotonic() - t0:.1f} s")
    assert rc == 0
    r = next(iter(json.loads((out / B.STATE_NAME).read_text(encoding="utf-8"))["jobs"].values()))["result"]
    assert r["candidates"] == 2 and len(r["all_candidates"]) == 2
    names = [c.split(":")[0] for c in r["all_candidates"]]
    # v1.2 (B2, 2026-11-05): the Solid body is the link bridged, "Solid body (1 link bridged)" (was "Solid body (links
    # fused)", the low-poly remake — now only its fallback, "Solid body (low-poly)")
    solid = next((n for n in names if n.startswith("Solid body (")), None)
    # v1.3 (2026-11-07), pinned wording changed: the Jointed title is "Jointed · 1 separate part" /
    # "Jointed · 2 pin hinges, 3 loose" (joints.jointed_title, ≤ 6 words).  Was: "Jointed (…)".
    # changed 2026-11-21 (1.7a A3): the Jointed output that sets no joint
    # is named "Loose parts · N, no joint" (was "Jointed · N loose parts")
    assert solid is not None and any(n.startswith(("Jointed · ", "Loose parts · ")) for n in names), names
    assert all(": OK" in c or ": WARN" in c for c in r["all_candidates"])   # 0 FAIL, both
    row = next(csv.DictReader(io.StringIO((out / B.SUMMARY_CSV).read_text(encoding="utf-8"))))
    assert row["all_candidates"].count(" | ") == 1 and solid in row["all_candidates"]
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert row["profile"].startswith("300: arc diameter 30 µm, layer 2 µm, critical 40°")
    h = (out / B.SUMMARY_HTML).read_text(encoding="utf-8")
    jn = next(n for n in names if n.startswith(("Jointed · ", "Loose parts · ")))     # (row P, 2026-11-21: was
    assert "All candidates" in h and solid in h and jn in h          # "Jointed · " in h; v1.3: "Jointed (")


def test_batch_optimize_result_uses_why_and_suggestions(tmp_path):
    (tmp_path / "optimize_summary.json").write_text(json.dumps({
        "original": {"fail_layers": 3, "warn_layers": 1}, "candidates": [],
        "why": "No redesign reached 0 FAIL at 500 µm (TEST sentence).", "suggestions": ["a size of 300 µm (TEST)"],
        "profile": {"preset": "300", "droplet_um": 25.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0}}))
    r = B.optimize_result(tmp_path, 1, {"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0})
    assert r["reason"].startswith("No redesign reached 0 FAIL at 500 µm (TEST sentence).")
    assert "[VERIFY] the optimizer ran with another profile: droplet_um 25.0 (batch: 30.0)" in r["reason"]
    assert r["suggestions"] == ["a size of 300 µm (TEST)"] and r["verdict"] == "FAIL (original)"


def test_batch_confirmation_limit_message_never_suggests_yes():
    log = ("estimate: 9,999 layers …\nerror: this slice is above the confirmation limit (9,999 layers > 2,000); "
           "nothing was sliced or written — pass --yes to slice anyway")
    msg = B._error_line(log)
    assert "--yes" not in msg and "never slices past the confirmation limit" in msg


# --------------------------------------------------------------------------- #
# D2 — update check, What's new, licences
# --------------------------------------------------------------------------- #
def test_version_order_and_feed_shapes():
    vt = AI.version_tuple
    assert vt("1.1.0") > vt("1.0.9") and vt("1.10.0") > vt("1.9.3") and vt("v1.1") == vt("1.1.0")
    assert vt("1.1.0rc1") < vt("1.1.0")
    i = AI.parse_feed({"latest": {"version": "1.2.0", "notes_url": "https://x/notes", "download_url": "https://x/dl",
                                  "date": "2026-12-01"}}, current="1.1.0")
    assert i.newer and i.latest == "1.2.0" and i.download_url == "https://x/dl" and "1.2.0 is available" in i.message()
    g = AI.parse_feed({"tag_name": "v1.1.0", "html_url": "https://github.com/o/r/releases/tag/v1.1.0"}, current="1.1.0")
    assert not g.newer and g.notes_url.startswith("https://github.com/")
    r = AI.parse_feed({"releases": [{"version": "1.0.5"}, {"version": "1.3.0"}, {"version": "1.2.9"}]}, current="1.1")
    assert r.latest == "1.3.0"
    j = AI.parse_feed({"version": "2.0.0", "download_url": "javascript:alert(1)"}, current="1.1.0")
    assert j.download_url == ""                                          # only http(s) links are kept
    with pytest.raises(ValueError):
        AI.parse_feed({"name": "no version"})


def test_update_check_file_and_http_feeds_and_silent_failures(tmp_path):
    feed = tmp_path / "feed.json"
    feed.write_text(json.dumps({"latest": {"version": "9.9.9", "notes_url": "https://example.org/n"}}))
    i = AI.check_for_update(feed.as_uri(), "1.1.0")
    assert i is not None and i.newer and i.latest == "9.9.9"

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(tmp_path), **k)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/feed.json"
        i = AI.check_for_update(url, "9.9.9")
        assert i is not None and not i.newer
        errs: list = []
        assert AI.check_for_update(f"http://127.0.0.1:{srv.server_address[1]}/missing.json", errors=errs) is None
        assert errs and "404" in errs[0]
    finally:
        srv.shutdown()
    # a server that accepts and never answers: None after the timeout (no retries)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    try:
        t0 = time.monotonic()
        assert AI.check_for_update(f"http://127.0.0.1:{s.getsockname()[1]}/f.json", timeout=0.5) is None
        assert time.monotonic() - t0 < 3.0
    finally:
        s.close()
    assert AI.UPDATE_TIMEOUT_S == 5.0
    for bad in ("", "ftp://x/feed.json", "not a url"):
        assert AI.check_for_update(bad) is None
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (AI.FEED_MAX_BYTES + 10) + b"{}")
    errs = []
    assert AI.check_for_update(big.as_uri(), errors=errs) is None and "larger than" in errs[0]
    assert AI.check_due(None) and not AI.check_due(__import__("datetime").datetime.now().astimezone().isoformat())


def test_whats_new_reads_the_changelog():
    h, body, exact = AI.changelog_section("1.1.0")
    assert exact and h.startswith("1.1.0") and "Batch runs" in body
    assert not any(ln.startswith("## ") for ln in body.splitlines())      # one section only
    h2, _b2, exact2 = AI.changelog_section("7.0.0")
    # the newest section, said so (1.7.0 release, 2026-11-18, dated edit — 1.7 shipped first;
    # was 1.6.0; before that 1.6.0b1, 1.5.0, 1.4.0, 1.3.0)
    # 1.7.1 release (2026-11-24, dated edit — the newest section follows the release): 1.7.1 (was 1.7.0)
    # 1.7.2 release (2026-11-28, dated edit — the newest section follows the release): 1.7.2 (was 1.7.1)
    # 1.8.0 release (2026-11-28, commit 7f085ce — the newest section follows the release): 1.8.0 (was 1.7.2)
    # 2026-11-30 (1.8.1): the 1.8.0 line above was missing (the check said 1.8.0 under a comment that said 1.7.2);
    # the newest section is now read from the running version (was the literal "1.8.0"), so the next release does
    # not break this test again; the one literal pin of the release is in test_v181_release.py
    # 2026-12-01 (1.8.2): the literal pin moved to test_v182_release.py; nothing checked here changed
    import ajslice
    assert not exact2 and h2.startswith(f"{ajslice.__version__} ")
    assert AI.changelog_section("1.0.0")[2]
    assert AI.whats_new_due(None, "1.1.0") and AI.whats_new_due("1.0.0", "1.1.0")
    assert not AI.whats_new_due("1.1.0", "1.1.0")


def test_licences_come_from_the_installed_metadata():
    from importlib import metadata
    d = AI.third_party(names=["numpy"])
    assert len(d) == 1
    md = metadata.metadata("numpy")
    raw_lic = (md.get("License-Expression") or md.get("License") or "").strip()
    assert d[0].licence and (d[0].licence == raw_lic or "License" in d[0].licence or "BSD" in d[0].licence)
    assert d[0].files and all(t.strip() for _, t in d[0].files)
    assert d[0].version == metadata.version("numpy")


def _fake_dist(site: Path, name: str, version: str, expr: str, text: str) -> None:
    di = site / f"{name}-{version}.dist-info"
    (di / "licenses").mkdir(parents=True)
    (di / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n"
                                 f"License-Expression: {expr}\nLicense-File: LICENSE\n", encoding="utf-8")
    (di / "licenses" / "LICENSE").write_text(text, encoding="utf-8")
    (di / "RECORD").write_text(f"{di.name}/METADATA,,\n{di.name}/licenses/LICENSE,,\n{di.name}/RECORD,,\n",
                               encoding="utf-8")


def test_ffmpeg_licence_is_read_from_the_executable_strings(tmp_path):
    gpl = tmp_path / "ffmpeg-win-x86_64-v7.1.exe"
    gpl.write_bytes(b"MZ\x00" * 50 + b"\x00%sconfiguration: --enable-gpl --enable-version3 --enable-static "
                    b"--enable-libx264\x00junk\x00libavutil license: GPL version 3 or later\x00"
                    b"7.1-essentials_build-www.gyan.dev\x00")
    i = AI.ffmpeg_info(gpl)
    assert i["gpl"] and i["version3"] and i["version"] == "7.1" and i["build"] == "7.1-essentials_build-www.gyan.dev"
    assert "GNU GPL v3 or later" in AI.ffmpeg_licence_line(i)
    lg = tmp_path / "ffmpeg-linux-v6.0"
    lg.write_bytes(b"\x00--disable-gpl --enable-static --disable-debug\x00libavcodec license: LGPL version 2.1 or "
                   b"later\x00")
    j = AI.ffmpeg_info(lg)
    assert not j["gpl"] and "LGPL v2.1 or later" in AI.ffmpeg_licence_line(j)
    site = tmp_path / "site"
    _fake_dist(site, "fakepkg", "1.0", "MIT", "FAKE MIT TEXT (test)")
    _fake_dist(site, "PySide6_Essentials", "6.12.0", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only", "")
    (site / "imageio_ffmpeg" / "binaries").mkdir(parents=True)
    shutil.copy(gpl, site / "imageio_ffmpeg" / "binaries" / gpl.name)
    ds = AI.third_party(path=[str(site)])
    ffs = [AI.ffmpeg_info(e) for e in AI.ffmpeg_executables(path=[str(site)])]
    txt = AI.notices_text(ds, ffs, extra_texts={"LGPL-3.0": "(test text)"}, title="t")
    assert "fakepkg" in txt and "FAKE MIT TEXT (test)" in txt and "separate dynamic libraries" in txt
    assert "GNU GPL v3 or later" in txt and "--enable-gpl --enable-version3" in txt


def test_about_info_has_build_git_and_preset_table():
    b = AI.build_info()
    assert b["version"] and b["git_ref"] and b["built"]
    pt = AI.preset_table_info()
    assert pt["sha256"] and len(pt["sha256"]) == 64 and "300" in pt["presets"]
    names = [n for n, _ in AI.versions()]
    assert names[:2] == ["ajslice", "Python"] and "numpy" in names and "manifold3d" in names


# --------------------------------------------------------------------------- #
# D2 — the installer (NSIS) and the build step
# --------------------------------------------------------------------------- #
def _build_module():
    spec = importlib.util.spec_from_file_location("ajslice_build_windows_bundle", PKG_WIN / "build_windows_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_nsi_logic_per_user_and_keeps_data():
    s = (PKG_WIN / "installer.nsi").read_text(encoding="utf-8")
    assert "RequestExecutionLevel user" in s and 'InstallDir "$LOCALAPPDATA\\Programs\\ajslice"' in s
    assert "HKLM" not in s                                                # per user: HKCU only
    assert 'Software\\Classes\\.ajslice' in s and '"%1"' in s             # the file association
    assert "CurrentVersion\\Uninstall\\ajslice" in s and "uninstall.exe" in s
    # v1.2 (2026-11-05): the section names the app by its display name (${APPNAME} = Tartnik)
    assert 'Section /o "un.Also remove my ${APPNAME} data' in s and '!define APPNAME "Tartnik"' in s   # unticked by default
    assert 'RMDir /r "$INSTDIR"\n' not in s and 'RMDir /r "$INSTDIR"' not in s.replace('RMDir /r "$INSTDIR\\', "")
    code = [ln.split(";")[0] for ln in s.splitlines() if not ln.lstrip().startswith(";")]
    assert not any("File" in ln and "/x" in ln for ln in code)           # no name filter (it hit app\ajslice\library)
    assert "ajslice command line.lnk" in s and "ajslice.lnk" in s


def test_build_helpers_version_and_signing_hook(tmp_path, monkeypatch, capsys):
    m = _build_module()
    assert m.numeric_version("1.1.0") == "1.1.0.0" and m.numeric_version("v1.2") == "1.2.0.0"
    assert m.numeric_version("HEAD") == "0.0.0.0"
    for k in m.SIGN_ENV:
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / "x.exe"
    f.write_bytes(b"MZ")
    assert m.sign_files([f]) == [] and "signing skipped" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        m.sign_files([f], required=True)
    if sys.platform == "win32":
        return
    log = tmp_path / "signtool.log"
    tool = tmp_path / "signtool"
    tool.write_text(f"#!/bin/sh\necho \"$@\" >> {log}\n")
    tool.chmod(0o755)
    monkeypatch.setenv("AJSLICE_SIGNTOOL", str(tool))
    monkeypatch.setenv("AJSLICE_SIGN_DLIB", "C:/x/Azure.CodeSigning.Dlib.dll")
    monkeypatch.setenv("AJSLICE_SIGN_METADATA", "C:/x/metadata.json")
    assert m.sign_files([f]) == [f]
    args = log.read_text().split()
    assert args[:2] == ["sign", "/v"] and "/fd" in args and "/dlib" in args and "/dmdf" in args
    assert args[args.index("/tr") + 1] == "http://timestamp.acs.microsoft.com" and args[-1] == str(f)


def _stand_in_bundle(root: Path) -> Path:
    """A tiny stand-in of the portable bundle (fake executables; the real layout, incl. app\\ajslice\\library\\)."""
    b = root / "ajslice_windows_test"
    for rel, data in {"python/python.exe": b"MZ python", "python/pythonw.exe": b"MZ pythonw",
                      "python/LICENSE.txt": b"stand-in", "python/Lib/site-packages/x/__init__.py": b"",
                      "app/ajslice/__init__.py": b"__version__ = '1.1.0'\n",
                      "app/ajslice/library/__init__.py": b"# the package, not the data folder\n",
                      "app/ajslice/library/repo.py": b"", "app/docs/CHANGELOG.md": b"## 1.1.0\n",
                      "Tartnik.exe": b"MZ app", "ajslice-cli.exe": b"MZ cli",   # v1.2 (2026-11-05): was ajslice.exe
                      "app/ajslice/gui/icons/app/tartnik.ico": ICO_BYTES, "ajslice.cmd": b"@echo off\r\n",
                      "ajslice-cli.cmd": b"@echo off\r\n", "selftest.cmd": b"@echo off\r\n",
                      "README_WINDOWS.txt": b"readme", "THIRD_PARTY_NOTICES.txt": b"notices"}.items():
        p = b / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (b / "library").mkdir()
    return b


@pytest.mark.skipif(shutil.which("makensis") is None, reason="makensis (NSIS 3) is not installed")
def test_nsis_installer_builds_on_a_stand_in_bundle(tmp_path):
    m = _build_module()
    b = _stand_in_bundle(tmp_path)
    t0 = time.monotonic()
    exe = m.build_installer(b, "1.1.0", makensis=shutil.which("makensis"))
    # v1.2 (2026-11-05): Tartnik_setup_<version>.exe (was ajslice_setup_…)
    assert exe.is_file() and exe.name == "Tartnik_setup_1.1.0.exe" and exe.read_bytes()[:2] == b"MZ"
    assert 30_000 < exe.stat().st_size < 2_000_000, exe.stat().st_size
    print(f"makensis on the stand-in: {time.monotonic() - t0:.1f} s, {exe.stat().st_size:,} bytes")
    z = shutil.which("7z") or shutil.which("7za")
    if z is None:
        pytest.skip("7-Zip not installed: the installer was built but not listed")
    lst = subprocess.run([z, "l", "-slt", str(exe)], capture_output=True, text=True, check=True).stdout
    names = {ln[7:].replace("\\", "/") for ln in lst.splitlines() if ln.startswith("Path = ")}
    want = {str(p.relative_to(b)).replace("\\", "/") for p in b.rglob("*") if p.is_file()}
    assert want <= names, sorted(want - names)                           # every program file, incl. ajslice/library/
    assert "uninstall.exe" in names
    assert not any(n == "library" or n.startswith("library/") for n in names)   # the data folder is never shipped


def test_build_info_and_notices_from_a_stand_in(tmp_path):
    m = _build_module()
    b = _stand_in_bundle(tmp_path)
    shutil.copy(REPO / "ajslice" / "appinfo.py", b / "app" / "ajslice" / "appinfo.py")
    site = b / "python" / "Lib" / "site-packages"
    _fake_dist(site, "fakepkg", "2.0", "BSD-3-Clause", "FAKE BSD TEXT (test)")
    p = m.write_build_info(b, "1.1.0", "v1.1.0", "abc1234")
    d = json.loads(p.read_text())
    assert d["version"] == "1.1.0" and d["git_commit"] == "abc1234" and d["built"]
    (b / "THIRD_PARTY_NOTICES.txt").unlink()
    n = m.write_notices(b, "1.1.0", fetch=False)
    t = n.read_bytes().decode("utf-8")
    assert "\r\n" in t and "fakepkg" in t and "FAKE BSD TEXT (test)" in t and "LGPL-3.0" in t


# --------------------------------------------------------------------------- #
# GUI (xvfb): About, What's new, Settings › App, the menu, the Batch sheet
# --------------------------------------------------------------------------- #
@pytest.fixture
def update_check_on(monkeypatch):
    """v1.1 fix round 2 (F4) — no update check for now (`gui.about.UPDATE_CHECK_ENABLED` = False); the tests
    of the kept code run with it patched to True (set before the window is built)."""
    pytest.importorskip("PySide6")
    from ajslice.gui import about
    monkeypatch.setattr(about, "UPDATE_CHECK_ENABLED", True)


@pytest.fixture
def gwin(tmp_path, monkeypatch):
    from .test_gui_app import pump, qapp, win  # noqa: F401
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from ajslice.gui.window import MainWindow, Prefs
    from .test_gui_app import StubDialogs, _ws_class
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    prefs = Prefs(QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    w = MainWindow(theme="dark", prefs=prefs, workspace_factory=_ws_class(monkeypatch))
    w.dialogs = StubDialogs(tmp_path)
    w.resize(1600, 960)
    w.show()
    pump(0.1)
    yield w
    w.close()


def _pump(s=0.1):
    from .test_gui_app import pump
    pump(s)


def test_gui_menu_about_whats_new_and_app_settings(update_check_on, gwin, tmp_path, monkeypatch):
    w = gwin
    texts = [a.text() for a in w.menu.actions()]
    assert texts[texts.index("Calibrate from images…") + 1] == "Batch…"
    assert texts[texts.index("About Tartnik") + 1] == "What's new"     # v1.2 (2026-11-05): was "About ajslice"
    w.open_about()
    _pump(0.2)
    sh = w._about_sheet
    from ajslice.gui.about import AboutSheet
    assert isinstance(sh, AboutSheet) and sh.isVisible()
    assert sh.info["build"]["git_ref"] and sh.info["presets"]["sha256"]
    assert any(d.name.lower().startswith("pyside6") for d in sh.dists)
    assert "separate dynamic libraries" in sh.qt_note.text()
    sh.close_sheet()
    monkeypatch.setattr(AI, "version", lambda: "1.1.0")
    wn = w.open_whats_new()
    assert wn.exact and "Batch runs" in wn.markdown and "1.1.0" in wn.title.text()
    wn.close_sheet()
    # it opens once after an update (the start-up hook; a temporary Prefs never schedules it by itself)
    from ajslice.gui.about import K_LAST_SEEN
    w.prefs.set(K_LAST_SEEN, "1.0.0")
    w._v11_p_startup()
    assert wn.isVisible() and w.prefs.get(K_LAST_SEEN) == "1.1.0"
    wn.close_sheet()
    w._v11_p_startup()
    assert not wn.isVisible()
    # Settings › App: off by default and disabled until a feed URL is set ([MISSING])
    a = w.app_settings
    assert "app" in w.settings.groups() and not a.toggle.isChecked() and not a.toggle.isEnabled()
    assert not a.check_btn.isEnabled() and "[MISSING]" in a.status.text() and a.url.text() == ""
    feed = tmp_path / "feed.json"
    feed.write_text(json.dumps({"latest": {"version": "9.0.0", "notes_url": "https://example.org/notes"}}))
    a.url.setText(feed.as_uri())
    a._url_edited()
    assert a.toggle.isEnabled() and not a.toggle.isChecked()             # still opt-in
    assert w.prefs.get("app/update_feed_url") == feed.as_uri()
    toasts0 = len(w.toasts.toasts())
    assert a.check_now()
    from .test_gui_app import wait
    assert wait(lambda: a.last_info is not None, 10)
    assert "9.0.0 is available" in a.status.text() and len(w.toasts.toasts()) > toasts0
    assert not a.auto_check()                                            # not ticked → no automatic check


def test_gui_batch_sheet_runs_and_opens_the_summary(gwin, tmp_path):
    from .test_gui_app import wait
    w = gwin
    sh = w.open_batch()
    d = tmp_path / "models"
    d.mkdir()
    shutil.copy(SYNTH / "SYNTH_cyl_vertical_d60_h400.stl", d / "a.stl")
    (d / "broken.stl").write_bytes(b"x")
    sh.add_paths([str(d)])
    sh.out.setText(str(tmp_path / "out"))
    sh.max_h.setValue(100.0)
    sh.max_w.setValue(800.0)
    _pump(0.1)
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert not sh.start_btn.isEnabled() and "Confirm your arc diameter" in sh.start_reason()   # the slice's own gate
    w.settings.set_values({"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0}, nozzle=300)
    w.settings.confirm.setChecked(True)
    _pump(0.4)
    sh._sync()
    assert sh.start_btn.isEnabled() and not sh.intent.isVisible()
    spec = sh.spec()
    assert spec.profile == {"nozzle": 300, "droplet": 30.0, "layer": 2.0, "crit": 40.0}
    assert spec.size == {"max_height": 100.0, "max_width": 800.0}
    opened = []
    sh._open_url = opened.append
    assert sh.start()
    assert wait(lambda: not sh.running() and sh.report is not None, 120)
    _pump(0.2)
    rows = {sh.tree.topLevelItem(i).text(0): (sh.tree.topLevelItem(i).text(1), sh.tree.topLevelItem(i).text(2))
            for i in range(sh.tree.topLevelItemCount())}
    assert rows["a.stl"][0] == "done" and rows["a.stl"][1].startswith("OK")
    assert rows["broken.stl"][0] == "error"
    assert opened == [str(tmp_path / "out" / B.SUMMARY_HTML)]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [B.STATE_NAME, B.SUMMARY_CSV, B.SUMMARY_HTML]
    # cancel: a second run with --force semantics, cancelled at its first job
    sh.force.setChecked(True)
    assert sh.start()
    sh.cancel()
    assert wait(lambda: not sh.running() and sh.report is not None, 60)
    assert sh.report.cancelled and "cancelled" in sh.status.text().lower()
    sh.close_sheet()
