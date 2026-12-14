"""
A run record per print (`ajslice.runs`, schema `ajslice.run_record/1`) and a preset fitted across runs.

Two runs are made here from the reference sheet of a real export (`gen grid --reference-set`) filled with synthetic
values (ids SYNTH_…, `is_synthetic` true): stored, read back, and a preset fitted over both whose growth range spans
both runs.  Runs of different inks (or stage speeds, or with either not recorded) are refused together unless pooled.
Values not given stay empty; the date is typed, never the clock.  Run at preset 300-LFP and at preset 300.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import csv
import datetime as dt
import io
import json
from pathlib import Path

import pytest

from ajslice import runs as R
from ajslice.cli import main

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param("300", id="300")]
GEO = ["--crit", "40", "--layer", "2", "--arc-diameter", "30"]
FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_calibration_v160"
#: SYNTH: (pillar height, pillar diameter, wall height, wall width) µm typed into each run's sheet — made up here
RUN_A = (64.0, 70.0, 58.0, 66.0)
RUN_B = (86.0, 74.0, 80.0, 71.0)


def _export(tmp: Path, preset: str, *extra) -> Path:
    out = tmp / f"exp_{preset}"
    assert main(["gen", "grid", "--angles", "90", "--rows", "1", "--layers", "20", "--nozzle", preset, *GEO,
                 "--reference-set", "--out", str(out), *extra]) == 0
    return out


def _filled(sheet: Path, dest: Path, vals, *, source: str = "native", blank: tuple = ()) -> Path:
    """SYNTH: the sheet with `vals` typed in (heights from `source`, widths from optical); `blank` rows left empty."""
    rows = list(csv.DictReader(io.StringIO(sheet.read_text(encoding="utf-8"))))
    order = {("P_REF", "height"): 0, ("P_REF", "diameter"): 1, ("W_REF", "height"): 2, ("W_REF", "width"): 3}
    for r in rows:
        key = (r["feature_id"].split("_B")[0].split("_S")[0], r["measure"])
        if key in blank:
            continue
        r["measured"] = f"{vals[order[key]]:g}"
        r["source"] = source if r["measure"] == "height" else "optical"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    dest.write_text(buf.getvalue(), encoding="utf-8")
    return dest


def _two_runs(tmp: Path, preset: str, ink: str, *, ink_b=None, speed_b=0.25):
    exp = _export(tmp, preset)
    sheet = exp / "PILLAR_GRID_reference.csv"
    a = R.make_run(_filled(sheet, tmp / "SYNTH_A.csv", RUN_A), run_id="SYNTH_run_A", date="2026-12-01", ink_id=ink,
                   stage_speed_mm_s=0.25, design=exp / "PILLAR_GRID.lsp", print_record=exp /
                   "PILLAR_GRID.print_record.json")
    b = R.make_run(_filled(sheet, tmp / "SYNTH_B.csv", RUN_B), run_id="SYNTH_run_B", date="2026-12-05",
                   ink_id=ink if ink_b is None else ink_b, stage_speed_mm_s=speed_b)
    return exp, a, b


@pytest.mark.parametrize("preset", PRESETS)
def test_two_runs_stored_read_back_and_fitted_over_both(tmp_path, preset):
    exp, a, b = _two_runs(tmp_path, preset, preset)
    folder = tmp_path / "runs"
    pa, pb = R.store(a, folder), R.store(b, folder)
    assert pa.name == "SYNTH_run_A.run.json" and pb.name == "SYNTH_run_B.run.json"
    back = R.list_runs(folder)
    assert [r["run_id"] for r in back] == ["SYNTH_run_A", "SYNTH_run_B"]
    assert back[0] == json.loads(json.dumps(a)) and back[1] == json.loads(json.dumps(b))
    ra = back[0]
    assert ra["schema"] == R.RUN_SCHEMA and ra["kind"] == "reference set" and ra["is_synthetic"] is True
    assert ra["date"] == "2026-12-01" and ra["ink_id"] == preset and ra["stage_speed_mm_s"] == 0.25
    assert ra["layers"] == 20
    assert ra["design"]["file"] == "PILLAR_GRID.lsp" and len(ra["design"]["sha256"]) == 64
    assert ra["print_record"]["file"] == "PILLAR_GRID.print_record.json"
    assert {(f["feature_id"], f["measure"], f["source"]) for f in ra["features"]} == {
        ("P_REF", "height", "native"), ("P_REF", "diameter", "optical"), ("W_REF", "height", "native"),
        ("W_REF", "width", "optical")}
    # each run's own fit: growth per drop / layer, the bead width at its layer count
    assert ra["fit"]["growth_um"]["pillar"]["typical"] == pytest.approx(RUN_A[0] / 20)
    assert ra["fit"]["growth_um"]["wall"]["typical"] == pytest.approx(RUN_A[2] / 20)
    assert ra["fit"]["bead_width_um"] == {"20": RUN_A[3]}
    assert ra["fit"]["pillar_diameter_um"] == {"20": RUN_A[1]}
    # the preset fitted over both: the range spans both runs, typical = the median, every point named with its run
    table, acr, notes = R.preset_over_runs(back, preset, preset_id="SYNTH_fitted")
    assert notes == []
    e = table["presets"]["SYNTH_fitted"]
    g = e["calibration"]["growth_range_um"]["pillar"]
    assert g["low"] == pytest.approx(RUN_A[0] / 20) and g["high"] == pytest.approx(RUN_B[0] / 20)
    assert g["typical"] == pytest.approx((RUN_A[0] + RUN_B[0]) / 40) and g["n"] == 2
    assert [p[0] for p in g["points"]] == ["SYNTH_run_A:P_REF", "SYNTH_run_B:P_REF"]
    w = e["calibration"]["growth_range_um"]["wall"]
    assert w["low"] == pytest.approx(RUN_A[2] / 20) and w["high"] == pytest.approx(RUN_B[2] / 20)
    assert e["pillar_drop_um"] == pytest.approx((RUN_A[0] + RUN_B[0]) / 40)
    assert e["layer_height_um"] == e["pillar_drop_um"]
    assert e["path_layer_um"] == pytest.approx((RUN_A[2] + RUN_B[2]) / 40)
    assert [r["run_id"] for r in e["calibration"]["runs"]] == ["SYNTH_run_A", "SYNTH_run_B"]
    assert e["calibration"]["growth_range_note"] == R.RUNS_RANGE_NOTE
    assert e["calibration"]["across_runs"]["bead_width_um"]["20"]["mean"] == pytest.approx((RUN_A[3] + RUN_B[3]) / 2)
    assert e["calibration"]["height_sources"]["SYNTH_run_B:W_REF"] == "native"
    # the entry is dated by the runs (the latest), not by the clock; its notes say runs, not the coupon
    assert e["calibration"]["date"] == "2026-12-05" and "2026-12-05" in e["label"]
    assert "coupon" not in e["notes"]["pillar_drop_um"] and "SYNTH_run_A" in e["notes"]["pillar_drop_um"]
    # values the runs do not measure stay the base preset's
    base = table["presets"][str(preset)]
    for k in ("clearance_um", "critical_angle_deg", "line_width_um", "fill_layer_um", "arc_diameter_um"):
        assert e.get(k) == base.get(k), k


@pytest.mark.parametrize("preset", PRESETS)
def test_different_inks_or_speeds_refused_unless_pooled(tmp_path, preset):
    other = "300-NMC"
    _exp, a, b = _two_runs(tmp_path, preset, preset, ink_b=other)
    with pytest.raises(R.PoolError, match="--pool-inks"):
        R.preset_over_runs([a, b], preset, preset_id="SYNTH_x")
    table, _acr, notes = R.preset_over_runs([a, b], preset, preset_id="SYNTH_x", pool_inks=True)
    assert notes and notes[0].startswith("inks pooled")
    assert table["presets"]["SYNTH_x"]["calibration"]["across_runs"]["pooled"] == notes
    _exp, a, b = _two_runs(tmp_path / "s", preset, preset, speed_b=0.3)
    with pytest.raises(R.PoolError, match="--pool-speeds"):
        R.preset_over_runs([a, b], preset, preset_id="SYNTH_x")
    assert R.preset_over_runs([a, b], preset, preset_id="SYNTH_x", pool_speeds=True)[2][0].startswith("speeds")
    # an ink not recorded cannot be told apart: refused too
    b2 = dict(b, ink_id="", stage_speed_mm_s=0.25)
    with pytest.raises(R.PoolError, match="not recorded"):
        R.check_pool([a, b2])


def test_empty_fields_stay_empty_and_no_clock(tmp_path):
    exp = _export(tmp_path, "300")
    sheet = _filled(exp / "PILLAR_GRID_reference.csv", tmp_path / "SYNTH_C.csv", RUN_A,
                    blank=(("W_REF", "height"), ("W_REF", "width")))
    run = R.make_run(sheet, run_id="SYNTH_run_C")
    assert run["date"] == "" and run["ink_id"] == "" and run["stage_speed_mm_s"] is None
    assert run["outcome"] is None and run["print_record"] is None and run["notes"] == ""
    blank = [f for f in run["features"] if f["feature_id"] == "W_REF"]
    assert blank and all(f["measured"] is None and f["source"] == "" for f in blank)
    assert "wall" not in run["fit"]["growth_um"] and run["fit"]["bead_width_um"] == {}
    folder = tmp_path / "runs"
    R.store(run, folder)
    assert R.load(folder / "SYNTH_run_C.run.json")["date"] == ""
    table, _a, _n = R.preset_over_runs([run], 300, preset_id="SYNTH_c")
    e = table["presets"]["SYNTH_c"]
    assert e["calibration"]["date"] == "undated" and "undated" in e["label"]
    assert dt.date.today().isoformat() not in e["label"] + json.dumps(e["calibration"])
    assert "wall" not in e["calibration"]["growth_range_um"]
    assert e.get("path_layer_um") == table["presets"]["300"].get("path_layer_um")


def test_coupon_sheet_is_a_run_and_fits_as_the_coupon_does(tmp_path):
    from ajslice.calibration import GROWTH_FIELDS, fit
    sheet = FIX / "SYNTH_v16_coupon_sheet_300.csv"
    run = R.make_run(sheet, run_id="SYNTH_coupon_1", date="2026-11-30", ink_id="300", stage_speed_mm_s=0.25)
    assert run["kind"] == "coupon" and run["layers"] is None and run["design"] is None
    res = fit(sheet)
    assert run["fit"]["growth_um"] == {k: res.growth_range[k].record(f) for k, f in GROWTH_FIELDS
                                       if k in res.growth_range}
    assert run["fit"]["bead_width_um"] == {str(n): w for n, w in res.width_by_layers.items()}
    # a coupon run and a reference-set run of the same ink and speed fit together
    exp = _export(tmp_path, "300")
    ref = R.make_run(_filled(exp / "PILLAR_GRID_reference.csv", tmp_path / "SYNTH_D.csv", RUN_B),
                     run_id="SYNTH_run_D", date="2026-12-02", ink_id="300", stage_speed_mm_s=0.25)
    table, acr, _n = R.preset_over_runs([run, ref], 300, preset_id="SYNTH_both")
    pts = acr["ranges"]["pillar"].points
    assert {p[0].split(":")[0] for p in pts} == {"SYNTH_coupon_1", "SYNTH_run_D"}


def test_multi_file_sheet_needs_the_file_and_takes_its_rows(tmp_path):
    exp = _export(tmp_path, "300", "--layers-per-band", "8")
    sheet = _filled(exp / "PILLAR_GRID_reference.csv", tmp_path / "SYNTH_E.csv", RUN_A)
    with pytest.raises(R.RunError, match="--file"):
        R.make_run(sheet, run_id="SYNTH_e")
    run = R.make_run(sheet, run_id="SYNTH_e", file_label="B3")
    assert run["file_label"] == "B3" and run["layers"] == 4                 # layers 16-19
    assert {f["feature_id"] for f in run["features"]} == {"P_REF_B3", "W_REF_B3"}
    assert run["design"]["file"] == "PILLAR_GRID_B3.lsp"
    assert R.make_run(sheet, run_id="SYNTH_w", file_label="whole")["layers"] == 20


def test_ink_must_be_an_ink_record_and_ids_are_checked(tmp_path):
    exp = _export(tmp_path, "300")
    sheet = _filled(exp / "PILLAR_GRID_reference.csv", tmp_path / "SYNTH_F.csv", RUN_A)
    known = R.ink_ids(tmp_path / "inkdata")
    assert "300" in known and "300-LFP" in known
    with pytest.raises(R.RunError, match="not an ink record"):
        R.make_run(sheet, run_id="SYNTH_f", ink_id="NO-SUCH-INK", known_inks=known)
    with pytest.raises(R.RunError, match="SYNTH_"):
        R.make_run(sheet, run_id="run_f", synthetic=True)
    assert R.make_run(sheet, run_id="SYNTH_f2")["is_synthetic"] is True
    with pytest.raises(R.RunError, match="YYYY-MM-DD"):
        R.make_run(sheet, run_id="SYNTH_f3", date="5 Dec")


def test_command_line_store_list_fit(tmp_path, capsys):
    exp = _export(tmp_path, "300-LFP")
    rec = exp / "PILLAR_GRID.print_record.json"
    before = rec.read_bytes()
    folder = tmp_path / "runs"
    inkdata = tmp_path / "inkdata"
    for rid, vals, date in (("SYNTH_cli_A", RUN_A, "2026-12-01"), ("SYNTH_cli_B", RUN_B, "2026-12-05")):
        s = _filled(exp / "PILLAR_GRID_reference.csv", tmp_path / f"{rid}.csv", vals)
        assert main(["runs", "store", str(s), "--runs", str(folder), "--id", rid, "--date", date, "--ink", "300-LFP",
                     "--speed", "0.25", "--record", str(rec), "--inks-data", str(inkdata)]) == 0
    assert rec.read_bytes() == before                         # the print record is pointed at, never written
    assert sorted(p.name for p in folder.iterdir()) == ["SYNTH_cli_A.run.json", "SYNTH_cli_B.run.json"]
    capsys.readouterr()
    assert main(["runs", "list", "--runs", str(folder)]) == 0
    assert "SYNTH_cli_A" in capsys.readouterr().out
    out = tmp_path / "table.json"
    assert main(["runs", "fit", "--runs", str(folder), "--base", "300-LFP", "--id", "SYNTH_cli_fit", "--out",
                 str(out)]) == 0
    txt = capsys.readouterr().out
    assert "growth range, pillars" in txt and "SYNTHETIC" in txt
    from ajslice.model import load_presets
    tab = load_presets(str(out))
    assert any(str(k) == "SYNTH_cli_fit" for k in tab)
    # a third run of another ink: the fit is refused (exit 2, nothing written) unless pooled
    s = _filled(exp / "PILLAR_GRID_reference.csv", tmp_path / "SYNTH_cli_C.csv", RUN_B)
    assert main(["runs", "store", str(s), "--runs", str(folder), "--id", "SYNTH_cli_C", "--ink", "300",
                 "--speed", "0.25", "--inks-data", str(inkdata)]) == 0
    out2 = tmp_path / "table2.json"
    assert main(["runs", "fit", "--runs", str(folder), "--base", "300", "--id", "SYNTH_x", "--out", str(out2)]) == 2
    assert "--pool-inks" in capsys.readouterr().err and not out2.exists()
    assert main(["runs", "fit", "--runs", str(folder), "--base", "300", "--id", "SYNTH_x", "--out", str(out2),
                 "--pool-inks", "--use", "SYNTH_cli_A,SYNTH_cli_C"]) == 0
    assert [r["run_id"] for r in json.loads(out2.read_text())["presets"]["SYNTH_x"]["calibration"]["runs"]] == [
        "SYNTH_cli_A", "SYNTH_cli_C"]
    # storing the same id again is refused unless asked
    assert main(["runs", "store", str(s), "--runs", str(folder), "--id", "SYNTH_cli_C"]) == 2


@pytest.mark.tier0
def test_registered_typical_rule():
    from ajslice.assumptions import find
    a = find("ACROSS_RUNS_TYPICAL", "ajslice.runs")
    assert a is not None and a.value() == "median" and "[ASSUMED]" in a.source
