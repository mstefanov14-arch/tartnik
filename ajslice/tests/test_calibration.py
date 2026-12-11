"""
v0.5.2 — the calibration coupon (Mike 2026-10-26: "a preloaded template 'Calibration File' for users to run with
their ink on the machine, to help define line thickness, layer thickness, etc."; measured with "SEM or Keyence"; the
print "no more than half an hour to an hour").
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ajslice import calibration as C
from ajslice.model import ProcessProfile, Severity, load_presets
from ajslice.pipeline import print_time_block
from ajslice.rules.constraints import run_all_checks

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def prof():
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def test_default_coupon_has_every_ladder_and_fits_the_time_budget(prof):
    plan, feats = C.coupon(prof)
    groups = {}
    for f in feats:
        groups.setdefault(f.group, []).append(f)
    assert [f.n for f in groups["wall"]] == [10, 25, 50, 100]
    # v1.6 (work-package, 2026-11-11; user/process M1 / M2 of 2026-11-10): the Arc stroke row (R…) and the pillar ledges (E…p) are
    # single pillars too (group "pillar"); the pillar LADDER is the 1.5 ids.  Before: `groups["pillar"]` itself
    assert [f.n for f in groups["pillar"] if not C.v16_row(f.id, f.group)] == [25, 50, 100, 200]
    assert [f.n for f in groups["pad"]] == [4, 8, 16]
    # v0.7 (user/process NMC coupon, 2026-10-28): finer comb and sweep; P100 is the sweep's 90° reference (no A90)
    assert [f.value for f in groups["gap"]] == [30, 45, 60, 70, 80, 90, 105, 120]
    assert [f.value for f in groups["angle"]] == [80, 70, 60, 55, 50, 40, 30]
    assert "90° reference" in next(f.design for f in groups["pillar"] if f.n == 100)
    assert len(groups["line"]) == 3 and len(groups["mark"]) == 1
    assert plan.n_layers == 200                                      # the tallest pillar
    # v1.6 (work-package, 2026-11-11; user/process M2 / M5 / M6 of 2026-11-10 add the ledge, Arc stroke, wall-ladder-by-layers and
    # tall-gap-comb rows): the whole coupon is held to user/process hour on the total estimate (deposition + travel + shutter
    # cycles, ours); the two bounds below are the 1.5 coupon's, checked on it (`v16_rows=False`, the same coupon as
    # before).  Before: they ran on `C.coupon(prof)` itself.
    from ajslice.lisp.order import plan_travel
    assert print_time_block(plan, plan_travel(plan))["total_seconds"] < 60 * 60
    old = C.coupon(prof, v16_rows=False)[0]
    sec = print_time_block(old)["seconds"]
    # v1.0: the auto (dense) pad pitch and the pad pitch row add ≈ 7 min → ≈ 32 min (ours); process rule: "no more
    # than half an hour to an hour"
    assert 15 * 60 <= sec <= 40 * 60, sec                           # ≈ 25 min of deposition in v0.7 (ours)
    assert old.predicted_features() < 1500                           # shutter cycles stay bounded


def test_each_ladder_step_has_its_number_of_layers(prof):
    plan, feats = C.coupon(prof)
    walls = {}
    for pf in plan.paths:
        if pf.id.startswith("W"):
            walls.setdefault(pf.id.split("_k")[0], set()).add(pf.k)
    assert {w: len(ks) for w, ks in walls.items()} == {"W10": 10, "W25": 25, "W50": 50, "W100": 100}
    cols = {c.id: len(c.centers) for c in plan.columns}
    assert cols["P25"] == 25 and cols["P200"] == 200 and cols["A30"] == 100


def test_gap_comb_pairs_are_the_designed_edge_gap_apart(prof):
    plan, feats = C.coupon(prof)
    lw = prof.line_width_mm
    for g in (30, 60, 120):
        a = next(p for p in plan.paths if p.id == f"G{g}a_k0")
        b = next(p for p in plan.paths if p.id == f"G{g}b_k0")
        edge = (b.vertices[0][0] - a.vertices[0][0]) - lw            # centre spacing − one line width
        assert edge * 1000 == pytest.approx(g, abs=1e-6)


def test_angle_columns_lean_at_their_angle_and_only_those_below_critical_fail(prof):
    plan, feats = C.coupon(prof)
    run_all_checks(plan)
    fails = {str(f.message).split(":")[0] for f in plan.flags if f.severity == Severity.FAIL}
    assert fails == {"A30"}                                          # 40° equals the critical angle → passes
    assert {f.code for f in plan.flags if f.severity == Severity.FAIL} == {"ANGLE"}


def test_unknown_or_bad_parameters_are_errors(prof):
    with pytest.raises(TypeError):
        C.coupon(prof, walls=(1, 2))
    with pytest.raises(ValueError):
        C.coupon(prof, wall_layers=(0, 10))


def _filled(feats, *, wall=2.4, off=1.5, drop=1.8, pad=3.1, open_from=60, stand_from=50):
    rows = C.sheet_rows(feats)
    for r in rows:
        n, g, m = int(r["n_layers"]), r["group"], r["measure"]
        r["measured"] = {("line", "width"): "52", ("wall", "width"): "58", ("pillar", "diameter"): "62",
                         ("wall", "height"): f"{off + wall * n}", ("pillar", "height"): f"{drop * n}",
                         ("pad", "thickness"): f"{pad * n}"}.get((g, m), "")
        if g == "gap":
            r["measured"] = "yes" if float(r["feature_id"][1:]) >= open_from else "no"
        if g == "angle" and m == "stands":
            r["measured"] = "yes" if float(r["feature_id"][1:]) >= stand_from else "no"
    return rows


def test_fit_recovers_layer_heights_clearance_and_critical_angle(prof):
    _, feats = C.coupon(prof)
    res = C.fit(_filled(feats))
    assert res.wall.per_layer_um == pytest.approx(2.4) and res.wall.offset_um == pytest.approx(1.5)
    assert res.pillar.per_layer_um == pytest.approx(1.8) and res.pad.per_layer_um == pytest.approx(3.1)
    assert res.line_width_um == pytest.approx(52) and res.wall_width_um == pytest.approx(58)
    assert res.pillar_diameter_um == pytest.approx(62)
    assert res.clearance_um == 60 and res.critical_angle_deg == 50
    assert not res.notes


def test_fit_reads_the_csv_and_flags_inconsistent_pass_fail(prof):
    _, feats = C.coupon(prof)
    rows = _filled(feats)
    for r in rows:                                                   # a narrower gap open after a wider one merged
        if r["feature_id"] == "G70" and r["measure"] == "open":
            r["measured"] = "no"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=C.SHEET_COLUMNS)
    w.writeheader()
    w.writerows(rows)
    res = C.fit(buf.getvalue())
    assert res.clearance_um == 80                                    # v0.7 comb: …, 70 (merged), 80, 90, …
    assert any("check the sheet" in n for n in res.notes)


def test_fit_with_too_few_points_says_so(prof):
    _, feats = C.coupon(prof)
    rows = [r for r in _filled(feats) if not (r["group"] == "wall" and r["measure"] == "height"
                                              and r["n_layers"] not in (10,))]
    res = C.fit(rows)
    assert res.wall.per_layer_um is None and "not enough points" in res.wall.text("wall layer height")


def test_preset_table_round_trip_gives_a_measured_profile(prof, tmp_path, monkeypatch):
    _, feats = C.coupon(prof)
    res = C.fit(_filled(feats))
    table = C.preset_table(res, 300, preset_id="300-TEST", ink="TEST-INK", when="2026-10-26", layer_from="walls")
    assert "300" in table["presets"] and "300-TEST" in table["presets"]          # the whole table + yours
    p = tmp_path / "my_nozzles.json"
    p.write_text(json.dumps(table), encoding="utf-8")
    entry = load_presets(str(p))["300-TEST"]
    # v0.7: the rate from the TALLEST measured feature (process rule: "assume heights off of the taller
    # structures") = (1.5 + 2.4 × 100) / 100; the line width from the single lines (v0.5.2: the walls' 58)
    assert entry["layer_height_um"] == pytest.approx(2.415) and entry["line_width_um"] == pytest.approx(52)
    assert entry["path_layer_um"] == pytest.approx(2.415) and entry["pillar_drop_um"] == pytest.approx(1.8)
    assert entry["fill_layer_um"] == pytest.approx(3.1) and entry["critical_angle_deg"] == 50
    assert entry["clearance_um"] == 60 and entry["notes"]["layer_height_um"].startswith("measured 2026-10-26, ink TEST-INK")
    pil = C.preset_table(res, 300, preset_id="x", layer_from="pillars")["presets"]["x"]
    assert pil["layer_height_um"] == pytest.approx(1.8)
    with pytest.raises(ValueError):
        C.preset_table(res, 300, preset_id="x", layer_from="cones")


def test_a_measured_layer_height_is_not_called_assumed_in_the_header(prof):
    _, feats = C.coupon(prof)
    entry = C.preset_table(C.fit(_filled(feats)), 300, preset_id="m")["presets"]["m"]
    measured = ProcessProfile(nozzle_um="m", droplet_um=30.0, layer_height_um=entry["layer_height_um"],
                              preset_notes=entry["notes"], preset_label=entry["label"])
    line = [x for x in measured.provenance_lines() if x.startswith("layer_height_um")][0]
    assert "[ASSUMED]" not in line and "measured" in line and "[VERIFY on your part]" in line
    typed = ProcessProfile(nozzle_um="m", layer_height_um=2.0, preset_notes=entry["notes"],
                           user_supplied=("layer_height_um",))
    assert "[ASSUMED] user estimate" in [x for x in typed.provenance_lines() if x.startswith("layer_height_um")][0]


def test_cli_gen_coupon_and_calibrate_fit(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "ajslice.cli", "gen", "coupon", "--nozzle", "300", "--droplet", "30",
                        "--layer", "2", "--crit", "40", "--out", str(out)], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr                               # the A30 ANGLE FAIL is expected
    assert "expected: all" in r.stdout
    names = {p.name for p in out.iterdir()}
    assert {"Calibration_Coupon.lsp", "Calibration_Coupon_measurements.csv", "Calibration_Coupon_map.png"} <= names
    rows = list(csv.DictReader(open(out / "Calibration_Coupon_measurements.csv", encoding="utf-8")))
    assert rows and set(rows[0]) == set(C.SHEET_COLUMNS)
    # fill it like a user would and fit
    plan, feats = C.coupon(ProcessProfile.from_nozzle(300, droplet_um=30, layer_height_um=2, critical_angle_deg=40))
    filled = tmp_path / "filled.csv"
    with open(filled, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=C.SHEET_COLUMNS)
        w.writeheader()
        w.writerows(_filled(feats))
    preset = tmp_path / "my_nozzles.json"
    r = subprocess.run([sys.executable, "-m", "ajslice.cli", "calibrate-fit", str(filled), "--id", "300-T",
                        "--ink", "T", "--out", str(preset)], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "(wall slope): 2.4 µm per layer" in r.stdout and "critical angle (design angle): 50°" in r.stdout
    assert "wall layer height: 2.42 µm per layer (tallest measured" in r.stdout          # v0.7 rate
    e = json.loads(preset.read_text(encoding="utf-8"))["presets"]["300-T"]
    assert e["layer_height_um"] == pytest.approx(1.8) and e["path_layer_um"] == pytest.approx(2.415)   # v0.7: pillars
    r = subprocess.run([sys.executable, "-m", "ajslice.cli", "calibrate-fit", str(filled), "--id", "300-T",
                        "--out", str(preset)], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 2 and "exists" in r.stderr                 # never overwritten silently


# 2026-11-30 (1.8.1): `test_app_generates_the_coupon_with_its_sheet_and_map` drove the retired
# browser app (design rule item 2) and was removed; docs/v1.8/RETIRED_TESTS.md says what it checked and what covers it
# in the desktop app now.
