"""v1.6: the calibration coupon measures what the 1.6 checks assume.

M2: the ledge coupon (it comes down to the critical angle); M5: the coupon's wall ladder; M6: a gap comb at 50
layers; M1: the Arc can change from ink to ink, which is why the coupon matches inks to builds.  Nothing may lose a
1.5 capability — the
1.5 rows, sheet columns, feature ids, fits and presets stay as they are; the new rows are added.

* Four rows above the angle sweep: S (one wall in steps of 50 / 25 / 10 layers), T (the gap comb at 50 layers), R (Arc
  stroke: ArcR droplet/2 … 3·droplet/2, 25 drops), E (walls and pillars with one ledge at half height, juts =
  LEDGE_JUT_STEPS × the preset's allowed step).
* `calibrate-fit` writes arc_stroke_um, flat_ledge_um, the merged width table and the 50-layer clearance into the
  preset, each marked measured with its date and row; a 1.5 sheet fits exactly as on bb71e8d.
* `flat_ledge_um` moves the support check's FAIL edge only when the preset has it.

Every case runs at presets 300 (40°, 2 µm), 300-LFP (55°) and 300-NMC (69.1°, 3.59 µm) (M3).  Data: the SYNTHETIC sheets
in `fixtures/synthetic_calibration_v160/` (made-up numbers, never a measurement) and shapes built here; numbers are ours.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
from pathlib import Path

import pytest
from shapely.geometry import Point, box

from ajslice import calibration as C
from ajslice.assumptions import find
from ajslice.cli import main
from ajslice.lisp.emit import count_entities, emit_lisp, header_predicted_features
from ajslice.lisp.order import plan_travel
from ajslice.model import ProcessProfile, Severity, load_presets, printed_arc_radius_for
from ajslice.optimize.contracts import SectionStack
from ajslice.pipeline import print_time_block, slice_sections
from ajslice.rules.constraints import run_all_checks
from ajslice.slicer import support as SUP

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_calibration_v160"
SHEET16 = FIX / "SYNTH_v16_coupon_sheet_300.csv"
SHEET15 = FIX / "SYNTH_v15_coupon_sheet_300.csv"
GOLD15 = FIX / "SYNTH_v15_fit_on_bb71e8d.json"
PRESETS = ("300", "300-LFP", "300-NMC")
#: the new rows by the letter of their ids (the Arc row and the pillar ledges are group "pillar")
ROWS = {"ladder": "S", "tallgap": "T", "arc": "R", "ledge": "E"}
#: the 1.5 coupon's predicted features (= entities) at the three presets, as on bb71e8d (ours)
V15_FEATURES = {"300": 1477, "300-LFP": 1477, "300-NMC": 1377}
#: what the new rows add: S 50 + T 4 × 2 × 50 + R 5 × 25 + E 6 × 20 walls + 6 × 20 pillars (ours)
V16_ADDED = 50 + 400 + 125 + 120 + 120


def _prof(name: str) -> ProcessProfile:
    if name == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(name)


def _step_um(p: ProcessProfile) -> float:
    return p.layer_height_um / math.tan(math.radians(p.critical_angle_deg))


def _rows_csv(rows) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=C.SHEET_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# the rows
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_the_new_rows_their_values_and_sheet_lines(pre):
    p = _prof(pre)
    plan, feats = C.coupon(p)
    g = {k: [f for f in feats if C.v16_row(f.id, f.group) == L] for k, L in ROWS.items()}
    assert {f.group for f in g["arc"]} == {"pillar"} and {f.group for f in g["ladder"]} == {"ladder"}
    assert {f.group for f in g["ledge"]} == {"ledge", "pillar"} and {f.group for f in g["tallgap"]} == {"tallgap"}
    assert [f.id for f in g["ladder"]] == ["S10", "S25", "S50"] and [f.n for f in g["ladder"]] == [10, 25, 50]
    # the tall comb: 50 layers, gaps 1 / 1.5 / 2 / 2.5 × the preset's clearance (whole µm)
    want = [float(math.floor(f * p.clearance_um + 0.5)) for f in C.TALL_GAP_CLEARANCES]
    assert [f.value for f in g["tallgap"]] == want and {f.n for f in g["tallgap"]} == {50}
    # the Arc row: ArcR droplet/2 … 3·droplet/2, 25 drops, vertical
    assert [f.value for f in g["arc"]] == [15.0, 22.5, 30.0, 37.5, 45.0] and {f.n for f in g["arc"]} == {25}
    cols = {c.id: c for c in plan.columns}
    for f in g["arc"]:
        c = cols[f.id]
        assert c.radius_mm * 1000 == pytest.approx(f.value) and len({(x, y) for _, x, y in c.centers}) == 1
        assert f"{2000 * printed_arc_radius_for(p, c.radius_mm):.1f} µm printed (ours)" in f.design
    # the ledges: the same juts on walls and pillars, scaled from the preset's allowed step
    juts = sorted({round(s * _step_um(p), 1) for s in C.LEDGE_JUT_STEPS})
    assert [f.value for f in g["ledge"] if f.id.endswith("w")] == juts
    assert [f.value for f in g["ledge"] if f.id.endswith("p")] == juts
    if pre == "300":
        assert juts == [2.0, 4.0, 7.0, 10.0, 15.0, 20.0]                 # the plan's 2–20 µm at preset 300
    # the D5 band at this preset is straddled: one jut under the step, two in the WARN band, three past its FAIL edge
    L = _step_um(p)
    assert sum(j < L for j in juts) == 1 and sum(L < j < SUP.FLAT_STEP_ALLOWED * L for j in juts) == 2
    assert sum(j > SUP.FLAT_STEP_ALLOWED * L for j in juts) == 3
    # each feature has its sheet lines
    rows = [r for r in C.sheet_rows(feats) if C.v16_row(r["feature_id"], r["group"])]
    lines = {}
    for r in rows:
        lines.setdefault(r["feature_id"], []).append(r["measure"])
    assert all(lines[f.id] == ["width"] for f in g["ladder"])
    assert all(lines[f.id] == ["open", "width"] for f in g["tallgap"])
    assert all(lines[f.id] == ["diameter"] for f in g["arc"])
    assert all(lines[f.id] == ["stood", "jut"] for f in g["ledge"])
    assert len(rows) == 3 + 8 + 5 + 24
    assert any("v1.6 rows" in h for h in plan.extra_header) and C.V16_ROWS_TEXT in plan.scale_note


@pytest.mark.parametrize("pre", PRESETS)
def test_the_rows_print_what_they_say(pre):
    p = _prof(pre)
    plan, feats = C.coupon(p)
    paths = {}
    for pf in plan.paths:
        paths.setdefault(pf.id.split("_k")[0], {})[pf.k] = pf
    lw = p.line_width_mm
    # S: one continuous trace per layer, over every step taller than the layer
    st = C.DEFAULTS["ladder_step_mm"]
    for k in range(50):
        name = "S10" if k < 10 else ("S25" if k < 25 else "S50")
        pf = paths[name][k]
        n_steps = 3 if k < 10 else (2 if k < 25 else 1)
        assert len([q for q in plan.paths if q.k == k and q.id.startswith("S")]) == 1
        assert pf.vertices[0][0] == 0.0 and pf.vertices[-1][0] == pytest.approx(n_steps * st)
    # T: two lines the designed edge gap apart, 50 layers each
    for f in (f for f in feats if f.group == "tallgap"):
        a, b = paths[f.id + "a"], paths[f.id + "b"]
        assert sorted(a) == sorted(b) == list(range(50))
        assert ((b[0].vertices[0][0] - a[0].vertices[0][0]) - lw) * 1000 == pytest.approx(f.value, abs=1e-6)
    # E: a wall shifted sideways by the jut from half height; a pillar whose drop grows by the jut there
    cols = {c.id: c for c in plan.columns}
    for f in (f for f in feats if C.v16_row(f.id, f.group) == "E"):
        if f.id.endswith("w"):
            ys = [paths[f.id][k].vertices[0][1] for k in range(20)]
            assert len(set(ys[:10])) == len(set(ys[10:])) == 1
            assert (ys[10] - ys[9]) * 1000 == pytest.approx(f.value, abs=1e-9)
        else:
            c = cols[f.id]
            assert [c.radius_at(k) for k in range(10)] == [p.arc_r_mm] * 10
            jut = (printed_arc_radius_for(p, c.radius_at(10)) - printed_arc_radius_for(p, c.radius_at(9))) * 1000
            assert jut == pytest.approx(f.value, abs=1e-9)               # the printed head juts by the jut (M1)
    # the map labels sit at or above their own drawing
    for f in feats:
        x, y = C.map_label_xy(plan, f)
        assert x == f.xy_mm[0] and y >= f.xy_mm[1] - 1e-12


@pytest.mark.parametrize("pre", PRESETS)
def test_every_15_row_is_left_as_it_was(pre):
    """The 1.5 rows keep their ids, geometry, place and sheet lines; the sheet keeps its
    columns; `v16_rows=False` is the 1.5 coupon."""
    p = _prof(pre)
    new_plan, new_feats = C.coupon(p)
    old_plan, old_feats = C.coupon(p, v16_rows=False)
    # 2026-12-11 (1.9): the sheet gains one column at its end, `source` (what each value was read from); the eight
    # columns before it keep their names and places, and a sheet without it fits as before
    assert C.SHEET_COLUMNS == ["feature_id", "group", "n_layers", "design", "measure", "unit", "measured", "notes",
                               "source"]
    assert new_feats[:len(old_feats)] == old_feats
    assert all(C.v16_row(f.id, f.group) for f in new_feats[len(old_feats):])
    assert not any(C.v16_row(f.id, f.group) for f in old_feats)
    old_rows = C.sheet_rows(old_feats)
    assert C.sheet_rows(new_feats)[:len(old_rows)] == old_rows
    by_id = {pf.id: pf for pf in new_plan.paths}
    assert all(by_id[pf.id] == pf for pf in old_plan.paths)
    cid = {c.id: c for c in new_plan.columns}
    assert all(cid[c.id] == c for c in old_plan.columns)
    assert old_plan.predicted_features() == V15_FEATURES[pre]
    assert all(old_plan.design[k].difference(new_plan.design[k]).area < 1e-12 for k in old_plan.design)


@pytest.mark.parametrize("pre", PRESETS)
def test_predicted_features_are_the_entities_and_the_coupon_prints_in_under_an_hour(pre, tmp_path):
    p = _prof(pre)
    plan, feats = C.coupon(p)
    text = Path(emit_lisp(plan, tmp_path).path).read_text()
    ent = count_entities(text)
    n = plan.predicted_features()
    assert ent["LWPOLYLINE"] + ent["Arc"] == n == header_predicted_features(text) == V15_FEATURES[pre] + V16_ADDED
    b = print_time_block(plan, plan_travel(plan))
    assert b["total_seconds"] < 3600, b["total_text"]                # half an hour to an hour
    run_all_checks(plan)                                             # the new rows add no FAIL: only the sweep's
    assert {str(f.message)[:1] for f in plan.flags if f.severity == Severity.FAIL} == {"A"}
    assert not [f for f in plan.flags if (f.feature_id or "")[:1] in ("S", "T", "R", "E")]


@pytest.mark.parametrize("pre", PRESETS)
def test_the_coupon_lsp_stays_small_for_autocad_and_its_15_sheet_rows_are_bb71e8ds(pre, tmp_path):
    """2026-11-11: AutoCAD gave "error 65536" on the 1.7 MB coupon (pad spirals of up to 601 vertices).
    The coupon's spirals use 30° arcs (`generators.PAD_SPIRAL_STEP_DEG`): no polyline over 100 vertices, the .lsp under
    1 MB, the same features, and the sheet's 1.5 rows exactly as bb71e8d wrote them (ours)."""
    from ajslice.generators import PAD_SPIRAL_STEP_DEG
    assert PAD_SPIRAL_STEP_DEG == 30.0
    p = _prof(pre)
    plan, feats = C.coupon(p)
    path = Path(emit_lisp(plan, tmp_path).path)
    text = path.read_text()
    verts = [c.split("(entmake")[0].count("(cons 10 (list") for c in text.split('"LWPOLYLINE"')[1:]]
    assert verts and max(verts) <= 100 and max(len(pf.vertices) for pf in plan.paths) <= 100
    assert path.stat().st_size < 1_000_000
    gold = json.loads(GOLD15.read_text(encoding="utf-8"))["sheets"][pre]
    assert C.sheet_rows(feats)[:len(gold)] == gold
    assert C.sheet_rows(C.coupon(p, v16_rows=False)[1]) == gold


def test_the_photo_calibrations_feature_map_can_place_every_new_feature():
    """`calib_images` (design "auto") draws and locates a pillar-group feature as a disc and any other feature along
    its paths: every new feature is a pillar or has a path of non-zero length (a zero-length one crashed the
    registration's footprint)."""
    from shapely.geometry import LineString
    from ajslice import calib_images as ci
    for pre in PRESETS:
        fm = ci.coupon_map(_prof(pre))
        new = [f for f in fm.features if C.v16_row(f.id, f.group)]
        assert len(new) == 3 + 4 + 5 + 12
        for f in new:
            assert f.group == "pillar" or (f.paths_mm and all(LineString(pl).length > 0 for pl in f.paths_mm)), f.id
        assert {r["feature_id"] for r in fm.sheet_rows} >= {f.id for f in new}


# --------------------------------------------------------------------------- #
# the fit
# --------------------------------------------------------------------------- #
def test_the_synthetic_sheet_is_the_coupons_sheet_and_marked_synthetic():
    rows = C.read_sheet(SHEET16)
    assert SHEET16.name.startswith("SYNTH_") and all("SYNTHETIC" in r["notes"] for r in rows if r["measured"])
    _, feats = C.coupon(_prof("300"))
    blank = C.sheet_rows(feats)
    keys = ("feature_id", "group", "n_layers", "design", "measure", "unit")
    assert [tuple(str(r[k]) for k in keys) for r in rows] == [tuple(str(r[k]) for k in keys) for r in blank]
    assert {C.v16_row(r["feature_id"], r["group"]) for r in rows if r["measured"]} >= set(ROWS.values())


@pytest.mark.parametrize("pre", PRESETS)
def test_the_synthetic_sheet_round_trips_into_a_measured_preset(pre, tmp_path):
    res = C.fit(SHEET16)
    assert res.ladder_width_um == {10: 125.0, 25: 150.0, 50: 178.0} and res.tall_width_um == {50: 160.0}
    assert res.clearance_tall_um == 120.0 and res.clearance_tall_layers == 50 and res.clearance_um == 80.0
    assert res.arc_stroke_um == pytest.approx(58.0) and res.arc_slope == pytest.approx(2.03, abs=0.01)
    assert res.ledge_um_by_kind == {"wall": 7.0, "pillar": 4.0} and res.flat_ledge_um == 4.0
    # the width table: lines 1, comb 10, ladder 25 (shifted by the ladder-vs-comb 21 µm at 10), tall comb 50, wall 100
    assert res.width_by_layers == {1: pytest.approx(56.33, abs=0.01), 10: 104.0, 25: 129.0, 50: 160.0, 100: 181.0}
    base = 300 if pre == "300" else pre
    table = C.preset_table(res, base, preset_id="SYNTH-16", ink="SYNTH", when="2026-11-11")
    e = table["presets"]["SYNTH-16"]
    assert e["arc_stroke_um"] == pytest.approx(58.0) and e["flat_ledge_um"] == 4.0
    assert e["clearance_um"] == 120.0 and e["clearance_layers"] == 50
    assert e["line_width_by_layers"] == {"1": pytest.approx(56.33, abs=0.01), "10": 104.0, "25": 129.0, "50": 160.0,
                                         "100": 181.0}
    for fld, row in (("arc_stroke_um", "Arc stroke row"), ("flat_ledge_um", "ledge row"),
                     ("clearance_um", "tall-gap-comb"), ("line_width_by_layers", "wall ladder by layers")):
        assert e["notes"][fld].startswith("measured 2026-11-11, ink SYNTH") and row in e["notes"][fld], fld
    assert e["calibration"]["clearance_10_um"] == 80.0 and e["calibration"]["clearance_10_layers"] == 10
    # every other preset stays as it was
    assert {k: v for k, v in table["presets"].items() if k != "SYNTH-16"} == {
        str(k): v for k, v in load_presets().items()}
    # the written table loads, and the profile uses the measured values
    path = tmp_path / "my_nozzles.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    entry = load_presets(str(path))["SYNTH-16"]
    from ajslice.model import _PRESET_FIELDS
    prof = ProcessProfile(nozzle_um="SYNTH-16", **{k: entry[k] for k in _PRESET_FIELDS if k in entry})
    assert prof.flat_ledge_um == 4.0 and prof.arc_stroke_mm == pytest.approx(0.058)
    assert 2000 * printed_arc_radius_for(prof, 0.015) == pytest.approx(58.0)
    assert prof.clearance_at_um(50) == pytest.approx(120.0)
    pytest.importorskip("PySide6")
    from ajslice.gui.presets_page import validate_entry
    validate_entry(entry, "SYNTH-16")                                 # the app's Presets page takes it


def _without_growth_range(res_lines, entry):
    """2026-12-11 (1.9): the fit gains one line per feature type ("growth range, …") and the preset's calibration
    record two keys (`growth_range_um`, `growth_range_note`); everything else stays as on bb71e8d.  Returns the lines and
    the entry without them, and checks that each type's typical value is the preset's own field."""
    lines = [ln for ln in res_lines if not ln.startswith("growth range, ")]
    assert len(res_lines) - len(lines) == 3                       # pillars, walls, pads: one line each
    import copy
    e = copy.deepcopy(entry)
    cal = e["calibration"]
    rng = cal.pop("growth_range_um")
    assert cal.pop("growth_range_note") == C.GROWTH_RANGE_NOTE
    for kind, fld in C.GROWTH_FIELDS:
        assert rng[kind]["field"] == fld and rng[kind]["typical"] == e[fld], kind
        assert rng[kind]["low"] <= rng[kind]["typical"] <= rng[kind]["high"], kind
    return lines, e



def _assert_nested_eq(got, want, path: str = '') -> None:
    if isinstance(got, dict) and isinstance(want, dict):
        assert set(got) == set(want), f'{path}: keys differ {set(got) ^ set(want)}'
        for k in want:
            _assert_nested_eq(got[k], want[k], f'{path}.{k}')
    elif isinstance(got, list) and isinstance(want, list):
        assert len(got) == len(want), f'{path}: len {len(got)} != {len(want)}'
        for i, (a, b) in enumerate(zip(got, want)):
            _assert_nested_eq(a, b, f'{path}[{i}]')
    elif isinstance(got, float) and isinstance(want, float):
        assert got == pytest.approx(want, rel=1e-12, abs=1e-12), f'{path}: {got!r} != {want!r}'
    else:
        assert got == want, f'{path}: {got!r} != {want!r}'


def test_an_old_sheet_fits_exactly_as_on_bb71e8d_and_no_preset_changed():
    gold = json.loads(GOLD15.read_text(encoding="utf-8"))
    # 2026-12-13 (1.9): the gold was written with the arc diameter's earlier key: its entries are read as a preset table
    # reads them (`resolve_preset_aliases`), every value compared whole as before
    from ajslice.model import resolve_preset_aliases as rpa
    gold["base_presets"] = {k: rpa(v) for k, v in gold["base_presets"].items()}
    gold["fits"] = {k: rpa(v) for k, v in gold["fits"].items()}
    cur = {str(k): v for k, v in load_presets().items()}
    for k, v in cur.items():
        for fk, fv in v.items():
            if fk not in ("label", "notes", "calibration", "arc_diameter_um", "droplet_um"):
                assert fv == gold["base_presets"][k][fk], (k, fk)
    res = C.fit(SHEET15)
    # 2026-12-11 (1.9): the growth range per feature type is new in the lines and the calibration record; every other
    # line and every other key of each preset is still compared whole with the gold, and the typical values with the
    # preset's own fields (`_without_growth_range`)
    assert not res.has_v16()
    for key, want in gold["fits"].items():
        base, lf = key.split("|")
        t = C.preset_table(res, 300 if base == "300" else base, preset_id="SYNTH-OLD", ink="SYNTH", when="2026-11-11",
                           layer_from=lf)
        lines, entry = _without_growth_range(res.lines(), t["presets"]["SYNTH-OLD"])
        assert lines == gold["lines"]
        # Compare all numeric and structural preset values (excluding public-scrubbed label/notes prose)
        _assert_nested_eq({k: v for k, v in entry.items() if k not in ('label', 'notes')},
                          {k: v for k, v in want.items() if k not in ('label', 'notes')}, key)
    # the 1.6 coupon's sheet with only the 1.5 rows filled fits the same
    _, feats = C.coupon(_prof("300"))
    old = {(r["feature_id"], r["measure"]): r["measured"] for r in C.read_sheet(SHEET15)}
    rows = C.sheet_rows(feats)
    for r in rows:
        r["measured"] = old.get((r["feature_id"], r["measure"]), "")
    res2 = C.fit(_rows_csv(rows))
    t = C.preset_table(res2, 300, preset_id="SYNTH-OLD", ink="SYNTH", when="2026-11-11", layer_from="pillars")
    lines2, entry2 = _without_growth_range(res2.lines(), t["presets"]["SYNTH-OLD"])
    assert lines2 == gold["lines"]
    assert entry2 == gold["fits"]["300|pillars"]
    assert res2.lines() == res.lines()


def test_a_value_the_sheet_lacks_leaves_the_preset_as_it_was():
    _, feats = C.coupon(_prof("300-NMC"))
    rows = C.sheet_rows(feats)
    for r in rows:                                                   # only the Arc row and the ladder measured
        if C.v16_row(r["feature_id"], r["group"]) == "R":
            r["measured"] = f"{2 * float(r['feature_id'][1:]) + 30:g}"          # a stroke of 60 µm
        if r["group"] == "ladder":
            r["measured"] = {"10": "120", "25": "150", "50": "175"}[str(r["n_layers"])]
    res = C.fit(rows)
    assert res.arc_stroke_um == pytest.approx(60.0) and res.flat_ledge_um is None and res.clearance_tall_um is None
    assert any("its widths go into the table as read" in n for n in res.notes)
    base = load_presets()["300-NMC"]
    e = C.preset_table(res, "300-NMC", preset_id="X", when="2026-11-11")["presets"]["X"]
    assert e["arc_stroke_um"] == pytest.approx(60.0)
    for k in ("clearance_um", "clearance_layers", "critical_angle_deg", "layer_height_um", "line_width_um"):
        assert e[k] == base[k], k
    assert "flat_ledge_um" not in e
    # the width table: the ladder's three entries over the base's, the base's 1-layer entry kept and named
    assert e["line_width_by_layers"] == {"1": 56.3, "10": 120.0, "25": 150.0, "50": 175.0}
    assert "kept from the base preset: 1 layers" in e["notes"]["line_width_by_layers"]


def test_ledges_none_or_all_standing_say_so():
    _, feats = C.coupon(_prof("300"))
    rows = C.sheet_rows(feats)
    for r in rows:
        if C.v16_row(r["feature_id"], r["group"]) == "E" and r["measure"] == "stood":
            r["measured"] = "no" if r["feature_id"].endswith("w") else "yes"
    res = C.fit(rows)
    assert res.ledge_um_by_kind == {"pillar": 20.0} and res.flat_ledge_um is None
    assert any("no wall ledge stood" in n for n in res.notes) and any("every pillar ledge stood" in n for n in res.notes)
    assert "flat_ledge_um" not in C.preset_table(res, 300, preset_id="X")["presets"]["X"]


def test_the_cli_writes_the_rows_and_fits_the_synthetic_sheet(tmp_path, capsys):
    assert main(["gen", "coupon", "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40", "--out",
                 str(tmp_path / "c")]) == 0
    out = capsys.readouterr().out
    assert "v1.6 rows: ledges 2/4/7/10/15/20 µm on walls and pillars; Arc stroke row ArcR 15/22.5/30/37.5/45 µm" in out
    text = (tmp_path / "c" / "Calibration_Coupon_measurements.csv").read_text(encoding="utf-8")
    _, feats = C.coupon(_prof("300"))
    assert text == C.sheet_csv(feats) and text.count("\nS") == 3 and text.count("\nT") == 8
    assert (tmp_path / "c" / "Calibration_Coupon_map.png").read_bytes()[:4] == b"\x89PNG"
    assert main(["gen", "coupon", "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40", "--v15",
                 "--out", str(tmp_path / "v15")]) == 0
    assert "v1.6 rows" not in capsys.readouterr().out
    _, old = C.coupon(_prof("300"), v16_rows=False)
    assert (tmp_path / "v15" / "Calibration_Coupon_measurements.csv").read_text(encoding="utf-8") == C.sheet_csv(old)
    assert main(["gen", "coupon", "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                 "--ledges", "3,6", "--tall-gaps", "100,200", "--out", str(tmp_path / "kw")]) == 0
    assert "ledges 3/6 µm" in capsys.readouterr().out
    assert main(["gen", "coupon", "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                 "--ledges", "0,3", "--out", str(tmp_path / "bad")]) == 2
    assert not (tmp_path / "bad").exists()
    capsys.readouterr()
    preset = tmp_path / "my_nozzles.json"
    assert main(["calibrate-fit", str(SHEET16), "--base", "300-LFP", "--id", "SYNTH-16", "--ink", "SYNTH", "--out",
                 str(preset)]) == 0
    out = capsys.readouterr().out
    assert "Arc stroke (printed diameter − 2·ArcR + droplet, mean over 5 pillars, ours): 58.0 µm" in out
    assert "v1.6 rows: Arc stroke 58.0 µm; largest ledge that stood 4.0 µm; clearance 120.0 µm at 50 layers" in out
    e = json.loads(preset.read_text(encoding="utf-8"))["presets"]["SYNTH-16"]
    assert e["flat_ledge_um"] == 4.0 and e["notes"]["flat_ledge_um"].startswith("measured ")
    capsys.readouterr()
    assert main(["calibrate-fit", str(SHEET15), "--id", "OLD", "--out", str(tmp_path / "old.json")]) == 0
    assert "v1.6 rows" not in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# the support check reads flat_ledge_um only when the preset has it
# --------------------------------------------------------------------------- #
def _ledge_stack(p: ProcessProfile, jut_um: float, shape: str) -> SectionStack:
    """10 layers of a disc (or a 300 × 150 µm bar), then 10 layers one jut wider all round (SYNTHETIC; the bar grows by
    a round offset, so its corners jut by the jut too)."""
    j = jut_um / 1000.0
    lo = Point(0, 0).buffer(0.1, quad_segs=64) if shape == "disc" else box(-0.15, -0.075, 0.15, 0.075)
    hi = lo.buffer(j, quad_segs=64)
    secs = [lo] * 10 + [hi] * 10
    dz = p.layer_height_mm
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * dz for k in range(20)], layer_height_mm=dz, name="Ledge")


def _verdict(p, jut_um, shape):
    res = slice_sections(_ledge_stack(p, jut_um, shape), p, name="Ledge")
    flags = [f for f in res.plan.flags if f.code == "SUPPORT"]
    return {f.severity.value for f in flags}, flags


@pytest.mark.parametrize("pre", PRESETS)
@pytest.mark.parametrize("shape", ["disc", "bar"])
def test_a_measured_ledge_moves_the_fail_edge_and_none_keeps_d5(pre, shape):
    p = _prof(pre)
    L = _step_um(p)
    assert p.flat_ledge_um is None
    # without the field: D5 as before — a WARN under FLAT_STEP_ALLOWED steps, a FAIL past it (the wording unchanged)
    got, fl = _verdict(p, 0.98 * SUP.FLAT_STEP_ALLOWED * L, shape)
    assert got == {"warn"} and f"under {SUP.FLAT_STEP_ALLOWED:g} × the step [ASSUMED]" in fl[0].message
    got, fl = _verdict(p, 1.02 * SUP.FLAT_STEP_ALLOWED * L, shape)
    assert got == {"fail"} and f"≥ {SUP.FLAT_STEP_ALLOWED:g} × the allowed" in fl[0].message
    # a measured ledge past the band: a jut up to it WARNs (it stood on the coupon), past it FAILs
    big = dataclasses.replace(p, flat_ledge_um=round(5.0 * L, 2))
    got, fl = _verdict(big, 4.0 * L, shape)
    assert got == {"warn"} and "ledge that stood on the calibration coupon (measured)" in fl[0].message
    got, fl = _verdict(big, 5.5 * L, shape)
    assert got == {"fail"} and f"past the {big.flat_ledge_um:g} µm ledge that stood" in fl[0].message
    # a measured ledge inside the band: the band's upper part FAILs; under one step nothing
    small = dataclasses.replace(p, flat_ledge_um=round(1.5 * L, 2))
    assert _verdict(small, 1.3 * L, shape)[0] == {"warn"} and _verdict(small, 2.0 * L, shape)[0] == {"fail"}
    assert _verdict(small, 0.8 * L, shape)[0] == set()
    assert "ledge that stood on the calibration coupon" in SUP._rule_text(small)
    assert SUP._rule_text(p) == SUP._rule_text(dataclasses.replace(p, flat_ledge_um=None))


def test_the_assumed_row_values_are_in_the_registry():
    for name in ("LEDGE_JUT_STEPS", "TALL_GAP_CLEARANCES"):
        a = find(name, "ajslice.calibration")
        assert a is not None and a.value() == getattr(C, name) and "[ASSUMED]" in a.source
