"""
Growth per layer kept as a range per feature type (walls, pillars, pads) over its coupon row.

The fit keeps, for each type it gives a growth for, the least-squares slope and intercept of height against layer count
and a range: `typical` is the value the preset already gets (the tallest feature's height / layers), `low` / `high`
the smallest / largest of each point's height / layers and the fitted slope (when positive).  The range is written to
the preset's calibration record (`growth_range_um`) and shown by the fit (one line per type); the leans are judged and
designed at its low end (`test_v19_growth_low_end`).  Old sheets give the same typical values and the same presets apart from the new record keys.

Every sheet here is synthetic (SYNTH_ fixtures, or rows built in the test with a known line): no measured value.
"""
from __future__ import annotations

import copy
import csv
import dataclasses
import io
import json
from pathlib import Path

import pytest

from ajslice import calibration as C
from ajslice import model as M
from ajslice.assumptions import find
from ajslice.cli import main
from ajslice.model import ProcessProfile, load_presets

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_calibration_v160"
SHEET15 = FIX / "SYNTH_v15_coupon_sheet_300.csv"
SHEET16 = FIX / "SYNTH_v16_coupon_sheet_300.csv"
GOLD15 = FIX / "SYNTH_v15_fit_on_bb71e8d.json"
PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]
OLD_SHEETS = [pytest.param(SHEET15, id="v15-sheet"), pytest.param(SHEET16, id="v16-sheet")]
NEW_KEYS = ("growth_range_um", "growth_range_note")


def _row(fid, group, n, measure, measured, source="", notes=""):
    return {"feature_id": fid, "group": group, "n_layers": str(n), "design": "", "measure": measure, "unit": "µm",
            "measured": measured, "notes": notes, "source": source}


def _line_rows(group, measure, letter, layers, slope, intercept):
    """SYNTH: one row of a type whose heights lie exactly on height = slope × layers + intercept."""
    return [_row(f"{letter}{n}", group, n, measure, f"{slope * n + intercept:g}") for n in layers]


def _csv(rows) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=C.SHEET_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _no_range(res):
    """The same fit result without its growth range (what the preset table was before the range)."""
    r = copy.deepcopy(res)
    r.growth_range = {}
    return r


def _entry(res, pre, **kw):
    return C.preset_table(res, pre, preset_id="SYNTH-GR", ink="SYNTH", when="2026-12-11", **kw)["presets"]["SYNTH-GR"]


# --------------------------------------------------------------------------- #
# old sheets: the same typical values, the same preset apart from the two new keys
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
@pytest.mark.parametrize("sheet", OLD_SHEETS)
def test_an_old_sheet_keeps_its_typical_values_and_its_preset(sheet, pre):
    res = C.fit(sheet)
    rates = {"pillar": res.pillar_rate, "wall": res.wall_rate, "pad": res.pad_rate}
    assert set(res.growth_range) == {"pillar", "wall", "pad"}
    for kind, g in res.growth_range.items():
        assert g.typical == rates[kind].per_layer_um                          # exactly today's value
        assert g.low <= g.typical <= g.high
    for lf in C.LAYER_FROM:
        e = _entry(res, pre, layer_from=lf)
        before = _entry(_no_range(res), pre, layer_from=lf)
        cal = dict(e["calibration"])
        rng = cal.pop("growth_range_um")
        assert cal.pop("growth_range_note") == C.GROWTH_RANGE_NOTE
        assert {k: v for k, v in e.items() if k != "calibration"} == {k: v for k, v in before.items()
                                                                       if k != "calibration"}
        assert cal == before["calibration"] and not any(k in before["calibration"] for k in NEW_KEYS)
        for kind, fld in C.GROWTH_FIELDS:
            assert rng[kind]["typical"] == e[fld] and rng[kind]["field"] == fld
        assert rng[{"pillars": "pillar", "walls": "wall", "pads": "pad"}[lf]]["typical"] == e["layer_height_um"]


@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
def test_the_v15_sheet_still_gives_the_gold_preset_apart_from_the_new_keys(pre):
    gold = json.loads(GOLD15.read_text(encoding="utf-8"))
    e = C.preset_table(C.fit(SHEET15), pre, preset_id="SYNTH-OLD", ink="SYNTH", when="2026-11-11",
                       layer_from="pillars")["presets"]["SYNTH-OLD"]
    assert all(k in e["calibration"] for k in NEW_KEYS)
    e = dict(e, calibration={k: v for k, v in e["calibration"].items() if k not in NEW_KEYS})
    # 2026-12-13 (1.9): the gold was written with the arc diameter's earlier key: read as a preset table reads it
    want = M.resolve_preset_aliases(gold["fits"][f"{pre}|pillars"])
    assert {k: v for k, v in e.items() if k not in ("label", "notes")} == {
        k: v for k, v in want.items() if k not in ("label", "notes")
    }


# --------------------------------------------------------------------------- #
# a row on a known line: the fit returns its slope and intercept; low / high as defined
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
def test_a_row_on_a_known_line_gives_its_slope_and_intercept(pre):
    rows = (_line_rows("pillar", "height", "P", (25, 50, 100, 200), 3.2, 6.0)       # positive intercept
            + _line_rows("wall", "height", "W", (10, 25, 50, 100), 2.5, -5.0)       # negative intercept
            + _line_rows("pad", "thickness", "D", (4, 8, 16), 1.25, 0.0))           # through the origin
    res = C.fit(_csv(rows))
    p, w, d = (res.growth_range[k] for k in ("pillar", "wall", "pad"))
    assert p.slope == pytest.approx(3.2, abs=1e-9) and p.intercept == pytest.approx(6.0, abs=1e-9)
    assert w.slope == pytest.approx(2.5, abs=1e-9) and w.intercept == pytest.approx(-5.0, abs=1e-9)
    assert d.slope == pytest.approx(1.25, abs=1e-9) and d.intercept == pytest.approx(0.0, abs=1e-9)
    # pillars: the short pillar carries the offset (high), the slope takes it out (low); typical = the tallest's h / n
    assert p.typical == pytest.approx((3.2 * 200 + 6.0) / 200) and p.high == pytest.approx((3.2 * 25 + 6.0) / 25)
    assert p.low == pytest.approx(3.2)
    # walls: a negative offset turns it round — the slope is the high end, the shortest wall the low end
    assert w.typical == pytest.approx((2.5 * 100 - 5.0) / 100) and w.high == pytest.approx(2.5)
    assert w.low == pytest.approx((2.5 * 10 - 5.0) / 10)
    # pads: no offset — every reading is the slope
    assert d.low == pytest.approx(1.25) and d.typical == pytest.approx(1.25) and d.high == pytest.approx(1.25)
    assert (p.n_points, w.n_points, d.n_points) == (4, 4, 3) and not (p.note or w.note or d.note)
    assert [f for f, _n, _h in p.points] == ["P25", "P50", "P100", "P200"]
    # the preset's record, to 3 decimals as the preset's own fields; the typical value is that field
    e = _entry(res, pre)
    rec = e["calibration"]["growth_range_um"]
    assert rec["pillar"] == {"low": 3.2, "typical": 3.23, "high": 3.44, "n": 4, "slope": 3.2, "intercept": 6.0,
                             "field": "pillar_drop_um",
                             "points": [["P25", 25, 86.0], ["P50", 50, 166.0], ["P100", 100, 326.0],
                                        ["P200", 200, 646.0]]}
    assert rec["wall"]["low"] == 2.0 and rec["wall"]["high"] == 2.5 and rec["wall"]["intercept"] == -5.0
    assert rec["pad"]["intercept"] == 0.0 and str(rec["pad"]["intercept"]) == "0.0"           # never "-0.0"
    assert (e["pillar_drop_um"], e["path_layer_um"], e["fill_layer_um"]) == (3.23, 2.45, 1.25)
    # shown: one line per type, in the fit's lines, after the slopes
    lines = res.lines()
    shown = [ln for ln in lines if ln.startswith("growth range, ")]
    assert shown == [
        "growth range, pillars (µm per drop): low 3.2, typical 3.23, high 3.44 (4 points; slope 3.2 µm per drop, "
        "intercept +6 µm)",
        "growth range, walls (µm per layer): low 2, typical 2.45, high 2.5 (4 points; slope 2.5 µm per layer, "
        "intercept -5 µm)",
        "growth range, pads (µm per layer): low 1.25, typical 1.25, high 1.25 (3 points; slope 1.25 µm per layer, "
        "intercept +0 µm)"]
    assert lines.index(shown[0]) == lines.index(res.pad.text("  (pad slope)")) + 1


@pytest.mark.tier0
def test_one_point_is_its_value_three_times_marked_one_point():
    res = C.fit([_row("W50", "wall", 50, "height", "137")])
    g = res.growth_range["wall"]
    assert (g.low, g.typical, g.high) == (137 / 50, 137 / 50, 137 / 50) and g.note == "one point"
    assert g.slope is None and g.intercept is None and g.n_points == 1
    assert set(res.growth_range) == {"wall"}                                    # no pillar, no pad: no range
    assert res.growth_range_lines() == [
        "growth range, walls (µm per layer): low 2.74, typical 2.74, high 2.74 (one point: W50)"]
    rec = _entry(res, 300)["calibration"]["growth_range_um"]
    assert rec == {"wall": {"low": 2.74, "typical": 2.74, "high": 2.74, "n": 1, "slope": None, "intercept": None,
                            "field": "path_layer_um", "points": [["W50", 50, 137.0]], "note": "one point"}}


@pytest.mark.tier0
def test_two_features_at_one_layer_count_give_a_spread_but_no_slope():
    res = C.fit([_row("P100", "pillar", 100, "height", "350"), _row("P100b", "pillar", 100, "height", "370")])
    g = res.growth_range["pillar"]
    assert g.typical == res.pillar_rate.per_layer_um == pytest.approx(3.7)    # ties: the larger height (as before)
    assert g.low == pytest.approx(3.5) and g.high == pytest.approx(3.7) and g.slope is None
    assert g.note == "one layer count: no slope" and g.n_points == 2
    assert "2 points; one layer count: no slope" in res.growth_range_lines()[0]


@pytest.mark.tier0
def test_a_slope_that_is_not_positive_is_left_out_of_the_range_and_said():
    res = C.fit([_row("P25", "pillar", 25, "height", "100"), _row("P50", "pillar", 50, "height", "90")])
    g = res.growth_range["pillar"]
    assert g.slope == pytest.approx(-0.4) and g.typical == pytest.approx(1.8)
    assert g.low == pytest.approx(1.8) and g.high == pytest.approx(4.0)
    assert g.note == "the slope is not positive: left out of the range"
    assert g.note in res.growth_range_lines()[0]


@pytest.mark.tier0
def test_a_sheet_without_heights_has_no_range_and_no_record():
    res = C.fit([_row("L1", "line", 1, "width", "55")])
    assert res.growth_range == {} and not any(ln.startswith("growth range") for ln in res.lines())
    assert not any(k in _entry(res, 300)["calibration"] for k in NEW_KEYS)


# --------------------------------------------------------------------------- #
# only the values the source rules admit are points
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
def test_the_points_are_the_heights_the_source_rules_admit(pre):
    rows = [_row("P25", "pillar", 25, "height", "40", "screenshot"),
            _row("P50", "pillar", 50, "height", "70", "screenshot"),          # read low on the screenshot …
            _row("P50", "pillar", 50, "height", "80", "tilt"),                # … the tilt view is used
            _row("P100", "pillar", 100, "height", "160", "native"),
            _row("P200", "pillar", 200, "height", "", "screenshot", f"LEFT OUT OF THE FIT ({C.TIP_UNDER_READ})"),
            _row("R15", "pillar", 25, "height", "999", "native"),             # the Arc row: not a ladder pillar
            _row("W50", "wall", 50, "height", "90", "side")]
    res = C.fit(rows)
    g = res.growth_range["pillar"]
    assert g.points == [("P25", 25, 40.0), ("P50", 50, 80.0), ("P100", 100, 160.0)]
    assert g.n_points == res.pillar.n_points == 3 and g.slope == res.pillar.per_layer_um
    assert g.typical == res.pillar_rate.per_layer_um == pytest.approx(1.6)
    assert {f for f, _n, _h in g.points} | {"W50"} == set(res.height_sources)
    cal = _entry(res, pre)["calibration"]
    assert [p[0] for p in cal["growth_range_um"]["pillar"]["points"]] == ["P25", "P50", "P100"]
    assert cal["heights_left_out"] == {"P200": f"screenshot: {C.TIP_UNDER_READ}"}


# --------------------------------------------------------------------------- #
# what the profile takes from it
# --------------------------------------------------------------------------- #
# 2026-12-12 (1.9): the leans are now judged and designed at the range's low end, so the profile from a fitted preset
# carries the low and typical value per type (`growth_low_um`); every other field and the provenance lines stay the
# same with or without the range (was: the two profiles equal in every field).
@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
def test_the_profile_from_a_fitted_preset_is_the_same_with_or_without_the_range(pre, tmp_path, monkeypatch):
    res = C.fit(SHEET16)
    with_range = _entry(res, pre)
    without = _entry(_no_range(res), pre)
    assert "growth_range_um" in with_range["calibration"] and "growth_range_um" not in without["calibration"]
    path = tmp_path / "SYNTH_table.json"
    path.write_text(json.dumps({"presets": {"SYNTH-GR": with_range, "SYNTH-GR0": without}}), encoding="utf-8")
    loaded = load_presets(str(path))
    for pid in ("SYNTH-GR", "SYNTH-GR0"):
        monkeypatch.setitem(M.NOZZLE_PRESETS, pid, loaded[pid])
    a, b = ProcessProfile.from_nozzle("SYNTH-GR"), ProcessProfile.from_nozzle("SYNTH-GR0")
    assert b.growth_low_um is None
    assert a.growth_low_um == {k: {"low": res.growth_range[k].record(f)["low"],
                                   "typical": res.growth_range[k].record(f)["typical"]} for k, f in C.GROWTH_FIELDS}
    assert dataclasses.replace(a, nozzle_um="X", growth_low_um=None) == dataclasses.replace(b, nozzle_um="X")
    assert a.provenance_lines(named=True) == b.provenance_lines(named=True)
    from ajslice.multimat import layer_height_interval
    assert layer_height_interval(loaded["SYNTH-GR"]) is None                    # the interval key is not written


# 2026-12-12 (1.9): the record's note now says the leans read the range's low end (was: nothing in slicing reads it)
@pytest.mark.tier0
def test_the_rule_is_a_registered_assumption():
    a = find("GROWTH_RANGE_READINGS", "ajslice.calibration")
    assert a is not None and a.value() == C.GROWTH_RANGE_READINGS and "[ASSUMED]" in a.source
    assert "fitted slope" in C.GROWTH_RANGE_READINGS
    assert "The leans are judged and designed at its low end" in C.GROWTH_RANGE_NOTE


# --------------------------------------------------------------------------- #
# calibrate-fit shows it and writes it
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("pre", PRESETS)
def test_calibrate_fit_prints_one_line_per_type_and_writes_the_range(pre, tmp_path, capsys):
    out = tmp_path / "SYNTH_my_nozzles.json"
    assert main(["calibrate-fit", str(SHEET16), "--base", str(pre), "--id", "SYNTH-GR", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    res = C.fit(SHEET16)
    for ln in res.growth_range_lines():
        assert ln in text.splitlines()
    assert sum(1 for ln in text.splitlines() if ln.startswith("growth range, ")) == 3
    e = json.loads(out.read_text(encoding="utf-8"))["presets"]["SYNTH-GR"]
    assert e["calibration"]["growth_range_um"] == {k: res.growth_range[k].record(f) for k, f in C.GROWTH_FIELDS}
    assert e["calibration"]["growth_range_note"] == C.GROWTH_RANGE_NOTE
