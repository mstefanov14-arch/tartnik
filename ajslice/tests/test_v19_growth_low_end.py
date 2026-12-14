"""
Leans judged and designed as a step per layer against the low end of a fitted preset's growth range.

A preset fitted on the calibration coupon keeps, per feature type, a growth range (low / typical / high) in its
calibration record (`growth_range_um`).  The profile built from it carries the low end per type (`growth_low_um`), and
every lean judged with a growth per layer is judged at that low end when the type's growth is the preset's measured
value: a step per layer is compared with what the critical angle allows at the lowest measured growth.  Where the
program turns an asked angle into a step it uses the same growth, so the asked angle holds there; a step typed as such
is used as it is.  A growth margin (`--growth-margin`, default 0) lowers that growth further.  The flag text and the
summary's lean block say which growth was assumed.  Without a range and without a margin nothing changes.

Every preset here is synthetic: made in the test from a shipped preset (`300-LFP`, `300`) with a range written into it.
No value here is a measurement or a default.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

from ajslice import lattice as LAT
from ajslice import model as M
from ajslice.cli import main
from ajslice.generators import pillar_grid
from ajslice.model import ProcessProfile, profile_asdict
from ajslice.rules.constraints import lean_z_lookup, run_all_checks, z_lookup

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
TILT60 = FIXTURES / "synthetic" / "SYNTH_cyl_tilt60_d60_h400.stl"
# The "_to40" lean sweep: per-column steps (µm per layer) of a file designed in angles (90 / 65 / 62 / 59 / 56 / 53 /
# 50 / 45 / 40°) at an estimated growth of 3.6 µm per layer.  A print of it grew about 2.9 µm per layer (a first look
# from its tilt views, not a calibration value).  Both growths are test inputs here, never a preset's or a default.
TO40_DX_UM = (0.0, 1.679, 1.914, 2.163, 2.428, 2.713, 3.021, 3.600, 4.290)
TO40_ANGLES = (90.0, 65.0, 62.0, 59.0, 56.0, 53.0, 50.0, 45.0, 40.0)
TYPICAL = 3.6
LOW = 2.9
CRIT = 40.0


def _entry(base, low=None, typical=TYPICAL, *, layer=TYPICAL, drop=TYPICAL) -> dict:
    """SYNTH: a user preset made from the shipped preset `base`: its layer height and pillar drop set to `layer` /
    `drop`, and — with `low` — a pillar growth range low / typical / high in its calibration record, as calibrate-fit
    writes it."""
    e = json.loads(json.dumps(M.NOZZLE_PRESETS[base]))
    e["label"] = f"SYNTH from {base}"
    e["layer_height_um"], e["pillar_drop_um"] = float(layer), float(drop)
    if low is not None:
        e["calibration"] = {"growth_range_um": {"pillar": {"low": float(low), "typical": float(typical),
                                                           "high": 4.6, "n": 3, "field": "pillar_drop_um"}}}
    return e


@pytest.fixture
def preset(monkeypatch):
    """register(base, low, …) → the id of a SYNTH preset in the loaded table (removed after the test)."""
    def register(base, low=None, typical=TYPICAL, *, layer=TYPICAL, drop=TYPICAL, pid=None) -> str:
        pid = pid or f"SYNTH-GL-{base}"
        monkeypatch.setitem(M.NOZZLE_PRESETS, pid, _entry(base, low, typical, layer=layer, drop=drop))
        return pid
    return register


def _to40(profile: ProcessProfile):
    plan = pillar_grid(profile, 100, 0.65, 5, col_dx_mm=[d / 1000.0 for d in TO40_DX_UM])
    run_all_checks(plan)
    return plan


def _angle_flags(plan) -> list:
    return [f for f in plan.flags if f.code == "ANGLE"]


def _cols(flags) -> set:
    return {f.feature_id.split("R")[0] for f in flags}


# --------------------------------------------------------------------------- #
# the profile carries the low end
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_a_fitted_range_reaches_the_profile_and_shipped_presets_have_none(base, preset):
    p = ProcessProfile.from_nozzle(preset(base, LOW))
    assert p.growth_low_um == {"pillar": {"low": LOW, "typical": TYPICAL}}
    assert p.growth_low_end("pillar") == (LOW, TYPICAL) and p.growth_low_end("wall") is None
    assert p.lean_growth_factor("pillar") == pytest.approx(LOW / TYPICAL) == p.lean_growth_factor(None)
    assert p.lean_growth_factor("wall") == 1.0
    for key in M.NOZZLE_PRESETS:                        # every shipped preset: no range, every lean as before
        if str(key).startswith("SYNTH"):
            continue
        q = ProcessProfile.from_nozzle(key)
        assert q.growth_low_um is None and q.lean_growth_factor(None) == 1.0 and q.lean_growth_text(None) is None
        assert q.lean_dz_mm(q.layer_height_mm, None) == q.layer_height_mm


@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_a_growth_typed_by_hand_replaces_the_range(base, preset):
    pid = preset(base, LOW)
    typed = ProcessProfile.from_nozzle(pid, pillar_drop_um=4.0)          # another pillar growth: its range goes
    assert typed.growth_low_end("pillar") is None and typed.lean_growth_factor(None) == 1.0
    same = ProcessProfile.from_nozzle(pid, pillar_drop_um=TYPICAL)       # the measured value typed again: it stays
    assert same.lean_growth_factor("pillar") == pytest.approx(LOW / TYPICAL)
    # another layer height with the measured pillar drop: the layer spacing scaled to the range's low end
    lay = ProcessProfile.from_nozzle(pid, layer_height_um=2.0)
    assert lay.lean_dz_mm(lay.layer_height_mm) == pytest.approx(0.002 * LOW / TYPICAL)
    assert "2 µm layer height scaled to the low end" in lay.lean_growth_text()


# --------------------------------------------------------------------------- #
# judging: the _to40 sweep
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_the_to40_steps_are_flagged_at_the_low_end_and_pass_at_the_typical_growth(base, preset):
    p = ProcessProfile.from_nozzle(preset(base, LOW), critical_angle_deg=CRIT, arc_diameter_um=15.0)
    plan = _to40(p)
    flags = _angle_flags(plan)
    assert _cols(flags) == {"C7", "C8"}                  # the 45° and 40° columns, all 5 rows
    assert {f.feature_id for f in flags} == {f"C{c}R{r}" for c in (7, 8) for r in range(5)}
    assert {f.severity for f in flags} == {M.Severity.FAIL}
    first = {f.feature_id: f.message for f in sorted(flags, key=lambda f: f.k)}
    assert first["C7R0"].startswith("C7R0: 38.9° < critical 40°")         # atan(2.9 / 3.600)
    assert first["C8R0"].startswith("C8R0: 34.1° < critical 40°")         # atan(2.9 / 4.290)
    for f in flags:                                      # the flag names the growth it used
        assert "judged at the low end of the preset's measured pillar growth, 2.9 µm per layer (typical 3.6)" in \
            f.message
    by_id = {c.id: c for c in plan.columns}
    assert by_id["C7R0"].min_lean_deg == pytest.approx(math.degrees(math.atan2(LOW, 3.600)))
    assert by_id["C6R0"].min_lean_deg == pytest.approx(math.degrees(math.atan2(LOW, 3.021)))   # 43.8°: passes
    # at 3.6: a range whose low end is 3.6, or no range with a 3.6 µm layer height — no column flagged
    for q in (ProcessProfile.from_nozzle(preset(base, TYPICAL, pid="SYNTH-GL-36"), critical_angle_deg=CRIT,
                                         arc_diameter_um=15.0),
              ProcessProfile.from_nozzle(preset(base, None, pid="SYNTH-GL-0"), critical_angle_deg=CRIT,
                                         arc_diameter_um=15.0)):
        assert q.lean_growth_factor(None) == 1.0
        assert _angle_flags(_to40(q)) == []


@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_gen_grid_says_the_growth_in_the_summary_and_the_header(base, preset, tmp_path):
    pid = preset(base, LOW)
    out = tmp_path / "grid"
    main(["gen", "grid", "--dx", ",".join(f"{d:g}" for d in TO40_DX_UM), "--rows", "5", "--cell", "650", "--layers",
          "100", "--nozzle", pid, "--crit", "40", "--droplet", "15", "--summary-json", "--out", str(out)])
    s = json.loads((out / "PILLAR_GRID_summary.json").read_text(encoding="utf-8"))
    assert s["lean"]["basis"] == ("per-layer lean judged at the low end of the preset's measured pillar growth, "
                                  "2.9 µm per layer (typical 3.6)")
    assert s["lean"]["n_below_critical"] == 10
    assert s["flag_counts"].get("fail:ANGLE", 0) == 2 * 5 * 99
    head = " ".join(ln.lstrip(";").strip() for ln in (out / "PILLAR_GRID.lsp").read_text(encoding="ascii").splitlines()
                    if ln.startswith(";"))           # the header block, its wrapped lines joined
    lean = head[head.index("lean: "):head.index("overlap: ")]
    assert "10 column(s) below the 40 deg critical angle (ANGLE FAIL)" in lean
    assert "judged at the low end of the preset's measured pillar growth, 2.9 um per layer (typical 3.6)" in lean
    prov = json.loads((out / "PILLAR_GRID.provenance.json").read_text(encoding="utf-8"))
    assert "growth_margin" not in prov["args"] and "growth_margin" not in prov["profile"]   # not given: not recorded
    assert prov["profile"]["growth_low_um"] == {"pillar": {"low": LOW, "typical": TYPICAL}}


# --------------------------------------------------------------------------- #
# the margin
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_the_margin_lowers_the_growth_the_leans_are_judged_at(base, preset):
    pid = preset(base, None)                             # no range: the 3.6 µm layer height, lowered by the margin
    p0 = ProcessProfile.from_nozzle(pid, critical_angle_deg=CRIT, arc_diameter_um=15.0)
    assert _angle_flags(_to40(p0)) == []
    p = dataclasses.replace(p0, growth_margin=0.2)       # 3.6 × 0.8 = 2.88 µm per layer
    assert p.lean_growth_factor(None) == pytest.approx(0.8)
    flags = _angle_flags(_to40(p))
    assert _cols(flags) == {"C7", "C8"}
    msg = min(flags, key=lambda f: (f.feature_id, f.k)).message
    assert msg.startswith("C7R0: 38.7° < critical 40°") and "less the 20 % growth margin" in msg
    # with the range too: the low end lowered again (2.9 × 0.9 = 2.61; the 50° column, 3.021 µm, passes at 40.8°)
    q = dataclasses.replace(ProcessProfile.from_nozzle(preset(base, LOW, pid="SYNTH-GL-R"), critical_angle_deg=CRIT,
                                                       arc_diameter_um=15.0), growth_margin=0.1)
    assert q.lean_dz_mm(q.layer_height_mm) == pytest.approx(0.0029 * 0.9)
    assert _cols(_angle_flags(_to40(q))) == {"C7", "C8"}


@pytest.mark.tier0
def test_the_margin_is_a_flag_and_a_registered_assumption(preset, tmp_path, capsys):
    from ajslice.assumptions import find
    a = find("GROWTH_MARGIN_DEFAULT", "ajslice.model")
    assert a is not None and a.value() == 0.0 == M.GROWTH_MARGIN_DEFAULT and "[ASSUMED]" in a.source
    assert ProcessProfile().growth_margin == M.GROWTH_MARGIN_DEFAULT
    pid = preset("300-LFP", None)
    out = tmp_path / "grid"
    main(["gen", "grid", "--dx", "0,3.6", "--rows", "1", "--cell", "650", "--layers", "20", "--nozzle", pid,
          "--crit", "40", "--droplet", "15", "--growth-margin", "0.2", "--summary-json", "--out", str(out)])
    s = json.loads((out / "PILLAR_GRID_summary.json").read_text(encoding="utf-8"))
    assert "less the 20 % growth margin" in s["lean"]["basis"] and s["lean"]["n_below_critical"] == 1
    prov = json.loads((out / "PILLAR_GRID.provenance.json").read_text(encoding="utf-8"))
    assert prov["args"]["growth_margin"] == 0.2 and prov["profile"]["growth_margin"] == 0.2
    assert "growth_margin" in prov["profile_user_supplied"]
    assert main(["params", "--growth-margin", "1"]) == 2
    assert main(["params", "--growth-margin", "-0.1"]) == 2
    assert "--growth-margin must be a fraction in [0, 1)" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# design: an asked angle becomes the step at the low end
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_an_asked_angle_gives_the_step_from_the_low_end(base, preset):
    def steps(p, **kw):
        plan = pillar_grid(p, 3, 0.65, 1, **kw)
        return [round((c.centers[1][1] - c.centers[0][1]) * 1000.0, 9) for c in plan.columns]
    p = ProcessProfile.from_nozzle(preset(base, LOW), critical_angle_deg=CRIT, arc_diameter_um=15.0)
    q = ProcessProfile.from_nozzle(preset(base, None, pid="SYNTH-GL-0"), critical_angle_deg=CRIT, arc_diameter_um=15.0)
    want = [0.0 if a >= 90 else LOW / math.tan(math.radians(a)) for a in TO40_ANGLES]
    old = [0.0 if a >= 90 else TYPICAL / math.tan(math.radians(a)) for a in TO40_ANGLES]
    assert steps(p, col_angles_deg=TO40_ANGLES) == pytest.approx(want)
    assert steps(q, col_angles_deg=TO40_ANGLES) == pytest.approx(old)
    assert steps(p, col_dx_mm=[d / 1000.0 for d in TO40_DX_UM]) == pytest.approx(list(TO40_DX_UM))   # --dx as typed
    # designed at the low end, the sweep passes its own check there
    plan = pillar_grid(p, 100, 0.65, 5, col_angles_deg=TO40_ANGLES)
    run_all_checks(plan)
    assert _angle_flags(plan) == []
    # the lattice's strut step and the optimizer's step limit read the same growth
    assert LAT.strut_angle(p)[1] * 1000.0 == pytest.approx(LOW / math.tan(math.radians(CRIT)))
    assert LAT.strut_angle(q)[1] * 1000.0 == pytest.approx(TYPICAL / math.tan(math.radians(CRIT)))
    assert p.max_dx_mm("off") * 1000.0 == pytest.approx(LOW / math.tan(math.radians(CRIT)))
    assert q.max_dx_mm("off") * 1000.0 == pytest.approx(TYPICAL / math.tan(math.radians(CRIT)))


# --------------------------------------------------------------------------- #
# a sliced model
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_a_sliced_lean_is_judged_at_the_low_end(base, preset, tmp_path):
    """SYNTH: the Ø60 µm cylinder at 60° from the substrate, critical angle 57°: it passes at the 3.6 µm layer height
    (60°) and fails at the low end 2.9 (atan(2.9 / (3.6 / tan 60°)) = 54.4°)."""
    res = {}
    for low in (None, LOW):
        pid = preset(base, low, pid=f"SYNTH-GL-{low}")
        out = tmp_path / str(low)
        main(["slice", str(TILT60), "--nozzle", pid, "--crit", "57", "--droplet", "30", "--height", "400",
              "--workers", "1", "--summary-json", "--out", str(out), "--name", "T"])
        res[low] = json.loads((out / "T_summary.json").read_text(encoding="utf-8"))
    a, b = res[None], res[LOW]
    assert a["flag_counts"].get("fail:ANGLE", 0) == 0 and a["lean"]["n_below_critical"] == 0
    assert a["lean"]["basis"] == "per-layer lean from the user's layer-height estimate 3.6 µm [ASSUMED]"
    assert b["flag_counts"].get("fail:ANGLE", 0) > 0 and b["lean"]["n_below_critical"] == 1
    assert b["lean"]["columns"][0]["min_lean_deg"] == pytest.approx(54.4, abs=0.3)
    assert "2.9 µm per layer (typical 3.6)" in b["lean"]["basis"]
    assert a["layers"] == b["layers"] and a["columns"] == b["columns"]   # the slice itself is the same


# --------------------------------------------------------------------------- #
# no range: every output as before
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_without_a_range_the_written_profile_has_no_new_key(base):
    p = ProcessProfile.from_nozzle(base)
    d = profile_asdict(p)
    assert set(d) == {f.name for f in dataclasses.fields(ProcessProfile)} - set(M.QUIET_DEFAULTS)
    assert list(d) == [k for k in dataclasses.asdict(p) if k not in M.QUIET_DEFAULTS]
    assert lean_z_lookup(pillar_grid(p, 3, 0.65, 1, col_dx_mm=[0.001]), "pillar")(0, 2) == \
        z_lookup(pillar_grid(p, 3, 0.65, 1, col_dx_mm=[0.001]))(0, 2)


def _outputs(out: Path, name: str) -> dict:
    """The .lsp, the plan (without its profile, which names the range) and the summary (without its clocks)."""
    plan = json.loads((out / f"{name}_plan.json").read_text(encoding="utf-8"))
    plan.pop("profile")
    s = json.loads((out / f"{name}_summary.json").read_text(encoding="utf-8"))
    for k in ("estimate", "timings_s", "files"):
        s.pop(k, None)
    return {"lsp": (out / f"{name}.lsp").read_text(encoding="ascii"), "plan": plan, "summary": s}


@pytest.mark.tier0
@pytest.mark.parametrize("base", PRESETS)
def test_a_range_that_moves_nothing_changes_no_output(base, preset, tmp_path):
    """No range, a range whose low end is its typical value, and a range on a growth typed by hand: the plan, the flags
    and the .lsp are the same (a slice and a gen grid).  Equality with the earlier version itself is the equality
    harness's and the slice records' (they run the shipped presets, which have no range)."""
    runs = {}
    for case, low, typed in (("none", None, []), ("inert", TYPICAL, []), ("typed", LOW, ["--pillar-drop", "3.6001"])):
        pid = preset(base, low, pid="SYNTH-GL-EQ")
        for what, args in (("grid", ["gen", "grid", "--angles", "90,80,70,60,50", "--rows", "2", "--cell", "500",
                                     "--layers", "40", "--name", "G"]),
                           ("slice", ["slice", str(TILT60), "--height", "400", "--workers", "1", "--name", "S"])):
            out = tmp_path / f"{case}_{what}"
            main(args + ["--nozzle", pid, "--crit", "40", "--droplet", "30", *typed, "--summary-json", "--plan-json",
                         "--out", str(out)])
            runs[(case, what)] = _outputs(out, args[-1])
    for what in ("grid", "slice"):
        a, b = runs[("none", what)], runs[("inert", what)]
        assert b == a, what
        # a growth typed by hand is named as typed in the header and the provenance; the drawing and the verdicts are
        # the same
        c = runs[("typed", what)]
        assert _body(c["lsp"]) == _body(a["lsp"])
        assert {k: v for k, v in c["plan"].items()} == a["plan"]
        for k in ("flag_counts", "lean", "worst_flags", "layers", "columns", "paths", "support"):
            assert c["summary"].get(k) == a["summary"].get(k), (what, k)


def _body(lsp: str) -> list:
    return [ln for ln in lsp.splitlines() if not ln.startswith(";")]


@pytest.mark.tier0
def test_the_range_and_the_margin_survive_every_round_trip(preset):
    from ajslice.gui.project import profile_from_dict, profile_to_dict
    from ajslice.optimize.candidates import _profile_doc, _profile_from_doc
    from ajslice.services.helpers import profile_from_key, profile_key
    p = dataclasses.replace(ProcessProfile.from_nozzle(preset("300-LFP", LOW)), growth_margin=0.1)
    assert profile_from_key(profile_key(p)) == p
    assert _profile_from_doc(json.loads(json.dumps(_profile_doc(p)))) == p
    assert profile_from_dict(json.loads(json.dumps(profile_to_dict(p)))) == p
    q = ProcessProfile.from_nozzle("300-LFP")                   # none: written without the keys, read back the same
    assert "growth_low_um" not in profile_key(q) and "growth_margin" not in _profile_doc(q)
    assert profile_from_key(profile_key(q)) == q and _profile_from_doc(_profile_doc(q)) == q
