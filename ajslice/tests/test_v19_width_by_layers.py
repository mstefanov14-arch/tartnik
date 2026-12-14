"""Tartnik 1.9 (row A2a): the bead width by layer count wherever a bead is drawn, measured or checked.

Asserted here, at preset 300-LFP (a bead width table) and at preset 300 (one bead width):
* the bead width a drawing or a measurement reads (`model.bead_width_at_mm`) is the width of the stack under the bead
  (`preview.coverage.bead_layers`); without a table, or with a one-row table equal to the bead width, it is exactly
  the one value, so every result is as before;
* with the 300-LFP table a 100-layer wall is measured wider than a 10-layer one (electrode metrics of a plan built
  directly; the drawings are in `test_v19_width_by_layers_gui.py`);
* the switch `width_by_layers_in_checks` is off by default and then changes no check; on, the clearance checks read
  the clearance's width growth at the stack height under each layer instead of the plan's height; with one bead
  width (no table, or a one-row table) it changes nothing;
* the command line flag, the batch refusal and the `.lsp` header line.
Every plan and mesh here is SYNTHETIC (built in the test, or the committed fixtures).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import collections
import dataclasses
import warnings
from pathlib import Path

import pytest

from ajslice import model as M
from ajslice.model import BuildPlan, PathFeature, ProcessProfile, SliceLayer

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
NEIGHBOURS = FIXTURES / "synthetic_v170" / "SYNTH_v170_neighbours40.stl"

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]


def _prof(preset: str, **kw) -> ProcessProfile:
    """Preset 300 with the values the user types (30 µm, 2 µm, 40°); 300-LFP as the table holds it."""
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0, **kw)
    return ProcessProfile.from_nozzle(preset, **kw)


def _one_value(p: ProcessProfile) -> ProcessProfile:
    """The same profile with a one-row width table equal to its bead width (one value at every height)."""
    return dataclasses.replace(p, line_width_by_layers={"1": float(p.line_width_mm) * 1000.0})


def _no_table(p: ProcessProfile) -> ProcessProfile:
    return dataclasses.replace(p, line_width_by_layers=None)


def _wall(p: ProcessProfile, n_layers: int, length_mm: float = 0.6) -> BuildPlan:
    """A single-trace wall built directly: the same straight path on layers 0 … n − 1 (no design, no sections)."""
    plan = BuildPlan(name=f"SYNTH_wall_{n_layers}", profile=p)
    for k in range(n_layers):
        plan.paths.append(PathFeature(k=k, kind="wall", vertices=[(0.0, 0.0), (length_mm, 0.0)], bulges=[0.0, 0.0],
                                      closed=False, layer_name="PATH", id=f"wall_{k}"))
    return plan


def _metrics(plan, p) -> dict:
    from ajslice.electrode import electrode_metrics
    m = electrode_metrics(plan, p)
    return {k: m[k] for k in ("solid_volume_mm3", "footprint_area_mm2", "height_um", "surface_area_mm2",
                              "solid_fraction")}


# --------------------------------------------------------------------------- #
# the bead width by layer count
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_bead_width_is_the_one_value_without_a_table(preset):
    p = _prof(preset)
    for q in (_no_table(p), _one_value(p)):
        for n in (1, 2, 10, 37, 100, 500):
            assert M.bead_width_at_mm(q, n) == q.line_width_mm        # exactly, not nearly
    if preset == "300-LFP":
        w = [M.bead_width_at_mm(p, n) for n in (1, 10, 25, 50, 100)]
        assert w[0] == p.line_width_mm
        assert w == [p.line_width_at_um(n) / 1000.0 for n in (1, 10, 25, 50, 100)]
        assert w[0] < w[1] < w[2] < w[3] <= w[4]
    else:
        assert not p.width_table()


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_bead_layers_is_the_stack_under_the_bead(preset):
    from ajslice.preview.coverage import bead_layers
    plan = _wall(_prof(preset), 12)
    assert [bead_layers(plan, pf) for pf in plan.paths] == list(range(1, 13))
    sliced = BuildPlan(name="SYNTH_sliced", profile=plan.profile,
                       layers=[SliceLayer(k=k, z_mm=0.002 * (k + 1)) for k in range(5)],
                       paths=[PathFeature(k=3, kind="wall", vertices=[(0.0, 0.0), (0.1, 0.0)], bulges=[0.0, 0.0],
                                          id="W3_0_0")])
    assert bead_layers(sliced, sliced.paths[0]) == 4                   # k + 1 in a sliced plan


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_one_value_table_measures_as_today(preset):
    p = _prof(preset)
    base = _no_table(p)
    for n in (1, 10, 100):
        want = _metrics(_wall(base, n), base)
        got = _metrics(_wall(_one_value(p), n), _one_value(p))
        assert got == want                                              # every number identical
    if preset == "300":                                                # preset 300 has no table: today's numbers
        assert _metrics(_wall(p, 100), p) == _metrics(_wall(base, 100), base)


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_tall_wall_is_measured_wider(preset):
    """The electrode metrics of a wall built directly (deposit footprints): with the 300-LFP table a 100-layer wall's
    footprint and mean section are wider than a 10-layer wall's; with one bead width they are the same width."""
    p = _prof(preset)
    m10, m100 = _metrics(_wall(p, 10), p), _metrics(_wall(p, 100), p)
    w10 = m10["solid_volume_mm3"] / (m10["height_um"] / 1000.0) / 0.6             # mean section area / length
    w100 = m100["solid_volume_mm3"] / (m100["height_um"] / 1000.0) / 0.6
    if preset == "300-LFP":
        assert m100["footprint_area_mm2"] > m10["footprint_area_mm2"]
        assert w100 > w10 > p.line_width_mm
    else:
        assert m100["footprint_area_mm2"] == pytest.approx(m10["footprint_area_mm2"], rel=1e-12)
        assert w100 == pytest.approx(w10, rel=1e-9)


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_echem_wavy_wall_thickness_by_layers(preset):
    from ajslice.echem.design import _wall_bead_um
    p = _prof(preset)
    if preset == "300-LFP":
        assert _wall_bead_um(p, 1) == p.line_width_um
        assert _wall_bead_um(p, 10) == pytest.approx(104.0)
        assert _wall_bead_um(p, 100) > _wall_bead_um(p, 10)
    else:
        assert _wall_bead_um(p, 1) == _wall_bead_um(p, 100) == p.line_width_um
    assert _wall_bead_um(_one_value(p), 100) == p.line_width_um
    assert _wall_bead_um(dataclasses.replace(p, line_width_um=None, line_width_by_layers=None), 10) == 55.0


@pytest.mark.parametrize("preset", PRESETS)
def test_echem_wavy_wall_reads_its_printed_layers(preset):
    """The Echem description of a wavy wall reads the bead at the wall's printed layer count (1 for one layer, 20 for
    twenty), not at the count of its layer edges."""
    from ajslice import generators as G
    from ajslice.echem.design import describe
    p = _prof(preset)
    for n in (1, 20):
        d = describe(G.wavy_wall(4.0, n, p), p)
        t = (d.get("metrics") or {}).get("constants", {}).get("thickness_um")
        t = t[0] if isinstance(t, (list, tuple)) else t
        assert t == pytest.approx(p.line_width_at_um(n) if p.width_table() else p.line_width_um)


# --------------------------------------------------------------------------- #
# the switch: checks
# --------------------------------------------------------------------------- #
def _two_walls(p: ProcessProfile, gap_um: float, wall_layers: int = 10, n_layers: int = 100) -> BuildPlan:
    """A plan in the sliced form, `n_layers` tall: two parallel single-trace walls `gap_um` apart edge to edge (at the
    one-layer bead) on layers 0 … wall_layers − 1, and one far post on every layer (so the plan is n_layers tall)."""
    from shapely.geometry import LineString
    lw = float(p.line_width_mm)
    y1 = lw + gap_um / 1000.0
    layers, paths = [], []
    for k in range(n_layers):
        polys = []
        lines = [((0.0, 0.0), (0.5, 0.0)), ((0.0, y1), (0.5, y1))] if k < wall_layers else []
        lines.append(((3.0, 3.0), (3.2, 3.0)))
        for i, (a, b) in enumerate(lines):
            polys.append(LineString([a, b]).buffer(lw / 2.0, cap_style="flat"))
            paths.append(PathFeature(k=k, kind="wall", vertices=[a, b], bulges=[0.0, 0.0], layer_name="PATH",
                                     id=f"W{k}_{i}_0"))
        layers.append(SliceLayer(k=k, z_mm=0.002 * (k + 1), polygons=polys))
    return BuildPlan(name="SYNTH_two_walls", profile=p, layers=layers, paths=paths)


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_switch_is_off_by_default_and_then_changes_no_check(preset):
    from ajslice.rules.constraints import check_path_clearance, clearance_text, path_clearance_mm
    p = _prof(preset)
    assert p.width_by_layers_in_checks is False and ProcessProfile().width_by_layers_in_checks is False
    assert not M.checks_by_layers(p)
    plan = _two_walls(p, 100.0)
    for k in (0, 9, 50, 99, None):
        assert M.check_layer_count(p, plan.n_layers, k) == plan.n_layers
        assert path_clearance_mm(plan, k) == path_clearance_mm(plan)
        assert clearance_text(plan, k) == clearance_text(plan)
    warn = [f for f in check_path_clearance(plan) if f.severity == M.Severity.WARN]
    if preset == "300-LFP":                  # 100 µm < 133 µm, the clearance at the plan's 100 layers
        assert len(warn) == 1 and "133 µm (clearance at 100 layers)" in warn[0].message
    else:
        assert warn == []                    # 100 µm ≥ 60 µm


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_switch_reads_the_clearance_at_the_stack_height(preset):
    """Two walls 10 layers tall in a plan 100 layers tall, 100 µm apart: off, judged at the plan's height; on, at the
    height of the stack under each layer (10 at their top layer)."""
    from ajslice.rules.constraints import check_path_clearance, clearance_text
    off = _two_walls(_prof(preset), 100.0)
    on = _two_walls(_prof(preset, width_by_layers_in_checks=True), 100.0)
    w_off = [f.message for f in check_path_clearance(off) if f.severity == M.Severity.WARN]
    w_on = [f.message for f in check_path_clearance(on) if f.severity == M.Severity.WARN]
    if preset == "300-LFP":
        assert M.checks_by_layers(on.profile)
        assert M.check_layer_count(on.profile, 100, 9) == 10 and M.check_layer_count(on.profile, 100, 150) == 100
        assert clearance_text(on, 9) == "75 µm" and clearance_text(on) == clearance_text(off)
        assert len(w_off) == 1 and w_on == []
        # a gap below the clearance at the walls' own height is still a WARN: from the first layer whose stack height
        # reads a clearance above the gap (below the 10 layers the clearance was measured at, the model's clearance
        # is smaller, as for a plan that short today) to the walls' top layer, named at that layer's stack height
        from ajslice.rules.constraints import CLEARANCE_TOL_MM
        tight = _two_walls(_prof(preset, width_by_layers_in_checks=True), 50.0)
        w = [f.message for f in check_path_clearance(tight) if f.severity == M.Severity.WARN]
        k0 = min(k for k in range(10) if tight.profile.clearance_at_mm(k + 1) - CLEARANCE_TOL_MM > 0.050 + 1e-9)
        assert 0 < k0 < 9
        assert len(w) == 1 and f"(clearance at {k0 + 1} layers) at k={k0}" in w[0] and f"k={k0}–9" in w[0]
    else:                                    # one bead width: nothing to read by layer, nothing changes
        assert not M.checks_by_layers(on.profile)
        assert w_on == w_off == []


@pytest.mark.parametrize("preset", PRESETS)
def test_switch_with_one_bead_width_changes_no_flag(preset):
    """A slice of a committed fixture: the switch on with one bead width (no table, or a one-row table) gives the same
    flags, messages included, as the switch off."""
    from ajslice.pipeline import slice_stl
    p = _prof(preset)
    one = _one_value(p) if preset == "300-LFP" else p

    def flags(q):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = slice_stl(str(NEIGHBOURS), q, workers=1)
        return [(f.severity.value, f.code, f.k, f.message) for f in res.plan.flags], res.layer_status_counts()

    assert flags(dataclasses.replace(one, width_by_layers_in_checks=True)) == flags(one)


def test_switch_at_lfp_only_relaxes_the_clearance():
    """At 300-LFP the switch reads a clearance no larger than the plan's on every layer: it never adds a CLEARANCE WARN,
    and every one it gives names the clearance at its first layer's stack height."""
    from ajslice.pipeline import slice_stl

    def run(q):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return slice_stl(str(NEIGHBOURS), q, workers=1).plan
    off, on = run(_prof("300-LFP")), run(_prof("300-LFP", width_by_layers_in_checks=True))
    c_off = collections.Counter(f.code for f in off.flags if f.severity == M.Severity.WARN)
    c_on = collections.Counter(f.code for f in on.flags if f.severity == M.Severity.WARN)
    assert c_on["CLEARANCE"] <= c_off["CLEARANCE"] and c_on["CONVERGE"] <= c_off["CONVERGE"]
    assert c_off["CLEARANCE"] > 0
    for f in on.flags:
        if f.code == "CLEARANCE" and f.severity == M.Severity.WARN and "(clearance at" in f.message:
            assert f"(clearance at {f.k + 1} layers) at k={f.k}" in f.message
    # everything but the clearance checks is as before
    rest = lambda plan: sorted((f.severity.value, f.code, f.k, f.message) for f in plan.flags   # noqa: E731
                               if f.code not in ("CLEARANCE", "CONVERGE", "GAP"))
    assert rest(on) == rest(off)
    assert [L.polygons for L in on.layers] == [L.polygons for L in off.layers]
    assert [(pf.k, pf.id, pf.vertices) for pf in on.paths] == [(pf.k, pf.id, pf.vertices) for pf in off.paths]


# --------------------------------------------------------------------------- #
# command line and header
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_command_line_flag_and_header(preset, tmp_path, capsys, monkeypatch):
    from ajslice.cli import build_parser, main, profile_from_args
    monkeypatch.chdir(tmp_path)
    typed = ["--nozzle", preset] + (["--arc-diameter", "30", "--layer", "2", "--crit", "40"] if preset == "300" else [])
    a = build_parser().parse_args(["params", *typed, "--width-by-layers-in-checks"])
    q = profile_from_args(a, announce=False)
    assert q.width_by_layers_in_checks is True and "width_by_layers_in_checks" in q.user_supplied
    assert profile_from_args(build_parser().parse_args(["params", *typed]), announce=False) \
        .width_by_layers_in_checks is False
    assert main(["batch", str(NEIGHBOURS), "--mode", "slice", "--width-by-layers-in-checks",
                 "--out", str(tmp_path / "b")]) == 2
    assert "--width-by-layers-in-checks" in capsys.readouterr().err
    assert not (tmp_path / "b").exists()
    line = "the checks grow the clearance by the bead width at each layer's stack height"
    for flag, out in (([], "off"), (["--width-by-layers-in-checks"], "on")):
        rc = main(["slice", str(NEIGHBOURS), *typed, *flag, "--out", str(tmp_path / out)])
        assert rc in (0, 1)
        hdr = (tmp_path / out / (NEIGHBOURS.stem + ".lsp")).read_text(encoding="utf-8")
        assert (line in hdr) == (out == "on" and preset == "300-LFP")
