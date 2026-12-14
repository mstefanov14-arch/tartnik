"""1.9: a one-trace stroke shorter than a few bead widths, printed on many layers in a row, gets one SHORT warning per
run of layers — it builds up as a cone, not a wall.

A section narrower than two arc diameters prints as ONE trace along its centreline: a doorway jamb 112.6 µm long and
one trace wide is a stroke about 50–56 µm long on each layer.  Its printed length (the centreline plus the bead at its
two ends, the bead read at the stroke's layer count) is compared with `SHORT_STROKE_BEAD_WIDTHS` bead widths; a run of
at least `SHORT_STROKE_MIN_LAYERS` consecutive layers on which the same short stroke prints gets ONE warning, on its
first layer, naming its layers.  A 600 µm one-trace wall is not short at either preset.  A warning, never a FAIL; on by
default, off with `ProcessProfile.short_stroke_check` (the command line's `--no-short-stroke-check`): then no warning
and everything else as before.

Geometry: SYNTHETIC boxes built in code (no file), at preset 300-LFP (a bead width table to 162 µm at 50 layers) and
300 (no table: 55 µm at every height)."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest
import trimesh
from shapely.geometry import box

from ajslice import pipeline
from ajslice.baseline import _profile
from ajslice.model import Severity, bead_width_at_mm
from ajslice.slicer import short_stroke as SS

from ._extrude import extrude

PRESETS = ("300-LFP", "300")
LW = 0.0563                          # one trace (under two arc diameters at both presets: printed as one centre trace)
JAMB, DOOR = 0.1126, 0.25            # jambs 112.6 µm long; a 250 µm doorway (the deck over it is 475 µm long)
JAMB_LAYERS, DECK_LAYERS = 100, 10
WALL = (0.0, 0.4, 0.6, 0.4 + LW)     # a 600 µm one-trace wall beside the doorway


def _doorway(jamb_layers: int = JAMB_LAYERS):
    """A SYNTHETIC doorway article: two one-trace jambs under a one-trace deck, and a 600 µm one-trace wall."""
    hj, hd = jamb_layers * 0.002, DECK_LAYERS * 0.002
    j1 = extrude(box(0.0, 0.0, JAMB, LW), hj)
    j2 = extrude(box(JAMB + DOOR, 0.0, 2 * JAMB + DOOR, LW), hj)
    deck = extrude(box(0.0, 0.0, 2 * JAMB + DOOR, LW), hd)
    deck.apply_translation([0.0, 0.0, hj])
    wall = extrude(box(*WALL), hj + hd)
    return trimesh.util.concatenate([j1, j2, deck, wall])


def _slice(mesh, prof):
    return pipeline.slice_mesh_obj(mesh, prof, workers=1, center_xy=False)


def _short(res):
    return [f for f in res.plan.flags if f.code == SS.SHORT_CODE]


def _in(xy, b, pad=1e-6):
    return b[0] - pad <= xy[0] <= b[2] + pad and b[1] - pad <= xy[1] <= b[3] + pad


@pytest.fixture(scope="module", params=PRESETS)
def sliced(request):
    prof = _profile(request.param)
    on = _slice(_doorway(), prof)
    off = _slice(_doorway(), dataclasses.replace(prof, short_stroke_check=False))
    return request.param, prof, on, off


def test_each_jamb_warns_once_for_its_run_and_the_wall_does_not(sliced):
    preset, prof, res, _ = sliced
    short = _short(res)
    assert len(short) == 2, [f.message for f in short]
    jambs = [(0.0, 0.0, JAMB, LW), (JAMB + DOOR, 0.0, 2 * JAMB + DOOR, LW)]
    assert sorted(next(i for i, b in enumerate(jambs) if _in(f.xy_mm, b)) for f in short) == [0, 1]
    for f in short:
        assert f.severity == Severity.WARN and f.k == 0
        assert f"prints on layers 0–{JAMB_LAYERS - 1} ({JAMB_LAYERS} layers)" in f.message, f.message
        assert "builds up as a cone, not a wall" in f.message and "[ASSUMED]" in f.message
        assert not _in(f.xy_mm, WALL)
    # the stroke against N bead widths at its layer count: the widest bead of the run (the table's end at 300-LFP)
    w = bead_width_at_mm(prof, JAMB_LAYERS) * 1000.0
    n = SS.SHORT_STROKE_BEAD_WIDTHS
    assert all(f"against {n:g} × {w:.0f} µm = {n * w:.0f} µm" in f.message for f in short), [f.message for f in short]
    # a warning, never a FAIL; the layer that says it, and no other
    st = {s.k: s for s in res.layer_status()}
    assert "SHORT" in st[0].codes and all("SHORT" not in st[k].codes for k in range(1, res.plan.n_layers))
    assert not [f for f in res.plan.flags if f.code == SS.SHORT_CODE and f.severity == Severity.FAIL]


def test_the_wall_is_long_enough_at_its_layer_count(sliced):
    """The 600 µm wall's stroke, as printed, against the limit at its tallest stack (the run's widest bead)."""
    preset, prof, res, _ = sliced
    import shapely
    walls = [pf for pf in res.plan.paths if pf.kind == "wall" and _in(pf.vertices[0], WALL)]
    n_layers = JAMB_LAYERS + DECK_LAYERS
    assert len(walls) == n_layers
    w = bead_width_at_mm(prof, n_layers)
    printed = min(shapely.LineString(pf.vertices).length for pf in walls) + w
    assert printed >= SS.SHORT_STROKE_BEAD_WIDTHS * w


def test_switch_off_gives_no_warning_and_the_same_plan(sliced, tmp_path):
    """Off: no SHORT flag; every other flag, every path and column, the layer statuses and the .lsp as with the check
    on once its warnings are taken out."""
    from ajslice.lisp.emit import emit_lisp
    _, _, on, off = sliced
    assert not _short(off) and off.plan.profile.short_stroke_check is False
    key = lambda f: (f.severity, f.code, f.k, f.message, f.xy_mm, f.feature_id)
    assert [key(f) for f in off.plan.flags] == [key(f) for f in on.plan.flags if f.code != SS.SHORT_CODE]
    pkey = lambda pf: (pf.k, pf.kind, pf.id, pf.closed, tuple(map(tuple, pf.vertices)), tuple(pf.bulges))
    assert [pkey(pf) for pf in off.plan.paths] == [pkey(pf) for pf in on.plan.paths]
    assert [(c.id, tuple(c.centers)) for c in off.plan.columns] == [(c.id, tuple(c.centers)) for c in on.plan.columns]
    plan = dataclasses.replace(on.plan, flags=[f for f in on.plan.flags if f.code != SS.SHORT_CODE],
                               profile=off.plan.profile)
    a = emit_lisp(off.plan, tmp_path / "off").text
    b = emit_lisp(plan, tmp_path / "on").text
    assert a == b


@pytest.mark.parametrize("preset", PRESETS)
def test_a_short_run_is_not_warned(preset):
    """Jambs on fewer than SHORT_STROKE_MIN_LAYERS layers are a low dab, not a cone: no warning."""
    res = _slice(_doorway(jamb_layers=SS.SHORT_STROKE_MIN_LAYERS - 1), _profile(preset))
    assert not _short(res), [f.message for f in _short(res)]
    res = _slice(_doorway(jamb_layers=SS.SHORT_STROKE_MIN_LAYERS), _profile(preset))
    assert len(_short(res)) == 2


@pytest.mark.parametrize("preset", PRESETS)
def test_a_pillar_is_not_a_stroke(preset):
    """A compact post prints as a drop column (Arcs): no SHORT, however many layers."""
    res = _slice(extrude(box(0.0, 0.0, 0.05, 0.05), 0.1), _profile(preset))
    assert res.plan.columns and not _short(res)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_line_joined_to_a_wider_print_is_not_alone(preset):
    """A short one-trace fin joined to a filled block on the same layers is part of that print: no SHORT."""
    from shapely.ops import unary_union
    g = unary_union([box(0.0, 0.0, 0.3, 0.3), box(0.3, 0.12, 0.3 + JAMB, 0.12 + LW)])
    res = _slice(extrude(g, 0.04), _profile(preset))
    assert not _short(res), [f.message for f in _short(res)]


# --------------------------------------------------------------------------------------------- the stroke rules
def _pf(k, verts, kind="wall", closed=False, pid=None):
    from ajslice.model import PathFeature
    return PathFeature(k=k, kind=kind, vertices=list(verts), bulges=[0.0] * len(verts), closed=closed,
                       layer_name="PATH", id=pid or f"W{k}_0_0")


def _plan(paths, preset="300"):
    from ajslice.model import BuildPlan
    plan = BuildPlan(name="T", profile=_profile(preset), cal_box_mm=None)
    plan.paths = list(paths)
    return plan


@pytest.mark.tier0
def test_the_printed_length_is_the_centreline_plus_the_bead_at_its_ends():
    """At preset 300 (55 µm at every height) a straight stroke is short below 3 × 55 − 55 = 110 µm of centreline."""
    lw = _profile("300").line_width_mm
    lim = (SS.SHORT_STROKE_BEAD_WIDTHS - 1.0) * lw
    m = SS.SHORT_STROKE_MIN_LAYERS
    short = _plan([_pf(k, [(0.0, 0.0), (lim * 0.999, 0.0)]) for k in range(m)])
    long_ = _plan([_pf(k, [(0.0, 0.0), (lim * 1.001, 0.0)]) for k in range(m)])
    assert len(SS.check_short_strokes(short)) == 1
    assert not SS.check_short_strokes(long_)


@pytest.mark.tier0
def test_a_bent_stroke_is_measured_by_its_extent():
    """An L-shaped stroke with 130 µm of centreline but at most 94 µm of extent is short at preset 300 (limit 110 µm
    of centreline for a straight one)."""
    m = SS.SHORT_STROKE_MIN_LAYERS
    plan = _plan([_pf(k, [(0.0, 0.0), (0.08, 0.0), (0.08, 0.05)]) for k in range(m)])
    out = SS.check_short_strokes(plan)
    assert len(out) == 1 and "on layers 0–9" in out[0].message


@pytest.mark.tier0
def test_runs_follow_the_same_stroke_and_break_where_it_stops():
    """Two strokes side by side are two runs; a missing layer breaks a run; a stroke that moves by less than one line
    width per layer stays one run."""
    m = SS.SHORT_STROKE_MIN_LAYERS
    a = [_pf(k, [(0.0, 0.0), (0.05, 0.0)], pid=f"W{k}_0_0") for k in range(m)]
    b = [_pf(k, [(0.5, 0.0), (0.55, 0.0)], pid=f"W{k}_1_0") for k in range(m)]
    assert len(SS.check_short_strokes(_plan(a + b))) == 2
    gap = [_pf(k, [(0.0, 0.0), (0.05, 0.0)]) for k in list(range(m)) + list(range(m + 1, 2 * m + 1))]
    out = SS.check_short_strokes(_plan(gap))
    assert [f.k for f in out] == [0, m + 1]
    lean = [_pf(k, [(0.002 * k, 0.0), (0.05 + 0.002 * k, 0.0)]) for k in range(m)]
    assert len(SS.check_short_strokes(_plan(lean))) == 1


@pytest.mark.tier0
def test_a_stroke_touching_another_deposit_is_not_alone():
    m = SS.SHORT_STROKE_MIN_LAYERS
    stroke = [_pf(k, [(0.0, 0.0), (0.05, 0.0)]) for k in range(m)]
    ring = [_pf(k, [(0.08, -0.02), (0.12, -0.02), (0.12, 0.02), (0.08, 0.02), (0.08, -0.02)], closed=True,
                pid=f"W{k}_1_0") for k in range(m)]
    fill = [_pf(k, [(0.0, 0.05), (0.2, 0.05)], kind="fill", pid=f"F{k}_0_0") for k in range(m)]
    assert not SS.check_short_strokes(_plan(stroke + ring))
    assert not SS.check_short_strokes(_plan(stroke + fill))
    far_fill = [_pf(k, [(0.0, 0.5), (0.2, 0.5)], kind="fill", pid=f"F{k}_0_0") for k in range(m)]
    assert len(SS.check_short_strokes(_plan(stroke + far_fill))) == 1


@pytest.mark.tier0
def test_the_layer_count_reads_the_bead_width_table():
    """At 300-LFP a 300 µm straight stroke (356 µm as printed at one layer) is long at first and short once the stack
    under it has widened the bead past 300 / 2 µm (3 × w > 300 + w): the run starts where it turns short."""
    prof = _profile("300-LFP")
    plan = _plan([_pf(k, [(0.0, 0.0), (0.3, 0.0)]) for k in range(60)], preset="300-LFP")
    out = SS.check_short_strokes(plan)
    assert len(out) == 1
    k_short = next(n for n in range(1, 61) if 0.3 + bead_width_at_mm(prof, n)
                   < SS.SHORT_STROKE_BEAD_WIDTHS * bead_width_at_mm(prof, n)) - 1
    assert out[0].k == k_short and f"on layers {k_short}–59" in out[0].message
    plan.profile = dataclasses.replace(plan.profile, short_stroke_check=False)
    assert SS.check_short_strokes(plan) == []


# --------------------------------------------------------------------------------------------- what the user reads
@pytest.mark.tier0
def test_the_app_says_it_in_plain_words():
    import re
    from ajslice.services import helpers as H
    from ajslice.services import plain as P
    for sev in ("warn", "fail"):
        s = P.code_sentence("SHORT", sev)
        assert s and "SHORT" not in s and not re.search(r"\d", s) and P.word_count(s) <= 16
    assert "SHORT" in P.CODE_PRIORITY and "SHORT" in P.CODE_HELP
    short, meaning = H.CODE_INFO["SHORT"]
    assert short and f"{SS.SHORT_STROKE_BEAD_WIDTHS:g} bead widths [ASSUMED]" in meaning
    assert "--" not in meaning and "--" not in P.CODE_HELP["SHORT"]


@pytest.mark.tier0
def test_the_numbers_are_registered():
    from ajslice import assumptions as AS
    for name in ("SHORT_STROKE_BEAD_WIDTHS", "SHORT_STROKE_MIN_LAYERS"):
        a = AS.find(name, "ajslice.slicer.short_stroke")
        assert a is not None and "[ASSUMED]" in a.source and a.measured_by
        assert a.value() == getattr(SS, name)


@pytest.mark.tier0
def test_the_command_line_switch():
    from ajslice import cli
    p = cli.build_parser()
    a = p.parse_args(["slice", "x.stl", "--no-short-stroke-check"])
    assert cli.profile_from_args(a, announce=False).short_stroke_check is False
    a = p.parse_args(["slice", "x.stl"])
    assert cli.profile_from_args(a, announce=False).short_stroke_check is True
    a = p.parse_args(["optimize", "x.stl", "--intent", "preserve", "--out", "o", "--no-short-stroke-check"])
    assert a.short_stroke_check is False


# --------------------------------------------------------------------------------------------- the printed plate
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_challenge_plate_warns_on_its_doorway_jambs(preset):
    """The challenge plate a print showed: every doorway article (one-trace jambs 112.6 µm long) printed as two cones.
    Its eight doorway articles warn once per jamb (16 warnings); the narrowed doorways (jambs printed as pillars) and
    the other articles do not.  Reads the plate from AJSLICE_PRINT_EVIDENCE; skipped without it."""
    root = os.environ.get("AJSLICE_PRINT_EVIDENCE")
    stl = Path(root) / "plate" / "plate.stl" if root else None
    if stl is None or not stl.is_file():
        pytest.skip("AJSLICE_PRINT_EVIDENCE not set or plate/plate.stl missing")
    res = pipeline.slice_stl(str(stl), _profile(preset), scale=1.0, workers=1)
    short = _short(res)
    assert len(short) == 16, [f.message for f in short]
    # the doorway articles (µm, as the plate lays them out: x span and row), two jambs each
    spans = [(-3684.5, -3299.7, 404.3), (-2756.7, -2282.1, 404.3), (-1883.0, -1498.2, 404.3),
             (-955.2, -570.4, 404.3), (-81.5, 303.3, 404.3),
             (-1093.2, -708.4, -404.3), (-165.4, 309.2, -404.3), (708.4, 1093.2, -404.3)]
    got = sorted(next(i for i, (a, b, y) in enumerate(spans) if a <= f.xy_mm[0] * 1000.0 <= b
                      and abs(f.xy_mm[1] * 1000.0 - y) < 50.0) for f in short)
    assert got == sorted(list(range(8)) * 2)
