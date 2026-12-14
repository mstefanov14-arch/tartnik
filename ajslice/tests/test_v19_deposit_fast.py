"""The deposit check's cost in 1.9: the centre line of a path without arcs is taken as it is (no arithmetic, the same
array bit for bit), and the check's fast beads (``fast=True``, the command line's --deposit-support-fast) are a switch
that is off by default: off, nothing changes; on, the same strokes drawn with finer round ends.

Every stack here is SYNTHETIC (shapes built in the test, mm); the checks run at presets 300 and 300-LFP."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from ajslice.model import ProcessProfile
from ajslice.preview import coverage as COV
from ajslice.slicer import deposit_support as D

PRESETS = ("300", "300-LFP")


def profile(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def _z(n: int, h: float) -> list:
    return [(k + 0.5) * h for k in range(n)]


def _report(rep: D.DepositSupportReport) -> dict:
    return dict(n_layers=rep.n_layers, n_pieces=rep.n_pieces, shares=list(rep.shares), threshold=rep.threshold,
                findings=[(f.k, f.kind, f.area_mm2, f.share, f.xy_mm, f.step_mm, f.message()) for f in rep.findings])


# --------------------------------------------------------------------------------------------- the centre line
@pytest.mark.tier0
def test_a_path_without_arcs_is_its_vertices_bit_for_bit():
    """No segment is an arc (every bulge zero, below the arc threshold, missing, or on a segment of no length): the
    centre line is the vertices, and the first again when closed — the values the general route gives then."""
    rng = np.random.default_rng(19)
    for _ in range(2000):
        n = int(rng.integers(2, 9))
        v = rng.normal(size=(n, 2)) * rng.choice([1e-3, 0.1, 1.0])
        v[int(rng.integers(0, n))] = v[0]                        # a segment of no length now and then
        kind = int(rng.integers(0, 4))
        if kind == 0:
            b = [0.0] * n
        elif kind == 1:
            b = list(rng.normal(size=n) * 1e-13)                 # below the arc threshold (1e-12)
        elif kind == 2:
            b = [0.0] * int(rng.integers(0, n))                  # a short list: the rest are zero
        else:
            b = [0.0] * n
            b[0] = 0.5                                           # an arc on the first segment, which has no length
            v[1] = v[0]
        for closed in (False, True):
            want = np.vstack([v, v[:1]]) if closed else v
            got = COV.bulge_polyline(v, b, closed)
            assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()
            assert got is not v                                  # a new array, as before
    arc = COV.bulge_polyline([(0.0, 0.0), (1.0, 0.0)], [0.5], False)
    assert len(arc) > 2 and np.allclose(arc[[0, -1]], [(0.0, 0.0), (1.0, 0.0)])   # an arc is still sampled


# --------------------------------------------------------------------------------------------- the fast beads
def _ledge_plan(preset: str):
    """SYNTHETIC: a plate, then a pad that starts in mid-air and a piece mostly past the edge of a ledge."""
    from ajslice.optimize.contracts import SectionStack
    from ajslice.pipeline import slice_sections
    P = profile(preset)
    h = P.layer_height_mm
    plate = box(0.0, 0.0, 0.66, 0.66)
    pad = box(1.2, 0.0, 1.35, 0.15)
    w = 0.15
    half = box(0.75 + 0.8 * w, 0.0, 0.75 + 1.8 * w, w)
    ledge = box(0.75 - w, 0.0, 0.75 + w, w)
    secs = ([plate] * 8 + [shapely.union_all([plate, pad])] * 4 + [shapely.union_all([plate, ledge])] * 2
            + [shapely.union_all([plate, half])] + [plate] * 10)
    return slice_sections(SectionStack(secs, _z(len(secs), h), h, "SYNTH_v19_ledge"), P).plan


@pytest.mark.parametrize("preset", PRESETS)
def test_the_fast_beads_find_the_same_pieces_here_and_leave_the_plan_as_it_was(preset, monkeypatch):
    """On this stack the fast beads find the same pieces on the same layers (their areas within 0.5 %), never build
    the deposit model's deposit, and leave no cache on the plan."""
    import ajslice.review as R
    plan = _ledge_plan(preset)
    keys = set(plan.__dict__)
    base = D.check_deposit_support(plan)
    calls = []
    real = R.deposit
    monkeypatch.setattr(R, "deposit", lambda p, k: (calls.append(k), real(p, k))[1])
    fast = D.check_deposit_support(plan, fast=True)
    assert not calls                                             # its own beads, not review.deposit
    assert set(plan.__dict__) == keys
    assert [(f.k, f.kind) for f in fast.findings] == [(f.k, f.kind) for f in base.findings]
    assert (8, "nothing") in {(f.k, f.kind) for f in fast.findings}
    assert any(f.k == 14 and f.kind == "mostly" for f in fast.findings)
    for a, b in zip(fast.findings, base.findings):
        assert a.area_mm2 == pytest.approx(b.area_mm2, rel=5e-3) and a.share == pytest.approx(b.share, abs=5e-3)
    assert fast.n_layers == base.n_layers and fast.n_pieces == base.n_pieces


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_fast_beads_reuse_repeated_layers_as_the_default_does(preset):
    """With the fast beads, reusing repeated layers gives the same report as building every layer (as the default)."""
    from ajslice.optimize.contracts import SectionStack
    from ajslice.pipeline import slice_sections
    P = profile(preset)
    h = P.layer_height_mm
    rng = random.Random(1900)
    pool = [box(0.0, 0.0, 0.3, 0.3), shapely.union_all([box(0.0, 0.0, 0.3, 0.3), box(0.25, 0.0, 0.5, 0.1)]),
            box(0.05, 0.05, 0.2, 0.2)]
    secs = [pool[0]] * 3 + [rng.choice(pool) for _ in range(57)]
    plan = slice_sections(SectionStack(secs, _z(len(secs), h), h, "SYNTH_v19_random"), P).plan
    assert _report(D.check_deposit_support(plan, fast=True)) == \
        _report(D.check_deposit_support(plan, fast=True, reuse=False))


def test_the_fast_beads_are_registered_and_finer_than_the_deposit_model():
    from ajslice import assumptions as AS
    a = AS.find("DEPOSIT_FAST_QUAD_SEGS", "ajslice.slicer.deposit_support")
    assert a is not None and a.value() == D.DEPOSIT_FAST_QUAD_SEGS == 8 and "[ASSUMED]" in a.source
    assert D.DEPOSIT_FAST_QUAD_SEGS > COV.QUAD_SEGS


# --------------------------------------------------------------------------------------------- the switch
def test_the_switch_is_off_by_default_and_absent_from_the_recorded_arguments():
    import inspect

    from ajslice import pipeline
    from ajslice.cli import build_parser
    for fn in (pipeline.slice_mesh_obj, pipeline.slice_sections):
        assert inspect.signature(fn).parameters["deposit_support_fast"].default is False
    assert inspect.signature(D.check_deposit_support).parameters["fast"].default is False
    a = build_parser().parse_args(["slice", "x.stl", "--nozzle", "300"])
    assert not hasattr(a, "deposit_support_fast")                # the run's recorded arguments are as before
    a = build_parser().parse_args(["slice", "x.stl", "--deposit-support", "--deposit-support-fast"])
    assert a.deposit_support_fast is True and a.deposit_support is True


@pytest.mark.parametrize("preset", PRESETS)
def test_the_command_line_takes_the_switch_only_with_the_check(preset, tmp_path, capsys):
    from ajslice import cli
    stl = __import__("pathlib").Path(__file__).resolve().parents[2] / "fixtures" / "synthetic" / \
        "SYNTH_cyl_vertical_d60_h400.stl"
    vals = ["--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40"] if preset == "300" else \
        ["--nozzle", preset]
    rc = cli.main(["slice", str(stl), *vals, "--height", "40", "--deposit-support-fast", "--out", str(tmp_path / "a")])
    assert rc == 2 and "--deposit-support-fast goes with --deposit-support" in capsys.readouterr().err
    assert not (tmp_path / "a").exists() or not any((tmp_path / "a").iterdir())
    rc = cli.main(["slice", str(stl), *vals, "--height", "40", "--deposit-support", "--deposit-support-fast",
                   "--summary-json", "--out", str(tmp_path / "b")])
    assert rc in (0, 1), capsys.readouterr().err                 # (1: the slice's own verdict; written either way)
    summ = json.loads(next((tmp_path / "b").glob("*_summary.json")).read_text(encoding="utf-8"))
    notes = [n for n in summ.get("notes", []) if n.startswith("deposit check (as printed)")]
    assert len(notes) == 1 and "fast: beads drawn finer" in notes[0]
