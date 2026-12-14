"""A stop lands promptly (1.8 E1): the user's stop is polled between units of work that
are already separate (a layer, a column, a piece), inside the steps that ran minutes without looking at it.

Every test counts units of work done after the stop was asked, never seconds (no test depends on the machine's speed).
The stop is asked from inside a unit (the request arrives while unit N runs); the bound is the units started after it.
Synthetic models only (`SYNTH_v160_mug`, `SYNTH_v160_tee`), at preset 300 (the usual values typed) and 300-LFP."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from ajslice.progress import (CancelToken, Cancelled, StopNow, poll, stop_point, stop_requested, stop_scope,
                              user_stop)

REPO = Path(__file__).resolve().parents[2]
MUG = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_mug.stl"
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
PRESETS = ["300", "300-LFP"]
#: units started after the stop was asked, at most (the poll sits between two units: the one running finishes)
AFTER_MAX = 1


def _profile(preset: str):
    from ajslice.model import ProcessProfile
    if preset == "300":
        return ProcessProfile.from_nozzle(300, critical_angle_deg=40.0, layer_height_um=2.0, arc_diameter_um=30.0)
    return ProcessProfile.from_nozzle(preset)


class _Counter:
    """Wraps a unit of work: counts its calls, those started after the stop was asked, and asks the stop (``tok``)
    as unit ``at`` finishes."""

    def __init__(self, monkeypatch, module: str, name: str, tok, at: int) -> None:
        self.mod = importlib.import_module(module)
        self.f0 = getattr(self.mod, name)
        self.tok, self.at = tok, at
        self.calls = self.after = 0
        monkeypatch.setattr(self.mod, name, self)

    def __call__(self, *a, **k):
        self.calls += 1
        if self.tok.cancelled:
            self.after += 1
        try:
            return self.f0(*a, **k)
        finally:
            if self.calls == self.at:
                self.tok.cancel()


# --------------------------------------------------------------------------------------------- the primitives
def test_a_stop_point_judges_the_users_stop_only():
    from ajslice.optimize.candidates import _Budget, _Cancel
    tok = CancelToken()
    bud = _Budget(_Cancel(tok), 0.0, 1e9)            # a chain budget already spent
    try:
        assert bud.cancelled                         # the budget says stop …
        stop_point(bud)                              # … a stop point does not judge it: no raise
        assert not stop_requested(bud)
        assert user_stop(bud) is tok
        tok.cancel()
        assert stop_requested(bud)
        with pytest.raises(Cancelled):
            stop_point(bud)
    finally:
        bud.close(settle=False)


def test_poll_sees_the_scope_and_a_scope_without_a_cancel_keeps_the_outer_one():
    poll()                                           # outside any scope: nothing
    tok = CancelToken()
    with stop_scope(tok):
        poll()
        with stop_scope(None):                       # a slice handed no cancel, inside a run that has one
            poll()
            tok.cancel()
            with pytest.raises(StopNow):             # (not an Exception: no "never fatal" handler swallows it)
                poll()
        with pytest.raises(StopNow):
            poll()
    poll()                                           # the scope is gone: nothing


def test_the_outermost_scope_turns_the_stop_into_cancelled_and_no_handler_swallows_it():
    tok = CancelToken()
    seen = []
    with pytest.raises(Cancelled):
        with stop_scope(tok):
            with stop_scope(tok):                    # an inner scope (a slice in the run) passes it on
                try:
                    tok.cancel()
                    poll()
                except Exception:                    # a "never fatal" handler on the way
                    seen.append("swallowed")
    assert not seen


# --------------------------------------------------------------------------------------------- a slice (the app's Slice)
# the units: thin walls per layer (`find_thin_walls`), the gap check per layer (`check_gaps`), classify's per-layer
# pass, the SUPPORT check's per-layer region — on the mug at 150 µm each runs 28–164 times (ours)
SLICE_UNITS = [("ajslice.slicer.widen", "thin_wall_pieces"), ("ajslice.slicer.widen", "_measure_layer"),
               ("ajslice.slicer.classify", "_layer_pass"), ("ajslice.slicer.support", "_support_region"),
               ("ajslice.slicer.classify", "_print_region")]


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("module,name", SLICE_UNITS)
def test_a_slice_stops_within_one_unit_of_the_request(module, name, preset, monkeypatch):
    from ajslice.pipeline import slice_stl
    tok = CancelToken()
    u = _Counter(monkeypatch, module, name, tok, at=3)
    with pytest.raises(Cancelled):
        slice_stl(MUG, _profile(preset), target_height_mm=0.15, workers=1, cancel=tok)
    assert u.calls >= 3, f"{name} ran {u.calls} times: the stop was never asked"
    assert u.after <= AFTER_MAX, f"{name}: {u.after} units started after the stop was asked"


@pytest.mark.parametrize("preset", PRESETS)
def test_a_slice_handed_no_cancel_stops_with_the_run_around_it(preset, monkeypatch):
    """A check slice inside the optimizer is handed no cancel of its own (`openings._local_check`, the pins' crops):
    it is stopped by the run's stop (`stop_scope`) at its own hooks and stop points."""
    from ajslice.pipeline import slice_stl
    tok = CancelToken()
    u = _Counter(monkeypatch, "ajslice.slicer.widen", "thin_wall_pieces", tok, at=3)
    with pytest.raises(Cancelled), stop_scope(tok):     # (the run's own scope: it turns the stop into Cancelled)
        slice_stl(MUG, _profile(preset), target_height_mm=0.15, workers=1)
    assert u.calls >= 3 and u.after <= AFTER_MAX


@pytest.mark.parametrize("preset", PRESETS)
def test_a_slice_not_stopped_is_the_same_with_the_stop_points(preset):
    """The stop points decide nothing: a slice with a token never cancelled equals one without a token."""
    from ajslice.pipeline import slice_stl
    from ajslice.slicepair import differences
    a = slice_stl(MUG, _profile(preset), target_height_mm=0.15, workers=1)
    b = slice_stl(MUG, _profile(preset), target_height_mm=0.15, workers=1, cancel=CancelToken())
    # (each slice loads its own mesh object: `differences` compares the mesh by identity, so it is left out here)
    assert [d for d in differences(a, b) if not d[0].startswith("result['mesh']")] == []


# --------------------------------------------------------------------------------------------- the optimizer
@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_an_optimizer_run_stops_within_one_layer_inside_its_slices(preset, monkeypatch):
    """The stop is asked in the middle of a slice the optimizer runs (its 10th thin-wall layer): the run ends after at
    most one more layer of that step — as a stop before any design (`Cancelled`) or with the designs scored by then."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.candidates import optimize
    tok = CancelToken()
    u = _Counter(monkeypatch, "ajslice.slicer.widen", "thin_wall_pieces", tok, at=10)
    try:
        res = optimize(load_mesh(TEE), _profile(preset), intent="preserve", target_height_mm=0.11, cancel=tok)
    except Cancelled:
        res = None
    assert u.calls >= 10, "the stop was never asked"
    assert u.after <= AFTER_MAX, f"{u.after} thin-wall layers ran after the stop was asked"
    if res is not None:
        assert getattr(res, "stopped_early", False)
