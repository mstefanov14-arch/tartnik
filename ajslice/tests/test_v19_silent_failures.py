"""1.9: failures that were silent are said (growth matching, the centreline search, a FAIL count, a stopped run).

* Growth matching that raises: the plan then prints one pass per layer, but STEP judged the drops growth matching
  would print (and the feature types no longer keep up with the layer height) — the result carries the CHECK_ERROR
  FAIL of the 1.8 line ("the growth matching could not be completed …"), never a pass.  Shown first: STEP's verdict
  on the drops growth matching prints differs from its verdict drop by drop.
* The centreline search of a thin wall of a wider section that raises (the Voronoi diagram): a WARN SUBTRACE names
  the layer, the section, the place and the error, whatever the wall's size (a short wall was dropped silently).
* A design's FAIL layers that cannot be counted: None ("not counted"), never 0.
* A run stopped when the model's holes, bores and rooms could not be found: the hand-over tells its caller the run's
  sentence as soon as it is known (the app's worker process is ended at once on a cancel, so it cannot say it after).

Each failure is forced with a monkeypatched function (RuntimeError).  Geometry: SYNTHETIC, built in code or the
synthetic fixtures; presets 300 and 300-LFP (300-NMC where only it has the measured step limit)."""
from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import Point, box
from shapely.ops import unary_union

from ajslice import pipeline as PL
from ajslice.baseline import _profile
from ajslice.model import BuildPlan, Column, ProcessProfile, Severity, SliceLayer

from ._extrude import extrude

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
PRESETS = ("300", "300-LFP")
CL = importlib.import_module("ajslice.slicer.classify")


def _boom(*a, **k):
    raise RuntimeError("a test error")


# --------------------------------------------------------------------------------------------- growth matching
@pytest.mark.tier0
def test_step_judged_on_the_growth_drops_differs_from_drop_by_drop():
    """Why a failed growth matching cannot keep the verdict: 300-NMC (the measured 3.59 µm drop and 1.155 µm step
    limit) at 2 µm layers and 40° (the user's values): growth matching leaves every other drop out.  A column that
    zig-zags 1.3 µm a layer passes STEP on the drops growth matching prints (they stand on one spot) and fails it drop
    by drop — what one pass per layer prints."""
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=2.0, critical_angle_deg=40.0)
    assert p.layers_per_printed_drop("auto") == 2
    n = 9
    col = Column(id="P0", centers=[(k, 0.0013 * (k % 2), 0.0) for k in range(n)], radius_mm=p.arc_r_mm)
    from ajslice.rules.constraints import check_columns

    def step_fails(mode):
        plan = BuildPlan(name="T", profile=p, layers=[SliceLayer(k=k, z_mm=(k + 0.5) * 0.002, polygons=[])
                                                      for k in range(n)],
                         columns=[Column(id=col.id, centers=list(col.centers), radius_mm=col.radius_mm)],
                         cal_box_mm=None)
        plan.growth_mode = mode
        return [f.k for f in check_columns(plan) if f.code == "STEP" and f.severity == Severity.FAIL]
    assert step_fails("auto") == []                    # judged on the growth-matched drops (k 0, 2, 4, …): no step
    assert step_fails("off") == list(range(1, n))      # one pass per layer: every drop steps 1.3 µm > 1.155 µm


@pytest.mark.parametrize("preset", PRESETS)
def test_growth_matching_that_raises_is_a_fail(preset, monkeypatch):
    import ajslice.slicer.growth as G
    monkeypatch.setattr(G, "apply_growth", _boom)
    res = PL.slice_stl(str(TEE), _profile(preset), workers=1, target_height_mm=0.11, growth="match")
    errs = PL.check_errors(res)
    model = [f for f in errs if f.k is None]
    assert len(model) == 1 and model[0].severity == Severity.FAIL
    assert model[0].message.startswith("the growth matching could not be completed: the program stopped with an "
                                       "error (RuntimeError: a test error)")
    assert "must not be treated as printable" in model[0].message
    counts = res.layer_status_counts()
    assert counts["fail"] == len(res.plan.layers) > 0 and counts["ok"] == counts["warn"] == 0
    assert any(n.startswith("growth matching failed (RuntimeError: a test error) — one pass per layer")
               for n in res.notes)                     # the note stays as before
    assert not getattr(res.plan, "growth", None)       # and the plan is the one-pass plan it says


@pytest.mark.parametrize("preset", PRESETS)
def test_growth_matching_that_runs_adds_no_flag(preset):
    res = PL.slice_stl(str(TEE), _profile(preset), workers=1, target_height_mm=0.11, growth="match")
    assert not PL.check_errors(res)


# --------------------------------------------------------------------------------------------- the centreline search
def _finned_block(fin_mm: float):
    """A SYNTHETIC 200 × 200 µm block with a Ø60 µm hole (its fill's outline sits inside the contour) and a 20 µm
    fin `fin_mm` long on its right side, 10 µm tall: the fin is a thin wall of the wider section."""
    sec = unary_union([box(0.0, 0.0, 0.2, 0.2).difference(Point(0.1, 0.1).buffer(0.03, 32)),
                       box(0.2, 0.09, 0.2 + fin_mm, 0.11)])
    return extrude(sec, 0.01)


def _failed_flags(res):
    return [f for f in res.plan.flags if f.code == "SUBTRACE" and "centreline search stopped with an error" in f.message]


@pytest.mark.parametrize("fin_mm", [0.09, 0.2], ids=["short_fin", "long_fin"])
@pytest.mark.parametrize("preset", PRESETS)
def test_a_centreline_search_that_raises_names_the_section(preset, fin_mm, monkeypatch):
    """Without the forced failure the fin is traced (one path per layer).  With it, every layer gets a WARN SUBTRACE
    naming the section, the place and the error; the short fin (under two line widths long) was dropped silently
    before."""
    plain = PL.slice_mesh_obj(_finned_block(fin_mm), _profile(preset), workers=1)
    traced = [pf for pf in plain.plan.paths if (pf.id or "").startswith("N")]
    assert len(traced) == len(plain.plan.layers) == 5 and not _failed_flags(plain)
    monkeypatch.setattr(CL, "voronoi_diagram", _boom)
    res = PL.slice_mesh_obj(_finned_block(fin_mm), _profile(preset), workers=1)
    got = _failed_flags(res)
    assert sorted(f.k for f in got) == list(range(len(res.plan.layers)))
    for f in got:
        assert f.severity == Severity.WARN and f.xy_mm is not None
        assert f.message.startswith(f"k={f.k}: the centreline search stopped with an error (RuntimeError: a test "
                                    "error) on 1 thin wall(s) of section 0 (")
        assert f.message.endswith("a defect of the program: NOT printed")
        assert f"near ({f.xy_mm[0] * 1000:.0f}, {f.xy_mm[1] * 1000:.0f}) µm" in f.message
    assert all(s.severity == "warn" for s in res.layer_status())
    assert not [pf for pf in res.plan.paths if (pf.id or "").startswith("N")]


# --------------------------------------------------------------------------------------------- a FAIL count
@pytest.mark.tier0
def test_a_fail_count_that_cannot_be_made_is_none(monkeypatch):
    from ajslice.optimize import worker as Wk
    from ajslice.services import helpers as H
    m = SimpleNamespace(fail_layers=3)
    assert Wk.fail_layers_of(SimpleNamespace(metrics=m, result=None)) == 3
    assert Wk.fail_layers_of(SimpleNamespace(metrics=None, result=None)) is None      # nothing to count
    monkeypatch.setattr(H, "layer_status_for", _boom)
    assert Wk.fail_layers_of(SimpleNamespace(metrics=None, result=object())) is None  # the count raised


@pytest.mark.parametrize("preset", PRESETS)
def test_a_fail_count_from_a_result(preset):
    from ajslice.optimize import worker as Wk
    res = PL.slice_stl(str(TEE), _profile(preset), workers=1, target_height_mm=0.11)
    n = Wk.fail_layers_of(SimpleNamespace(metrics=None, result=res))
    assert n == res.layer_status_counts()["fail"] and n > 0


# --------------------------------------------------------------------------------------------- a stopped run
@pytest.mark.tier0
def test_the_handover_tells_its_caller_the_elements_sentence():
    from ajslice.optimize import candidates as C
    said, scored = [], []

    class Caller:
        def __call__(self, cand, info):
            scored.append(cand)

        def elements_unchecked(self, text):
            said.append(text)
    sink = C._Handover(Caller())
    sink.unchecked("SYNTH sentence")
    assert sink.elements_unchecked == "SYNTH sentence" and said == ["SYNTH sentence"] and not scored
    plain = C._Handover(lambda c, i: None)               # a caller without the hook: kept on the sink only
    plain.unchecked("SYNTH sentence")
    assert plain.elements_unchecked == "SYNTH sentence"


@pytest.mark.tier0
def test_the_worker_sends_the_sentence_and_the_job_keeps_it():
    from ajslice.optimize import worker as Wk

    class Q:
        def __init__(self):
            self.items = []

        def put(self, x):
            self.items.append(x)
    q = Q()
    Wk._Scored(q, "").elements_unchecked("SYNTH sentence")
    assert q.items == [("elements_unchecked", "SYNTH sentence")]
    job = Wk.WorkerJob.__new__(Wk.WorkerJob)             # the reader's step only (no process)
    import threading
    job._lock, job.elements_unchecked = threading.Lock(), ""
    assert job._take(("elements_unchecked", "SYNTH sentence")) is False
    assert job.elements_unchecked == "SYNTH sentence"


@pytest.mark.parametrize("preset", PRESETS)
def test_a_stop_when_the_elements_could_not_be_found_reaches_the_caller(preset, monkeypatch):
    """The real run: finding the elements raises and the user stops right after; the caller's hook had the run's
    sentence before the stop, and the stop carries the same sentence."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize import elements as EL
    from ajslice.progress import CancelToken, Cancelled
    tok = CancelToken()

    def boom(*a, **k):
        tok.cancel()
        raise RuntimeError("SYNTH test: on purpose")
    monkeypatch.setattr(EL, "find_elements", boom)
    said = []

    class Caller:
        def __call__(self, cand, info):
            pass

        def elements_unchecked(self, text):
            said.append(text)
    C._DIAG_CACHE.clear()
    try:
        import trimesh
        mesh = trimesh.load(str(TEE), process=False)
        with pytest.raises(Cancelled) as ei:
            C.optimize(mesh, _profile(preset), intent="preserve", target_height_mm=0.11, max_width_mm=8.0,
                       cancel=tok, on_design=Caller())
    finally:
        C._DIAG_CACHE.clear()
    assert len(said) == 1 and said[0] == ei.value.elements_unchecked
    assert said[0].startswith("The element check (holes, bores, rooms kept) could not be completed: finding the "
                              "model's holes, bores and rooms failed with an error (RuntimeError: SYNTH test: on "
                              "purpose).")


@pytest.mark.tier0
def test_the_in_process_job_keeps_the_sentence_of_its_stop():
    """The app's fallback (a thread of the app): a run stopped before any design keeps the stop's sentence."""
    from ajslice.optimize import worker as Wk
    from ajslice.progress import Cancelled

    class Stub:
        @staticmethod
        def optimize(source, profile, *, cancel=None, **kw):
            import time
            while not cancel():
                time.sleep(0.01)
            exc = Cancelled("stopped")
            exc.elements_unchecked = "SYNTH sentence"
            raise exc
    job = Wk.InProcessJob(Stub, None, None, {"intent": "preserve", "allow_removal": False}, None, note="test")
    import time
    t0 = time.monotonic()
    while not job.running and time.monotonic() - t0 < 10:
        time.sleep(0.01)
    job.cancel()
    assert job.wait(30) and job.status == "cancelled"
    assert job.elements_unchecked == "SYNTH sentence"
