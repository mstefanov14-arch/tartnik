"""Work counts of the slice pipeline and the time-left estimate (`progress.WorkCounts`, `pipeline._Reporter._eta`).

* The counts (layers cut, classified, rule-checked and SUPPORT-checked; contours classified; deposits SUPPORT
  checked) are returned with the result (`SliceResult.work`, `summary()["work"]`, the final progress event) and are
  the same on two runs, with `workers=1` and `workers=2`, with and without a progress consumer, and while another
  process keeps a CPU busy.  Nothing here asserts seconds.
* Timing sample layers for the estimate changes no result (same plan, flags and summary with and without a consumer).
* The estimate's arithmetic, on a fake clock: the current pass at its own measured rate, later stages at their
  prediction × the measured ÷ predicted ratio of the stages already done.

Models are SYNTHETIC: `fixtures/synthetic_v160/SYNTH_v160_mushroom.stl` and `SYNTH_v160_table.stl` (ours) and a
cylinder built here.  Profile: preset 300 with droplet 30 µm, layer 2 µm [ASSUMED estimate], critical 40°."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest
import trimesh

from ajslice import pipeline
from ajslice.model import ProcessProfile
from ajslice.progress import CancelToken, Cancelled, WorkCounts
from ajslice.slicer import parallel

SYN = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v160"
MUSHROOM = SYN / "SYNTH_v160_mushroom.stl"
TABLE = SYN / "SYNTH_v160_table.stl"
H_MM = 0.3                     # 150 layers at 2 µm: long enough to time one sample layer (ETA_SAMPLE_SHARE)


def _prof():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _slice(path, **kw):
    return pipeline.slice_mesh_obj(trimesh.load(str(path), force="mesh"), _prof(), target_height_mm=H_MM, **kw)


def _fingerprint(res):
    p = res.plan
    s = res.summary()
    s.pop("timings_s")
    s.pop("workers")
    return ([(L.k, L.z_mm, [g.wkb for g in L.polygons]) for L in p.layers],
            [(c.id, c.centers, c.radius_mm) for c in p.columns],
            [(f.k, f.kind, f.vertices, f.closed, f.id) for f in p.paths],
            [(f.severity, f.code, f.k, f.message) for f in p.flags], s)


@pytest.fixture(scope="module")
def serial_runs():
    a = _slice(MUSHROOM, workers=1)
    ev = []
    with pytest.MonkeyPatch.context() as mp:        # time sample layers on this short job too (the gate is tested below)
        mp.setattr(pipeline, "ETA_MIN_JOB_S", 0.0)
        b = _slice(MUSHROOM, workers=1, progress=ev.append)
    return a, b, ev


def test_counts_are_returned_and_describe_the_work(serial_runs):
    a, b, ev = serial_runs
    w, n = a.work, a.plan.n_layers
    assert isinstance(w, WorkCounts) and n == 150
    assert w.layers_cut == n and w.layers_from_sections == 0
    assert w.layers_classified == n and w.layers_rule_checked == n
    assert w.contours_classified == sum(len(L.polygons) for L in a.plan.layers)
    assert 0 < w.layers_support_checked <= n - 1          # layer 0 sits on the substrate
    assert w.deposits_support_checked == a.support.n_checked > 0
    assert w.support_refine_calls == a.support.n_refine > 0     # calls of the SUPPORT check's refinement path
    assert a.summary()["work"] == w.as_dict()
    assert ev[-1].stage == "done" and ev[-1].work == b.work                # reported with the last event
    per = [e for e in ev if e.stage == "support" and e.units_total is not None]
    assert per and per[-1].units_done == per[-1].units_total == b.work.layers_support_checked


def test_counts_are_the_same_on_two_runs_and_with_a_progress_consumer(serial_runs):
    a, b, _ = serial_runs
    c = _slice(MUSHROOM, workers=1)
    assert a.work == b.work == c.work


def test_timing_sample_layers_for_the_estimate_changes_no_result(serial_runs):
    a, b, _ = serial_runs
    assert "eta_calibration" in b.timings and "eta_calibration" not in a.timings
    assert _fingerprint(a) == _fingerprint(b)


def test_counts_do_not_depend_on_workers(serial_runs, monkeypatch):
    monkeypatch.setattr(parallel, "PROBE_S", 0.0)          # every stage goes to the pool after its first layer
    monkeypatch.setattr(parallel, "PARALLEL_MIN_SECONDS", 0.0)
    a = serial_runs[0]
    b = _slice(MUSHROOM, workers=2)
    assert b.workers == 2
    assert a.work == b.work
    assert _fingerprint(a) == _fingerprint(b)


def test_counts_do_not_depend_on_load():
    a = _slice(TABLE, workers=1)
    burn = subprocess.Popen([sys.executable, "-c", "import time\nt = time.time()\nwhile time.time() - t < 120: pass"])
    try:
        b = _slice(TABLE, workers=1, progress=lambda e: None)
        c = _slice(TABLE, workers=1)
    finally:
        burn.kill()
        burn.wait()
    assert a.work == b.work == c.work
    assert a.work.layers_cut == a.plan.n_layers and a.work.layers_support_checked > 0


def test_refinement_calls_travel_back_from_a_worker():
    import pickle
    from ajslice.slicer.support import _LayerResult
    r = _LayerResult(([], 3, None))
    r.n_refine = 7
    back = pickle.loads(pickle.dumps(r))
    flags, n, rec = back
    assert (flags, n, rec) == ([], 3, None) and back.n_refine == 7 and back == ([], 3, None)


def test_how_many_sample_layers_a_job_times():
    w = 5
    assert pipeline.ETA_SAMPLE_SHARE == 0.05
    assert pipeline.eta_sample_count(0, w) == 0 and pipeline.eta_sample_count(119, w) == 0
    assert pipeline.eta_sample_count(120, w) == 3 and pipeline.eta_sample_count(100000, w) == 3
    # a job predicted (one probe pair × its layers) shorter than ETA_MIN_JOB_S times none
    assert pipeline.ETA_MIN_JOB_S == 5.0
    assert pipeline.eta_sample_count(1000, w, predicted_s=4.99) == 0
    assert pipeline.eta_sample_count(1000, w, predicted_s=5.01) == 3
    assert pipeline.eta_sample_count(100, w, predicted_s=100.0) == 0
    # the first sample's work, about window + 1 layers, is within the share of the job's layers
    assert (w + 1) <= pipeline.ETA_SAMPLE_SHARE * 120 + 1e-9


def test_sampling_stops_at_its_share_of_the_predicted_job():
    import numpy as np
    m = trimesh.load(str(MUSHROOM), force="mesh")
    from ajslice.io.stl import prepare_mesh
    mm, _ = prepare_mesh(m, target_height_mm=H_MM)
    heights = np.arange(150) * 0.002 + 0.001
    recs = []
    pipeline._sample_costs(mm, _prof(), heights, 3, 100.0, 3, below=5, records=recs, max_share=1e-6)
    assert len(recs) == 1                       # the first sample already took more than the share
    recs = []
    pipeline._sample_costs(mm, _prof(), heights, 3, 100.0, 3, below=5, records=recs, max_share=None)
    assert len(recs) == 3


def test_a_short_job_times_no_sample_layers_and_still_has_an_estimate():
    ev = []
    m = trimesh.load(str(MUSHROOM), force="mesh")
    res = pipeline.slice_mesh_obj(m, _prof(), target_height_mm=0.2, workers=1, progress=ev.append)   # 100 layers
    assert res.plan.n_layers == 100 and "eta_calibration" not in res.timings
    assert ev[-1].eta_s == 0.0 and all(e.eta_s is None or e.eta_s >= 0.0 for e in ev)


def test_section_stack_counts():
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(trimesh.creation.cylinder(radius=0.1, height=0.05, sections=48), _prof())
    r1 = pipeline.slice_sections(st, _prof())
    r2 = pipeline.slice_sections(st, _prof(), progress=lambda e: None)
    assert r1.work == r2.work
    assert r1.work.layers_cut == 0 and r1.work.layers_from_sections == st.n_layers == r1.plan.n_layers
    assert r1.work.layers_classified == r1.plan.n_layers and r1.work.layers_rule_checked == r1.plan.n_layers


def test_empty_result_has_zero_counts():
    flat = trimesh.creation.box(extents=(1.0, 1.0, 0.0))
    res = pipeline.slice_mesh_obj(flat, _prof(), workers=1)
    assert res.work == WorkCounts()


def test_cancel_while_timing_sample_layers():
    tok = CancelToken()
    tok.cancel()
    import numpy as np
    m = trimesh.load(str(MUSHROOM), force="mesh")
    with pytest.raises(Cancelled):
        pipeline._sample_costs(m, _prof(), np.arange(10) * 0.002 + 0.001, 3, 1.5, 1, cancel=tok)


# --------------------------------------------------------------------------- #
# the estimate's arithmetic on a fake clock (no real time involved)
# --------------------------------------------------------------------------- #
class _Clock:
    """Stands in for the `time` module inside `ajslice.pipeline` only: `perf_counter()` returns `t`."""
    def __init__(self):
        self.t = 100.0

    def perf_counter(self):
        return self.t

    def __getattr__(self, name):
        import time
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(pipeline, "time", c)
    return c


def _reporter(clock, prior, shape=None):
    ev = []
    rp = pipeline._Reporter(ev.append, None)
    rp.begin("scale", "scale")
    clock.t += 1.0
    rp.calibrate(prior, shape)
    return rp, ev


def test_eta_follows_the_pass_own_rate_and_corrects_later_stages(clock):
    prior = {"slice": 10.0, "classify": 20.0, "checks": 0.0, "support": 30.0, "overhang": 0.0, "report": 0.0}
    rp, ev = _reporter(clock, prior)
    rp.begin("slice", "slice")
    n = 100
    for k in range(1, n + 1):                  # the slice pass runs at twice its predicted rate per layer
        clock.t += 2.0 * prior["slice"] / n
        rp.layer("slicing", k, n, k - 1)
    rp.end("sliced")
    rp.begin("classify", "classify")          # c = 20 s real ÷ 10 s predicted = 2
    assert rp._eta(clock.t) == pytest.approx(2.0 * (20.0 + 30.0))
    for k in range(1, 51):                     # half the classify pass, at its predicted rate
        clock.t += prior["classify"] / n
        rp.layer("classifying", k, n, k - 1)
    # u = 0.5: (1 − u) × (10 s measured + (1 − u) × 2 × 20 s), then support 30 s × c (still 2)
    assert rp._eta(clock.t) == pytest.approx(0.5 * (10.0 + 0.5 * 2.0 * 20.0) + 2.0 * 30.0)
    assert all(e.eta_s is None or e.eta_s >= 0.0 for e in ev)


def test_eta_spreads_a_stage_over_its_layers_by_the_samples(clock):
    prior = {"support": 10.0, "overhang": 0.0, "report": 0.0}
    # the samples found the top of the part 9× as costly per layer as the bottom
    rp, _ = _reporter(clock, prior, shape={"support": ([0.25, 0.75], [1.0, 9.0])})
    rp.begin("support", "support")
    rp.layer("support check", 50, 100, 49)
    import numpy as np
    u = float(np.interp(0.5, *rp.shape["support"]))
    assert u < 0.5                             # less than half the predicted work is behind at half the layers
    assert rp._eta(clock.t) == pytest.approx((1.0 - u) * (0.0 + (1.0 - u) * 1.0 * 10.0))


def test_eta_without_a_prediction_uses_the_pass_rate(clock):
    rp = pipeline._Reporter(None, None)
    rp.begin("slice", "slice")
    clock.t += 4.0
    rp.layer("preparing", 40, 100, 39)
    rest = rp._eta(clock.t)
    # the pass: 4 s for 40 % → 6 s; later stages at their STAGE_WEIGHTS share of no finished stage → unknown
    assert rest is None
    rp.end("done slicing")
    rp.begin("classify", "classify")
    clock.t += 1.0
    rp.layer("classifying", 50, 100, 49)
    w = pipeline.STAGE_WEIGHTS
    later = sum(w[s] for s in ("checks", "support", "overhang", "report")) * 4.0 / w["slice"]
    assert rp._eta(clock.t) == pytest.approx(1.0 + later)


def test_heartbeat_thread_safe_eta(clock):
    rp, _ = _reporter(clock, {"support": 5.0, "overhang": 0.0, "report": 0.0})
    rp.begin("support", "support")
    out = []
    t = threading.Thread(target=lambda: out.append(rp._eta(clock.t)))
    t.start()
    t.join()
    assert out == [5.0]
