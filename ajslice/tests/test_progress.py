"""v0.3 contract (ajslice/progress.py) as implemented by the pipeline: progress events, cancel, estimate,
scale suggestion, workers (identical results), layer status / failure ranges.

Meshes are SYNTHETIC test fixtures (fixtures/synthetic/ or built here with trimesh, dimensions in mm) or the
committed Eiffel fixture — never data.  Profile: 300 µm preset, droplet 30 µm, layer 2 µm [ASSUMED estimate],
min trace 30 µm, critical 40°."""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from ajslice import pipeline, progress
from ajslice.model import Severity
from ajslice.progress import (LAYER_CONFIRM, STAGES, Cancelled, CancelToken, FailureRange, LayerStatus,
                              ProgressEvent, ScaleSuggestion, SliceEstimate)
from ajslice.slicer import parallel


def _revolve(profile_rz, n_sec=128):
    """Closed solid of revolution of a closed (r, z) polygon (mm, r > 0) about Z (SYNTHETIC)."""
    P = list(profile_rz)
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V = [(r * math.cos(p), r * math.sin(p), z) for r, z in P for p in phis]
    F = []
    for j in range(len(P)):
        j2 = (j + 1) % len(P)
        for i in range(n_sec):
            i2 = (i + 1) % n_sec
            a, b, c, d = j * n_sec + i, j * n_sec + i2, j2 * n_sec + i2, j2 * n_sec + i
            F += [(a, b, c), (a, c, d)]
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _kinked_bowl(r0=0.3, w=0.05, z_kink=0.04, h=0.1, low=30.0, high=60.0):
    """Bowl wall (horizontal width w) leaning OUT at `low`° up to z_kink, then at `high`° up to h."""
    a, b = z_kink / math.tan(math.radians(low)), (h - z_kink) / math.tan(math.radians(high))
    return _revolve([(r0, 0.0), (r0 + w, 0.0), (r0 + w + a, z_kink), (r0 + w + a + b, h), (r0 + a + b, h),
                     (r0 + a, z_kink)])


# --------------------------------------------------------------------------- #
# progress events
# --------------------------------------------------------------------------- #
def test_events_cover_every_stage_in_order(synth, prof_v02):
    ev: list[ProgressEvent] = []
    res = pipeline.slice_stl(synth("SYNTH_cyl_tilt30_d60_h400"), prof_v02, progress=ev.append, workers=1)
    stages = [e.stage for e in ev]
    assert all(s in STAGES for s in stages)
    seen = list(dict.fromkeys(stages))
    assert seen == [s for s in STAGES if s in seen]                       # pipeline order
    assert set(seen) == set(STAGES)                                        # every stage reported
    assert ev[-1].stage == "done" and ev[-1].fraction == 1.0 and ev[-1].eta_s == 0.0
    fr = [e.fraction for e in ev if e.fraction is not None]
    assert fr == sorted(fr) and 0.0 <= fr[0] and fr[-1] == 1.0
    el = [e.elapsed_s for e in ev]
    assert el == sorted(el)
    assert all(isinstance(e.message, str) and e.message for e in ev)
    assert "200 layers" in ev[-1].message and res.plan.n_layers == 200


def test_per_layer_events_at_least_every_percent(synth, prof_v02):
    """200 layers: ≥ 1 event per 1 % (k and n_layers set); < 100 layers: every layer."""
    ev: list[ProgressEvent] = []
    pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, progress=ev.append, workers=1)
    for stage, verb in (("slice", "slicing layer"), ("classify", "classifying layer"),
                        ("classify", "measuring contours, layer")):
        per = [e for e in ev if e.stage == stage and e.k is not None and e.message.startswith(verb)]
        assert len(per) >= 100 and all(e.n_layers == 200 for e in per)
        done = [int(e.message.split("layer ")[1].split("/")[0]) for e in per]
        assert done[-1] == 200 and max(np.diff([0] + done)) <= 2           # never more than 1 % (2 layers) apart
    assert any(e.message.startswith("un-tilting strut track 1/1") for e in ev)
    ev2: list[ProgressEvent] = []
    pipeline.slice_mesh_obj(trimesh.creation.cylinder(radius=0.03, height=0.04, sections=32), prof_v02,
                            progress=ev2.append, workers=1)
    per = [e for e in ev2 if e.stage == "slice" and e.k is not None]
    assert [e.k for e in per] == list(range(20))                            # every layer below 100


def test_preview_is_the_layer_just_sliced_about_once_a_second(synth, prof_v02, monkeypatch):
    monkeypatch.setattr(pipeline, "PREVIEW_EVERY_S", 0.0)                 # every slice event may carry one
    ev: list[ProgressEvent] = []
    res = pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, progress=ev.append, workers=1)
    pv = [e for e in ev if e.stage == "slice" and e.preview is not None]
    assert pv and all(isinstance(p, Polygon) for e in pv for p in e.preview)
    e = pv[-1]
    assert [p.wkb for p in e.preview] == [p.wkb for p in res.plan.layers[e.k].polygons]
    monkeypatch.undo()                                                     # back to ~once a second
    ev2: list[ProgressEvent] = []
    pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, progress=ev2.append, workers=1)
    assert 1 <= sum(1 for e in ev2 if e.preview is not None) <= 3          # default: ~once a second (fast run)


def test_progress_lines_go_to_the_logger(synth, prof_v02, caplog):
    with caplog.at_level(logging.INFO, logger="ajslice.progress"):
        pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, workers=1)
    msgs = [r.getMessage() for r in caplog.records if r.name == "ajslice.progress"]
    for stage in ("load", "repair", "scale", "slice", "classify", "checks", "support", "overhang", "report", "done"):
        assert any(m.startswith(stage + ":") for m in msgs), stage
    assert len(msgs) < 60                                                  # per-layer lines are throttled


# --------------------------------------------------------------------------- #
# cancel
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("stage", ["slice", "classify", "support", "overhang"])
def test_cancel_raises_in_every_stage(synth, prof_v02, stage):
    tok = CancelToken()
    seen = []

    def cb(e: ProgressEvent) -> None:
        seen.append(e.stage)
        if e.stage == stage:
            tok.cancel()

    with pytest.raises(Cancelled):
        pipeline.slice_stl(synth("SYNTH_bowl30_w50_h100"), prof_v02, progress=cb, cancel=tok, workers=1)
    assert "done" not in seen and seen[-1] == stage


def test_cancel_before_start_slices_nothing(synth, prof_v02):
    tok = CancelToken()
    tok.cancel()
    ev = []
    with pytest.raises(Cancelled):
        pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, cancel=tok, progress=ev.append)
    assert not any(e.stage == "slice" for e in ev)


# --------------------------------------------------------------------------- #
# estimate / suggestion
# --------------------------------------------------------------------------- #
def test_estimate_contract_and_confirmation(synth, prof_v02):
    m = trimesh.load(synth("SYNTH_cyl_vertical_d60_h400"), force="mesh")
    e = pipeline.estimate_slice(m, prof_v02, workers=1)
    assert isinstance(e, SliceEstimate)
    assert (e.n_layers, e.scale, e.workers) == (200, 1.0, 1) and e.height_mm == pytest.approx(0.4)
    assert e.est_seconds is not None and e.est_seconds > 0 and e.sample_layers >= 3
    assert e.seconds_per_layer > 0 and not e.needs_confirmation and e.notes
    big = pipeline.estimate_slice(m, prof_v02, target_height_mm=6.2, workers=1)        # 3,100 layers
    assert big.n_layers == 3100 > LAYER_CONFIRM and big.needs_confirmation
    assert pipeline.estimate_slice(m, prof_v02, scale=2.0, workers=1).n_layers == 400
    for bad in (dict(scale=0), dict(target_height_mm=-1), dict(scale=2, target_height_mm=1)):
        with pytest.raises(ValueError):
            pipeline.estimate_slice(m, prof_v02, **bad)


def test_estimate_returns_in_seconds_for_60000_layers(prof_v02, record_property):
    # T-c (process rule, design rule; changed 2026-11-14): "the estimate took < 15 s" became the work it does — it
    # slices at most its `sample_layers` (20) samples of two planes each (layers k − 1, k; `pipeline._sample_costs`)
    # and none of the job's 60,000 layers; the planes are counted where they are cut (`slice.section_planes`); the
    # seconds are reported, not asserted
    from ajslice.slicer import slice as SL
    m = trimesh.creation.cylinder(radius=0.03, height=0.4, sections=64)
    cut = []
    real = SL.section_planes

    def counting(arr, heights, *a, **kw):
        cut.append(len(heights))
        return real(arr, heights, *a, **kw)

    mp = pytest.MonkeyPatch()
    mp.setattr(SL, "section_planes", counting)
    try:
        t = time.perf_counter()
        e = pipeline.estimate_slice(m, prof_v02, target_height_mm=120.0, workers=1)    # SYNTHETIC, 60,000 layers
        dt = time.perf_counter() - t
    finally:
        mp.undo()
    record_property("estimate_s", round(dt, 2))
    assert e.n_layers == 60000 and e.needs_confirmation
    assert 0 < e.sample_layers <= 20 and len(cut) == e.sample_layers
    assert cut and max(cut) <= 2 and sum(cut) <= 2 * 20, cut   # at most 20 samples of 2 planes: never the job itself


def test_estimate_within_x2_on_eiffel_750um(eiffel_stl, prof_v02):
    """P2: the estimate vs the real run, back to back (Eiffel 750 µm, 375 layers).  The estimate is in process CPU
    seconds (= an idle core), so the run is measured in CPU seconds too (serial run, all in this process)."""
    from ajslice.io.stl import load_mesh
    m = load_mesh(eiffel_stl)
    e = pipeline.estimate_slice(m, prof_v02, target_height_mm=0.75, workers=1)
    t = time.process_time()
    res = pipeline.slice_mesh_obj(m, prof_v02, target_height_mm=0.75, workers=1)
    actual = time.process_time() - t
    assert e.n_layers == res.plan.n_layers == 375
    assert 0.5 <= e.est_seconds / actual <= 2.0, (e.est_seconds, actual)


def test_suggest_scale_wraps_min_printable_scale(synth, prof_v02):
    from ajslice.slicer.scale import min_printable_scale
    m = trimesh.load(synth("SYNTH_minscale_two_prisms"), force="mesh")
    s = pipeline.suggest_scale(m, prof_v02)
    rep = min_printable_scale(m, prof_v02)
    assert isinstance(s, ScaleSuggestion) and s.report is not None
    assert s.scale == rep.scale and s.height_mm == rep.height_mm and s.survive_fraction == 0.95
    from ajslice.slicer.slice import layer_heights
    assert s.n_layers == len(layer_heights(0.0, s.height_mm, prof_v02.layer_height_mm))
    assert s.method.startswith("min-printable-scale") and "95%" in s.method
    s9 = pipeline.suggest_scale(m, prof_v02, survive_fraction=0.9)
    assert s9.survive_fraction == 0.9 and s9.scale == min_printable_scale(m, prof_v02, survive_fraction=0.9).scale


def test_suggest_scale_eiffel(eiffel_stl, prof_v02):
    from ajslice.io.stl import load_mesh
    s = pipeline.suggest_scale(load_mesh(eiffel_stl), prof_v02)
    # v0.4 follow-up (process rule): the minimum printable scale is the AREA test (≥ 95 % of the probed
    # contour area at least min-trace thick) — 0.1009 / 12.2 mm / 6,100 layers under the v0.2–v0.3 per-contour rule
    assert s.scale == pytest.approx(0.1098, abs=5e-4) and s.height_mm == pytest.approx(13.28, abs=0.06)
    assert s.n_layers == pytest.approx(6640, abs=30)


# --------------------------------------------------------------------------- #
# workers: same result, process pool
# --------------------------------------------------------------------------- #
def test_resolve_workers():
    assert parallel.resolve_workers(1) == 1 and parallel.resolve_workers(3) == 3
    assert parallel.resolve_workers(None) == max(1, min(4, parallel.cpu_count() - 1))
    for bad in (0, -1, 1.5, "x"):
        with pytest.raises(ValueError):
            parallel.resolve_workers(bad)


@pytest.fixture
def force_parallel(monkeypatch):
    """Every stage goes to the pool after its first layer (the default waits 2 s and needs ≥ 8 s of work)."""
    monkeypatch.setattr(parallel, "PROBE_S", 0.0)
    monkeypatch.setattr(parallel, "PARALLEL_MIN_SECONDS", 0.0)


def _plan_fingerprint(res):
    p = res.plan
    return ([(L.k, L.z_mm, L.dropped_subtrace, [g.wkb for g in L.polygons]) for L in p.layers],
            [(c.id, c.centers, c.radius_mm, c.lean_deg) for c in p.columns],
            [(f.k, f.kind, f.vertices, f.bulges, f.closed, f.id) for f in p.paths],
            [(f.severity, f.code, f.k, f.message, f.xy_mm, f.feature_id, f.feature_ids) for f in p.flags])


def test_parallel_is_identical_to_serial_on_eiffel_750um(eiffel_stl, prof_v02, force_parallel, tmp_path):
    """P4: same polygons, same plan, same flags, same summary, same .lsp bytes (2 spawned workers)."""
    from ajslice.lisp.emit import emit_lisp
    from ajslice.tests.cachekit import cached_slice
    # T-d (process rule, design rule; 2026-11-14): the serial run is the cached one (shared with the layer-status
    # test); one worker never starts a pool (pipeline.slice_mesh_obj: LazyPool only when workers > 1), so the
    # force_parallel patch does not touch it; the two-worker run is computed here
    a = cached_slice(eiffel_stl, prof_v02, target_height_mm=0.75, workers=1)
    ev = []
    b = pipeline.slice_stl(eiffel_stl, prof_v02, target_height_mm=0.75, workers=2, progress=ev.append)
    assert a.workers == 1 and b.workers == 2 and "pool_start" in b.timings
    assert _plan_fingerprint(a) == _plan_fingerprint(b)
    assert a.slice_stats == b.slice_stats
    sa, sb = a.summary(), b.summary()
    for s in (sa, sb):
        s.pop("timings_s")
        s.pop("workers")
    assert sa == sb
    la = emit_lisp(a.plan, tmp_path / "a", slice_report=a.summary()).path.read_bytes()
    lb = emit_lisp(b.plan, tmp_path / "b", slice_report=b.summary()).path.read_bytes()
    assert la == lb
    per = [e for e in ev if e.stage == "slice" and e.k is not None]
    assert per and per[-1].message.startswith("slicing layer 375/375")


def test_parallel_cancel_stops_the_pool(synth, prof_v02, force_parallel, record_property):
    # T-c (process rule, design rule; changed 2026-11-14): "cancelled within 120 s" became the work not done — once
    # cancelled during classify, no later stage starts and classify does not finish its layers; seconds are reported
    tok = CancelToken()
    seen = []

    def cb(e):
        seen.append(e)
        if e.stage == "classify" and e.k is not None:
            tok.cancel()

    t = time.perf_counter()
    with pytest.raises(Cancelled):
        pipeline.slice_stl(synth("SYNTH_bowl30_w50_h100"), prof_v02, progress=cb, cancel=tok, workers=2)
    record_property("cancel_s", round(time.perf_counter() - t, 2))
    assert not {e.stage for e in seen} & {"checks", "support", "overhang", "report", "done"}
    per = [e for e in seen if e.stage == "classify" and e.units_done is not None]
    assert per and all(e.units_done < e.units_total for e in per)          # classify stopped short of its layers


def test_pool_that_cannot_start_falls_back_to_serial(synth, prof_v02, force_parallel, monkeypatch):
    def nope(self, *a, **k):
        raise parallel.PoolUnavailable("process pool could not start (test)")

    monkeypatch.setattr(parallel.WorkerPool, "__init__", nope)
    # T-d (process rule, design rule; 2026-11-14): the serial run is the shared cached bowl (one worker never builds
    # a WorkerPool, so the patch does not touch it); the two-worker run is computed here
    from ajslice.tests.test_v17_t2 import sliced_bowl30
    a = sliced_bowl30(synth, prof_v02)
    b = pipeline.slice_stl(synth("SYNTH_bowl30_w50_h100"), prof_v02, workers=2)
    assert _plan_fingerprint(a) == _plan_fingerprint(b) and b.workers == 1
    assert any("ran serially" in n for n in b.notes)


# --------------------------------------------------------------------------- #
# layer status / failure ranges (P5)
# --------------------------------------------------------------------------- #
def test_layer_status_30deg_cylinder_all_layers_fail(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_cyl_tilt30_d60_h400"), prof_v02, workers=1)
    st = res.layer_status()
    assert len(st) == res.plan.n_layers == 200 and all(isinstance(s, LayerStatus) for s in st)
    # v0.4.1/v0.4.2 (parent): the mesh check marks a layer amber at most — layer 0 (no leaning step yet) is WARN
    # from it; ANGLE (unchanged) fails every leaning step k ≥ 1
    # v1.6 D1 + M1 + work-package (process rule): the Ø60 µm strut leaning 30° is a strut on its true section, but its one
    # drop (printed r ≈ 30 µm) covers ≈ 50 % of the 60 × 120 µm sliced section — the STRUT_DROP WARN joins layer 0
    # (1.5's ArcR 30 drop printed r 45 and covered it); every later layer FAILs ANGLE as before
    assert [s.k for s in st] == list(range(200)) and st[0].severity == "warn"
    assert st[0].codes == ("OVERHANG", "STRUT_DROP")
    assert all(s.severity == "fail" for s in st[1:])
    assert all("OVERHANG" in s.codes for s in st) and all("ANGLE" in s.codes for s in st[1:])
    assert st[5].z_mm == pytest.approx(0.011)
    fr = res.failure_ranges()
    assert len(fr) == 1 and isinstance(fr[0], FailureRange)
    assert (fr[0].k0, fr[0].k1, fr[0].n_layers, fr[0].severity) == (0, 199, 200, "fail")
    # v1.6: D1 + M1: STRUT_DROP (above).  (work-package plan item 2 had each 30° step FAIL SUPPORT too; v1.6 work-package fix 3,
    # 2026-11-11, one cause one verdict: a moving drop whose step FAILs ANGLE is ANGLE's alone — the SUPPORT part of
    # e0d5292 reverted, 1.5's codes again)
    assert fr[0].codes == ("ANGLE", "OVERHANG", "STRUT_DROP")
    assert not any(f.code == "SUPPORT" for f in res.plan.flags)
    s = res.summary()
    assert s["layer_status_counts"] == {"ok": 0, "info": 0, "warn": 1, "fail": 199}
    assert s["failure_ranges"] == [{"k0": 0, "k1": 199, "z0_um": 1.0, "z1_um": 399.0, "n_layers": 200,
                                    "severity": "fail", "codes": ["ANGLE", "OVERHANG", "STRUT_DROP"]}]   # v1.6 work-package


def test_layer_status_60deg_cylinder_none_fail(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_cyl_tilt60_d60_h400"), prof_v02, workers=1)
    st = res.layer_status()
    assert len(st) == 200 and not [s for s in st if s.severity in ("warn", "fail")]
    assert res.failure_ranges() == [] and res.failure_ranges("fail") == []
    assert res.summary()["layer_status_counts"]["fail"] == 0


def test_bowl_fails_only_where_the_wall_is_shallow(prof_v02):
    """SYNTHETIC bowl: 30° up to z = 40 µm, 60° above.  SUPPORT fails k = 1–19, the 30° faces are OVERHANG (amber
    since v0.4.1) on k = 0–19; the 60° part (k ≥ 20, step 1.15 µm < 2.38 µm) is clean."""
    res = pipeline.slice_mesh_obj(_kinked_bowl(), prof_v02, name="kink_bowl", center_xy=False, workers=1)
    st = res.layer_status()
    assert len(st) == 50
    bad = [s.k for s in st if s.severity == "fail"]
    assert bad == list(range(1, 20)) and st[0].severity == "warn"
    assert all(s.severity in ("ok", "info") for s in st[20:])
    assert all("SUPPORT" in s.codes for s in st[1:20]) and st[0].codes == ("OVERHANG",)
    fr = res.failure_ranges()
    assert [(r.k0, r.k1, r.codes) for r in fr] == [(0, 19, ("SUPPORT", "OVERHANG"))]
    assert fr[0].z0_mm == pytest.approx(0.001) and fr[0].z1_mm == pytest.approx(0.039)


def test_layer_status_eiffel_750um_matches_the_flags(eiffel_stl, prof_v02):
    from ajslice.tests.cachekit import cached_slice
    res = cached_slice(eiffel_stl, prof_v02, target_height_mm=0.75, workers=1)   # T-d (design rule; 2026-11-14): cached
    st = res.layer_status()
    assert len(st) == 375
    n = len(st)
    for f in res.plan.flags:                                               # every WARN/FAIL with a layer shows
        if f.severity in (Severity.WARN, Severity.FAIL) and f.k is not None and f.code != "OVERHANG":
            assert f.code in st[f.k].codes and st[f.k].severity in ("warn", "fail")
    oh_layers = [s.k for s in st if "OVERHANG" in s.codes]
    # 17.3 % of the surface → the mesh check FAILs at model level; v0.4.1 (parent, [ASSUMED]): per layer it marks
    # amber only (OVERHANG_LAYER_MAX_RANK = 2), only where the slab's own share ≥ 1 % and above the substrate band
    _, codes, _ = res._layer_ranks()
    share = res._slab_shares()
    assert oh_layers and all(codes[k]["OVERHANG"] == 2 for k in oh_layers)
    assert all(share[k] >= pipeline.OVERHANG_LAYER_SHARE for k in oh_layers)
    m = res.mesh
    mask = res.overhang.face_mask
    z = np.asarray(m.vertices)[:, 2][np.asarray(m.faces)[mask]]
    first = math.floor(z.min() / 0.002 + 1e-6)
    assert min(oh_layers) == min(k for k in range(first, n) if share[k] >= pipeline.OVERHANG_LAYER_SHARE)
    assert max(oh_layers) <= n - 1
    fr = res.failure_ranges()
    covered = {k for r in fr for k in range(r.k0, r.k1 + 1)}
    assert covered == {s.k for s in st if s.severity in ("warn", "fail")}
    assert all(r.k1 + 1 < q.k0 for r, q in zip(fr, fr[1:]))                 # merged: no two ranges touch
    assert sum(res.summary()["layer_status_counts"].values()) == 375
    assert res.failure_ranges("fail") and all(r.severity == "fail" for r in res.failure_ranges("fail"))
    with pytest.raises(ValueError):
        res.failure_ranges("ok")


def test_layer_status_ignores_bookkeeping_info(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, workers=1)
    assert all(s.severity == "ok" and s.codes == () and s.n_flags == 0 for s in res.layer_status())


def test_sample_layers_for_the_preview_window():
    s = progress.sample_layers(6100, must_include=(4321,))
    assert s[0] == 0 and s[-1] == 6099 and 4321 in s and len(s) in (100, 101)


def test_heartbeat_repeats_the_current_step_and_stops(monkeypatch):
    """A heavy layer / one-step stage: after HEARTBEAT_S without an event the current step is re-emitted
    ("… still working (N s)", same stage, k and fraction) from a helper thread, which ends with the run."""
    import threading
    monkeypatch.setattr(pipeline, "HEARTBEAT_S", 0.2)
    ev: list[ProgressEvent] = []
    rp = pipeline._Reporter(ev.append, None)
    rp.start_heartbeat()
    rp.begin("support", "checking SUPPORT")
    rp.layer("support check", 1, 2267, 1, None)
    time.sleep(0.8)
    rp.done("done")
    rp.stop_heartbeat()
    beats = [e for e in ev if "still working" in e.message]
    assert beats and all(e.stage == "support" and e.k == 1 and e.n_layers == 2267 for e in beats)
    assert all(b.fraction == ev[1].fraction for b in beats)
    assert ev[-1].stage == "done"
    assert not [t for t in threading.enumerate() if t.name == "ajslice-progress-heartbeat"]


def test_no_heartbeat_thread_survives_a_run_or_a_cancel(synth, prof_v02):
    import threading
    pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, progress=lambda e: None, workers=1)
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(Cancelled):
        pipeline.slice_mesh_obj(trimesh.creation.cylinder(radius=0.03, height=0.04), prof_v02,
                                progress=lambda e: None, cancel=tok, workers=1)
    assert not [t for t in threading.enumerate() if t.name == "ajslice-progress-heartbeat"]



# --------------------------------------------------------------------------- #
# v0.3 fix round (blind report v0.3): P-F1 float32 z, P-F2 raster direction, P-F3 keep a printable model
# --------------------------------------------------------------------------- #
def _sheared_pillar(lean_deg=30.0, h=(0.1, 0.1, 0.1), r=0.03, n_sec=64):
    """SYNTHETIC: vertical Ø60 µm, then a section whose circles drift at `lean_deg`, then vertical (mm)."""
    c = 1.0 / math.tan(math.radians(lean_deg))
    z1, z2, z3 = h[0], h[0] + h[1], sum(h)
    rings = [(0.0, 0.0), (z1, 0.0), (z2, h[1] * c), (z3, h[1] * c)]
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V = [(x + r * math.cos(p), r * math.sin(p), z) for z, x in rings for p in phis]
    F = []
    for j in range(len(rings) - 1):
        for i in range(n_sec):
            i2 = (i + 1) % n_sec
            a, b, c2, d = j * n_sec + i, j * n_sec + i2, (j + 1) * n_sec + i2, (j + 1) * n_sec + i
            F += [(a, b, c2), (a, c2, d)]
    V += [(0.0, 0.0, 0.0), (h[1] * c, 0.0, z3)]
    nb, nt = len(V) - 2, len(V) - 1
    F += [(nb, (i + 1) % n_sec, i) for i in range(n_sec)]
    top = (len(rings) - 1) * n_sec
    F += [(nt, top + i, top + (i + 1) % n_sec) for i in range(n_sec)]
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def test_pf1_float32_stl_face_on_a_layer_boundary_does_not_spill(prof_v02, tmp_path):
    """A 30° section from z = 100 to 200 µm: OVERHANG on slabs 50–99 only.  Through an STL file the face top is
    float32 0.20000000298 mm — v0.2.1's 1e-6-layer tolerance tagged slab 100 too."""
    m = _sheared_pillar()
    stl = tmp_path / "SYNTH_sheared.stl"
    m.export(str(stl))
    from ajslice.io.stl import load_mesh
    f = load_mesh(stl)
    assert float(np.asarray(f.vertices)[:, 2].max()) != 0.3                  # really float32-rounded
    a = pipeline.slice_mesh_obj(m, prof_v02, center_xy=False, workers=1)
    b = pipeline.slice_stl(stl, prof_v02, center_xy=False, workers=1)
    oh = lambda r: [s.k for s in r.layer_status() if "OVERHANG" in s.codes]
    assert oh(a) == oh(b) == list(range(50, 100))
    assert [(r.k0, r.k1) for r in a.failure_ranges()] == [(r.k0, r.k1) for r in b.failure_ranges()]
    assert b.failure_ranges()[-1].k1 == 99 and b.z_tol_layers >= 1e-3


def test_pf1_float32_stl_height_keeps_its_top_layer(prof_v02, tmp_path):
    """6.2 mm tall STL (stored 6.19999981 mm): 3,100 layers everywhere (v0.2.1: 3,099)."""
    stl = tmp_path / "SYNTH_tall62.stl"
    trimesh.creation.cylinder(radius=0.03, height=6.2, sections=24).export(str(stl))
    from ajslice.io.stl import load_mesh
    m = load_mesh(stl)
    assert float(m.extents[2]) < 6.2 and math.floor(float(m.extents[2]) / 0.002 + 1e-6) == 3099
    assert pipeline.layer_count(m, prof_v02) == 3100
    assert pipeline.estimate_slice(m, prof_v02, workers=1).n_layers == 3100
    assert pipeline.slice_mesh_obj(m, prof_v02, workers=1).plan.n_layers == 3100


def test_pf1_z_tolerance_rule():
    from ajslice.slicer.slice import F32_EPS, Z_TOL_MAX_LAYERS, Z_TOL_MIN_LAYERS, z_tolerance_layers
    assert z_tolerance_layers(0.002) == Z_TOL_MIN_LAYERS == 1e-3            # floor: 2 nm at 2 µm layers
    assert z_tolerance_layers(0.002, 100.0) == pytest.approx(2 * F32_EPS * 100.0 / 0.002)   # grows with |z|
    assert z_tolerance_layers(0.002, 1e6) == Z_TOL_MAX_LAYERS                # capped
    # a layer short by more than the tolerance is still not a layer
    from ajslice.slicer.slice import layer_heights
    assert len(layer_heights(0.0, 0.2 - 0.002 * 0.01, 0.002)) == 99 and len(layer_heights(0.0, 0.2 - 1e-12, 0.002)) == 100


def test_pf2_raster_direction_ignores_rounding_noise():
    """The test plate's square base flipped 0°/90° (9 ↔ 3 fill paths) for a < 1 ppm size change: the direction
    must depend on the shape only."""
    from shapely import affinity
    from shapely.geometry import Polygon, box
    from ajslice.slicer.fill import mrr_angle_deg, raster_fill
    holes = [box(0.2 + 0.4 * i, 0.6, 0.35 + 0.4 * i, 0.9).exterior.coords[::-1] for i in range(3)] + \
            [box(0.4, 0.2, 0.55, 0.35).exterior.coords[::-1], box(0.9, 1.1, 1.1, 1.3).exterior.coords[::-1]]
    plate = Polygon([(0, 0), (1.5, 0), (1.5, 1.5), (0, 1.5)], holes)        # SYNTHETIC 5-hole square plate (mm)
    seen = set()
    for s in (0.015075444991085358, 0.0150754, 0.0150755, 0.01507, 1.0, 1.0 + 1e-7, 1.0 - 1e-7, 3.3):
        g = affinity.scale(plate, s, s, origin=(0, 0))
        a = mrr_angle_deg(g)
        seen.add((a, len(raster_fill(g, 0.015 * s, a, 0.03 * s))))
    assert seen == {(0.0, len(raster_fill(plate, 0.015, 0.0, 0.03)))}, seen
    rect = affinity.rotate(box(0, 0, 2.0, 0.5), 120.0, origin=(0, 0))       # long side along 120° ≡ −60°
    assert mrr_angle_deg(rect) == pytest.approx(-60.0)
    assert mrr_angle_deg(Polygon(list(rect.exterior.coords)[::-1])) == pytest.approx(-60.0)
    sq = affinity.rotate(box(0, 0, 1, 1), 30.0, origin=(0, 0))
    assert mrr_angle_deg(sq) == pytest.approx(30.0)                          # of 30° / 120° the one nearer x


def test_pf3_suggestion_keeps_a_model_that_already_prints(prof_v02):
    from ajslice.slicer.scale import min_printable_scale
    short = trimesh.creation.cylinder(radius=0.03, height=0.3, sections=48)  # SYNTHETIC, prints at x1, 150 L
    s = pipeline.suggest_scale(short, prof_v02)
    rep = min_printable_scale(short, prof_v02)
    assert (s.scale, s.n_layers) == (1.0, 150) and s.height_mm == pytest.approx(0.3)
    assert s.report.scale == rep.scale < 1.0 and "already prints" in s.method and "min-printable-scale" in s.method
    assert any(n.startswith("kept as loaded (x1") for n in s.notes)
    tall = trimesh.creation.cylinder(radius=0.03, height=6.4, sections=24)   # prints, but 3,200 layers > 3,000
    s = pipeline.suggest_scale(tall, prof_v02)
    assert s.scale == min_printable_scale(tall, prof_v02).scale < 1.0 and s.n_layers < 3000
    thin = trimesh.creation.cylinder(radius=0.01, height=0.3, sections=24)   # Ø20 µm: does not print → scale up
    s = pipeline.suggest_scale(thin, prof_v02)
    assert s.scale == min_printable_scale(thin, prof_v02).scale > 1.0 and s.method.startswith("min-printable-scale")
