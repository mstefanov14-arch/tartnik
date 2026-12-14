"""The SUPPORT check's near-threshold refinement is cheaper and gives the very same answer.

`support._max_on_lines` refines around the coarse samples that could still hold the maximum by sampling every piece
next to them at h.  A wall within about 1° of the critical angle makes σ (the distance to the layer below) nearly the
same all round the outline, so the old Lipschitz pruning measured every fine sample (≈ 88,000 per call on the 39°
cone, ours).  `support._seg_bound` bounds σ on each piece by the distance to ONE boundary segment (convex along a
line), and only the samples whose bound can reach the coarse best are measured.  And `support._run_fails_anyway`:
a run of 2 … w − 1 layers whose triangle is below the angle already on a subset of the samples records nothing, so it
is not measured in full.  Asserted here: the bound is a bound, the answer (value AND point) is bit for bit the one of
measuring every sample, a run said to FAIL fails when measured in full, the SUPPORT report is v1.6's, and the work
(distances measured, refinement calls — 2026-11-15: fewer calls, every verdict identical) drops.  Nothing here
asserts seconds.

Geometry is built here (regular and perturbed polygons, a short 39° frustum from `test_v17_t2.cone_mesh`); profile:
preset 300 with droplet 30 µm, layer 2 µm [ASSUMED estimate], critical 40°."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box

from ajslice import pipeline
from ajslice.model import ProcessProfile
from ajslice.slicer import support as S
from ajslice.tests.test_v17_t2 import cone_mesh

DZ = 0.002                                            # 2 µm layer [ASSUMED estimate]
LIM = DZ / math.tan(math.radians(40.0))               # the allowed step at 40° (ours)


def _ngon(r, n=128, wobble=0.0, seed=0):
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    rr = r + (np.random.default_rng(seed).uniform(-wobble, wobble, n) if wobble else 0.0)
    return Polygon(np.column_stack([rr * np.cos(a), rr * np.sin(a)]))


def _ring(r_in, r_out, **kw):
    return _ngon(r_out, **kw).difference(_ngon(r_in, n=kw.get("n", 128)))


def _counting(dist):
    """`dist` that counts the points it measures (keeps the attributes the bound reads)."""
    n = [0]

    def f(xy, *index):
        n[0] += len(np.asarray(xy).reshape(-1, 2))
        return dist(xy, *index)
    f.segments, f.nearest, f.count = dist.segments, dist.nearest, n
    return f


def _cases():
    """(spot outline, distance to the layer below, h, lim) — near-threshold rings (the 39° wall), perturbed rings and a
    star, each with the limit set inside the coarse slack so the full refinement runs."""
    out = []
    step39 = DZ / math.tan(math.radians(39.0))          # the 39° wall's step per layer (ours)
    for k, (wob, n, seed) in enumerate([(0.0, 128, 0), (0.0, 64, 0), (2e-4, 128, 1), (1e-3, 96, 2), (5e-3, 40, 3)]):
        below = _ring(0.30, 0.35 + k * 1e-3, n=n)
        above = _ring(0.30, 0.35 + k * 1e-3 + step39, n=n, wobble=wob, seed=seed)
        spot = above.difference(below.buffer(min(LIM, 0.015), quad_segs=S.QUAD_SEGS))
        for lim in (LIM, step39, 2 * LIM):
            out.append((spot, S._dist_to(below), max(lim / S.DENSIFY_DIVISOR, 1e-6), lim))
    return out + _gap_cases()


def _gap_cases():
    """A section bridging the gap between two blocks of the layer below, turned: on its outline across the gap σ
    peaks BETWEEN coarse samples, so the fine samples decide the answer (the bound must keep them)."""
    out = []
    for g in (0.0123, 0.0151, 0.0177):
        for ang in (0.0, 17.0, 33.0):
            below = affinity.rotate(shapely.union_all([box(-0.1, 0, -g / 2, 0.05), box(g / 2, 0, 0.1, 0.05)]), ang,
                                    origin=(0, 0))
            sec = affinity.rotate(box(-0.1, 0, 0.1, 0.05), ang, origin=(0, 0))
            spot = sec.difference(below.buffer(LIM, quad_segs=S.QUAD_SEGS))
            out.append((spot, S._dist_to(below), LIM / S.DENSIFY_DIVISOR, 0.98 * g / 2))
    return out


def _reference(lines, dist, h, lim, monkeypatch):
    """v1.6's refinement: every fine sample measured (no bound)."""
    with monkeypatch.context() as m:
        m.setattr(S, "_seg_bound", lambda *a, **k: None)
        return S._max_on_lines(lines, dist, h, lim)


def test_the_bound_is_never_below_the_distance():
    rng = np.random.default_rng(7)
    for poly in (_ngon(0.3), _ngon(0.3, n=40, wobble=0.02, seed=4), _ring(0.2, 0.3, n=17, wobble=0.03, seed=5)):
        dist = S._dist_to(poly)
        a0 = rng.uniform(-0.4, 0.4, (200, 2))
        pts = np.stack([a0, a0 + rng.uniform(-0.01, 0.01, (200, 2))], axis=1).reshape(-1, 2)   # short pieces
        ends = np.column_stack([np.arange(0, 400, 2), np.arange(1, 400, 2)])
        t = np.linspace(0.0, 1.0, 11)[:, None]
        ub = S._seg_bound(dist, pts, ends, t)
        a, b = pts[ends[:, 0]], pts[ends[:, 1]]
        xy = (a[:, None, :] + (b - a)[:, None, :] * t[None]).reshape(-1, 2)
        true = dist(xy)
        assert ub.shape == true.shape
        assert np.all(ub >= true - 1e-15)                 # a bound (float rounding aside, far below the margin)
        assert np.mean(ub - true < 1e-3) > 0.3            # and not a vacuous one


def test_no_boundary_gives_no_bound():
    empty = S._dist_to(shapely.GeometryCollection())
    assert empty.segments is None
    assert S._seg_bound(empty, np.zeros((2, 2)), np.array([[0, 1]]), np.linspace(0, 1, 11)[:, None]) is None


def test_the_refinement_answer_is_bit_for_bit_the_old_one(monkeypatch):
    for spot, dist, h, lim in _cases():
        new = S._max_on_lines(spot.boundary, dist, h, lim)
        old = _reference(spot.boundary, dist, h, lim, monkeypatch)
        assert repr(new) == repr(old)                     # value and point, exactly
        pn = S._protrusion(spot, dist, h, lim)
        with monkeypatch.context() as m:
            m.setattr(S, "_seg_bound", lambda *a, **k: None)
            po = S._protrusion(spot, dist, h, lim)
        assert repr(pn) == repr(po)


def test_the_gap_cases_need_the_fine_samples(monkeypatch):
    """The test above can see a bound that drops a sample it must keep: on the gap cases, measuring no fine sample
    gives a different (smaller) answer."""
    real = S._seg_bound
    changed = 0
    for spot, dist, h, lim in _gap_cases():
        right = S._max_on_lines(spot.boundary, dist, h, lim)
        with monkeypatch.context() as m:
            m.setattr(S, "_seg_bound", lambda *a, **k: np.full_like(real(*a, **k), -np.inf))
            wrong = S._max_on_lines(spot.boundary, dist, h, lim)
        assert wrong[0] <= right[0]
        changed += wrong[0] < right[0]
    assert changed >= 3


def test_near_threshold_refinement_measures_far_fewer_distances(monkeypatch):
    """The 39° ring (σ the same to < 0.001 µm all round, ours): the same refinement calls, ≥ 5× fewer distances."""
    step39 = DZ / math.tan(math.radians(39.0))
    below = _ring(0.30, 0.35)
    spot = _ring(0.30, 0.35 + step39).difference(below.buffer(LIM, quad_segs=S.QUAD_SEGS))
    h = LIM / S.DENSIFY_DIVISOR
    counts = {}
    for name, patch in (("new", False), ("old", True)):
        d = _counting(S._dist_to(below))
        S._REFINE.n = 0
        with monkeypatch.context() as m:
            if patch:
                m.setattr(S, "_seg_bound", lambda *a, **k: None)
            r = S._max_on_lines(spot.boundary, d, h, LIM)
        counts[name] = (d.count[0], S._REFINE.n, repr(r))
    assert counts["new"][1] == counts["old"][1] == 1      # one refinement call each: the count is not what changed
    assert counts["new"][2] == counts["old"][2]
    assert counts["new"][0] * 5 <= counts["old"][0], counts


def _v16(m):
    """Patch the support check back to v1.6's work: every fine sample measured, every run measured in full."""
    m.setattr(S, "_seg_bound", lambda *a, **k: None)
    m.setattr(S, "_run_fails_anyway", lambda *a, **k: False)


def test_a_run_that_fails_anyway_fails_when_measured_in_full():
    """`_run_fails_anyway` says FAIL only where the full measurement (`_protrusion`) gives a slope below critical."""
    prof = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    said = [0, 0]
    for spot, dist, h, lim in _cases():
        for j in (2, 3, 5):
            for rise in (j * DZ, j * DZ * 1.04, j * DZ * 0.96):
                quick = S._run_fails_anyway(spot, dist, h, rise, prof)
                pw, _ = S._protrusion(spot, dist, h, j * lim)
                full = prof.below_critical(math.degrees(math.atan2(rise, pw)) if pw > 0 else 90.0)
                assert full or not quick
                said[quick] += 1
    assert said[0] and said[1]                            # both answers occur: the shortcut is not idle


def test_a_short_39_degree_frustum_keeps_every_support_verdict(monkeypatch):
    """The slice's SUPPORT report (flags, per-layer records) is the same as v1.6's work gives; only the count of
    refinement calls drops (the runs of 2 … 4 layers that FAIL anyway are not refined)."""
    prof = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    res = pipeline.slice_mesh_obj(cone_mesh(39, 50, 6), prof, name="cone", center_xy=False, workers=1)
    new = S.check_support(res.plan)
    with monkeypatch.context() as m:
        _v16(m)
        old = S.check_support(res.plan)
    key = lambda r: ([(f.severity, f.code, f.k, f.message, f.xy_mm, f.feature_id, f.feature_ids) for f in r.flags],  # noqa: E731
                     {k: repr(v) for k, v in r.layers.items()}, r.n_checked, r.n_fail, r.n_warn, r.max_step_um)
    assert key(new) == key(old)
    fail_ks = {f.k for f in new.flags if f.code == "SUPPORT" and f.severity.name == "FAIL"}
    assert fail_ks == {1, 2, 3, 4, 5}                     # every layer from k = 1 FAILs: the 39° wall
    assert 0 < new.n_refine < old.n_refine


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
