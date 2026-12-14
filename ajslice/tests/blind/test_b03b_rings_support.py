"""
User decision (b), SPEC v0.2: a thin-walled bowl or cone wall is ONE closed ring per layer; the next
layer's ring is concentric and one per-layer (droplet-spacing) step out; every deposit is checked
against the layer below (SUPPORT: FAIL when the step leans below the critical angle).

My geometry: conical (frustum) walls with a 50 µm horizontal ring width leaning outward 30–60° from the
substrate, and a spherical-cap bowl whose wall angle runs from 0° (bottom) to ~70° (rim).  Analytic
per-layer step of a cone wall = dz · cot θ (2 µm layers): 60° → 1.155 µm, 45° → 2.000 µm,
40° limit → 2.384 µm, 30° → 3.464 µm.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import numpy as np
import pytest

from . import _bt

# (changed 2026-11-14): the cone walls are 20 layers tall (40 µm; same angle,
# width, radius and 2 µm layers) instead of 50 (100 µm), and every slice goes through the test cache with this file's
# own meshes and the profile and options of `_bt.run_pipeline`; the 1.6.0 tests at 50 layers are the `nightly` twins
# `..._50_layers`.
SHORT_LAYERS, FULL_LAYERS = 20, 50
SHORT_H_UM = SHORT_LAYERS * 2.0                     # 40 µm of 2 µm layers


def _run(mesh, **kw):
    """`_bt.run_pipeline(mesh, **kw)` through the test cache: the same profile and the same options."""
    from ajslice.tests import cachekit
    pkw = {k: kw.pop(k) for k in list(kw) if k in ("arc_diameter_um", "layer_height_um", "critical_angle_deg",
                                                   "min_trace_um", "nozzle", "clearance_um", "pillar_max_diam_um")}
    return cachekit.cached_slice(mesh, _bt.profile(**pkw), center_xy=kw.pop("center_xy", False), **kw)


def _support(res, sev="fail"):
    return sorted({f.k for f in res.plan.flags if f.code == "SUPPORT" and f.severity.value == sev})


def _ring_stats(path):
    v = np.asarray(path.vertices)
    c = v.mean(axis=0)
    return c, float(np.hypot(*(v - c).T).mean())


def _check_concentric_rings(res, angle, n):
    paths = res.plan.paths
    assert not res.plan.columns
    by_k = {}
    for p in paths:
        by_k.setdefault(p.k, []).append(p)
    assert sorted(by_k) == list(range(n))
    assert all(len(v) == 1 and v[0].closed for v in by_k.values()), "one CLOSED ring per layer"
    stats = [_ring_stats(by_k[k][0]) for k in range(n)]
    assert max(math.hypot(*c) for c, _ in stats) * 1000 < 0.5, "rings must be concentric (< 0.5 µm)"
    radii = np.array([r for _, r in stats]) * 1000
    want = 2.0 / math.tan(math.radians(angle))
    assert np.mean(np.diff(radii)) == pytest.approx(want, rel=0.03), "ring steps out by dz·cot θ per layer"


@pytest.mark.parametrize("angle", [30, 35, 60])
def test_cone_wall_one_closed_concentric_ring_per_layer(angle):
    _check_concentric_rings(_run(_bt.cone_wall(angle, h_um=SHORT_H_UM)), angle, SHORT_LAYERS)


@pytest.mark.nightly
@pytest.mark.parametrize("angle", [30, 35, 60])
def test_cone_wall_one_closed_concentric_ring_per_layer_50_layers(angle):
    """The 1.6.0 test at 50 layers (the nightly twin)."""
    _check_concentric_rings(_bt.run_pipeline(_bt.cone_wall(angle)), angle, FULL_LAYERS)


def _check_cone_wall_support_verdicts(run, n):
    # edit of v0.4.1 reverted in v0.4.2 (2026-10-25): the substrate allowance was removed
    assert _support(run(30)) == list(range(1, n)), "30° wall: every layer ≥ 1 FAILs"
    assert _support(run(35)) == list(range(1, n))
    assert _support(run(60)) == []
    # the same rule moves with the user's critical angle
    assert _support(run(60, critical_angle_deg=65)) == list(range(1, n))


def test_cone_wall_support_verdicts():
    _check_cone_wall_support_verdicts(lambda a, **kw: _run(_bt.cone_wall(a, h_um=SHORT_H_UM), **kw), SHORT_LAYERS)


@pytest.mark.nightly
def test_cone_wall_support_verdicts_50_layers():
    """The 1.6.0 test at 50 layers (the nightly twin)."""
    _check_cone_wall_support_verdicts(lambda a, **kw: _bt.run_pipeline(_bt.cone_wall(a), **kw), FULL_LAYERS)


def _check_no_false_support_fail(res, angle, width, n_sec):
    fails = [f for f in res.plan.flags if f.code == "SUPPORT" and f.severity.value == "fail"]
    assert not fails, (f"{angle}° cone ({width} µm ring, {n_sec}-gon): {len(fails)} false SUPPORT FAIL, e.g. "
                       f"k={fails[0].k}: {fails[0].message}")


@pytest.mark.parametrize("angle, width, n_sec", [(45, 55, 128), (45, 55, 64), (50, 40, 128), (50, 50, 64)])
def test_no_false_support_fail_on_printable_cone(angle, width, n_sec):
    """A 45° or 50° wall steps 2.00 / 1.68 µm per layer — inside the 2.38 µm limit at 40°.  The SUPPORT
    check must not FAIL it because of tessellation or the tool's own path simplification."""
    res = _run(_bt.cone_wall(angle, width_um=width, n_sec=n_sec, h_um=SHORT_H_UM))
    assert len(res.plan.layers) == SHORT_LAYERS
    _check_no_false_support_fail(res, angle, width, n_sec)


@pytest.mark.nightly
@pytest.mark.parametrize("angle, width, n_sec", [(45, 55, 128), (45, 55, 64), (50, 40, 128), (50, 50, 64)])
def test_no_false_support_fail_on_printable_cone_50_layers(angle, width, n_sec):
    """The 1.6.0 test at 50 layers (the nightly twin)."""
    _check_no_false_support_fail(_bt.run_pipeline(_bt.cone_wall(angle, width_um=width, n_sec=n_sec)),
                                 angle, width, n_sec)


def test_bowl_support_follows_the_local_wall_angle():
    """Spherical-cap bowl (inner R 400 µm, 50 µm thick, 300 µm tall).  The down-facing outer surface at
    height z leans atan((Rₒ−z')/r) … (analytic, ours); SUPPORT must FAIL where it is below 40° by more
    than 3° and must not FAIL where it is above 40° by more than 3°."""
    R, w, H = 0.400, 0.050, 0.300
    Ro, zc = R + w, R + w
    res = _run(_bowl(R, w, H))                    # (2026-11-14): cached
    fails = set(_support(res))
    assert fails, "the flat bottom of a bowl must fail SUPPORT"
    checked = 0
    for k in range(1, 150):
        z = k * 0.002                                         # boundary between layers k-1 and k
        r = math.sqrt(max(Ro * Ro - (zc - z) ** 2, 1e-12))
        incl = math.degrees(math.atan2(r, zc - z))            # outer-surface inclination from the substrate
        if incl < 37:
            assert k in fails, f"k={k}: outer wall at {incl:.1f}° < 40° but no SUPPORT FAIL"
            checked += 1
        elif incl > 43:
            assert k not in fails, f"k={k}: outer wall at {incl:.1f}° > 40° but SUPPORT FAIL"
            checked += 1
    assert checked > 100


def test_thin_bowl_rings_are_closed_where_printable():
    """30 µm-thick bowl wall (one droplet): wherever the wall is steeper than 40°, the layer must be ONE
    closed ring (no fills, no open halves)."""
    R, w, H = 0.400, 0.030, 0.300
    res = _run(_bowl(R, w, H))                    # (2026-11-14): cached
    Ro, zc = R + w, R + w
    by_k = {}
    for p in res.plan.paths:
        by_k.setdefault(p.k, []).append(p)
    n = 0
    for k, ps in by_k.items():
        z = (k + 0.5) * 0.002
        incl = math.degrees(math.atan2(math.sqrt(max(Ro * Ro - (zc - z) ** 2, 0)), zc - z))
        if incl > 42:
            assert len(ps) == 1 and ps[0].closed and ps[0].kind == "wall", \
                f"k={k} ({incl:.0f}°): {[(p.kind, p.closed) for p in ps]}"
            n += 1
    assert n > 50


@pytest.mark.parametrize("angle", [45, 50])
def test_50um_thin_cone_wall_is_one_closed_ring(angle):
    """A cone wall 50 µm thick (normal to the wall, < 2 droplets) leaning 45–50° slices 65–71 µm wide.
    Decision (b) speaks of a thin-walled cone as ONE closed ring per layer; the tool classifies by the
    horizontal slice width (≤ 2 × droplet = 60 µm) and emits chained concentric rings (one OPEN polyline)."""
    width = 50.0 / math.sin(math.radians(angle))
    res = _bt.run_pipeline(_bt.cone_wall(angle, width_um=width))
    kinds = {(p.kind, p.closed) for p in res.plan.paths}
    per_k = {}
    for p in res.plan.paths:
        per_k[p.k] = per_k.get(p.k, 0) + 1
    assert set(per_k.values()) == {1}, "one entity per layer"
    assert kinds == {("wall", True)}, f"{angle}°, {width:.0f} µm slice width: got {kinds}"


def _bowl(R, w, H, n_arc=60, n_sec=128):
    """Spherical-cap bowl shell: outer sphere radius R+w and inner sphere R share the centre z = R+w, so the
    bowl's lowest point touches z = 0; cut flat at z = H.  A 0.1 µm axial pin-hole avoids r = 0."""
    zc = R + w
    to = math.acos((zc - H) / (R + w))
    ti = math.acos((zc - H) / R)
    outer = [((R + w) * math.sin(t), zc - (R + w) * math.cos(t)) for t in np.linspace(0, to, n_arc)]
    inner = [(R * math.sin(t), zc - R * math.cos(t)) for t in np.linspace(ti, 0, n_arc)]
    outer[0] = (1e-4, outer[0][1])
    inner[-1] = (1e-4, inner[-1][1])
    return _bt.revolve(outer + inner, n_sec)
