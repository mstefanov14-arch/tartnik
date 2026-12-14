"""v1.8 (E4, FOLLOWUPS W1, 2026-12-01): the support check's window measures how far a spot reaches PAST a window layer
P(k − j) — the distance to P(k − j) as a region, 0 inside it — as the rule's triangle reads (RULES P-4; calculus §2:
"for some run j = 2 … 5, P(k) \\ (P(k − j) ⊕ j δ) is empty" → WARN).  Before, `support._dist_to` measured to the
OUTLINE of P(k − j) also from points inside it, so a spot lying inside an earlier, wider layer was said to reach far
past it (the v1.6 mug at 400 µm: layer 140 at preset 300, 141 at 300-LFP, FAIL where the rule says WARN).

Asserted here, at preset 300 and 300-LFP (their own droplet, layer height and critical angle):
  * a small polygon stack — the mug's case reduced: the window layers wider, layer k − 1 receded, layer k juts between
    one and three steps past k − 1 while lying inside every window layer → WARN (it was a FAIL);
  * the same jut over a wall that moves out faster than the angle every layer → still FAIL;
  * a spot partly inside and partly far outside the window layers → still FAIL (a real fault never passes);
  * the rule module (`rules.morph.reaches_beyond`, buffer arithmetic, no `_dist_to`) agrees with each verdict;
  * the bound functions with the region distance against brute force on seeded random polygons: the distance is
    shapely's point-to-polygon distance, `_seg_bound` is an upper bound, `_pruned_dist` keeps the maximum,
    `_max_on_lines` / `_protrusion` are within the sampling step of a dense brute-force maximum, and
    `_run_fails_anyway`'s lower bound is never above the reach `_protrusion` finds.
Geometry built here (SYNTHETIC); nothing asserts seconds."""
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from ajslice.baseline import _profile
from ajslice.rules import morph
from ajslice.slicer import support as S

PRESETS = ("300", "300-LFP")


def _cfg(preset):
    p = _profile(preset)
    return S._SupCfg(p.droplet_mm, math.tan(math.radians(p.critical_angle_deg)), p), p.layer_height_mm


def _layer(cfg, dz, sec_k, sec_below, window_secs):
    """`_support_layer` on hand-made sections: one checked deposit in layer k (a point inside it), none elsewhere."""
    c = sec_k.representative_point()
    items = [S._Item("P1", Point(c.x, c.y), 1e-4, True)]
    win = [(j, [g], []) for j, g in window_secs]
    return S._support_layer(10, 10 * dz, [sec_k], items, [sec_below], [], dz, cfg, win)


def _verdict(res):
    rec = res[2]
    return "ok" if rec is None else rec.severity, ([] if rec is None else list(rec.spot_kind))


def _morph_verdict(sec_k, sec_below, window_secs, lim):
    """The rule module's verdict on the same stack (its own buffer arithmetic)."""
    kw = dict(quad_segs=S.QUAD_SEGS, area_eps=S.AREA_EPS_MM2)
    spots = morph.support_spots(sec_k, sec_below, lim, window_secs, flat_factor=S.FLAT_STEP_ALLOWED,
                                noise_edge=1e-9, noise_area=1e-12, **kw)
    return morph.layer_verdict(spots)


A = 0.1                                               # 100 µm square (ours)


@pytest.mark.parametrize("preset", PRESETS)
def test_a_jut_inside_the_wider_window_layers_is_a_warning(preset):
    cfg, dz = _cfg(preset)
    L = dz / cfg.tanc
    below = box(0, 0, A, A)                           # k − 1 receded by 10 steps from the window layers
    win = [(j, box(0, 0, A + 10 * L, A + 10 * L)) for j in range(2, 6)]
    k = box(0, 0, A + 2 * L, A + 2 * L)               # juts 2 steps past k − 1 (inside the 1–3 step band)
    sev, kinds = _verdict(_layer(cfg, dz, k, below, win))
    assert sev == "warn" and kinds and set(kinds) == {"jut"}, (sev, kinds)
    assert _morph_verdict(k, below, win, L) == "warn"
    # the old measurement (the outline of P(k − j), also from inside) said FAIL here: the spot sits ≈ 8 steps inside
    spot = k.difference(below.buffer(L, quad_segs=S.QUAD_SEGS))
    h = L / S.DENSIFY_DIVISOR
    old, _ = S._protrusion(spot, S._dist_to(win[0][1]), h, 5 * L)
    new, _ = S._protrusion(spot, S._dist_to(win[0][1], zero_inside=True), h, 5 * L)
    assert old > 5 * L and new == 0.0


@pytest.mark.parametrize("preset", PRESETS)
def test_a_wall_moving_out_too_fast_still_fails(preset):
    cfg, dz = _cfg(preset)
    L = dz / cfg.tanc
    s = 1.5 * L                                       # out 1.5 steps every layer: below the angle over every run
    below = box(0, 0, A, A)
    win = [(j, box(0, 0, A - s * (j - 1), A - s * (j - 1))) for j in range(2, 6)]
    k = box(0, 0, A + s, A + s)
    sev, kinds = _verdict(_layer(cfg, dz, k, below, win))
    assert sev == "fail" and "angled" in kinds, (sev, kinds)
    assert _morph_verdict(k, below, win, L) == "fail"


@pytest.mark.parametrize("preset", PRESETS)
def test_a_spot_partly_inside_and_partly_far_outside_still_fails(preset):
    cfg, dz = _cfg(preset)
    L = dz / cfg.tanc
    below = box(0, 0, A, A)
    # the window layers hold the lower half of the jut only; the upper half lies 50 µm outside them
    win = [(j, box(0, 0, A + 10 * L, A / 2)) for j in range(2, 6)]
    k = box(0, 0, A + 2 * L, A)
    sev, kinds = _verdict(_layer(cfg, dz, k, below, win))
    assert sev == "fail" and "angled" in kinds, (sev, kinds)
    assert _morph_verdict(k, below, win, L) == "fail"


# ------------------------------------------------------------------------------ the bounds against brute force
def _random_region(rng):
    """A star polygon, sometimes with a hole, sometimes two bodies (mm, ≈ 10–30 µm across: small enough for a
    brute-force grid at the sampling step)."""
    def star(cx, cy, r, n):
        a = np.sort(rng.uniform(0, 2 * math.pi, n))
        rr = r * rng.uniform(0.5, 1.0, n)
        return Polygon(np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a)])).buffer(0)
    g = star(0, 0, 0.015, int(rng.integers(5, 30)))
    if rng.random() < 0.5:
        g = g.difference(star(0, 0, 0.003, 8))
    if rng.random() < 0.4:
        g = g.union(star(0.025, 0.005, 0.008, 12))
    return g


def _dense_max(spot, B, h):
    pts = shapely.get_coordinates(shapely.segmentize(spot.boundary, h / 4))
    x0, y0, x1, y1 = spot.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, h / 2), np.arange(y0, y1, h / 2))
    g = np.column_stack([xs.ravel(), ys.ravel()])
    g = g[shapely.contains_xy(spot, g[:, 0], g[:, 1])]
    return float(shapely.distance(shapely.points(np.vstack([pts, g])), B).max())


@pytest.mark.slow                                     # ≈ 30 s per preset (ours): the dense brute-force grid
@pytest.mark.parametrize("preset", PRESETS)
def test_the_region_distance_and_its_bounds_against_brute_force(preset):
    cfg, dz = _cfg(preset)
    L = dz / cfg.tanc
    h = L / S.DENSIFY_DIVISOR
    rng = np.random.default_rng(20261201)
    for _ in range(12):
        B = _random_region(rng)
        dist = S._dist_to(B, zero_inside=True)
        # the distance: shapely's point-to-polygon distance (0 inside)
        xy = rng.uniform(-0.025, 0.04, (2000, 2))
        assert np.allclose(dist(xy), shapely.distance(shapely.points(xy), B), rtol=0, atol=1e-12)
        # _seg_bound: an upper bound on short pieces
        a0 = rng.uniform(-0.025, 0.04, (300, 2))
        pts = np.stack([a0, a0 + rng.uniform(-0.001, 0.001, (300, 2))], axis=1).reshape(-1, 2)
        ends = np.column_stack([np.arange(0, 600, 2), np.arange(1, 600, 2)])
        t = np.linspace(0.0, 1.0, 11)[:, None]
        ub = S._seg_bound(dist, pts, ends, t)
        a, b = pts[ends[:, 0]], pts[ends[:, 1]]
        true = dist((a[:, None, :] + (b - a)[:, None, :] * t[None]).reshape(-1, 2))
        assert np.all(ub >= true - 1e-15)
        # _pruned_dist: the same maximum as measuring every sample
        line = shapely.segmentize(shapely.LineString(rng.uniform(-0.025, 0.04, (6, 2))), 2e-4)
        lp = shapely.get_coordinates(line)
        assert float(S._pruned_dist(dist, lp, 0.0).max()) == float(dist(lp).max())
        # a spot (another random region, cut by B grown a little: partly inside B, partly outside)
        spot = _random_region(rng)
        spot = shapely.affinity.translate(spot, *rng.uniform(-0.01, 0.01, 2)).difference(B.buffer(-0.001))
        spot = max(shapely.get_parts(spot), key=lambda g: g.area) if not spot.is_empty else spot
        if spot.is_empty or spot.area < 1e-8:
            continue
        for lim in (L, 3 * L, 5 * L):
            reach, _ = S._protrusion(spot, dist, h, lim)
            ref = _dense_max(spot, B, h)
            # never above the dense maximum (beyond its own sampling error, < h); the decision against `lim` the
            # dense maximum's wherever that is more than 6 h from `lim` (the coarse slack is 5 h)
            assert reach <= ref + h, (reach, ref, h)
            if abs(ref - lim) > 6 * h:
                assert (reach > lim) == (ref > lim), (reach, ref, lim, h)
            for j in (2, 3, 4):
                if S._run_fails_anyway(spot, dist, h, j * dz, cfg.profile):
                    assert cfg.profile.below_critical(math.degrees(math.atan2(j * dz, reach)) + 1e-9)
