"""(1.7): an articulated model gets both of its designs — why *Solid body* passed the memory budget at 300-LFP.

The cause (measured, ours): the Solid body's two chains (`bridge.bridge_links`, `lowpoly.fuse`) took the union of up
to m consecutive layers, m being the joint gap or the clearance in layers (82 at 300-LFP: 161 µm / 2 µm; 45 at preset
300), by adding one layer at a time.  Consecutive layers of a sliced wall are the same outline with their vertices at
different places along the same edges; unioned one by one their vertices about double every 4 layers.  The window
unions are now taken from the sections at once when the one-at-a-time way floods (`lowpoly._RunUnion`, FLOOD_FACTOR).  These tests: the run union holds the outline
only (and the old way floods on the same input — the fixture is a real case); a linked two-body stack with such
layers bridges within a small memory growth at 300-LFP's window (a generous margin, stated); the run union is the
union of its sections.  And the design plan's geometry keeps the precision model its slice used (xfail: the defect
of held_and_hooked 300-NMC / 225, not in this package's files).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from ajslice.model import ProcessProfile

#: a generous bound on the bridged chain's memory growth on the small stack below (ours: a few MB measured; the
#: one-layer-at-a-time unions ran out of a 3 GB address space after 95 s on it).  A margin, not a measurement.
GROWTH_MARGIN_MB = 250.0


def _noisy(poly: np.ndarray, k: int) -> Polygon:
    """The outline `poly` with one extra vertex on every edge at a place that changes from layer to layer — what a
    mesh cut at another height gives on the same facets (collinear up to float rounding)."""
    pts = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        pts.append(a)
        f = ((k * 0.618034 + i * 0.31) % 1.0) * 0.8 + 0.1
        pts.append(a + (b - a) * f)
    return Polygon(pts)


def _round(cx: float, cy: float, r: float, n: int = 16) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def _coords(g) -> int:
    return int(shapely.get_num_coordinates(g))


def test_run_union_holds_the_outline_only():
    from ajslice.optimize.lowpoly import _RunUnion, _WindowUnion
    base = _round(0.3, 0.2, 0.1)
    secs = [_noisy(base, k) for k in range(82)]
    total = sum(_coords(s) for s in secs)
    w = _RunUnion(secs, 82)
    assert w.flooded                                   # (taken one layer at a time it floods: given up, at once)
    for a, b in ((0, 81), (10, 70), (3, 3), (40, 41)):
        g = w.union(a, b)
        assert _coords(g) <= sum(_coords(s) for s in secs[a:b + 1])
        assert g.symmetric_difference(shapely.union_all(secs[a:b + 1])).area < 1e-15
    assert _coords(w.union(0, 81)) <= total
    assert w.union(5, 4).is_empty
    # the same input taken one layer at a time (`_WindowUnion`, kept for joints.py) floods: the fixture is a real case
    old16 = _coords(_WindowUnion(secs[:16], 16).union(0, 15))
    assert old16 > 4 * _coords(shapely.union_all(secs[:16]))


def test_run_union_without_a_flood_is_the_old_one_bit_for_bit():
    """Where the layer-by-layer unions do not flood, `_RunUnion` gives `_WindowUnion`'s geometry exactly (the designs
    of every model that got its Solid body before stay the same)."""
    from ajslice.optimize.lowpoly import _RunUnion, _WindowUnion
    secs = []
    for k in range(60):
        t = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False) + 0.05 * k
        r = 0.1 + 0.002 * k
        secs.append(Polygon(np.c_[0.3 + r * np.cos(t), 0.2 + 0.5 * r * np.sin(t)]))
    new, old = _RunUnion(secs, 25), _WindowUnion(secs, 25)
    assert not new.flooded
    for a in range(0, 60, 3):
        for b in (a, a + 7, a + 24):
            b = min(b, 59)
            assert shapely.to_wkb(new.union(a, b)) == shapely.to_wkb(old.union(a, b))


def test_run_union_is_the_union_of_its_sections():
    """Every run, any window length, any start: the union of exactly its own sections (None and empty skipped)."""
    from ajslice.optimize.lowpoly import _RunUnion
    from ajslice.optimize.stack import EMPTY
    rng = np.random.default_rng(7)
    secs = []
    for k in range(37):
        if k in (4, 20):
            secs.append(None if k == 4 else EMPTY)
            continue
        cx, cy = rng.uniform(0, 1, 2)
        secs.append(Polygon(_round(cx, cy, 0.05 + 0.1 * rng.uniform(), 8)))
    w = _RunUnion(secs, 9)
    for a in range(0, 37):                             # (callers never ask before layer 0)
        for b in range(a, min(37, a + 9)):
            want = [s for s in secs[a:b + 1] if s is not None and not s.is_empty]
            got = w.union(a, b)
            if not want:
                assert got.is_empty
            else:
                assert got.symmetric_difference(shapely.union_all(want)).area < 1e-12


def _linked_stack(prof):
    """Two bodies at 2 µm layers: a round post (body 1, layers 0–59) and an arch whose roof passes over it 10 layers
    above its top (body 2: a leg beside it, layers 0–109, the roof layers 70–109) — a link through the layers
    (`bridge_links` step 3, m = the joint gap in layers).  Every layer's outline has its vertices at other places."""
    from ajslice.optimize.contracts import SectionStack
    h = float(prof.layer_height_mm)
    post = _round(0.30, 0.30, 0.06)
    leg = np.array([[0.50, 0.20], [0.60, 0.20], [0.60, 0.40], [0.50, 0.40]])
    roof = np.array([[0.20, 0.20], [0.60, 0.20], [0.60, 0.40], [0.20, 0.40]])
    secs = []
    for k in range(110):
        parts = []
        if k < 60:
            parts.append(_noisy(post, k))
        parts.append(_noisy(roof if k >= 70 else leg, k))
        secs.append(shapely.union_all(parts) if len(parts) > 1 else parts[0])
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(110)], layer_height_mm=h, name="wpm_link")


def test_bridged_chain_memory_growth_at_lfp_window():
    """The bridging at 300-LFP (window 82 layers) on a small linked stack whose layers flood when unioned one at a
    time: its resident growth stays under GROWTH_MARGIN_MB (a generous margin, ours) and the link is bridged."""
    from ajslice.optimize.bridge import bridge_links
    from ajslice.optimize.candidates import _rss_mb
    from ajslice.optimize.joints import joint_gap_mm
    prof = ProcessProfile.from_nozzle("300-LFP")
    st = _linked_stack(prof)
    g, _ = joint_gap_mm(prof, "ceramic", n_layers=st.n_layers)
    assert math.ceil(g / float(prof.layer_height_mm)) + 1 >= 80      # (the window is 300-LFP's: about 82 layers)
    r0 = _rss_mb()
    if r0 <= 0:
        pytest.skip("no resident-memory reading on this system")
    peak, done = [r0], [False]

    def watch():
        while not done[0]:
            peak[0] = max(peak[0], _rss_mb())
            time.sleep(0.02)
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        out, info = bridge_links(st, prof)
    finally:
        done[0] = True
        th.join()
    assert info["bodies_before"] == 2 and info["links"], info
    assert info["added_mm3"] > 0
    assert peak[0] - r0 < GROWTH_MARGIN_MB, f"+{peak[0] - r0:.0f} MB"


def test_plan_keeps_the_precision_its_slice_used():
    import json

    from ajslice.optimize.candidates import design_plan_doc, design_plan_stack
    from ajslice.optimize.contracts import SectionStack
    prof = ProcessProfile.from_nozzle(300, arc_diameter_um=30, layer_height_um=2, critical_angle_deg=40)
    secs = [shapely.set_precision(Polygon(_round(0.3, 0.3, 0.1)), 1e-4) for _ in range(3)]
    st = SectionStack(sections=secs, z_mm=[0.001, 0.003, 0.005], layer_height_mm=0.002, name="wpm_grid")
    st2, _ = design_plan_stack(json.loads(json.dumps(design_plan_doc(st, prof), default=str)))
    assert [float(shapely.get_precision(s)) for s in st2.sections] == [float(shapely.get_precision(s)) for s in secs]
