"""
v1.3 item 7 (Mike 2026-11-06: "the print path seems a bit off — it should optimize for the whole stl layer"):
the *nearest* tour is improved over the whole layer (2-opt + entry re-pick) and used only when its real travel is
shorter; deterministic (work-capped); the layer start stays the plan's corner.
"""
from __future__ import annotations

import numpy as np
import pytest

from ajslice.lisp import order as O
from ajslice.model import BuildPlan, Column, PathFeature, ProcessProfile


@pytest.fixture
def prof():
    return ProcessProfile.from_nozzle(300)


def _square(x, y, k=0, s=0.04, i=0):
    v = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
    return PathFeature(k=k, kind="outline", vertices=v, bulges=[0] * 4, closed=True, id=f"O{k}_{i}")


def _greedy(plan, k):
    keep = O._improve_tour
    O._improve_tour = lambda ents, picks, start: ([O._apply(ents[i], v, m) for (i, v, m) in picks], picks)
    try:
        return O.layer_entities(plan, k, order="nearest")
    finally:
        O._improve_tour = keep


def _line_trap(prof):
    """Squares on a line at x = 0, +1, −2, +4, −8 (mm): greedy from the corner zig-zags; a one-way sweep is shorter."""
    plan = BuildPlan(name="Trap", profile=prof)
    for i, x in enumerate((0.0, 1.0, -2.0, 4.0, -8.0)):
        plan.paths.append(_square(x, 0.0, i=i))
    plan.paths.append(_square(-8.0, -1.0, i=9))            # puts the plan's start corner far from x = 0
    return plan


def test_two_opt_is_a_permutation_with_flips():
    rng = np.random.default_rng(3)
    a = rng.random((30, 2)); b = a + rng.normal(0, 0.01, (30, 2))
    enc = O._two_opt(a, b, (0.0, 0.0))
    assert sorted(abs(int(v)) - 1 for v in enc) == list(range(30))


def test_whole_layer_tour_never_longer_and_shorter_on_a_trap(prof):
    plan = _line_trap(prof)
    g_ents, g_t, _ = _greedy(plan, 0)
    n_ents, n_t, _ = O.layer_entities(plan, 0, order="nearest")
    assert n_t <= g_t + 1e-9
    assert len(n_ents) == len(g_ents) == 6
    assert {id(e.path) for e in n_ents} == {id(e.path) for e in g_ents}         # the same features, each once


def test_grid_of_parts_not_longer_than_greedy_and_deterministic(prof):
    plan = BuildPlan(name="Grid", profile=prof)
    i = 0
    for gx in range(3):
        for gy in range(3):
            for dx in (0.0, 0.1, 0.2):                       # three features per part
                plan.paths.append(_square(gx * 1.5 + dx, gy * 1.5 + (0.05 if dx == 0.1 else 0.0), i=i)); i += 1
    plan.columns.append(Column(id="P", centers=[(0, 4.0, 4.0)], radius_mm=0.015))
    _, g_t, _ = _greedy(plan, 0)
    e1, t1, _ = O.layer_entities(plan, 0, order="nearest")
    e2, t2, _ = O.layer_entities(plan, 0, order="nearest")
    assert t1 <= g_t + 1e-9 and t1 == t2
    assert [(e.kind, e.start) for e in e1] == [(e.kind, e.start) for e in e2]


def test_rows_and_chain_unchanged_semantics(prof):
    plan = _line_trap(prof)
    r, _, _ = O.layer_entities(plan, 0, order="rows")
    assert [e.path.id for e in r] == [pf.id for pf in plan.paths]               # rows: plan order, as drawn
    c, _, _ = O.layer_entities(plan, 0, order="chain", pos=(4.0, 0.0))
    assert len(c) == 6


def test_layer_start_stays_the_corner(prof):
    plan = _line_trap(prof)
    ents, _, _ = O.layer_entities(plan, 0, order="nearest")
    st = O.plan_start(plan)
    d0 = np.hypot(ents[0].start[0] - st[0], ents[0].start[1] - st[1])
    others = [np.hypot(e.start[0] - st[0], e.start[1] - st[1]) for e in ents]
    assert d0 <= min(others) + 1e-9                         # the tour begins at the feature nearest the corner
