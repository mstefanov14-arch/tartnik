"""Shared, cached optimizer runs for the optimizer-side tests (Tartnik 1.7), and the tests of that sharing.

the decisions of 2026-11-12 19:30 (`docs/v1.7/INPUTS_NEEDED_NOW.md` Part 0, "The defaults are all fine"):
*: a test of optimizer *logic* uses a cut-down run (one operator, one candidate, about 50 layers); each behaviour
  keeps one full-size twin in `nightly`.
*: assertions on seconds become assertions on counts of work; seconds are reported.
*: a shared cached run; a blind file keeps its own mesh builder and its own assertions.

`app_run(...)` is `optimize()` as the app's sheet calls it (max width 8 mm) through `cachekit.cached_optimize`: a run
made with the same mesh, profile and options in another file (or an earlier process on the same code) is read back
instead of computed.  Two models were optimized with the same mesh, profile and options in several files at 1.6.0 and
differ only in the label the file gave the run (`name=`): the cabin (`blind/test_v11_notes.py`,
`blind/test_v11_fixround.py`, `test_v11_f1.py`; 3 runs, about 506 s at 300-LFP, `docs/qa/TIMINGS_v1.6.0.md` §4) and,
since 1.7, `SYNTH_pin_hinge` (`blind/test_v11_notes.py`, `blind/test_v11_fixround.py`).  Those files now give the
run one shared label, `SHARED_NAMES` (the name labels the design and its plan, nothing else — tested below), so they
share one stored result.  A run with a numeric time budget (`chain_budget_s=0.5`) is never cached: its result depends
on the machine's speed.  `AJSLICE_TEST_CACHE=off` computes every run fresh.  Every mesh here is SYNTHETIC.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import numbers
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")
pytest.importorskip("manifold3d")

import trimesh  # noqa: E402

from ajslice.tests import cachekit as K  # noqa: E402

OPT_SYN = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic"
MAX_WIDTH_MM = 8.0
#: the label every file gives a run it shares: file key → shared name
SHARED_NAMES = {"QA_cabin": "SYNTH_cabin", "QA2_cabin": "SYNTH_cabin", "F1_cabin": "SYNTH_cabin",
                "QA_pin_hinge": "SYNTH_pin_hinge", "QA2_pin_hinge": "SYNTH_pin_hinge"}


def shared_name(key: str) -> str:
    return SHARED_NAMES.get(key, key)


def cacheable(options: dict) -> bool:
    """False for a run whose result depends on the machine's speed (a numeric chain time budget)."""
    b = options.get("chain_budget_s", None)
    return not (isinstance(b, numbers.Number) and not isinstance(b, bool))


def app_run(mesh, profile, *, intent: str, height_mm: float, name: str, **kw):
    """`optimize(mesh, profile, intent=…, target_height_mm=height_mm, max_width_mm=8.0, name=name, **kw)` through the
    test cache, or computed fresh when `cacheable(kw)` is False."""
    opts = dict(intent=intent, target_height_mm=height_mm, max_width_mm=MAX_WIDTH_MM, name=name, **kw)
    if cacheable(kw):
        return K.cached_optimize(mesh, profile, **opts)
    from ajslice.optimize.candidates import optimize
    return optimize(mesh, profile, **opts)


def cached_or_fresh(mesh, profile, cached: bool, **options):
    """`optimize(mesh, profile, **options)` through the test cache when `cached`, else computed in this process (the
    nightly twins that assert the result's profile IS the object passed in)."""
    if cached:
        return K.cached_optimize(mesh, profile, **options)
    from ajslice.optimize.candidates import optimize
    return optimize(mesh, profile, **options)


# --------------------------------------------------------------------------- the sharing itself
def _cabin_builders():
    from ajslice.tests import test_v11_f1 as f1
    from ajslice.tests.blind import test_v11_fixround as fx
    from ajslice.tests.blind import test_v11_notes as nt
    return {"notes": nt, "fixround": fx, "f1": f1}


def test_the_three_cabins_are_one_mesh_and_two_of_three_profiles_agree():
    """The three files build byte for byte the same cabin (each with its own builder); at 300-LFP all three
    profiles are equal, at 300 the header profile of the two blind files differs from `test_v11_f1.app_profile()` only in
    `user_supplied` — so the 300 run is shared by two files, the 300-LFP run by three."""
    mods = _cabin_builders()
    ids = {n: K._source_id(m.synth_cabin()[0]) for n, m in mods.items()}
    assert len({i["mesh"] for i in ids.values()}) == 1, ids
    assert {m.synth_cabin()[1] for m in mods.values()} == {0.340}
    canon = {n: {k: K._canon(f()) for k, f in m.PROFILES.items()} for n, m in mods.items()}
    assert canon["notes"] == canon["fixround"]
    assert canon["f1"]["300-LFP@55"] == canon["notes"]["300-LFP@55"]
    assert canon["f1"]["300@40"] != canon["notes"]["300@40"]


def test_the_files_runs_share_one_stored_result(monkeypatch, tmp_path):
    """Each file's own `run(...)` of the cabin at 300-LFP / preserve and of the pin hinge goes through one cache key:
    the first is computed, the others are read back (the optimizer stubbed: this checks the keys, not a result)."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize import candidates as C
    from ajslice.tests.blind import test_v11_fixround as fx
    from ajslice.tests.blind import test_v11_notes as nt
    calls = []

    def fake(source, profile, **kw):
        calls.append(kw["name"])
        return ["one stored result"]
    monkeypatch.setattr(C, "optimize", fake)
    monkeypatch.setattr(C, "_source_stack", lambda *a, **k: ("orig", None, None))
    monkeypatch.setenv("AJSLICE_TEST_CACHE", str(tmp_path / "cache"))
    mods = _cabin_builders()
    for m in mods.values():
        monkeypatch.setattr(m, "_RUNS", {})
    K.STATS.clear()
    for key, m in (("QA_cabin", mods["notes"]), ("QA2_cabin", mods["fixround"]), ("F1_cabin", mods["f1"])):
        mesh, h = m.synth_cabin()
        _p, orig, cands = m.run(key, mesh, "300-LFP@55", "preserve", h)
        assert cands == ["one stored result"] and orig == "orig"
    assert calls == ["SYNTH_cabin"] and K.STATS == {"optimize:miss": 1, "optimize:hit": 2}, (calls, K.STATS)
    K.STATS.clear()
    hinge = load_mesh(OPT_SYN / "SYNTH_pin_hinge.stl")
    for prof_key in ("300@40", "300-LFP@55"):
        nt.run("QA_pin_hinge", hinge, prof_key, "preserve", 0.5)
        fx.run("QA2_pin_hinge", hinge, prof_key, "preserve", 0.5)
    assert K.STATS == {"optimize:miss": 2, "optimize:hit": 2}, K.STATS
    K.STATS.clear()
    fx._pair(chain_budget_s=0.5)                                   # a time-budgeted run: always computed
    assert K.STATS == {} and calls[-1] == "SYNTH_pin_hinge"


def test_the_name_labels_the_run_and_nothing_else(prof_app):
    """What the shared label relies on: two runs that differ only in `name` give the same designs — names, ops,
    metrics, per-layer fingerprint — and only the plan's and the stack's name differ (a cut-down run)."""
    from ajslice.optimize.candidates import optimize
    mesh = trimesh.load(str(OPT_SYN / "SYNTH_mushroom.stl"))
    kw = dict(intent="preserve", target_height_mm=0.1, operators=("widen_below",), max_candidates=1)
    a = optimize(mesh, prof_app, name="QA_mushroom", **kw)
    b = optimize(mesh, prof_app, name="SYNTH_mushroom", **kw)
    assert len(a) == len(b) >= 1
    assert a.notes == b.notes and a.why == b.why and a.outcome == b.outcome
    for ca, cb in zip(a, b):
        assert ca.name == cb.name and [o.op for o in ca.ops] == [o.op for o in cb.ops]
        assert ca.metrics.fail_layers == cb.metrics.fail_layers
        assert ca.metrics.volume_iou == cb.metrics.volume_iou
        assert K.fingerprint(ca.result) == K.fingerprint(cb.result)
        assert all(np.array_equal(np.asarray(pa.exterior.coords), np.asarray(pb.exterior.coords))
                   for sa, sb in zip(ca.stack.sections, cb.stack.sections)
                   for pa, pb in zip(getattr(sa, "geoms", [sa]), getattr(sb, "geoms", [sb]))
                   if sa is not None and sb is not None and not sa.is_empty and not sb.is_empty)
        assert ca.stack.name != cb.stack.name


def test_a_time_budgeted_run_is_never_cached():
    assert not cacheable({"chain_budget_s": 0.5}) and not cacheable({"chain_budget_s": 600})
    assert cacheable({}) and cacheable({"chain_budget_s": None}) and cacheable({"operators": ("widen_below",)})


@pytest.fixture(scope="module")
def prof_app():
    from ajslice.model import ProcessProfile
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
