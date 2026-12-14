"""The AJentic track's two speed changes in 1.7 (`ajslice.slicepair`), off by default and proven equal.

(a) `pipeline.slice_sections(..., pair={})`: one pass for the with-mesh and the no-mesh slice of a stack; the call's
result is returned and the no-mesh one is in ``box["plain"]``.  (b) `slicepair.without_print_time()`: the notes of a
slice made without the print-time estimate (`SliceResult.summary(print_time=False)`).

Equal means `slicepair.differences(...) == []`: every value of the result and of its plan (layers, columns, paths,
flags, notes, stats, work counts, reports; geometry by WKB, arrays by value, dicts with their key order) but its clock
(`timings`), its lazy caches and the mesh object (by identity).  The fast tests (tier0) use hand-made boxes of a few
layers; the full sweep (`kit/slicepair_equal.py`: every synthetic fixture at 300 / 300-LFP / 300-NMC and six of them at
70°) runs in the release step (marker `release`, 1.7a), a sample of it (`SAMPLE`) nightly.  No assertion on seconds.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import copy
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from ajslice import pipeline as PL
from ajslice import slicepair as SP
from ajslice.model import ProcessProfile

P = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
KIT = Path(__file__).resolve().parents[2] / "kit" / "slicepair_equal.py"


def part(h_um=12.0):
    """A plate with a post standing past its edge (an overhang SUPPORT judges), mm, on z = 0."""
    a = trimesh.creation.box(extents=(0.24, 0.18, h_um / 2000.0))
    a.apply_translation((0, 0, h_um / 4000.0))
    b = trimesh.creation.box(extents=(0.06, 0.06, h_um / 2000.0))
    b.apply_translation((0.10, 0.0, 3 * h_um / 4000.0))
    return trimesh.util.concatenate([a, b])


def prepared(mesh=None, profile=P):
    from ajslice.optimize.stack import prepare_source, stack_from_prepared
    src = prepare_source(part() if mesh is None else mesh, profile, target_height_mm=None, scale=1.0)
    return src.mesh, stack_from_prepared(src, profile, name="SYNTH_pair")


def genuine(st, mesh, profile=P, **kw):
    return PL.slice_sections(st, profile, mesh=mesh, **kw), PL.slice_sections(st, profile, **kw)


@pytest.fixture(autouse=True)
def _stats():
    SP.clear_stats()
    yield
    SP.clear_stats()


@pytest.mark.tier0
def test_off_by_default():
    assert PL.NOTES_SKIP_PRINT_TIME.get() is False
    assert inspect.signature(PL.slice_sections).parameters["pair"].default is None
    assert inspect.signature(PL.SliceResult.summary).parameters["print_time"].default is True
    with SP.without_print_time():
        assert PL.NOTES_SKIP_PRINT_TIME.get() is True
    assert PL.NOTES_SKIP_PRINT_TIME.get() is False
    f = PL.slice_sections                              # never replaced (test_v17_t1.test_the_pipeline_is_never_patched)
    pm, st = prepared()
    PL.slice_sections(st, P, mesh=pm, pair={})
    assert PL.slice_sections is f and f.__module__ == "ajslice.pipeline" and not hasattr(f, "__wrapped__")


@pytest.mark.tier0
def test_the_comparison_sees_a_difference():
    """The negative control: one note, one stat, one layer's geometry, one flag or the mesh object changed is seen."""
    pm, st = prepared()
    a = PL.slice_sections(st, P, mesh=pm)
    assert SP.differences(a, a) == [] and SP.differences(a, PL.slice_sections(st, P, mesh=pm)) == []
    for change in ("note", "stat", "layer", "flag", "mesh", "work"):
        b = PL.slice_sections(st, P, mesh=pm)
        if change == "note":
            b.notes.append("x")
        elif change == "stat":
            b.slice_stats["kept_area_mm2"] = float(b.slice_stats["kept_area_mm2"]) + 1e-12
        elif change == "layer":
            L = b.plan.layers[1]
            L.polygons = [box(0, 0, 1e-3, 1e-3)] + list(L.polygons)[1:]
        elif change == "flag":
            b.plan.flags.pop()
        elif change == "mesh":
            b.mesh = pm.copy()
        else:
            b.work.layers_classified += 1
        assert SP.differences(a, b), change


@pytest.mark.tier0
def test_notes_without_the_print_time_estimate_are_the_same():
    pm, st = prepared()
    for mesh in (pm, None):
        a = PL.slice_sections(st, P, mesh=mesh)
        with SP.without_print_time():
            b = PL.slice_sections(st, P, mesh=mesh)
        assert a.notes == b.notes and SP.differences(a, b) == []
        assert "travel" not in b._cache                # the estimate was not computed for the notes
        assert a.summary()["print_time"] == b.summary()["print_time"]      # still there when asked for
        assert b.summary(print_time=False)["print_time"] is None


@pytest.mark.tier0
@pytest.mark.parametrize("skip", [False, True], ids=["with-print-time", "without-print-time"])
def test_one_pass_gives_both_results(skip):
    pm, st = prepared()
    gm, gp = genuine(st, pm)
    box_: dict = {}
    if skip:
        with SP.without_print_time():
            m = PL.slice_sections(st, P, mesh=pm, pair=box_)
    else:
        m = PL.slice_sections(st, P, mesh=pm, pair=box_)
    assert box_["shared"] is True and "why" not in box_
    assert m.mesh is pm and box_["plain"].mesh is None
    assert SP.differences(m, gm) == [] and SP.differences(box_["plain"], gp) == []
    assert box_["plain"].notes[0] == PL.SECTIONS_NOTE and gm.notes[:1] != [PL.SECTIONS_NOTE]
    assert [(s.k, s.severity, s.codes) for s in m.layer_status()] == [(s.k, s.severity, s.codes) for s in
                                                                       gm.layer_status()]
    assert gp.layer_status_counts().get("fail", 0) >= 1      # the post past the plate's edge: SUPPORT judged something
    assert SP.STATS["shared"] == 1


@pytest.mark.tier0
def test_the_cut_stats_and_repairs_stay_with_the_mesh_result():
    """A with-mesh slice of a stack takes the cut's open-contour counts and the repairs from ``stack.meta``; the plain
    one does not: the paired pass splits them exactly (values and key order)."""
    pm, st = prepared()
    st.meta["slice_stats"] = {"open_contours": 3, "layers_with_open_contours": 2, "first_open_plane": 1,
                              "kept_area_mm2": 99.0}                     # (kept area: not taken from the cut)
    st.meta["repairs"] = ["filled 1 hole"]
    gm, gp = genuine(st, pm)
    b: dict = {}
    m = PL.slice_sections(st, P, mesh=pm, pair=b)
    assert b["shared"] and SP.differences(m, gm) == [] and SP.differences(b["plain"], gp) == []
    assert m.slice_stats["open_contours"] == 3 and m.repairs == ["filled 1 hole"] and b["plain"].repairs == []
    assert list(m.slice_stats) == list(gm.slice_stats) and list(b["plain"].slice_stats) == list(gp.slice_stats)


@pytest.mark.tier0
@pytest.mark.parametrize("kw", [{"thin": "drop"}, {"growth": "off"}, {"order": "rows"}, {"fill": "raster"},
                                {"passes": 2, "name": "other"}, {"square_fillets": False},
                                {"edge": "inset"}],
                         ids=lambda kw: ",".join(kw))
def test_other_keywords_are_shared_too(kw):
    """The plain result is the same call without the mesh, every other keyword as given."""
    pm, st = prepared()
    gm, gp = genuine(st, pm, **kw)
    b: dict = {}
    m = PL.slice_sections(st, P, mesh=pm, pair=b, **kw)
    assert b["shared"] is True
    assert SP.differences(m, gm) == [] and SP.differences(b["plain"], gp) == []


@pytest.mark.tier0
def test_not_shared_falls_back_to_two_slices_and_says_why():
    pm, st = prepared()
    gm, gp = genuine(st, pm)
    b: dict = {}
    r = PL.slice_sections(st, P, pair=b)                               # no mesh: the call is the plain one
    assert b == {"shared": False, "why": "no mesh", "plain": r} and SP.differences(r, gp) == []
    b = {}
    r = PL.slice_sections(st, P, mesh=pm, with_mesh=True, pair=b)
    assert b["shared"] is False and b["why"] == "with_mesh"
    assert SP.differences(r, PL.slice_sections(st, P, mesh=pm, with_mesh=True)) == []
    assert SP.differences(b["plain"], PL.slice_sections(st, P, with_mesh=True)) == [] or \
        b["plain"].mesh is not None                                    # (stack_to_mesh: a new mesh object each call)
    assert SP.STATS["not_shared"] == 2 and SP.STATS["why"] == {"no mesh": 1, "with_mesh": 1}


@pytest.mark.tier0
def test_not_shared_when_a_fillet_changes_a_layer(monkeypatch):
    """A squared-off fillet changes the with-mesh layers: the two computations differ, the plain result is sliced on
    its own (and both equal the genuine ones)."""
    from ajslice.slicer import fillets as F
    pm, st = prepared()

    def fake(mesh, d, **k):
        return [F.EdgeFillet(kind="bottom", z0_mm=0.0, z1_mm=0.0025, footprint=box(-0.2, -0.2, 0.2, 0.2),
                             faces=np.zeros(0, dtype=int), width_mm=0.01, min_incl_deg=10.0)]
    monkeypatch.setattr(F, "find_edge_fillets", fake)
    gm, gp = genuine(st, pm)
    assert gm.fillets                                  # the fake changed a layer
    b: dict = {}
    m = PL.slice_sections(st, P, mesh=pm, pair=b)
    assert b["shared"] is False and b["why"] == "an edge fillet changed a layer"
    assert SP.differences(m, gm) == [] and SP.differences(b["plain"], gp) == []


@pytest.mark.tier0
def test_the_plain_result_is_its_own_object():
    """Nothing of the plain result is shared with the with-mesh one (a later change to one never reaches the other);
    the profile is the very object passed, as in a separate slice."""
    pm, st = prepared()
    b: dict = {}
    m = PL.slice_sections(st, P, mesh=pm, pair=b)
    p = b["plain"]
    assert p.plan.profile is P and m.plan.profile is P
    assert p.plan is not m.plan and p.plan.layers[0] is not m.plan.layers[0] and p.slice_stats is not m.slice_stats
    assert p.support is not m.support and p.work is not m.work
    before = SP.differences(p, PL.slice_sections(st, P))
    m.plan.layers[0].polygons = []
    m.slice_stats["kept_area_mm2"] = -1.0
    assert before == [] and SP.differences(p, PL.slice_sections(st, P)) == []


# --------------------------------------------------------------------------- the full sweep (nightly)
def _kit():
    spec = importlib.util.spec_from_file_location("slicepair_equal", KIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _keys() -> list:
    try:
        return [k for k, *_ in _kit().items()]
    except Exception:                                  # pragma: no cover - collected without the fixtures
        return []


#: the sample that stays in the nightly tier (1.7a: a sample of the
#: fixtures stays nightly, the full sweep gets a release-only marker): every fixture set, every preset and the 70°
#: angle, a refused flat sheet, an overhang frustum, a bowl, a sphere, a gear, the link pair, the three-ring chain, the
#: pin hinge, the mug and the hull.  The other units carry the `release` marker (conftest: run by
#: `kit/suite.sh release`); none is dropped.  Summed seconds of these 15 in 1.7.0's cache-off nightly: 171 s of
#: 4,396 s for the 192 units (ours; scratch/release/nightly_off).
SAMPLE = ("prim_SYNTH_flat_square_1mm@300", "prim_SYNTH_bowl30_w50_h100@300-LFP",
          "prim_SYNTH_strut_drop_L140_h100@300-NMC", "opt_SYNTH_link_pair@300-NMC", "opt_SYNTH_mushroom@300-LFP",
          "opt_SYNTH_pin_hinge@300@crit70", "opt_SYNTH_hull@300-LFP", "opt_SYNTH_block_hole@300",
          "v160_SYNTH_v160_frustum_out45@300", "v160_SYNTH_v160_chain3@300-NMC", "v160_SYNTH_v160_gear@300-LFP",
          "v160_SYNTH_v160_mug@300", "v160_SYNTH_v160_arch@300@crit70", "v160_SYNTH_v160_sphere@300-NMC",
          "v160_SYNTH_v160_plate_holes@300-NMC")


def _params() -> list:
    return [pytest.param(k, marks=() if k in SAMPLE else pytest.mark.release) for k in _keys()]


def test_the_nightly_sample_is_part_of_the_sweep():
    """Every sample key is a unit of the sweep (a renamed fixture cannot leave the sample empty), and the sweep keeps
    every unit: the sample nightly, the rest under `release`."""
    keys = _keys()
    assert keys and len(set(SAMPLE)) == len(SAMPLE) and set(SAMPLE) <= set(keys)
    ps = _params()
    assert [p.values[0] for p in ps] == keys
    rel = [p for p in ps if any(m.name == "release" for m in p.marks)]
    assert len(rel) == len(keys) - len(SAMPLE)
    assert {p.values[0] for p in ps if not p.marks} == set(SAMPLE)


@pytest.mark.nightly
@pytest.mark.parametrize("key", _params())
def test_every_synthetic_fixture_pairs_exactly(key):
    """Every synthetic fixture at 300 / 300-LFP / 300-NMC (and six at 70°): the paired results (made without the
    print-time estimate) equal the genuine with-mesh and no-mesh slices — values, statuses, notes, summaries; the
    mesh result carries the very mesh passed."""
    rec = _kit().run_unit(key)
    if rec.get("refused"):                             # a flat sheet: no stack to slice, refused like `optimize`
        assert "zero-height" in rec["refused"]
        return
    assert rec["equal"], (rec["diff_mesh"][:5], rec["diff_plain"][:5])
    if not rec["shared"]:
        assert rec["why"] in ("an edge fillet changed a layer", "the edge-fillet check failed"), rec["why"]
