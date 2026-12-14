"""A plan that reopens as itself; a design's STL that closes; no print-time estimate nobody reads.

* The plan keeps the precision grids its slice used (`candidates._wkb_table` "grid", `_grid_tree` / `_with_grid`):
  a part of a section put on `pins.SNAP_MM`'s grid keeps that grid inside a floating MultiPolygon, every overlay the
  slicer makes on it snaps to it, and WKB holds none of it (QA's held_and_hooked at 300-NMC / 225: its Jointed plan
  reopened as another build, paths 1352 → 1384).  Read back bit for bit, grids and all; a plan whose
  geometry carries no grid is written as before (no "grid" key).
* The mesh drops a hole that its own hairline closing sealed when `clean_section`'s rule calls it noise
  (`stack.mesh_section`): chain3's loose parts at 300 µm wrote one-layer voids that way.
* `optimize()` and the CLI's `review` make no print-time estimate their notes never read (`slicepair`).
SYNTHETIC geometry only; every number is ours.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from ajslice.model import ProcessProfile

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v170_x"


def _prof() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _stack(secs, name="wpx", meta=None):
    from ajslice.optimize.contracts import SectionStack
    return SectionStack(sections=list(secs), z_mm=[0.001 + 0.002 * k for k in range(len(secs))],
                        layer_height_mm=0.002, name=name, meta=dict(meta or {}))


def _round_trip(st, prof):
    from ajslice.optimize.candidates import design_plan_doc, design_plan_stack
    doc = json.loads(json.dumps(design_plan_doc(st, prof), default=str))
    return doc, design_plan_stack(doc)[0]


# --------------------------------------------------------------------------- #
# 1. the plan
# --------------------------------------------------------------------------- #
def test_plan_reads_back_every_grid_bit_for_bit():
    """Sections and kept-open spaces with a grid on the whole, on one part of a floating MultiPolygon, on none: read
    back with the same WKB and the same grids (`_grid_tree`) on every layer."""
    from ajslice.optimize.candidates import _grid_tree
    from ajslice.optimize.pins import SNAP_MM
    a = shapely.set_precision(Point(0.2, 0.2).buffer(0.08), SNAP_MM)
    b = Point(0.5, 0.2).buffer(0.08)
    mixed = MultiPolygon([a, b])                       # a floating collection, its first part gridded
    assert float(shapely.get_precision(mixed)) == 0.0 and _grid_tree(mixed) == [0.0, [SNAP_MM, None]]
    whole = shapely.union_all([a, shapely.set_precision(b, SNAP_MM)])
    secs = [a, mixed, whole, b, None, mixed]
    st = _stack(secs, meta={"keep_open": [None, a, None, mixed, None, None]})
    doc, st2 = _round_trip(st, _prof())
    assert "grid" in doc["sections"] and "grid" in doc["keep_open"]
    for g, h in zip(secs, st2.sections):
        if g is None:
            assert h is None
            continue
        assert bytes(shapely.to_wkb(h)) == bytes(shapely.to_wkb(g))
        assert _grid_tree(h) == _grid_tree(g)
    for g, h in zip(st.meta["keep_open"], st2.meta["keep_open"]):
        assert (g is None and h is None) or (bytes(shapely.to_wkb(h)) == bytes(shapely.to_wkb(g))
                                             and _grid_tree(h) == _grid_tree(g))


def test_plan_without_a_grid_is_written_as_before():
    """No geometry carries a grid → the table is {"wkb", "layer"} exactly as before (the same plan text)."""
    from ajslice.optimize.candidates import _wkb_table
    secs = [box(0, 0, 0.1, 0.1), None, box(0, 0, 0.1, 0.1), Point(0.3, 0.3).buffer(0.05)]
    t = _wkb_table(secs)
    assert sorted(t) == ["layer", "wkb"] and t["layer"] == [0, -1, 0, 1]
    doc, st2 = _round_trip(_stack(secs), _prof())
    assert "grid" not in doc["sections"]
    assert all(float(shapely.get_precision(s)) == 0.0 for s in st2.sections if s is not None)


def test_same_wkb_other_grid_is_another_entry():
    """Two layers with the same coordinates, one gridded and one not, are two entries of the table (not one)."""
    from ajslice.optimize.candidates import _wkb_table, _wkb_untable
    from ajslice.optimize.pins import SNAP_MM
    p = box(0.0, 0.0, 0.1, 0.1)
    g = shapely.set_precision(p, SNAP_MM, mode="pointwise")       # (its corners are on the grid)
    assert bytes(shapely.to_wkb(g)) == bytes(shapely.to_wkb(p))
    t = json.loads(json.dumps(_wkb_table([p, g, p])))
    assert t["layer"] == [0, 1, 0] and t["grid"] == [None, SNAP_MM]
    back = _wkb_untable(t)
    assert [float(shapely.get_precision(x)) for x in back] == [0.0, SNAP_MM, 0.0]


@pytest.mark.nightly
def test_held_and_hooked_jointed_plan_reopens_as_its_build():
    """QA's held_and_hooked at 300-NMC / 225 µm: its *Jointed · 1 pin, 1 separate* plan as writes it (41 of 62
    layers hold parts on the 0.1 µm grid) reopens as the build it records (1352 paths); the same plan with its grids
    dropped — what the plan held before — reopens as another build (1384 paths, ours): the fixture is the case."""
    from ajslice.optimize.candidates import reopen_design_plan
    doc = json.loads(gzip.decompress((FIX / "SYNTH_x_held_and_hooked_nmc225_jointed_plan.json.gz").read_bytes()))
    de = doc["design"]
    assert de["build"]["paths"] == 1352 and "grid" in de["sections"]
    # 2026-12-13 (1.9): the plan was written before 1.9, whose SHORT warning (a short one-trace stroke on many layers
    # builds up as a cone; on by default) adds 3 SHORT flags and one WARN layer, 9 not 8: the pin is the recorded
    # build plus those.  With that check off the plan still reopens as the build it records, flag for flag.
    assert de["build"]["warn_layers"] == 8 and "warn:SHORT" not in de["build"]["flags"]
    pin = {**de["build"], "warn_layers": 9, "flags": {**de["build"]["flags"], "warn:SHORT": 3}}
    _res, got = reopen_design_plan(json.loads(json.dumps(de)))
    assert got == pin
    quiet = json.loads(json.dumps(de))
    quiet["profile"]["short_stroke_check"] = False
    _res, got_quiet = reopen_design_plan(quiet)
    assert got_quiet == de["build"]
    bare = json.loads(json.dumps(de))
    bare["sections"].pop("grid")
    _res, got2 = reopen_design_plan(bare)
    assert got2["paths"] != de["build"]["paths"], got2


# --------------------------------------------------------------------------- #
# 2. the STL
# --------------------------------------------------------------------------- #
def _notched(k_notch: int, n: int, notch_um: tuple, slit_nm: float, hole_um=None):
    """n layers of a 100 µm square; on layer `k_notch` a notch of notch_um (w, h) µm whose only way out is a slit
    `slit_nm` wide through the wall; `hole_um`: also a closed square hole that size on that layer (a design hole)."""
    sq = box(0.0, 0.0, 0.1, 0.1)
    w, h = notch_um[0] / 1000.0, notch_um[1] / 1000.0
    s = slit_nm / 1e6
    notch = box(0.05 - w / 2, 0.09 - h, 0.05 + w / 2, 0.09)
    slit = box(0.05 - s / 2, 0.09 - 1e-6, 0.05 + s / 2, 0.1 + 1e-3)
    layer = sq.difference(notch.union(slit))
    if hole_um is not None:
        a = hole_um / 1000.0
        layer = layer.difference(box(0.03, 0.03, 0.03 + a, 0.03 + a))
    return [layer if k == k_notch else sq for k in range(n)]


def _shells(secs):
    from ajslice.optimize import stack as S
    m = S.stack_to_mesh(_stack(secs), per_body=True, profile=_prof())
    sh = S.mesh_shells(m)
    return [s["kind"] for s in sh["shells"]], all(s["closed"] for s in sh["shells"]), m


def test_a_notch_the_hairline_closing_seals_is_no_void():
    """A 4.4 × 1.9 µm notch open to the outside through a 20 nm slit (chain3's loose parts at 300 µm, layer 3): the
    mesh's hairline closing (50 nm) seals it, and the hole it would leave is noise by `clean_section`'s rule (a
    5.5 µm disc does not fit) — the STL is one closed shell, no one-layer void."""
    kinds, closed, m = _shells(_notched(2, 5, (4.4, 1.9), 20.0))
    assert closed and kinds == ["body"], kinds
    assert m.metadata["mesh_report"].get("sealed_holes") == 1


def test_chain3_loose_parts_mesh_is_three_shells():
    """Layers 2–4 of chain3's *Jointed · 3 loose parts* design at preset 300 / 300 µm (its STL had 11 shells for 3
    rings: 8 one-layer voids on layer 3, ours): the stack's layer 3 holds notches open through slits under 50 nm; the
    mesh no longer seals them into voids — three bodies, three closed shells."""
    from ajslice.optimize import stack as S
    from ajslice.optimize.candidates import design_plan_stack
    doc = json.loads(gzip.decompress((FIX / "SYNTH_x_chain3_loose_layers2-4.json.gz").read_bytes()))
    st, prof = design_plan_stack(doc["design"])
    m = S.stack_to_mesh(st, per_body=True, profile=prof)
    sh = S.mesh_shells(m)
    assert [s["kind"] for s in sh["shells"]] == ["body"] * 3 and all(s["closed"] for s in sh["shells"])
    assert m.metadata["mesh_report"].get("sealed_holes", 0) >= 1


# 2026-11-23, Tartnik 1.7a row E (18 of 86 design STLs held cavity shells the print does not have;
# The go on the 1.7a list, 2026-11-20): with the profile the mesh writer now fills a closed cavity the slicer prints
# over (every slice narrower than the min trace, 30 µm here).  The 8 µm hole of the 1.7.0 test is such a cavity: it is
# filled, and counted as filled, not as noise.  What the 1.7.0 test protected — the noise rule (`clean_section`'s
# 5.5 µm disc) removes no design hole — is asserted on holes the print keeps (40 µm).  The 8 µm notch sealed by the
# mesh's hairline closing stays a void as at 1.7.0 (it is a notch of the design's section, not a hole of it).
def test_a_design_hole_and_a_sealed_large_notch_stay():
    """A closed 40 µm hole of the design stays a void, and so does a sealed 40 µm notch (neither is noise, neither is
    printed over); an 8 µm closed hole is not noise either (a 5.5 µm disc fits: `clean_section`'s rule, unchanged)
    but the slicer prints over it, so the STL has it filled (row E); a sealed 8 µm notch stays; a notch open wider
    than the hairline is not touched."""
    kinds, closed, m = _shells(_notched(2, 5, (4.4, 1.9), 20.0, hole_um=40.0))
    assert closed and sorted(kinds) == ["body", "void"], kinds
    assert not m.metadata["mesh_report"].get("subtrace_voids_filled")
    kinds, closed, m = _shells(_notched(2, 5, (40.0, 40.0), 20.0))
    assert closed and sorted(kinds) == ["body", "void"], kinds
    assert not m.metadata["mesh_report"].get("subtrace_voids_filled")
    kinds, closed, m = _shells(_notched(2, 5, (4.4, 1.9), 20.0, hole_um=8.0))
    assert closed and kinds == ["body"], kinds
    assert m.metadata["mesh_report"].get("subtrace_voids_filled") == 1
    kinds, closed, _m = _shells(_notched(2, 5, (8.0, 8.0), 20.0))        # (1.7.0's assertion, unchanged: the notch is
    assert closed and sorted(kinds) == ["body", "void"], kinds            # no hole of the layer's design, row E leaves it)
    kinds, closed, m = _shells(_notched(2, 5, (4.4, 1.9), 200.0))
    assert closed and kinds == ["body"], kinds
    assert not m.metadata["mesh_report"].get("sealed_holes")


# 2026-11-17: strict xfail removed — envelope.label_bodies now pairs the parts of two layers of one run by where
# they lie (brief, "the test passes without its xfail marker"); the assertions are unchanged.
def test_hooked_separate_parts_mesh_is_closed():
    """The first three layers of QA's hooked model's *Separate parts* design at preset 300 / 220 µm (the run that
    wrote no STL, `fixtures/synthetic_v170_j5/SYNTH_j5_hooked.stl`): meshed per body, every shell is closed and the
    three bodies are three shells."""
    from ajslice.optimize import stack as S
    from ajslice.optimize.candidates import design_plan_stack
    st, prof = design_plan_stack(json.loads((FIX / "SYNTH_x_j5_hooked_sep_layers0-2.json").read_text())["design"])
    m = S.stack_to_mesh(st, per_body=True, profile=prof)
    sh = S.mesh_shells(m)
    assert all(s["closed"] for s in sh["shells"]) and len(sh["shells"]) == 3, len(sh["shells"])


def test_mesh_section_leaves_a_section_without_sealed_holes_as_regularize_makes_it():
    from ajslice.optimize import stack as S
    lim = S.noise_limits(None, _prof())
    for g in (box(0, 0, 0.1, 0.1), box(0, 0, 0.1, 0.1).difference(box(0.03, 0.03, 0.04, 0.04)),
              MultiPolygon([box(0, 0, 0.1, 0.1), box(0.2, 0, 0.3, 0.1)])):
        a = S.mesh_section(g, lim)
        b = S.regularize_section(S.clean_section(g, lim))
        assert bytes(shapely.to_wkb(a)) == bytes(shapely.to_wkb(b))


# --------------------------------------------------------------------------- #
# 3. no print-time estimate nobody reads
# --------------------------------------------------------------------------- #
def test_optimize_and_review_run_without_the_notes_print_time(monkeypatch):
    """Every slice inside `optimize()` and the CLI's `review` is made with `pipeline.NOTES_SKIP_PRINT_TIME` set (the
    notes' estimate skipped); outside, the flag is as before (off)."""
    import ajslice.pipeline as PL
    from ajslice.optimize import candidates as C
    seen = []

    def fake(*a, **k):
        seen.append(PL.NOTES_SKIP_PRINT_TIME.get())
        raise RuntimeError("stop")
    monkeypatch.setattr(C, "_optimize", fake)
    with pytest.raises(RuntimeError):
        C.optimize(None, _prof(), intent="preserve")
    assert seen == [True] and PL.NOTES_SKIP_PRINT_TIME.get() is False

    import ajslice.cli as CLI
    seen.clear()

    def fake_sliced(*a, **k):
        seen.append(PL.NOTES_SKIP_PRINT_TIME.get())
        raise RuntimeError("stop")
    monkeypatch.setattr(CLI, "_sliced", fake_sliced)
    monkeypatch.setattr(CLI, "_check_mesh_file", lambda p: None)
    assert CLI.main(["review", "nothing.stl"]) != 0          # (the CLI says the error and returns its code)
    assert seen == [True] and PL.NOTES_SKIP_PRINT_TIME.get() is False
