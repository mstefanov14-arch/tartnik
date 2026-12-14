"""v1.6.0 fix round (2026-11-12): what the blind QA (docs/QA_v1.6_wave2.md) and the UI review
(docs/qa/UI_REVIEW_v1.6.md) found on 1.6.0-rc1, pinned.  SYNTHETIC fixtures only (fixtures/synthetic_v160)."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

from pathlib import Path

import pytest

from ajslice.model import ProcessProfile

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "synthetic_v160"


def _p300() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def test_an_optimized_designs_stl_reopens_without_the_mesh_overhang_fail(tmp_path):
    """(An optimized design's STL reopens without a FAIL): the frustum leaning out at 40° as a stack of
    layers (as the optimizer writes a design) — its flat steps between layers face down at 0°.  Without the design
    header the mesh check reads them as overhangs; with it they are judged on their layers (SUPPORT), as the optimizer
    judged the design, and the slice says so."""
    import trimesh
    from ajslice.model import Severity
    from ajslice.optimize.stack import design_header, stack_from_mesh, stack_to_mesh, stl_bytes
    from ajslice.pipeline import slice_stl
    p = _p300()
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_v160_frustum_out40.stl")), p, target_height_mm=0.1,
                         name="SYNTH_stair")
    mesh = stack_to_mesh(st)
    plain, design = tmp_path / "plain.stl", tmp_path / "design.stl"
    plain.write_bytes(stl_bytes(mesh, ""))
    design.write_bytes(stl_bytes(mesh, design_header("SYNTH_stair_opt1")))
    a, b = slice_stl(plain, p, scale=1.0), slice_stl(design, p, scale=1.0)
    oh_a = [f for f in a.plan.flags if f.code == "OVERHANG" and f.severity == Severity.FAIL]
    oh_b = [f for f in b.plan.flags if f.code == "OVERHANG" and f.severity == Severity.FAIL]
    assert oh_a, "the plain staircase reads as a mesh overhang (the check this route leaves out for a design)"
    assert not oh_b and b.overhang.fraction_below == 0.0
    assert any("flat steps between layers are judged on their layers as printed" in n for n in b.notes), b.notes
    # the layers' own checks are the same; only the mesh check's amber (its treads as overhangs) is gone, as in the
    # optimizer's slice of the design (the blind QA: WARN layers 0–25 in the design, 26–73 reopened plainly)
    ca, cb = a.layer_status_counts(), b.layer_status_counts()
    assert ca.get("fail", 0) == cb.get("fail", 0) == 0 and cb.get("warn", 0) <= ca.get("warn", 0)
    assert cb.get("warn", 0) == 0, cb


def test_the_strut_family_has_one_name():
    """UI-10: "Angled struts" family vs "Upright struts" card vs "Angled struts — … upright struts" row."""
    from ajslice.gui.optimizer import OP_LABELS
    from ajslice.optimize import strut_support as SS
    from ajslice.optimize.candidates import STRUT_CHAIN
    assert STRUT_CHAIN == SS.CHAIN_NAME == OP_LABELS["strut_support"] == "Struts under the roof"


def test_a_gap_of_exactly_the_clearance_is_clear():
    """"edge gap 60 µm < 60 µm" — two Ø30 pillars 115 µm apart print 55 µm wide (M1), 60 µm apart: clear."""
    from ajslice.rules.constraints import CLEARANCE_TOL_MM
    assert 0 < CLEARANCE_TOL_MM <= 1e-5
    gap = 0.115 - 2 * 0.0275
    assert not (gap < 0.060 - CLEARANCE_TOL_MM)


def test_the_axis_keeps_its_sign_when_no_side_faces_down():
    """Two different turns both read "turned 46.6° about X"."""
    import numpy as np
    from ajslice import orient as O
    a = O.Pose((0.0, float(np.sin(np.radians(46.6))), -float(np.cos(np.radians(46.6)))))
    b = O.Pose((0.0, -float(np.sin(np.radians(46.6))), -float(np.cos(np.radians(46.6)))))
    assert a.text() != b.text(), (a.text(), b.text())
    assert O.Pose((0, 1, 0)).text() == "turned 90° about X (+Y side down)"       # a side down: as before


def test_a_measured_value_stays_measured_when_confirmed():
    """UI-02: *These are my values* on 300-NMC kept the values but made them "unmeasured" (the .lsp header, the badge,
    the what-if line)."""
    from ajslice.lisp.emit import _measured
    from ajslice.ui import _helpers as H
    p = ProcessProfile.from_nozzle("300-NMC", layer_height_um=3.59, critical_angle_deg=69.1)
    assert p.is_measured("layer_height_um") and p.is_measured("critical_angle_deg")
    assert _measured(p, "layer_height_um") and _measured(p, "critical_angle_deg")
    assert H.field_provenance(p, "critical_angle_deg")[0] == "preset"
    q = ProcessProfile.from_nozzle("300-NMC", critical_angle_deg=65.0)
    assert not q.is_measured("critical_angle_deg") and q.is_measured("layer_height_um")
    assert not ProcessProfile.from_nozzle(300).is_measured("layer_height_um")


def test_a_share_under_one_percent_is_never_rich_text():
    """UI-32: "<1 %" read as a tag on the cards: "Prints outside" and nothing after it."""
    from ajslice.gui.optimizer import _pct0
    assert _pct0(0.001) == "under 1 %" and "<" not in _pct0(0.001) and _pct0(0.12) == "12 %"


def test_a_tiny_removed_volume_is_nothing_removed():
    """UI-14: "Material ×1.43 · 1.44e-08 mm³ removed" — float noise under one drop."""
    from types import SimpleNamespace as NS
    from ajslice.gui.optimizer import material_text
    assert material_text(NS(volume_ratio=1.43, removed_mm3=1.44e-8, added_mm3=0.001)) == "Material ×1.43 · nothing removed"
    assert material_text(NS(volume_ratio=1.2, removed_mm3=2.5e-6, added_mm3=0.001)) == "Material ×1.20 · 2,500 µm³ removed"


def test_an_operator_that_meets_a_design_another_chain_gave_it_reuses_that_result():
    """The 1.5-regression gate (sand-dune pot, 500 µm): when the operators before it change nothing, the hollow support
    of "keeps the look" meets the design "Hollow support only" gave it — reused, not computed again; and the cache keeps
    that result for the chains still to come."""
    import trimesh
    from ajslice.optimize import candidates as C
    from ajslice.optimize.stack import stack_from_mesh
    from ajslice.optimize.contracts import OpReport
    p = _p300()
    st = stack_from_mesh(trimesh.load(str(SYN / "SYNTH_v160_frustum_out40.stl")), p, target_height_mm=0.04,
                         name="SYNTH_reuse")
    calls = {"noop": 0, "grow": 0}

    def noop(s, profile, **kw):
        calls["noop"] += 1
        return s, OpReport(op="noop", params={}, summary="nothing to change")

    def grow(s, profile, **kw):
        calls["grow"] += 1
        import copy
        new = copy.copy(s)
        new.sections = [x.buffer(0.001) if x is not None else x for x in s.sections]
        return new, OpReport(op="grow", params=dict(kw.get("mode") and {"mode": kw["mode"]} or {}), summary="grew")

    ops = {"noop": noop, "grow": grow}
    first = [("grow", {"mode": "shell"})]
    second = [("noop", {}), ("grow", {"mode": "shell"})]
    third = [("noop", {}), ("grow", {"mode": "solid"})]
    cache: dict = {}
    can = C._Cancel(None)
    a, ra, _ = C._run_chain(st, p, "preserve", first, ops, can, cache)
    C._prune_cache(cache, [second, third])
    assert C._prefix_key(first, 1) in cache, "the result the next chain can meet is kept"
    b, rb, _ = C._run_chain(st, p, "preserve", second, ops, can, cache)
    assert calls == {"noop": 1, "grow": 1}, calls
    assert b is a and [r.op for r in rb] == ["grow"]
    C._run_chain(st, p, "preserve", third, ops, can, cache)
    assert calls == {"noop": 1, "grow": 2}, "another option is computed"


def test_the_element_redesigns_own_design_starts_no_run_budget():
    """The 1.5-regression gate (Benchy, 470 µm, the 1.5 route): the element redesign's own design no longer holds the
    run's aim — its time is left out, and the chains with a support after it are tried as when it did not print."""
    import inspect
    import re
    from ajslice.optimize import candidates as C
    src = inspect.getsource(C._optimize)
    # 2026-11-30 (1.8, package D1): the run's aim also leaves out the hand-over of scored designs (`t_hand`, 0 when no
    # caller takes them); the element redesign's own time is left out as before
    # 2026-12-13 (1.9): the run's aim also leaves out the time of the designs that close an element, scored aside and
    # offered only when no design that keeps every element prints (`t_lossy`); the element redesign's own time is
    # left out as before
    assert "any(id(c) not in alone_ids for c in out)" in src and \
        re.search(r"- t_new\[0\] - t_alone\[0\] - t_hand\[0\] - t_lossy\[0\]\s*> TIME_BUDGET_S", src)
    from ajslice.optimize.envelope import gusset_seconds
    assert gusset_seconds() >= 0.0
