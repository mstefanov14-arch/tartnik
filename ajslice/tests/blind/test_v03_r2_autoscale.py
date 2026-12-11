"""
Blind v0.3 — requirement 2, auto-scale.

The suggestion must be `slicer/scale.py::min_printable_scale` (smallest uniform scale at which ≥ 95 % of the
contour area survives the min trace).  I compute the expected threshold myself for a mesh I built
(`scale_case_mesh`: the answer is set by an L-shaped contour whose width is its corner inscribed circle, not its
bounding rectangle), check the tool's own min-trace filter at and just below the suggestion, apply it (stated
height and layer count), override it, and compare the CLI (`estimate`, `slice --auto-scale`) with the pipeline.
2026-11-30 (1.8.1): the comparison with the retired browser app (AppTest) was removed (D-166 item 2;
docs/v1.8/RETIRED_TESTS.md).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from . import test_v03_common as C

STL = C.SCRATCH / "r2" / "BT3_SYNTH_scale_case.stl"


@pytest.fixture(scope="module")
def case():
    m, s_star = C.scale_case_mesh()
    C.write_mesh(m, STL)
    from ajslice.io.stl import load_mesh
    return load_mesh(STL), s_star


def _tool_survive_fraction(mesh, scale: float) -> float:
    """Area fraction kept by the tool's own min-trace filter (section_polygons) at the 40 relative probe levels."""
    from ajslice.slicer.slice import section_polygons
    m = mesh.copy()
    m.apply_scale(scale)
    zz = float(m.bounds[0, 2]) + (np.arange(40) + 0.5) / 40 * float(m.extents[2])
    st: dict = {}
    section_polygons(m, zz, min_trace_mm=C.profile().min_trace_mm, stats=st)
    return st["kept_area_mm2"] / (st["kept_area_mm2"] + st["dropped_area_mm2"])


def _my_opening_fraction(mesh, scale: float, min_trace_um: float = 30.0, n: int = 40) -> float:
    """Parent edit 2026-10-25: my own area-opening share (independent of the tool): at n relative probe levels, the area of
    each section opened by the min trace (shrink by mt/2, grow back) over the section area."""
    m = mesh.copy()
    m.apply_scale(scale)
    z0, h = float(m.bounds[0, 2]), float(m.extents[2])
    r = min_trace_um / 2000.0
    kept = tot = 0.0
    for i in range(n):
        sec = m.section(plane_origin=[0, 0, z0 + (i + 0.5) / n * h], plane_normal=[0, 0, 1])
        if sec is None:
            continue
        for poly in sec.to_2D()[0].polygons_full:
            tot += poly.area
            kept += poly.buffer(-r).buffer(r).area
    return kept / tot if tot else 0.0


def test_suggestion_is_min_printable_scale_and_matches_my_threshold(case):
    from ajslice.pipeline import suggest_scale
    from ajslice.slicer.scale import min_printable_scale
    mesh, s_star = case
    prof = C.profile()
    sug = suggest_scale(mesh, prof)
    rep = min_printable_scale(mesh, prof)
    # parent edit 2026-10-24 (v0.3 fix round, P-F3): a model that already prints as loaded and is within 3,000 layers
    # is kept at x1; the min-printable-scale report is still attached. This case prints as loaded -> x1.
    assert sug.scale == 1.0 and sug.report is not None and sug.report.scale == rep.scale, (sug.scale, rep.scale)
    assert "min-printable-scale" in sug.method and "95" in sug.method
    # the attached minimum-scale report keeps the original checks: my threshold x the 0.5 % margin, within 1 %
    assert s_star * 1.0 < rep.scale < s_star * 1.01, (rep.scale, s_star)
    # parent edit 2026-10-25: the definition is now the AREA opening (maintainer 23:44), checked with my own computation
    assert _my_opening_fraction(mesh, rep.scale) >= 0.95
    assert _my_opening_fraction(mesh, 0.99 * s_star) < 0.95
    # stated height and layer count follow from the kept scale (x1)
    assert sug.height_mm == pytest.approx(sug.scale * float(mesh.extents[2]), rel=1e-12)
    assert abs(sug.n_layers - math.floor(sug.height_mm / (C.LAYER_UM / 1000.0) + 1e-6)) <= 1


def test_applying_the_suggestion_gives_the_stated_height_and_layers(case):
    from ajslice.pipeline import slice_mesh_obj, suggest_scale
    mesh, _ = case
    sug = suggest_scale(mesh, C.profile())
    res = slice_mesh_obj(mesh, C.profile(), scale=sug.scale, workers=1)
    assert res.plan.n_layers == sug.n_layers
    assert float(res.mesh.extents[2]) == pytest.approx(sug.height_mm, rel=1e-9)
    # ... and at that size the slice keeps >= 95 % of its contour area (the sub-trace note agrees)
    s = res.summary()
    assert s["subtrace_area_fraction"] is not None and s["subtrace_area_fraction"] <= 0.05 + 1e-9, s["subtrace_area_fraction"]


def _json_tail(text: str) -> dict:
    i, j = text.index("{"), text.rindex("}")
    return json.loads(text[i:j + 1])


def test_cli_estimate_and_auto_scale_agree_with_the_pipeline(case, tmp_path):
    from ajslice.pipeline import suggest_scale
    mesh, _ = case
    sug = suggest_scale(mesh, C.profile())
    r = C.cli("estimate", STL, *C.PROFILE_ARGS, "--json")
    assert r.rc == 0, r.both[-2000:]
    d = _json_tail(r.out)
    assert d["suggestion"]["scale"] == pytest.approx(sug.scale, rel=1e-12)
    assert d["suggestion"]["n_layers"] == sug.n_layers
    assert d["estimate_at_suggested_scale"]["n_layers"] == sug.n_layers
    assert f"x{sug.scale:.6g}" in r.out
    out = tmp_path / "auto"
    r = C.cli("slice", STL, *C.PROFILE_ARGS, "--auto-scale", "--summary-json", "--out", out)
    assert r.rc in (0, 1), r.both[-2000:]
    s = C.summary(out, STL.stem)
    assert s["layers"] == sug.n_layers
    assert s["estimate"]["auto_scale"]["scale"] == pytest.approx(sug.scale, rel=1e-12)
    assert f"x{sug.scale:.4g}" in s["scale_note"]


def test_user_override_beats_the_suggestion_cli(tmp_path):
    out = tmp_path / "ovr"
    r = C.cli("slice", STL, *C.PROFILE_ARGS, "--auto-scale", "--height", "150", "--summary-json", "--out", out)
    assert r.rc in (0, 1), r.both[-2000:]
    assert "--auto-scale ignored" in r.err
    assert C.summary(out, STL.stem)["layers"] == 75


# 2026-11-30 (1.8.1): `test_app_prefills_the_suggestion_and_the_user_can_override` drove the retired
# browser app (design rule item 2) and was removed; docs/v1.8/RETIRED_TESTS.md says what it checked and what covers it
# in the desktop app now.
