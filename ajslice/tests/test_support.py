"""
v0.4 (builder S, 2026-10-24) — routing-independent SUPPORT from cross-sections (S1), the per-layer size rule (S2),
stable centrelines on identical sections (S3), `SliceResult.explain_layer` / `section` and the `explain` CLI (S4),
the print-time metric and Mike's 20:05 suggestion rules (S5).

Every mesh here is SYNTHETIC test geometry built with trimesh at test time (never a print or a measurement); Mike's
own test models are never referenced.  mm inside the meshes, µm in messages.  Layer height 2 µm and 40° are the
[ASSUMED] user values of the other tests (`prof_v02`).
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest
import shapely
import trimesh
from shapely.geometry import Polygon

from ajslice import pipeline
from ajslice.explain import LayerExplain, OverhangSpot
from ajslice.model import Severity
from ajslice.slicer import support as S
from ajslice.tests.test_v17_t2 import FULL_LAYERS, SHORT_LAYERS, sliced_bowl30, sliced_cone

L_UM = 2.0 / math.tan(math.radians(40.0))          # allowed step at 2 µm / 40° = 2.384 µm


def _revolve(profile_rz, n_sec: int = 128) -> trimesh.Trimesh:
    P = list(profile_rz)
    m = len(P)
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V = [(r * math.cos(p), r * math.sin(p), z) for (r, z) in P for p in phis]
    F = []
    for j in range(m):
        j2 = (j + 1) % m
        for i in range(n_sec):
            i2 = (i + 1) % n_sec
            a, b, c, d = j * n_sec + i, j * n_sec + i2, j2 * n_sec + i2, j2 * n_sec + i
            F += [(a, b, c), (a, c, d)]
    mesh = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _cone(angle_deg, width_um, r0=0.3, h=0.1, n_sec=128):
    c, w = 1.0 / math.tan(math.radians(angle_deg)), width_um / 1000.0
    return _revolve([(r0, 0.0), (r0 + w, 0.0), (r0 + w + h * c, h), (r0 + h * c, h)], n_sec)


def _extrude(poly: Polygon, z0: float, z1: float) -> trimesh.Trimesh:
    """Watertight vertical prism of a polygon (holes allowed) between z0 and z1 — caps triangulated with
    shapely's constrained Delaunay, each side edge one quad split by a diagonal (so a section at height z
    crosses that diagonal at a z-dependent point: the same polygon with sliding collinear vertices)."""
    rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in poly.interiors]
    pts = np.vstack(rings)
    key = {tuple(np.round(q, 12)): i for i, q in enumerate(pts)}
    n = len(pts)
    V = np.vstack([np.column_stack([pts, np.full(n, z0)]), np.column_stack([pts, np.full(n, z1)])])
    F = []
    for t in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
        a, b, c = (key[tuple(np.round(q, 12))] for q in np.asarray(t.exterior.coords)[:3])
        F += [(a, c, b), (n + a, n + b, n + c)]
    off = 0
    for r in rings:
        m = len(r)
        for i in range(m):
            a, b = off + i, off + (i + 1) % m
            F += [(a, b, n + b), (a, n + b, n + a)]
        off += m
    mesh = trimesh.Trimesh(V, np.asarray(F), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _clip(height=0.1) -> trimesh.Trimesh:
    """SYNTHETIC thin 'clip' (a 0.40 × 0.20 mm frame with 4 holes, every bar 40 µm wide → a branched wall)
    extruded vertically: every layer's section is the SAME polygon, but its collinear vertices sit at different
    places along the straight sides from layer to layer — what Mike's cable holder does."""
    holes = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for x0, x1 in ((0.04, 0.18), (0.22, 0.36))
             for y0, y1 in ((0.04, 0.08), (0.12, 0.16))]
    return _extrude(Polygon([(0, 0), (0.4, 0), (0.4, 0.2), (0, 0.2)], holes), 0.0, height)


def _sup(res, sev=None):
    return sorted({f.k for f in res.plan.flags if f.code == "SUPPORT" and (sev is None or f.severity.value == sev)})


# --------------------------------------------------------------------------- #
# S1 — routing-independent SUPPORT
# --------------------------------------------------------------------------- #
def test_prismatic_part_has_no_support_flag_and_the_same_path_on_every_layer(prof_v02):
    """S1 + S3: an unchanged cross-section is never a SUPPORT FAIL, and every identical layer gets the SAME
    paths (translated in z only) — the .lsp of a prismatic part shows one routing."""
    res = pipeline.slice_mesh_obj(_clip(), prof_v02, name="clip", center_xy=False, workers=1)
    assert res.plan.n_layers == 50
    assert not _sup(res), [f.message for f in res.plan.flags if f.code == "SUPPORT"][:2]
    by_k: dict = {}
    for p in res.plan.paths:
        by_k.setdefault(p.k, []).append(p)
    assert sorted(by_k) == list(range(50))
    ref = [(p.kind, p.closed, tuple(map(tuple, np.round(p.vertices, 12)))) for p in by_k[0]]
    for k in range(1, 50):
        got = [(p.kind, p.closed, tuple(map(tuple, np.round(p.vertices, 12)))) for p in by_k[k]]
        assert got == ref, f"layer {k} routed differently from layer 0"
        assert [p.id.split("_", 1)[1] for p in by_k[k]] == [p.id.split("_", 1)[1] for p in by_k[0]]
        assert all(p.id.startswith(("W", "O", "H", "F")) and p.id[1:].startswith(f"{k}_") for p in by_k[k])
    assert res.classify_counts["reused_sections"] == 49
    assert res.layer_status_counts()["fail"] == 0


def test_reuse_is_off_switchable_and_the_sections_really_differ_in_vertices(prof_v02):
    """The fixture is the hard case: the same polygon, different collinear vertices layer to layer."""
    from ajslice.slicer.slice import slice_mesh
    layers = slice_mesh(_clip(), prof_v02, prof_v02.layer_height_mm)
    a, b = layers[3].polygons[0], layers[4].polygons[0]
    assert a.symmetric_difference(b).area < 1e-12
    assert not np.array_equal(np.asarray(a.exterior.coords), np.asarray(b.exterior.coords))


def test_same_shape_tolerance_compares_with_the_run_root(prof_v02):
    """A wall that tapers by less than the reuse tolerance per layer must not drift: the comparison is with the
    section the paths came from, so the paths are recomputed once the shape has moved by > 0.01 µm."""
    from ajslice.slicer.classify import SAME_SECTION_TOL_MM, _measure, _reuse_map
    shapes = [(k, [_measure(shapely.box(0, 0, 0.4, 0.02 + k * 0.4 * SAME_SECTION_TOL_MM))]) for k in range(6)]
    reuse, _ = _reuse_map(shapes)
    roots = {k: m[0] for k, m in reuse.items()}
    assert roots.get(1) == (0, 0) and roots.get(2) == (0, 0)       # 0.004, 0.008 µm from layer 0
    assert 3 not in roots                                          # 0.012 µm > 0.01 µm: recomputed (new root)
    assert roots.get(4) == (3, 0)


def _check_cone_verdicts(res, angle, fails, n_layers, k_explain):
    assert _sup(res, "fail") == (list(range(1, n_layers)) if fails else [])      # (v0.4.1's substrate band reverted)
    if fails:
        ex = res.explain_layer(k_explain)
        want = 2.0 / math.tan(math.radians(angle))
        assert ex.severity == "fail" and "SUPPORT" in ex.codes
        assert ex.spots and ex.spots[0].protrusion_um == pytest.approx(want, abs=0.01)
        assert ex.spots[0].slope_deg == pytest.approx(angle, abs=0.2)
        assert ex.spots[0].beyond_allowed_um == pytest.approx(want - L_UM, abs=0.01)


# T-a / T-d (process rule, design rule; changed 2026-11-14): the cones are 20 layers tall (same angle, width, 2 µm
# layers), sliced once through the test cache and shared with test_pipeline.py (`test_v17_t2.sliced_cone`); the layer
# explained is k = 10, the middle of the short cone, as k = 20 was of the 50-layer one; the 1.6.0 body at 50 layers is
# the `nightly` twin below.
@pytest.mark.parametrize("angle, fails", [(30, True), (35, True), (39, True), (41, False), (45, False), (60, False)])
def test_cone_verdicts_from_sections(prof_v02, angle, fails):
    res = sliced_cone(prof_v02, angle, 50, SHORT_LAYERS)
    assert len(res.plan.layers) == SHORT_LAYERS
    _check_cone_verdicts(res, angle, fails, SHORT_LAYERS, 10)


@pytest.mark.nightly
@pytest.mark.parametrize("angle, fails", [(30, True), (35, True), (39, True), (41, False), (45, False), (60, False)])
def test_cone_verdicts_from_sections_50_layers(prof_v02, angle, fails):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    res = pipeline.slice_mesh_obj(_cone(angle, 50), prof_v02, name="cone", center_xy=False, workers=1)
    _check_cone_verdicts(res, angle, fails, FULL_LAYERS, 20)


def test_class_change_fill_to_wall_still_fails_on_sections(prof_v02):
    """A solid disc under a 100 µm wall leaning out at 30°: the class changes (fill → wall) at k = 4, the outline
    steps 2·cot 30° = 3.46 µm — judged on the sections, so it FAILs whatever the deposit classes.  v0.4.2 (parent,
    Mike 2026-10-25): an angled build is judged by its 5-layer triangle, which drops below 40° at k = 7."""
    c = 1.0 / math.tan(math.radians(30))
    prof = [(1e-4, 0.0), (0.25, 0.0), (0.25, 0.007), (0.25 + 0.043 * c, 0.05), (0.15 + 0.042 * c, 0.05),
            (0.15, 0.008), (1e-4, 0.008)]
    res = pipeline.slice_mesh_obj(_revolve(prof), prof_v02, name="disc_wall", center_xy=False, workers=1)
    assert _sup(res, "fail")[:3] == [7, 8, 9]
    ex = res.explain_layer(7)
    assert ex.spots[0].protrusion_um == pytest.approx(2 * c, abs=0.02)


# --------------------------------------------------------------------------- #
# S2 — size rule
# --------------------------------------------------------------------------- #
def _post_with_ledge(ledge_w_um: float, ledge_out_um: float, z0_um: float = 50.0, r=0.5):
    """SYNTHETIC: a Ø1 mm vertical post 100 µm tall; from z0 up a rectangular ledge (ledge_w wide along the
    outline, sticking out ledge_out) on its +x side — an overhang at exactly one layer (k = z0 / 2 µm).  Two
    stacked prisms touching at z0 (no slice plane lies on z0)."""
    circle = shapely.Point(0, 0).buffer(r, quad_segs=64)
    lw, lo = ledge_w_um / 1000.0, ledge_out_um / 1000.0
    top = shapely.union_all([circle, shapely.box(r - 0.01, -lw / 2, r + lo, lw / 2)])
    return trimesh.util.concatenate([_extrude(circle, 0.0, z0_um / 1000.0), _extrude(top, z0_um / 1000.0, 0.1)])


def _ledge_or_skip(*a):
    return _post_with_ledge(*a)


@pytest.mark.parametrize("w, out, sev", [(200.0, 50.0, "fail"),     # a flat ledge → FAIL
                                         (10.0, 10.0, "fail"),      # v0.4.2 (maintainer): a flat jut FAILs at any size
                                         (4.0, 4.0, None)])         # facet-sized (< 15 µm, < 225 µm²) → nothing
def test_size_rule_fail_warn_noise(prof_v02, w, out, sev):
    mesh = _ledge_or_skip(w, out)
    res = pipeline.slice_mesh_obj(mesh, prof_v02, name="ledge", center_xy=False, workers=1)
    k = 25                                                       # z0 = 50 µm → first layer with the ledge
    flags = [f for f in res.plan.flags if f.code == "SUPPORT"]
    assert {f.k for f in flags} <= {k}
    ex = res.explain_layer(k)
    st = res.layer_status()[k]
    assert ex.severity == st.severity and ex.codes == st.codes
    if sev is None:
        assert not flags and res.support.layers[k].n_noise >= 1 and not ex.spots
        assert "facet-sized" in ex.text
    else:
        assert flags and all(f.severity.value == sev for f in flags)
        assert res.support.layers[k].severity == sev and ex.spots     # (the stacked-prism seam adds OVERHANG)
        far = (math.hypot(0.5 + out / 1000.0, w / 2000.0) - 0.5) * 1000.0     # the ledge's outer corner
        assert ex.spots[0].protrusion_um == pytest.approx(far, abs=0.6)
        assert res.support.layers[k].spot_kind[0] == "flat" and "flat overhang" in ex.text


def test_lid_over_a_tube_fails_by_area_and_measures_the_interior(prof_v02):
    """A lid closing a tube has almost no overhanging OUTLINE (the spot is inside the section) — the area rule
    FAILs it, and the protrusion is the hole radius, reached at the middle of the lid (interior maximum)."""
    prof = [(0.2, 0.0), (0.25, 0.0), (0.25, 0.07), (1e-4, 0.07), (1e-4, 0.05), (0.2, 0.05)]
    res = pipeline.slice_mesh_obj(_revolve(prof, 128), prof_v02, name="lid", center_xy=False, workers=1)
    assert _sup(res, "fail") == [25]
    ex = res.explain_layer(25)
    s0 = ex.spots[0]
    assert s0.edge_len_um < 1.0 and s0.area_um2 > 0.01 * ex.section.area * 1e6
    assert s0.protrusion_um == pytest.approx(200.0, abs=1.5)
    assert ex.below is not None and ex.section is not None


def test_floating_island_and_empty_layer_below(prof_v02):
    """A pad, and far from it a block that starts at z = 50 µm in mid-air: FAIL 'nothing below supports it'."""
    pad = trimesh.creation.box(extents=[0.4, 0.4, 0.1])
    pad.apply_translation([0, 0, 0.05])
    island = trimesh.creation.box(extents=[0.1, 0.1, 0.05])
    island.apply_translation([1.0, 0, 0.075])
    res = pipeline.slice_mesh_obj(trimesh.util.concatenate([pad, island]), prof_v02, name="isle", center_xy=False,
                                  workers=1)
    f = [x for x in res.plan.flags if x.code == "SUPPORT"]
    assert [x.k for x in f] == [25] and f[0].severity == Severity.FAIL
    assert "nothing below supports it" in f[0].message
    ex = res.explain_layer(25)
    assert ex.severity == "fail" and "mid-air" in ex.text


def test_hand_built_plan_without_polygons_uses_deposit_footprints(prof_v02):
    """No design polygons (a hand-built plan): the drops / beads stand in for the sections."""
    from ajslice.model import BuildPlan, Column, SliceLayer
    layers = [SliceLayer(k=k, z_mm=0.001 + 0.002 * k) for k in range(4)]
    lean10 = Column("P000", [(k, 0.0114 * k, 0.0) for k in range(4)], radius_mm=0.015)
    floating = Column("P001", [(2, 1.0, 0.0), (3, 1.0, 0.0)], radius_mm=0.015)
    rep = S.check_support(BuildPlan("t", prof_v02, layers=layers, columns=[lean10, floating]))
    # 2026-11-10 (work-package; D5 / work-package item 2): a drop whose column moved is no longer exempt — the 10° lean steps
    # 11.4 µm a layer (≥ 3 × the allowed 2.38 µm: flat) on layers 1–3.  Was: [("P001", 2)] (the floating column only)
    # 2026-11-11 (work-package fix 3, one cause one verdict — the same hunk as test_pipeline's): those 10° steps FAIL ANGLE,
    # so they are ANGLE's alone again; P001 floating is SUPPORT's (the 1.5 expectation)
    assert sorted((x.feature_id, x.k) for x in rep.flags) == [("P001", 2)]
    from ajslice.rules.constraints import check_columns
    assert [(f.code, f.k) for f in check_columns(BuildPlan("t", prof_v02, layers=layers, columns=[lean10]))
            if f.severity == Severity.FAIL] == [("ANGLE", 1), ("ANGLE", 2), ("ANGLE", 3)]
    assert rep.layers[2].basis == "deposit"


# --------------------------------------------------------------------------- #
# S4 — explain_layer / section / CLI
# --------------------------------------------------------------------------- #
def test_explain_matches_layer_status_on_every_layer(synth, prof_v02):
    res = sliced_bowl30(synth, prof_v02)      # T-d (process rule, design rule; 2026-11-14): the shared cached bowl
    st = res.layer_status()
    for k in range(res.plan.n_layers):
        ex = res.explain_layer(k)
        assert isinstance(ex, LayerExplain)
        assert ex.severity == st[k].severity and ex.codes == st[k].codes
        assert ex.allowed_step_um == pytest.approx(L_UM, rel=1e-6) and ex.layer_height_um == pytest.approx(2.0)
        assert all(isinstance(s, OverhangSpot) and s.polygon is not None for s in ex.spots)
        assert 1 <= len(re.findall(r"[.!?](?:\s|$)", ex.text)) <= 3, ex.text
    ex = res.explain_layer(20)
    assert ex.section.equals(shapely.union_all(res.plan.layers[20].polygons))
    assert ex.below.equals(res.section(19))
    # v0.4.2 (parent): an angled build — user/process triangle over the last 5 layers
    assert "over the last 5 layers" in ex.text and "a 30° build" in ex.text and "3.46 µm in this layer" in ex.text
    assert "40° = 2.38 µm per 2 µm layer" in ex.text and "[ASSUMED layer height]" in ex.text
    assert 0.4 < ex.overhang_edge_fraction < 0.6                 # the outer ring of an annulus overhangs
    t0 = res.explain_layer(0).text
    assert t0.startswith("Layer 0 sits on the substrate") and "WARN because of OVERHANG" in t0   # amber (v0.4.1)
    assert res.section(10_000) is None
    with pytest.raises(IndexError):
        res.explain_layer(10_000)


def test_explain_angle_line_names_the_column(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_cyl_tilt30_d60_h400"), prof_v02, workers=1)
    ex = res.explain_layer(50)
    assert ex.severity == "fail" and "ANGLE" in ex.codes
    line = next(x for x in ex.other if "ANGLE" in x)
    assert re.search(r"column P\d{3} leans 30\.\d° from the substrate", line), line
    assert "3.46 µm" in line or "3.47 µm" in line
    assert any("OVERHANG" in x for x in ex.other)


def _check_cli_explain(tmp_path, h_mm, k, z_um):
    from ajslice import cli
    stl = tmp_path / "SYNTH_cone30.stl"
    _cone(30, 50, h=h_mm).export(str(stl))
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(["explain", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                       "--k", f"{k},{k + 2}", "--json", "--workers", "1"])
    out = buf.getvalue()
    assert rc == 0
    head = next(x for x in out.splitlines() if x.startswith(f"layer {k} "))
    assert head.startswith(f"layer {k} (z = {z_um:.1f} µm): FAIL — ") and "SUPPORT" in head
    assert "3.46 µm in this layer" in out
    js = json.loads(out[out.index("{"): out.rindex("}") + 1])
    assert [e["k"] for e in js["explain"]] == [k, k + 2]
    assert js["explain"][0]["spots"][0]["protrusion_um"] == pytest.approx(3.46, abs=0.01)
    assert "polygon_um" not in js["explain"][0]["spots"][0]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(["explain", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                       "--workers", "1"])
    assert rc == 0 and "layer 0 (z = 1.0 µm): WARN — OVERHANG" in buf.getvalue()  # default: first layer of each range
    assert cli.main(["explain", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                     "--k", "999", "--workers", "1"]) == 2


# T-a (process rule, design rule; changed 2026-11-14): the command line explains the 20-layer 30° cone (same angle,
# width, 2 µm layers) at k = 10, 12 (z = 21 µm) instead of the 50-layer one at k = 20, 22 (z = 41 µm); the 1.6.0 run at
# 50 layers is the `nightly` twin.
def test_cli_explain_text_and_json(tmp_path, prof_v02):
    _check_cli_explain(tmp_path, SHORT_LAYERS * 2.0 / 1000.0, 10, 21.0)


@pytest.mark.nightly
def test_cli_explain_text_and_json_50_layers(tmp_path, prof_v02):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    _check_cli_explain(tmp_path, 0.1, 20, 41.0)


# --------------------------------------------------------------------------- #
# S5 — print time; process rule suggestion rules
# --------------------------------------------------------------------------- #
def test_print_time_is_path_length_over_scan_speed(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02, workers=1)
    pt = res.summary()["print_time"]
    c = res.plan.columns[0]
    arcs = c.radius_mm * math.radians(350.0) * len(c.centers)
    assert pt["arc_length_mm"] == pytest.approx(arcs, abs=1e-6) and pt["polyline_length_mm"] == 0.0
    assert pt["seconds"] == pytest.approx(arcs / prof_v02.scan_speed_mm_s, abs=1e-3)
    assert "[ASSUMED]" in pt["basis"] and "shutter" in pt["basis"]
    ring = pipeline.slice_stl(synth("SYNTH_bowl60_w50_h100"), prof_v02, workers=1).summary()["print_time"]
    assert ring["arc_length_mm"] == 0.0 and ring["polyline_length_mm"] > 0


@pytest.mark.parametrize("what", ["pillar", "ring", "disc"])
def test_print_time_estimate_is_close_to_the_full_slice(prof_v02, what):
    if what == "pillar":
        mesh = trimesh.creation.cylinder(radius=0.03, height=0.2, sections=64)
    elif what == "ring":
        mesh = _cone(60, 40)
    else:
        mesh = trimesh.creation.cylinder(radius=0.4, height=0.04, sections=128)
    full = pipeline.slice_mesh_obj(mesh, prof_v02, name="pt", workers=1).summary()["print_time"]["seconds"]
    est = pipeline.estimate_print_time(mesh, prof_v02, scale=1.0)
    assert est.n_layers > 0 and est.seconds == pytest.approx(full, rel=0.3)


def _slab(x_mm, y_mm, z_mm):
    m = trimesh.creation.box(extents=[x_mm, y_mm, z_mm])
    m.apply_translation([0, 0, z_mm / 2])
    return m


def test_suggestion_small_printable_model_keeps_x1(prof_v02):
    sug = pipeline.suggest_scale(trimesh.creation.cylinder(radius=0.03, height=0.3, sections=64), prof_v02)
    assert sug.scale == 1.0 and sug.n_layers == 150
    assert any("print time at the suggestion" in n for n in sug.notes)


def test_suggestion_flat_part_keeps_the_minimum_printable_scale(prof_v02):
    """A 20 µm-wide strip 10 µm tall does not print as loaded; its minimum printable scale (~×1.5) gives 7 layers,
    and that is the suggestion.  v1.3 (Mike 2026-11-07, dated edit): no 50-layer floor.  Was: the floor won, ×10 →
    100 µm, 50 layers, with a note."""
    m = _slab(0.4, 0.02, 0.01)
    sug = pipeline.suggest_scale(m, prof_v02)
    assert pipeline.MIN_SUGGEST_LAYERS == 1
    assert sug.report.scale is not None and sug.report.scale < 2.0
    assert sug.scale == sug.report.scale and sug.n_layers == 7
    assert not any("raised to" in n for n in sug.notes) and "at least" not in sug.method
    res = pipeline.slice_mesh_obj(m, prof_v02, scale=sug.scale, workers=1)
    assert res.plan.n_layers == sug.n_layers


def test_suggestion_shrinks_a_printable_but_too_long_model(prof_v02):
    """A 10 × 10 mm slab 0.5 mm tall prints as loaded (250 layers) but fills ~4.4 m of path per layer — far above
    12 h of deposition: the minimum printable scale is suggested (then the layer floor — one layer since v1.3, was 50),
    with both times."""
    m = _slab(10.0, 10.0, 0.5)
    pt1 = pipeline.estimate_print_time(m, prof_v02, scale=1.0)
    assert pt1.hours > pipeline.MAX_SUGGEST_PRINT_H
    sug = pipeline.suggest_scale(m, prof_v02)
    assert sug.scale < 1.0 and sug.n_layers >= pipeline.MIN_SUGGEST_LAYERS
    note = next(n for n in sug.notes if n.startswith("print time ~"))
    assert "as loaded →" in note and f"x{sug.scale:.6g}" in note and "12 h" in note
    pts = pipeline.estimate_print_time(m, prof_v02, scale=sug.scale)
    assert pts.seconds < pt1.seconds


def test_cli_estimate_prints_both_print_times(tmp_path, prof_v02):
    from ajslice import cli
    stl = tmp_path / "SYNTH_slab.stl"
    _slab(10.0, 10.0, 0.5).export(str(stl))
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli.main(["estimate", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                         "--json", "--workers", "1"]) == 0
    out = buf.getvalue()
    assert "print time as loaded (no scaling): ~" in out and "print time at the suggestion: ~" in out
    js = json.loads(out[out.index("{"): out.rindex("}") + 1])
    assert js["print_time"]["as_loaded"]["hours"] > 12 and js["print_time"]["at_suggestion"]["hours"] is not None


# --------------------------------------------------------------------------- #
# per-layer OVERHANG share (S2)
# --------------------------------------------------------------------------- #
def test_overhang_layer_is_red_only_where_its_own_share_is_at_least_1_percent(prof_v02, monkeypatch):
    """SYNTHETIC: a wide 30° inverted frustum (z 0–20 µm, then vertical) fails the mesh check (> 1 % of the
    surface); far away a Ø10 µm stub starts at z = 100 µm — its flat underside is a failing face too, but < 1 %
    of that layer's surface: amber there, red in the frustum layers."""
    c = 1.0 / math.tan(math.radians(30.0))
    body = _revolve([(1e-4, 0.0), (1.0, 0.0), (1.0 + 0.02 * c, 0.02), (1.0 + 0.02 * c, 0.2), (1e-4, 0.2)], 256)
    stub = trimesh.creation.cylinder(radius=0.005, height=0.1, sections=16)
    stub.apply_translation([3.0, 0, 0.15])
    # v0.4.1 (parent): the v0.4 mapping (red at ≥ the slab share) is OVERHANG_LAYER_MAX_RANK = None; the default
    # (amber at most, share-filtered) is checked at the end
    monkeypatch.setattr(pipeline, "OVERHANG_LAYER_MAX_RANK", None)
    # v0.4.2: the 20 µm frustum foot under a vertical wall is a bottom chamfer — kept as designed here (this test is
    # about the mesh check's per-layer share, not about squaring off fillets)
    res = pipeline.slice_mesh_obj(trimesh.util.concatenate([body, stub]), prof_v02, name="share", center_xy=False,
                                  workers=1, square_fillets=False)
    assert res.overhang.fraction_below > res.overhang.fail_fraction
    _, codes, _ = res._layer_ranks()
    share = res._slab_shares()
    assert all(codes[k].get("OVERHANG") == 3 for k in range(1, 10)) and min(share[1:10]) > 0.5
    assert codes[50].get("OVERHANG") == 2 and 0 < share[50] < 0.01
    assert not codes[30].get("OVERHANG")
    monkeypatch.setattr(pipeline, "OVERHANG_LAYER_MAX_RANK", 2)
    res._cache.clear()
    _, codes, _ = res._layer_ranks()
    assert all(codes[k].get("OVERHANG") == 2 for k in range(1, 10))    # amber at most
    assert not codes[50].get("OVERHANG")                              # below the 1 % share: no mark


# --------------------------------------------------------------------------- #
# one-hole thin sections → ONE closed ring (process rule), also wavy and locally sub-trace thin
# --------------------------------------------------------------------------- #
def _wavy_annulus(n_lobes: int = 24, amp: float = 0.03, r=0.4, w_um: float = 22.0, bump_um: float = 9.0) -> Polygon:
    """SYNTHETIC: a ring of mean radius r whose radius ripples by ±amp with n_lobes lobes (the vase's dunes), w_um
    wide except one bump to w_um + bump_um near θ = 0 (so the section survives the 30 µm min-trace filter, as the
    vase does at its widest spot) — elsewhere narrower than the min trace."""
    th = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    R = r * (1.0 + amp * np.cos(n_lobes * th))
    w = (w_um + bump_um * np.maximum(0.0, np.cos(th)) ** 8) / 1000.0
    outer = np.column_stack([(R + w / 2) * np.cos(th), (R + w / 2) * np.sin(th)])
    inner = np.column_stack([(R - w / 2) * np.cos(th), (R - w / 2) * np.sin(th)])[::-1]
    return Polygon(outer, [inner])


def test_wavy_thin_annulus_is_one_closed_ring_with_full_bead_coverage(prof_v02):
    """The vase case (builder R, 2026-10-24): v0.3 covered a ~22 µm wavy ring with 21–28 open pieces routed differently
    on every layer (~78 % bead coverage).  Now: one closed ring per layer, bead (printed line, 55 µm) coverage ≥ 99 %,
    and the same ring on every (identical) layer."""
    poly = _wavy_annulus()
    assert 2 * poly.area / poly.length * 1000 == pytest.approx(21.0, abs=1.0)      # mean width, like the vase
    res = pipeline.slice_mesh_obj(_extrude(poly, 0.0, 0.02), prof_v02, name="wavy", center_xy=False, workers=1)
    assert res.plan.n_layers == 10
    th = np.linspace(0.0, 2 * np.pi, 7201)
    R = 0.4 * (1.0 + 0.03 * np.cos(24 * th))
    mid_len = float(np.hypot(np.diff(R * np.cos(th)), np.diff(R * np.sin(th))).sum())     # 2.81 mm (lobes)
    for k in range(10):
        ps = [p for p in res.plan.paths if p.k == k]
        assert len(ps) == 1 and ps[0].closed and ps[0].kind == "wall", [(p.kind, p.closed) for p in ps]
        sec = res.section(k)
        ring = shapely.LinearRing(ps[0].vertices)
        cover = ring.buffer(prof_v02.line_width_mm / 2).intersection(sec).area / sec.area
        assert cover >= 0.99 and _bead_cover(res, k) == pytest.approx(cover, abs=1e-9), (k, cover)
        assert ring.length == pytest.approx(mid_len, rel=0.02)                # follows the lobes, no zigzag
    assert not _sup(res)


def test_one_hole_ring_keeps_a_real_spoke():
    """A thin ring with a long radial spoke (> 10 % of the medial length, so not a residual bump): the ring is ONE
    closed path and the spoke's centreline beyond the ring's bead stays as an open piece."""
    from ajslice.slicer.classify import wall_centrelines
    ring = shapely.Point(0, 0).buffer(0.4, quad_segs=64).difference(shapely.Point(0, 0).buffer(0.375, quad_segs=64))
    tab = shapely.box(0.39, -0.0125, 0.75, 0.0125)
    lines = wall_centrelines(shapely.union_all([ring, tab]), 0.03)
    closed = [l for l in lines if len(l) >= 4 and l[0] == l[-1]]
    assert len(closed) == 1
    assert shapely.LineString(closed[0]).length == pytest.approx(2 * math.pi * 0.3875, rel=0.02)
    opens = [shapely.LineString(l) for l in lines if not (len(l) >= 4 and l[0] == l[-1])]
    assert opens and max(o.length for o in opens) > 0.3                    # the spoke beyond the ring's bead


# --------------------------------------------------------------------------- #
# thin-wall bead coverage (parent 2026-10-24: every branch covered, ≥ 95 % of a wall ≤ one bead wide)
# --------------------------------------------------------------------------- #
def _bead_cover(res, k: int) -> float:
    """Share of layer k's section under its paths' beads — one bead = the printed LINE width (Mike 2026-10-24 23:44:
    one wall trace makes a 50–60 µm wall; `ProcessProfile.line_width_mm`, 55 µm preset)."""
    from ajslice.slicer.support import path_coords
    d = res.plan.profile.line_width_mm
    beads = shapely.union_all([shapely.LineString(path_coords(p)).buffer(d / 2) for p in res.plan.paths if p.k == k])
    sec = res.section(k)
    return beads.intersection(sec).area / sec.area


def _s_clip(w_mm: float) -> Polygon:
    """SYNTHETIC S-shaped clip: a sine-curve wall 0.3 mm long, w_mm wide (flat ends)."""
    t = np.linspace(0, 1, 200)
    return shapely.LineString(np.column_stack([0.3 * t, 0.08 * np.sin(2 * np.pi * t)])).buffer(w_mm / 2,
                                                                                             cap_style="flat")


def _frame(bar: float, W: float = 0.4, H: float = 0.2) -> Polygon:
    """SYNTHETIC W × H mm frame with 4 holes, every bar `bar` mm wide (branched medial axis)."""
    holes = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for x0, x1 in ((bar, W / 2 - bar / 2), (W / 2 + bar / 2, W - bar))
             for y0, y1 in ((bar, H / 2 - bar / 2), (H / 2 + bar / 2, H - bar))]
    return Polygon([(0, 0), (W, 0), (W, H), (0, H)], holes)


@pytest.mark.parametrize("what", ["s_clip_30um", "frame_28um_bars"])
def test_thin_wall_cover_visits_every_branch(prof_v02, what):
    """v0.3 dropped medial-axis branches (Mike's cable holder: 2 paths, ~60 % of the section under a bead).  A wall no
    wider than one bead is now covered ≥ 95 % (the S clip by ONE path; the 4-hole frame by a few, every bar visited).
    (A wall must reach the 30 µm min trace somewhere to be sliced at all: 30.5 µm S, 28 µm bars with wider joints.)"""
    poly = _s_clip(0.0305) if what == "s_clip_30um" else _frame(0.028)
    res = pipeline.slice_mesh_obj(_extrude(poly, 0.0, 0.01), prof_v02, name="cover", center_xy=False, workers=1)
    assert res.plan.n_layers == 5 and not res.plan.columns
    for k in range(5):
        n = len([p for p in res.plan.paths if p.k == k])
        assert (n == 1) if what == "s_clip_30um" else (1 <= n <= 8), n
        assert _bead_cover(res, k) >= 0.95, (k, _bead_cover(res, k))


@pytest.mark.parametrize("what", ["s_clip_40um", "frame_40um_bars"])
def test_one_line_covers_a_wall_up_to_one_line_width(prof_v02, what):
    """Mike 2026-10-24 23:44: one wall trace makes a 50–60 µm wall → a 40 µm wall (≤ 2 droplets) is ONE centreline
    and its 55 µm line covers it (v0.4 before the line-width field: a 30 µm bead, ~75 %)."""
    poly = _s_clip(0.04) if what == "s_clip_40um" else _frame(0.04)
    res = pipeline.slice_mesh_obj(_extrude(poly, 0.0, 0.01), prof_v02, name="w40", center_xy=False, workers=1)
    for k in range(res.plan.n_layers):
        assert _bead_cover(res, k) >= 0.95, (k, _bead_cover(res, k))
    assert (len([p for p in res.plan.paths if p.k == 0]) == 1) if what == "s_clip_40um" else True


@pytest.mark.parametrize("what", ["s_clip_59um", "frame_59um_bars"])
def test_wide_walls_opt_in_loops_cover_walls_wider_than_one_line(prof_v02, what):
    """SPEC A.2 (default, Mike: single line): a 59 µm wall (≤ 2 droplets) gets ONE centreline — its 55 µm line
    covers ~93 %.  `classify(wide_walls="loops")` (opt-in only): the loops inset by line_width/2 + the centreline
    pieces they miss → ≥ 95 %."""
    from ajslice.slicer.classify import classify
    from ajslice.slicer.slice import slice_mesh
    poly = _s_clip(0.059) if what == "s_clip_59um" else _frame(0.059, 0.8, 0.4)
    layers = slice_mesh(_extrude(poly, 0.0, 0.01), prof_v02, prof_v02.layer_height_mm)
    d = prof_v02.line_width_mm
    for mode, lo in (("centreline", 0.0), ("loops", 0.95)):
        cls = classify(layers, prof_v02, wide_walls=mode)
        for L in layers:
            beads = shapely.union_all([shapely.LineString(p.vertices + ([p.vertices[0]] if p.closed else []))
                                       .buffer(d / 2) for p in cls.paths if p.k == L.k])
            sec = shapely.union_all(L.polygons)
            c = beads.intersection(sec).area / sec.area
            if mode == "loops":
                assert c >= lo, (L.k, c)
            elif what == "s_clip_59um":
                assert c < 0.95                                  # one 55 µm line cannot cover a 59 µm wall
                # (the 4-hole frame's branched cover with its tip pieces reaches ~100 % already)
    with pytest.raises(ValueError):
        classify(layers, prof_v02, wide_walls="zigzag")
