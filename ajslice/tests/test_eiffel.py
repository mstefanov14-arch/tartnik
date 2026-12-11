"""End-to-end on fixtures/eiffel_final.stl scaled to 750 µm."""
from __future__ import annotations

import time

import numpy as np
import pytest

from ajslice.io.stl import load_mesh, mesh_report, prepare_mesh, repair_if_needed, split_components
from ajslice.model import BuildPlan, Severity
from ajslice.rules.constraints import run_all_checks
from ajslice.slicer import classify, column_lean_report, layer_summary, mesh_overhang, slice_mesh

N_LAYERS = 200
HEIGHT_MM = 0.75


@pytest.fixture(scope="module")
def eiffel_prepared(eiffel_stl):
    t0 = time.perf_counter()
    m = load_mesh(eiffel_stl)
    rep = mesh_report(m)
    m, split_notes = split_components(m)
    m, repair_notes = repair_if_needed(m)
    m, note = prepare_mesh(m, target_height_mm=HEIGHT_MM)
    return dict(mesh=m, report=rep, split_notes=split_notes, repair_notes=repair_notes,
                note=note, t_load=time.perf_counter() - t0)


def test_eiffel_mesh_health(eiffel_prepared):
    rep = eiffel_prepared["report"]
    assert rep["faces"] == 162502
    assert rep["watertight"] and rep["winding_consistent"]
    assert rep["n_components"] == 5 and rep["largest_component_fraction"] > 0.999
    assert eiffel_prepared["split_notes"] and "4 tiny shell" in eiffel_prepared["split_notes"][0]
    assert eiffel_prepared["repair_notes"] == []
    m = eiffel_prepared["mesh"]
    assert m.bounds[1][2] == pytest.approx(HEIGHT_MM) and m.bounds[0][2] == pytest.approx(0.0)
    assert abs(m.bounds[0][0] + m.bounds[1][0]) < 1e-9
    assert "x0.0062" in eiffel_prepared["note"]


def test_eiffel_slice_classify_under_90s(eiffel_prepared, eiffel_profile, record_property):
    # T-c (process rule, design rule; changed 2026-11-14): "slice < 60 s, slice + classify < 90 s" became counts of
    # work — every plane is cut once and every layer classified once (the progress hooks of both steps); the seconds
    # are reported (record_property), not asserted
    m = eiffel_prepared["mesh"]
    cut, classified = [], []
    t0 = time.perf_counter()
    layers = slice_mesh(m, eiffel_profile, n_layers=N_LAYERS, on_layer=lambda d, n, k, _p: cut.append((d, n, k)))
    t_slice = time.perf_counter() - t0
    res = classify(layers, eiffel_profile, on_layer=lambda d, n, k, _p: classified.append((d, n, k)))
    t_total = time.perf_counter() - t0
    record_property("slice_s", round(t_slice, 2))
    record_property("slice_classify_s", round(t_total, 2))
    for done in (cut, classified):
        assert sorted(k for _, _, k in done) == list(range(N_LAYERS)), "each layer once, none twice"
        assert done[-1][:2] == (N_LAYERS, N_LAYERS) and {n for _, n, _ in done} == {N_LAYERS}

    summ = layer_summary(layers)
    assert summ["n_layers"] == N_LAYERS
    assert summ["dropped_subtrace"] > 1000          # the truss work is sub-trace at this scale
    assert summ["polygons_total"] > 0

    # base layer: exactly the four legs, each tracked as a pillar column from k=0
    assert len(layers[0].polygons) == 4
    base_cols = [c for c in res.columns if c.k_start == 0]
    assert len(base_cols) == 4
    assert sorted(c.id for c in base_cols) == ["P000", "P001", "P002", "P003"]
    assert all(c.layer_name == f"PILLAR_{c.id}" for c in base_cols)
    xs = sorted(round(c.base_xy[0], 3) for c in base_cols)
    assert xs[0] < 0 < xs[-1] and abs(xs[0] + xs[-1]) < 0.002   # symmetric about the origin
    for c in base_cols:
        assert eiffel_profile.arc_r_mm <= c.radius_mm <= 3 * eiffel_profile.arc_r_mm

    plan = BuildPlan("Eiffel_750um", eiffel_profile, layers=layers, columns=res.columns,
                     paths=res.paths, source_stl="eiffel_final.stl", scale_note=eiffel_prepared["note"])
    assert plan.predicted_features() > 0
    flags = run_all_checks(plan)
    assert any(f.code == "SUBTRACE" and f.severity == Severity.WARN for f in flags)
    assert res.flags[0].code == "CLASSIFY"
    rep = column_lean_report(res.columns, eiffel_profile.critical_angle_deg, eiffel_profile.layer_height_mm)
    assert len(rep) == len(res.columns) and all("min_lean_deg" in r for r in rep)


def test_eiffel_dense_layers_do_not_raise(eiffel_prepared, eiffel_profile):
    """The 6,000-segment frame layers around 40 % height must classify cleanly."""
    m = eiffel_prepared["mesh"]
    # first platform (~0.29–0.31 mm): the only solid cross-section of the mid tower.
    # At 750 µm it is a ~105 µm square → compact (≤ 4 droplets) → a pillar column by contract.
    # v1.6 D1, process rule: one Arc up to one line + 2 droplets (115 µm): 7 of the 8 sections are one column
    # (ArcR 40.7 µm, so it prints their width), the one wider than 115 µm prints traced, outline + fill (was 8 drops)
    layers = slice_mesh(m, eiffel_profile, z0=0.29, z1=0.31, n_layers=8)
    assert all(len(L.polygons) == 1 for L in layers)
    assert max(len(L.polygons[0].exterior.coords) for L in layers) > 200     # 257-vertex frame
    res = classify(layers, eiffel_profile)
    # v1.6 work-package fix 1 / fix 3 (coordinator 2026-11-11): was one column of 7 drops (k 0–2, 4–7), 1 outline + 1 fill.
    # work-package's per-layer ArcR grows 37.8 → 42.4 µm from k = 4 to 5, so the drop at 5 would print 4.6 µm past layer 4's
    # print (step 4.47 µm, ours) while the section at 5 lies inside layer 4's (0.00 µm): k = 5 prints traced, and k = 6
    # (its drop past the traced 5) too — 2 columns (k 0, 1, 2, 4 and k 7), 3 outlines + 3 fills (k 3, 5, 6)
    assert [[k for k, _, _ in c.centers] for c in res.columns] == [[0, 1, 2, 4], [7]]
    assert res.counts["strut_traced"] == 1 and res.counts["strut_drop_jut"] == 2
    assert sum(1 for p in res.paths if p.kind == "outline") == 3 and sum(1 for p in res.paths if p.kind == "fill") == 3
    step = eiffel_profile.layer_height_mm / np.tan(np.radians(eiffel_profile.critical_angle_deg))
    for k in (5, 6):                                   # the design itself does not jut there: traced, the verdict its own
        assert layers[k].polygons[0].difference(layers[k - 1].polygons[0].buffer(step)).area == 0.0
    # just above the platform the lattice is all sub-trace: every polygon dropped, none kept, no crash
    above = slice_mesh(m, eiffel_profile, z0=0.315, z1=0.33, n_layers=4)
    assert all(L.polygons == [] and L.dropped_subtrace > 50 for L in above)
    assert classify(above, eiffel_profile).paths == []
    # Scaled 4x (3 mm tower) the same platform is a 1,400-vertex fill region → outline + ONE raster path
    big, _ = prepare_mesh(m, scale=4.0)
    layers = slice_mesh(big, eiffel_profile, z0=1.16, z1=1.24, n_layers=8)
    assert all(len(L.polygons) == 1 for L in layers)
    assert max(len(L.polygons[0].exterior.coords) for L in layers) > 1000
    res = classify(layers, eiffel_profile)
    assert res.columns == []
    assert sum(1 for p in res.paths if p.kind == "outline") == 8
    fills = [p for p in res.paths if p.kind == "fill"]
    assert len(fills) == 8 and all(len(p.vertices) >= 10 for p in fills)
    for p in res.paths:
        assert len(p.vertices) == len(p.bulges) >= 2 and p.layer_name in ("OUTLINE", "FILL")


def test_eiffel_overhang_report(eiffel_prepared, eiffel_profile):
    rep = mesh_overhang(eiffel_prepared["mesh"], eiffel_profile.critical_angle_deg, eiffel_profile)
    assert 0.0 < rep.fraction_below < 1.0
    assert rep.verdict in ("printable", "fix needed")
    assert rep.face_mask.sum() == rep.n_faces_below
    assert rep.area_total_mm2 == pytest.approx(float(eiffel_prepared["mesh"].area))


# --------------------------------------------------------------------------- #
# v0.2: through the shared pipeline at the brief's settings (numbers recorded 2026-10-23, branch b1)
# --------------------------------------------------------------------------- #
import json

from ajslice import pipeline
from ajslice.model import ProcessProfile


def _prof(layer_um: float) -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=layer_um, critical_angle_deg=40.0)


# T-d / T-c (process rule, design rule; changed 2026-11-14): the two pipeline runs go through the test cache, and
# "the pipeline took < 90 s" became counts of work (`_check_work`): every layer cut, classified and rule-checked once;
# the seconds of a fresh run are reported (record_property), not asserted.
@pytest.fixture(scope="module")
def eiffel_750(eiffel_stl):
    from ajslice.tests.cachekit import cached_slice
    t0 = time.perf_counter()
    res = cached_slice(eiffel_stl, _prof(2.0), target_height_mm=0.75, thin="drop")  # Checkpoint 2 file; v0.6: the v0.5 drop mode (default now widens, process rule)
    return res, time.perf_counter() - t0


@pytest.fixture(scope="module")
def eiffel_4mm(eiffel_stl):
    from ajslice.tests.cachekit import cached_slice
    t0 = time.perf_counter()
    res = cached_slice(eiffel_stl, _prof(10.0), target_height_mm=4.0, thin="drop")  # v0.6: the v0.5 drop mode (default now widens, process rule)
    return res, time.perf_counter() - t0


def _check_work(s):
    """The pipeline's work (`summary()["work"]`): each of the plan's layers cut from the mesh once, classified once and
    rule-checked once; nothing re-sliced, no layer from a section stack; SUPPORT judged layers above layer 0 only."""
    w, n = s["work"], s["layers"]
    assert (w["layers_cut"], w["layers_classified"], w["layers_rule_checked"]) == (n, n, n)
    assert w["layers_from_sections"] == 0
    assert 0 < w["layers_support_checked"] <= n - 1 and w["deposits_support_checked"] == s["support"]["checked"]


def test_eiffel_750um_pipeline(eiffel_750, record_property):
    """750 µm tall, 2 µm layers, 30 µm droplet, 40° (300 µm nozzle): mostly unprintable — the right answer."""
    res, dt = eiffel_750
    s = res.summary()
    json.dumps(s)                                             # the console/app schema is JSON-able
    # 29 → 26 paths vs the first v0.2 run: the square platform frames at k = 66–69 are ring walls, now ONE
    # closed ring per layer (process rule) instead of a cut cycle + corner-spur paths.
    # Fix round (2026-10-23, after the blind test): 26 → 17 paths / 142 → 133 features — the leaning frame at
    # k = 74–76 (4 chained thick-wall rings per layer) is ONE leaning ring per layer (A3)
    # v0.4 (S3, 2026-10-24): 17 → 12 paths / 133 → 128 features — a one-hole thin section is always ONE closed
    # ring (process rule; the medial graph no longer has to be a single cycle): the platform frame at
    # k = 70–73 is one closed ring per layer (v0.3: two open halves of ~268 µm, plus a 12 µm stub at k = 71).
    # Eiffel 4 mm / 10 µm: the same 516 paths.
    # v1.6 work-package (D1, process rule; D2): 57 → 58 columns, 12 → 14 paths, 128 → 129 features (ours) — ArcR =
    # d/2 + (D − line)/2 moves where the widening breaks fall; one section wider than one Arc prints (115 µm) is traced
    assert (s["layers"], s["columns"], s["paths"], s["predicted_features"]) == (375, 58, 14, 129)
    assert s["dropped_subtrace"] == 24815
    assert s["closed_subtrace_holes"] == 47                   # A5: sub-trace holes printed over
    assert s["subtrace_area_fraction"] == pytest.approx(0.3389, abs=5e-4)
    assert s["overhang"]["fraction_below"] == pytest.approx(0.1734, abs=1e-4)   # (v0.4.1's 0.1732 band reverted)
    assert s["overhang"]["verdict"] == "fix needed"
    codes = s["flag_counts"]
    assert codes["fail:OVERHANG"] == 1 and codes["warn:SUBTRACE"] == 1 and codes.get("fail:ANGLE", 0) == 0
    assert codes["fail:SUPPORT"] == s["support"]["fail"] > 0  # columns that start above dropped trusses
    assert any(n.startswith("more than 5%") for n in s["notes"])
    assert {f["code"] for f in s["worst_flags"]} >= {"OVERHANG", "SUPPORT"}
    assert s["lean"]["n_columns"] == 58 and "[ASSUMED]" in s["lean"]["basis"]           # v1.6 work-package (was 57)
    _check_work(s)                                            # T-c (2026-11-14): was dt < 90 s
    record_property("pipeline_s", round(dt, 2))


def test_eiffel_4mm_pipeline(eiffel_4mm, record_property):
    """4 mm / 10 µm layers: v0.1 found 254 columns + 527 paths = 1,995 features; v0.2 agreed.
    Fix round (2026-10-23): 527 → 522 paths / 1,995 → 1,990 features — 39 holes narrower than the min trace
    are printed over (A5: 3 hole outlines + 1 raster zone at k = 61, 1 wall branch at k = 45); 254 → 267
    columns — at 13 places (the 4 legs at k = 24, 8 trusses at k = 58, the spire at k = 224) the next section's
    own drop would be 13.3–20.9 µm wider in ArcR than the drop below (> dz/tan 40° = 11.9 µm per 10 µm layer):
    the wider part starts a new column (widening break), its in-column step leaves ANGLE (424 → 415) and its
    first drop is SUPPORT's (radius-aware)."""
    res, dt = eiffel_4mm
    s = res.summary()
    # v0.3 fix round (P-F2): 522 → 516 paths / 1,990 → 1,984 features — the raster direction is now taken modulo
    # 180° and ties broken by the shape, not by rounding noise; at k = 25, 26, 43, 59 (square platforms, a frame)
    # v0.2.1 had picked the reversed direction (−90.16° vs 89.84°, 180° vs 0°, …) of the SAME rows, which chained
    # into 6 more fill zones.  Flag counts unchanged.
    # v0.8 (design rule, fill edges auto by default): 20 patterned sections (close neighbours) are inset by half a line
    # width — at k = 60 / 61 the shrunk fill zones need one raster zone fewer each: 516 → 514 paths / 1,984 → 1,982
    # features; with edge="contour" (v0.7) the counts are unchanged (parent check 2026-10-30).
    # v1.5 (E1, 2026-11-09): edges auto are decided per body over its whole height — every body is inset except the
    # 21 flat-pad bodies (7 fill sections stay on the contour), so 166 fill sections are inset instead of 20 and their
    # shrunk fill zones need fewer raster zones: 514 → 503 paths / 1,982 → 1,971 features; with edge="contour" the
    # counts are unchanged (516 / 1,984, as v0.7), and the flags of every rule below too (ours)
    # v1.6 work-package (2026-11-10; D1 per process rule): 267 → 243 columns, 503 → 602 paths, 1,971 → 1,969
    # features (ours) — the strut rule (review F2): 4 sections whose drop would miss them and 97 whose one drop covers
    # < 75 % print as walls / fills; D1: the columns take ArcR = d/2 + (D − line)/2, so the diagonal-truss steps that
    # FAIL ANGLE are 415 → 366, and no section is a near miss (no --pillar-max hint: nothing over the 120 µm limit is
    # one Arc's 115 µm); D2: no flat-pad bodies — every fill section is inset (166 → 173)
    # v1.6 work-package (2026-11-10; process rule "Check the true section"): 602 → 610 paths (ours) — 8 leaning
    # diagonal-truss sections at k = 44 whose one drop covers < 75 % of their TRUE section print as walls / fills
    # (strut_low_cover 97 → 105, STRUT_DROP 123 → 115); columns, features, ANGLE and dropped_subtrace unchanged.  With
    # thin="drop" (widening off) one ≈ 13 µm branch of a k = 44 wall (779 µm²) is skipped with its SUBTRACE WARN, as
    # every sub-trace part in that mode; the default (widen) skips nothing there (coordinator check, ours)
    # v1.6 work-package fix 1 / fix 3 (coordinator 2026-11-11): 610 → 614 paths (ours) — 4 drops whose printed disc would jut
    # past the layer below while their section does not print traced (strut_drop_jut 4); columns and features unchanged
    # (4 Arcs → 4 paths).  SUPPORT FAIL flags 515 → 390 and WARN 257 → 91 (fix 3: a step that FAILs ANGLE is ANGLE's;
    # fix 1), STRUT_DROP WARN 76 → 92; ANGLE 366 and the 272 FAIL layers unchanged
    assert (s["layers"], s["columns"], s["paths"], s["predicted_features"]) == (400, 243, 614, 1969)
    assert res.classify_counts["strut_drop_jut"] == 4
    # (v1.6 work-package, coordinator 2026-11-11: the 4 traced sections are fills with their outline inset, 173 → 177)
    assert res.classify_counts["edge_inset"] == 177 and res.classify_counts["edge_fallback"] == 0
    assert res.classify_counts["edge_contour"] == 0 and "edge_pad_bodies" not in res.classify_counts
    assert s["dropped_subtrace"] == 24429 and s["closed_subtrace_holes"] == 39
    # 2026-12-03 (1.8 F2, design rule, triage item 4): a column step past the allowed step is a warning while the column over
    # the last 2-5 layers stays within the angle (RULES P-4, as any section), its jut read on the printed discs: 47 of
    # the 366 truss steps (1.15-1.77 steps) are ANGLE warnings and 4 pass (their drop narrows); each checked with
    # rules.morph (scratch/f2/scan.py, ours); FAIL layers 272 → 271
    assert s["flag_counts"]["fail:ANGLE"] == 315              # the diagonal trusses (was 366)
    assert s["flag_counts"]["warn:ANGLE"] == 47
    assert s["lean"]["n_below_critical"] > 0
    assert s["compact_over_pillar_max"] == 0 and not any("--pillar-max" in n for n in s["notes"])
    w = s["worst_flags"]
    assert w and all(f["severity"] == "fail" for f in w[:3])
    assert {"ANGLE", "OVERHANG", "SUPPORT"} <= {f["code"] for f in w}   # codes interleave
    _check_work(s)                                            # T-c (2026-11-14): was dt < 90 s
    record_property("pipeline_s", round(dt, 2))


def test_eiffel_fast_engine_matches_trimesh(eiffel_prepared, eiffel_profile):
    """The touching-contour layers (k ≈ 40–59 at 2 µm) are where a DFS-order mistake shows up."""
    from ajslice.slicer.slice import section_polygons
    m, _ = prepare_mesh(eiffel_prepared["mesh"], target_height_mm=HEIGHT_MM)
    zs = 0.001 + 0.002 * np.arange(40, 60)
    sa, sb = {}, {}
    a = section_polygons(m, zs, min_trace_mm=0.03, engine="trimesh", stats=sa)
    b = section_polygons(m, zs, min_trace_mm=0.03, engine="fast", stats=sb)
    for (ka, da), (kb, db) in zip(a, b):
        assert da == db and len(ka) == len(kb)
        for pa, pb in zip(ka, kb):
            assert pa.symmetric_difference(pb).area <= 1e-12 * max(pa.area, 1e-12)
    assert sa["kept_area_mm2"] == pytest.approx(sb["kept_area_mm2"], rel=1e-12)
    # dropped area of prefiltered loops = oriented shoelace on the raw segments (stat only): ≤ 1e-6 rel
    assert sa["dropped_area_mm2"] == pytest.approx(sb["dropped_area_mm2"], rel=1e-6)
    assert sb["prefiltered"] > 0
