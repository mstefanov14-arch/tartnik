"""pipeline.slice_stl / slice_mesh_obj on the SYNTHETIC fixtures (fixtures/synthetic/, test fixtures — not data).

Profile throughout: 300 µm nozzle preset, droplet 30 µm, layer 2 µm [ASSUMED estimate], min trace 30 µm,
critical 40° (the brief's settings)."""
from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np
import pytest
import trimesh

from ajslice import pipeline
from ajslice.model import Severity
from ajslice.tests.test_v17_t2 import BOWL30, FULL_LAYERS, SHORT_LAYERS, sliced_bowl30, sliced_cone

FROZEN_KEYS = {"name", "source_stl", "scale_note", "profile", "provenance", "layers", "columns", "paths",
               "predicted_features", "predicted_features_with_cal_box", "dropped_subtrace", "overhang", "lean",
               "flag_counts", "worst_flags", "repairs", "notes"}
V02_KEYS = {"compact_over_pillar_max", "strut_width", "support", "subtrace_area_fraction", "open_contours",
            "classify_counts", "timings_s"}


def _codes(res, sev=None):
    return [f.code for f in res.plan.flags if sev is None or f.severity == sev]


def _mid(values):
    n = len(values)
    return values[n // 5: n - n // 5]


# --------------------------------------------------------------------------- #
# the four brief cases (+ the AJ300-native oblique variants)
# --------------------------------------------------------------------------- #
def test_vertical_cylinder(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02)
    s = res.summary()
    json.dumps(s)
    assert FROZEN_KEYS | V02_KEYS <= set(s)
    assert (s["layers"], s["columns"], s["paths"], s["predicted_features"]) == (200, 1, 0, 200)
    assert not _codes(res, Severity.FAIL) and not _codes(res, Severity.WARN)
    assert s["overhang"]["fraction_below"] == 0.0 and "OVERHANG" not in _codes(res)
    assert s["strut_width"]["columns"][0]["modelled_um"] == pytest.approx(60.0, rel=0.01)
    assert s["strut_width"]["columns"][0]["printed_um"] == pytest.approx(60.0, rel=0.01)
    assert "STRUT_WIDTH" not in _codes(res, Severity.INFO)          # modelled == printed
    # v1.6 D1 (2026-11-10): ArcR = d/2 + (D − line)/2 = 17.5 µm prints the Ø60 µm (was D/2 = 30 µm, process rule)
    assert res.plan.columns[0].radius_mm == pytest.approx(0.0175, rel=0.01)
    assert s["name"] == "SYNTH_cyl_vertical_d60_h400" and s["source_stl"] == "SYNTH_cyl_vertical_d60_h400.stl"


@pytest.mark.parametrize("name", ["SYNTH_cyl_tilt60_d60_h400", "SYNTH_cyl_oblique60_d60_h400"])
def test_60deg_cylinder_raises_neither(synth, prof_v02, name):
    res = pipeline.slice_stl(synth(name), prof_v02)
    assert len(res.plan.columns) == 1 and res.plan.paths == []
    c = res.plan.columns[0]
    assert float(np.median(c.lean_deg)) == pytest.approx(60.0, abs=1.0)
    assert min(_mid(c.lean_deg)) == pytest.approx(60.0, abs=1.0) and max(_mid(c.lean_deg)) == pytest.approx(60.0, abs=1.0)
    assert "ANGLE" not in _codes(res) and "OVERHANG" not in _codes(res) and "SUPPORT" not in _codes(res)
    assert not _codes(res, Severity.FAIL)
    assert res.overhang.fraction_below == 0.0
    row = res.lean_report[0]
    assert row["ok"] is True and row["min_lean_deg"] == pytest.approx(60.0, abs=1.0)


@pytest.mark.parametrize("name", ["SYNTH_cyl_tilt30_d60_h400", "SYNTH_cyl_oblique30_d60_h400"])
def test_30deg_cylinder_fails_angle_and_overhang(synth, prof_v02, name):
    res = pipeline.slice_stl(synth(name), prof_v02)
    assert len(res.plan.columns) == 1 and res.plan.paths == []
    c = res.plan.columns[0]
    assert float(np.median(c.lean_deg)) == pytest.approx(30.0, abs=1.0)
    assert min(_mid(c.lean_deg)) == pytest.approx(30.0, abs=1.0) and max(_mid(c.lean_deg)) == pytest.approx(30.0, abs=1.0)
    fails = _codes(res, Severity.FAIL)
    assert "ANGLE" in fails and "OVERHANG" in fails
    oh = [f for f in res.plan.flags if f.code == "OVERHANG"][0]
    assert res.overhang.fraction_below > prof_v02.surface_fail_fraction
    assert oh.k is not None and 0 <= oh.k < 200 and oh.xy_mm is not None
    lo, hi = res.mesh.bounds
    assert lo[0] - 1e-9 <= oh.xy_mm[0] <= hi[0] + 1e-9
    s = res.summary()
    assert {"ANGLE", "OVERHANG"} <= {f["code"] for f in s["worst_flags"][:4]}   # 199 ANGLEs cannot hide it
    assert s["lean"]["n_below_critical"] == 1
    w = s["lean"]["worst"][0]
    assert w["min_lean_deg"] < 40 and "min_lean_k" in w and "[ASSUMED]" in w["basis"]
    assert s["overhang"]["worst"]["angle_deg"] == pytest.approx(30.0, abs=1.0)


def test_100um_wall(synth, prof_v02):
    """The 100 µm wall (> 2 droplets) becomes ONE chained concentric polyline per layer ([ASSUMED] rule)."""
    res = pipeline.slice_stl(synth("SYNTH_wall_w100_l1000_h100"), prof_v02)
    s = res.summary()
    assert (s["layers"], s["columns"], s["paths"], s["predicted_features"]) == (50, 0, 50, 50)
    assert {p.kind for p in res.plan.paths} == {"wall"} and s["classify_counts"]["thick_wall"] == 50
    assert not _codes(res, Severity.FAIL) and not _codes(res, Severity.WARN)


def test_tilted_thin_strut_column_fails_angle(synth, prof_v02):
    """R1: Ø40 µm strut at 20° → one Column (not a wall) → ANGLE FAIL (20° < 40°)."""
    res = pipeline.slice_stl(synth("SYNTH_strut_tilt20_d40_h200"), prof_v02)
    assert len(res.plan.columns) == 1 and res.plan.paths == []
    c = res.plan.columns[0]
    assert float(np.median(c.lean_deg)) == pytest.approx(20.0, abs=1.0)
    assert "ANGLE" in _codes(res, Severity.FAIL)
    assert res.strut_width_mm[c.id] == pytest.approx(0.04, rel=0.02)
    sw = res.summary()["strut_width"]
    assert sw["n_wider_than_droplet"] == 1 and sw["columns"][0]["modelled_um"] == pytest.approx(40.0, rel=0.02)


# --------------------------------------------------------------------------- #
# R2 SUPPORT: bowls
# --------------------------------------------------------------------------- #
def test_bowl_steeper_than_critical_passes_support(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_bowl60_w50_h100"), prof_v02)
    assert len(res.plan.paths) == 50 and all(p.closed and p.kind == "wall" for p in res.plan.paths)
    assert "SUPPORT" not in _codes(res)
    assert res.support.n_checked == 49 and res.support.n_fail == res.support.n_warn == 0
    assert res.support.limit_um == pytest.approx(2.0 / math.tan(math.radians(40.0)), rel=1e-3)
    assert "OVERHANG" not in _codes(res)


def test_bowl_shallower_than_critical_fails_support(synth, prof_v02):
    res = sliced_bowl30(synth, prof_v02)      # T-d (process rule, design rule; 2026-11-14): the shared cached bowl
    sup = [f for f in res.plan.flags if f.code == "SUPPORT"]
    assert len(sup) == 49 and all(f.severity == Severity.FAIL for f in sup)
    assert sorted(f.k for f in sup) == list(range(1, 50))          # layer 0 (substrate) excluded
    for f in sup:
        assert f.feature_id and f.xy_mm is not None and "[ASSUMED]" in f.message
        off = float(re.search(r"≈([\d.]+) µm", f.message).group(1))
        assert off == pytest.approx(2.0 / math.tan(math.radians(30.0)), abs=0.35)   # 3.46 µm radial growth
    assert "OVERHANG" in _codes(res, Severity.FAIL)                # the mesh check agrees
    s = res.summary()
    assert s["support"]["fail"] == 49 and any(n.startswith("SUPPORT (R2)") for n in s["notes"])


def _ring_geometry(res):
    """Per layer: (k, closed?, kind, mean vertex radius µm, centre offset µm) of the single path."""
    per_k: dict = {}
    for p in res.plan.paths:
        per_k.setdefault(p.k, []).append(p)
    rows = []
    for k in sorted(per_k):
        assert len(per_k[k]) == 1, f"layer {k}: {len(per_k[k])} paths, expected ONE ring"
        p = per_k[k][0]
        v = np.asarray(p.vertices)
        c = v.mean(axis=0)
        rows.append((k, p.closed, p.kind, float(np.hypot(*(v - c).T).mean() * 1000), float(np.hypot(*c) * 1000)))
    return rows


@pytest.mark.parametrize("name, lean, support_fail", [("SYNTH_bowl60_w50_h100", 60.0, False),
                                                      ("SYNTH_bowl30_w50_h100", 30.0, True)])
def test_thin_bowl_is_one_closed_concentric_ring_per_layer(synth, prof_v02, name, lean, support_fail):
    """Mike 2026-10-23 20:43: a bowl wall is ONE continuous ring per layer; the next layer is a slightly larger
    concentric ring one per-layer step (dz·cot θ) away.  Never an open path, never inner + outer outlines."""
    # T-d (process rule, design rule; 2026-11-14): the 30° bowl is the shared cached slice
    res = sliced_bowl30(synth, prof_v02) if name == BOWL30 else pipeline.slice_stl(synth(name), prof_v02)
    rows = _ring_geometry(res)
    assert len(rows) == 50 and [r[0] for r in rows] == list(range(50))
    assert all(closed and kind == "wall" for _, closed, kind, _, _ in rows)
    assert not [p for p in res.plan.paths if p.kind == "outline"]
    radii = np.array([r[3] for r in rows])
    step = 2.0 / math.tan(math.radians(lean))                       # µm per 2 µm layer
    assert radii[0] == pytest.approx(225.0 + step / 2, abs=0.5)        # inner 200 + 25 µm, mid-layer z = 1 µm
    assert np.all(np.diff(radii) > 0)
    assert np.all(np.abs(np.diff(radii) - step) <= 0.10 * step)
    assert max(r[4] for r in rows) < 0.5                             # concentric (µm)
    fails = [f for f in res.plan.flags if f.code == "SUPPORT" and f.severity == Severity.FAIL]
    assert bool(fails) is support_fail
    assert res.plan.predicted_features() == 50


def test_support_skips_in_column_steps_but_checks_first_drops(prof_v02):
    """A column's own steps are ANGLE's job; a strut that starts in mid-air is SUPPORT's.  (v1.6 WP-A, plan item 2
    (2026-11-10): an in-column drop is exempt only where its ArcR and centre equal the layer below's; v1.6 WP-A4 fix 3
    (2026-11-11, one cause one verdict): a moving drop whose step already FAILs ANGLE is ANGLE's alone again — a 10°
    lean's steps; a moving drop whose step ANGLE passes stays SUPPORT's, test_v16_wpA4.)"""
    from ajslice.model import BuildPlan, Column, SliceLayer
    from ajslice.slicer.support import check_support
    layers = [SliceLayer(k=k, z_mm=0.001 + 0.002 * k) for k in range(4)]
    lean10 = Column("P000", [(k, 0.0114 * k, 0.0) for k in range(4)], radius_mm=0.015)   # 10° steps
    floating = Column("P001", [(2, 1.0, 0.0), (3, 1.0, 0.0)], radius_mm=0.015)
    plan = BuildPlan("t", prof_v02, layers=layers, columns=[lean10, floating])
    rep = check_support(plan)
    # v1.6 work-package fix 3 (2026-11-11, one cause one verdict; reverts the SUPPORT part of 55799dc): P000's 10° steps FAIL
    # ANGLE, so SUPPORT does not repeat them (1.5's expectation); P001 still FAILs as floating
    assert [(f.feature_id, f.k) for f in rep.flags] == [("P001", 2)]
    from ajslice.rules.constraints import check_columns
    assert [(f.code, f.k) for f in check_columns(plan) if f.feature_id == "P000" and f.severity == Severity.FAIL] \
        == [("ANGLE", 1), ("ANGLE", 2), ("ANGLE", 3)]                          # P000's steps still FAIL, as ANGLE
    # v1.3 (item 2, 2026-11-06): the verdict is unchanged (FAIL, floating); the reach is now measured from P000's
    # PRINTED drop below (ArcR 15 + droplet / 2 = 30 µm — maintainer 01:50: support counts real drops), 15 µm less than ≈988
    # v1.6 M1 (work-package, process rule: an R15 drop prints 55 µm): P000's printed drop is one line wide (radius
    # 27.5 µm, was ArcR + d/2 = 30), so the reach is 2.5 µm longer (was ≈973.6)
    # v1.6 work-package (plan item 1): P001's own drop counts with its printed disc too (radius 27.5 µm, was ArcR 15), so its
    # far edge is 12.5 µm further out: ≈976.1 → ≈988.6 µm, over a 2,372 µm² region (was 706, the ArcR disc)
    assert rep.flags[0].severity == Severity.FAIL and "≈988.6" in rep.flags[0].message   # 1 mm from P000's drop
    plan.columns = [floating]                                     # now layer 1 is empty below P001
    rep = check_support(plan)
    assert len(rep.flags) == 1 and "nothing is deposited on layer 1" in rep.flags[0].message


# --------------------------------------------------------------------------- #
# degenerate inputs: never an exception, always a note
# --------------------------------------------------------------------------- #
def test_open_cap_mesh(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_open_cap_cyl_d60_h400"), prof_v02)
    assert res.repairs and any("not watertight" in r for r in res.repairs)
    assert len(res.plan.columns) == 1 and res.plan.predicted_features() == 200


def test_open_strip_mesh(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_open_strip_cyl_d60_h400"), prof_v02)
    s = res.summary()
    assert s["predicted_features"] == 0 and s["open_contours"] == 200
    assert any("open contour" in n for n in s["notes"]) and any(n.startswith("0 printable") for n in s["notes"])
    # fix round A4: an open mesh that loses its area is a FLAG (the CLI's FAIL/WARN count), not only a note
    om = [f for f in res.plan.flags if f.code == "OPEN_MESH"]
    assert len(om) == 1 and om[0].severity == Severity.FAIL and om[0].k == 0
    assert "200 open contour(s) in 200 layer(s)" in om[0].message and "0 printable" in om[0].message
    assert s["flag_counts"]["fail:OPEN_MESH"] == 1


def test_open_mesh_that_keeps_features_warns(prof_v02):
    """A pillar with an unrepairable gap next to an intact one: features remain → OPEN_MESH is a WARN."""
    a = trimesh.creation.cylinder(radius=0.03, height=0.04, sections=32)
    keep = np.ones(len(a.faces), bool)
    keep[:6] = False
    a = trimesh.Trimesh(a.vertices, a.faces[keep], process=False)
    b = trimesh.creation.cylinder(radius=0.03, height=0.04, sections=32)
    b.apply_translation([0.5, 0.0, 0.0])
    res = pipeline.slice_mesh_obj(trimesh.util.concatenate([a, b]), prof_v02, name="half_open")
    om = [f for f in res.plan.flags if f.code == "OPEN_MESH"]
    assert res.plan.predicted_features() == 20 and len(om) == 1 and om[0].severity == Severity.WARN
    assert res.summary()["open_contours"] == 20


def test_mesh_below_z0(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_below_z0_cyl_d60_h400"), prof_v02)
    assert res.mesh.bounds[0][2] == pytest.approx(0.0)
    assert "below z=0" in res.scale_note and any("below z = 0" in n for n in res.notes)
    assert len(res.plan.columns) == 1 and res.plan.predicted_features() == 200


def test_zero_height_mesh(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_flat_square_1mm"), prof_v02)
    s = res.summary()
    json.dumps(s)
    assert s["layers"] == 0 and s["predicted_features"] == 0
    assert any("zero-height" in n for n in s["notes"])


def test_everything_subtrace(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_tiny_cyl_d6_h40"), prof_v02, thin="drop")  # v0.6: the v0.5 drop mode (default now widens, process rule)
    s = res.summary()
    assert s["layers"] == 20 and s["predicted_features"] == 0 and s["dropped_subtrace"] == 20
    assert s["subtrace_area_fraction"] == pytest.approx(1.0)
    assert any("every contour is narrower" in n for n in s["notes"]) and any("min-scale" in n for n in s["notes"])
    assert "SUBTRACE" in _codes(res, Severity.WARN)


def test_empty_mesh_and_scaling_errors(prof_v02):
    """Fix round A4: what cannot be sliced raises a clear ValueError BEFORE slicing (the CLI prints one
    `error:` line, exit 2) instead of writing an empty .lsp."""
    with pytest.raises(ValueError, match="empty mesh"):
        pipeline.slice_mesh_obj(trimesh.Trimesh(), prof_v02, name="empty")
    m = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    for kw, why in ((dict(target_height_mm=-0.005), "target height must be a positive number .got -5 um"),
                    (dict(target_height_mm=0.0), "target height"), (dict(target_height_mm=float("nan")), "target height"),
                    (dict(scale=0.0), "scale must be a positive"), (dict(scale=-2.0), "scale"),
                    (dict(target_height_mm=0.1, scale=2.0), "not both")):
        with pytest.raises(ValueError, match=why):
            pipeline.slice_mesh_obj(m, prof_v02, **kw)


@pytest.mark.parametrize("content", [b"", b"\x00\x01garbage" * 300, b"solid x\nendsolid x\n"],
                         ids=["empty", "garbage", "no-facets"])
def test_unreadable_mesh_file_raises(tmp_path, prof_v02, content):
    f = tmp_path / "SYNTH_bad.stl"
    f.write_bytes(content)
    with pytest.raises(ValueError, match="SYNTH_bad.stl: no triangles|not a mesh"):
        pipeline.slice_stl(f, prof_v02)
    with pytest.raises(FileNotFoundError):
        pipeline.slice_stl(tmp_path / "missing.stl", prof_v02)


# --------------------------------------------------------------------------- #
# OVERHANG severity band, summary details, fixtures integrity
# --------------------------------------------------------------------------- #
def test_overhang_warn_band(prof_v02):
    """0 < failing fraction ≤ 1 %  → OVERHANG WARN (not FAIL)."""
    big = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    big.apply_translation([0.0, 0.0, 0.5])
    ledge = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
    ledge.apply_translation([0.525, 0.0, 0.6])            # a small shelf on the side, bottom face at 0° in mid-air
    res = pipeline.slice_mesh_obj(trimesh.util.concatenate([big, ledge]), prof_v02, name="ledge")
    oh = [f for f in res.plan.flags if f.code == "OVERHANG"]
    assert len(oh) == 1 and oh[0].severity == Severity.WARN
    assert 0 < res.overhang.fraction_below <= 0.01
    assert oh[0].xy_mm[0] == pytest.approx(0.5, abs=0.01)    # 0.525 − 0.025 (bbox centred on the origin)


def test_worst_flags_interleave_and_dedupe(synth, prof_v02):
    res = pipeline.slice_stl(synth("SYNTH_cyl_tilt30_d60_h400"), prof_v02)
    w = res.worst_flags()
    codes = [f.code for f in w]
    assert codes.count("ANGLE") == 1                          # one per feature id per code
    assert set(codes) >= {"ANGLE", "OVERHANG"} and all(f.severity == Severity.FAIL for f in w[:2])


def test_compact_over_pillar_max_note(prof_v02):
    """Ø128 µm pillars (Mike's as-printed size) exceed the 120 µm default → counted + --pillar-max hint.

    v1.6 D1, Mike 2026-11-10 11:49: one Arc prints a post to size up to one line + 2 droplets (115 µm), so the
    Ø128 µm post is no near miss — no hint; with --pillar-max 130 it prints traced (outline + fill, solid) rather
    than as one Arc.  The hint stands where a higher limit would make columns: Ø110 µm posts under a 100 µm limit."""
    from dataclasses import replace
    cyl = trimesh.creation.cylinder(radius=0.064, height=0.04, sections=64)
    res = pipeline.slice_mesh_obj(cyl, prof_v02, name="pillar128")
    s = res.summary()
    assert s["columns"] == 0 and s["compact_over_pillar_max"] == 0
    assert not [n for n in s["notes"] if "--pillar-max" in n]
    res2 = pipeline.slice_mesh_obj(cyl, replace(prof_v02, pillar_max_diam_um=130.0), name="pillar128")
    s2 = res2.summary()
    assert s2["columns"] == 0 and s2["compact_over_pillar_max"] == 0 and res2.classify_counts["strut_traced"] == 20
    c110 = trimesh.creation.cylinder(radius=0.055, height=0.04, sections=64)
    s3 = pipeline.slice_mesh_obj(c110, replace(prof_v02, pillar_max_diam_um=100.0), name="pillar110").summary()
    assert s3["columns"] == 0 and s3["compact_over_pillar_max"] == 20
    assert s3["compact_over_pillar_max_diam_um"][0] == pytest.approx(109.9, abs=0.5)
    note = [n for n in s3["notes"] if "--pillar-max" in n][0]
    assert "pillar_max_diam 100" in note and "--pillar-max 111" in note
    s4 = pipeline.slice_mesh_obj(c110, replace(prof_v02, pillar_max_diam_um=112.0), name="pillar110").summary()
    assert s4["columns"] == 1 and s4["compact_over_pillar_max"] == 0
    assert s4["strut_width"]["columns"][0]["modelled_um"] == pytest.approx(109.9, abs=0.5)


def test_summary_timings_and_profile(synth, prof_v02):
    s = pipeline.slice_stl(synth("SYNTH_cyl_vertical_d60_h400"), prof_v02).summary()
    assert {"load", "slice", "classify", "support", "overhang", "total"} <= set(s["timings_s"])
    assert s["profile"]["pillar_max_diam_um"] == pytest.approx(120.0)
    assert any("layer_height_um" in line and "[ASSUMED]" in line for line in s["provenance"])


def test_committed_fixtures_match_generator(make_synthetic, synth):
    """fixtures/synthetic/*.stl are what fixtures/make_synthetic.py builds (and are marked SYNTHETIC): the committed
    bytes match the MANIFEST hashes, and a fresh build has the same triangles to 1e-12 mm.  Byte identity of a fresh
    build is not required: values like 0.03 * cos(pi/2) ~ 1.8e-18 mm come out with different noise bits from
    Linux's and Windows' maths libraries (seen on the v0.5.3 Windows selftest, 2026-10-28)."""
    manifest = json.loads((synth("SYNTH_cyl_vertical_d60_h400").parent / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["is_synthetic"] is True
    built = make_synthetic.build()
    assert set(f"{n}.stl" for n in built) == set(manifest["files"])
    for name, (mesh, _) in built.items():
        data = make_synthetic.stl_bytes(mesh)
        committed = synth(name).read_bytes()
        assert data[:20] == b"SYNTHETIC TEST FIXTU" and data[:84] == committed[:84]          # header + count
        assert hashlib.sha256(committed).hexdigest() == manifest["files"][f"{name}.stl"]["sha256"]
        if data != committed:
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            got, want = np.frombuffer(data[84:], rec), np.frombuffer(committed[84:], rec)
            assert len(got) == len(want) and np.array_equal(got["a"], want["a"]), name
            assert np.allclose(got["v"], want["v"], rtol=0, atol=1e-12), name
            assert np.allclose(got["n"], want["n"], rtol=0, atol=1e-6), name


# v1.6 D1 (2026-11-10): ArcR = d/2 + (D − line)/2, at least d/2 — a strut under one line prints one line wide and the
# INFO says so (was "point drop" at Ø20 µm); one Arc up to one line + 2 droplets (115 µm; process rule) and a
# wider post up to the 120 µm limit prints traced, so no column is capped (was Ø120 µm → ArcR 45 µm "capped"): Ø45 µm
# is the second narrow case
@pytest.mark.parametrize("diam_um, r_um, why", [(20.0, 15.0, "narrower than one line"),
                                                (45.0, 15.0, "narrower than one line")])
def test_arc_radius_clamp(prof_v02, diam_um, r_um, why):
    """ArcR = D/2 clamped to [droplet/2, 3 x droplet/2] (Mike 2026-10-23); both ends raise STRUT_WIDTH INFO."""
    import dataclasses
    # a sub-droplet strut only survives the sub-trace filter if min trace < droplet (user setting)
    prof = dataclasses.replace(prof_v02, min_trace_um=15.0) if diam_um < prof_v02.droplet_um else prof_v02
    cyl = trimesh.creation.cylinder(radius=diam_um / 2000.0, height=0.04, sections=64)
    res = pipeline.slice_mesh_obj(cyl, prof, name="Clamp")
    assert len(res.plan.columns) == 1
    assert res.plan.columns[0].radius_mm == pytest.approx(r_um / 1000.0, rel=1e-6)
    msgs = [f.message for f in res.plan.flags if f.code == "STRUT_WIDTH"]
    assert msgs and why in msgs[0]


# --------------------------------------------------------------------------- #
# fix round 2026-10-23 (after the blind test): A1–A7 — SYNTHETIC meshes built here (test fixtures)
# --------------------------------------------------------------------------- #
def _revolve(profile_rz, n_sec=128):
    """Closed solid of revolution of a closed (r, z) polygon (mm, all r > 0) about Z."""
    P = list(profile_rz)
    phis = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    V = [(r * math.cos(p), r * math.sin(p), z) for r, z in P for p in phis]
    F = []
    for j in range(len(P)):
        j2 = (j + 1) % len(P)
        for i in range(n_sec):
            i2 = (i + 1) % n_sec
            a, b, c, d = j * n_sec + i, j * n_sec + i2, j2 * n_sec + i2, j2 * n_sec + i
            F += [(a, b, c), (a, c, d)]
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _cone(angle_deg, width_um, r0=0.3, h=0.1, n_sec=128):
    """Frustum wall leaning OUTWARD at angle_deg, horizontal width width_um, inner radius r0 at z = 0."""
    c, w = 1.0 / math.tan(math.radians(angle_deg)), width_um / 1000.0
    return _revolve([(r0, 0.0), (r0 + w, 0.0), (r0 + w + h * c, h), (r0 + h * c, h)], n_sec)


def _support_fail_ks(res):
    return sorted({f.k for f in res.plan.flags if f.code == "SUPPORT" and f.severity == Severity.FAIL})


# T-a / T-d (process rule, design rule; changed 2026-11-14): the A1 cones are 20 layers tall (same angle, width and
# 2 µm layers) and sliced once through the test cache (`test_v17_t2.sliced_cone`, shared with test_support.py); the
# 1.6.0 bodies at 50 layers, unchanged, are the `nightly` twins `..._50_layers` below.
def _check_printable_cone(res, angle):
    assert not _support_fail_ks(res)
    assert len({len(p.vertices) for p in res.plan.paths}) == 1          # one vertex count on every layer
    radii = [float(np.hypot(*np.asarray(p.vertices).T).mean()) * 1000 for p in sorted(res.plan.paths, key=lambda p: p.k)]
    assert np.allclose(np.diff(radii), 2.0 / math.tan(math.radians(angle)), rtol=2e-3)


def _check_wall_below_critical(res, angle, n_layers):
    assert _support_fail_ks(res) == list(range(1, n_layers))
    off = float(re.search(r"≈([\d.]+) µm", [f for f in res.plan.flags if f.code == "SUPPORT"][10].message).group(1))
    assert off == pytest.approx(2.0 / math.tan(math.radians(angle)), abs=0.01)


@pytest.mark.parametrize("angle, width, n_sec", [(45, 55, 128), (45, 55, 64), (50, 40, 128), (41, 50, 128)])
def test_a1_printable_cone_has_no_false_support_fail(prof_v02, angle, width, n_sec):
    """A1: a wall steeper than critical steps dz·cot θ ≤ dz/tan θc per layer; the ring centreline is rebuilt
    from the slice's own vertices (no Voronoi wobble) and simplified only by tol/25, so every layer keeps
    the same vertex angles and the measured step equals the analytic one (41°: 2.30 µm vs 2.38 µm)."""
    res = sliced_cone(prof_v02, angle, width, SHORT_LAYERS, n_sec=n_sec)
    assert len(res.plan.layers) == SHORT_LAYERS
    _check_printable_cone(res, angle)


@pytest.mark.nightly
@pytest.mark.parametrize("angle, width, n_sec", [(45, 55, 128), (45, 55, 64), (50, 40, 128), (41, 50, 128)])
def test_a1_printable_cone_has_no_false_support_fail_50_layers(prof_v02, angle, width, n_sec):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    res = pipeline.slice_mesh_obj(_cone(angle, width, n_sec=n_sec), prof_v02, name="cone", center_xy=False)
    assert len(res.plan.layers) == FULL_LAYERS
    _check_printable_cone(res, angle)


@pytest.mark.parametrize("angle", [39, 35, 30])
def test_a1_every_wall_below_critical_still_fails(prof_v02, angle):
    res = sliced_cone(prof_v02, angle, 50, SHORT_LAYERS)
    _check_wall_below_critical(res, angle, SHORT_LAYERS)          # every layer from k = 1 on: 1 … 19


@pytest.mark.nightly
@pytest.mark.parametrize("angle", [39, 35, 30])
def test_a1_every_wall_below_critical_still_fails_50_layers(prof_v02, angle):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    res = pipeline.slice_mesh_obj(_cone(angle, 50), prof_v02, name="cone", center_xy=False)
    _check_wall_below_critical(res, angle, FULL_LAYERS)


def test_a1_support_uses_below_critical(prof_v02):
    """At exactly the critical angle the step equals dz/tan θc: not a FAIL (ProcessProfile.below_critical)."""
    res = sliced_cone(prof_v02, 40, 50, SHORT_LAYERS, name="cone40")
    assert len(res.plan.layers) == SHORT_LAYERS
    assert not _support_fail_ks(res)


@pytest.mark.nightly
def test_a1_support_uses_below_critical_50_layers(prof_v02):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    res = pipeline.slice_mesh_obj(_cone(40, 50), prof_v02, name="cone40", center_xy=False)
    assert not _support_fail_ks(res)


def test_a2_class_change_fill_to_thick_wall_fails(prof_v02, monkeypatch):
    """A2: a solid disc (fill, outline bead centred on the contour) under a 100 µm wall leaning out at 30°
    (leaning ring / thick wall, bead edge ON the contour).  Unclipped, the outline's outer half-bead hid the
    first step; the design-clipped comparison sees the 3.46 µm step on every layer from the class change on."""
    c = 1.0 / math.tan(math.radians(30))
    # outer wall leans from z = 7 µm (the k = 3 plane), the disc top / hole start at z = 8 µm: k = 0–3 disc,
    # k = 4 the first annulus, a full 2·cot 30° = 3.46 µm outside the disc's contour at k = 3
    prof = [(1e-4, 0.0), (0.25, 0.0), (0.25, 0.007), (0.25 + 0.043 * c, 0.05), (0.15 + 0.042 * c, 0.05),
            (0.15, 0.008), (1e-4, 0.008)]
    res = pipeline.slice_mesh_obj(_revolve(prof), prof_v02, name="disc_wall", center_xy=False)
    kinds = {p.k: p.kind for p in res.plan.paths if p.kind != "fill"}
    assert kinds[3] == "outline" and kinds[4] == "wall"                    # the class changes at k = 4
    fails = _support_fail_ks(res)
    # v0.4.2 (parent, process rule: angled builds by their 5-layer triangle): the lean starts from a vertical
    # run, so the triangle drops below 40° at k = 7 (4 × 3.46 µm > 5 × 2.38 µm); the class change hides nothing
    assert fails[:3] == [7, 8, 9] and not set(fails) & {1, 2, 3, 4, 5, 6}
    msg = [f.message for f in res.plan.flags if f.code == "SUPPORT" and f.k == 7][0]
    assert float(re.search(r"≈([\d.]+) µm", msg).group(1)) == pytest.approx(2 * c, abs=0.02)


@pytest.mark.parametrize("what", ["pillar", "tube"])
def test_a2_deposit_sitting_on_a_pad_is_supported(prof_v02, what):
    """A vertical pillar / tube standing inside a pad sits on solid, designed material: no SUPPORT flag
    (the bead centres below are a raster/spiral 15 µm apart — a pure centre-to-centre rule would FAIL it)."""
    pad = trimesh.creation.cylinder(radius=0.3, height=0.02, sections=96)
    pad.apply_translation([0, 0, 0.01])
    if what == "pillar":
        top = trimesh.creation.cylinder(radius=0.03, height=0.04, sections=64)
    else:
        top = trimesh.creation.annulus(r_min=0.1, r_max=0.15, height=0.04, sections=96)
    top.apply_translation([0.05, 0.0, 0.04])
    res = pipeline.slice_mesh_obj(trimesh.util.concatenate([pad, top]), prof_v02, name="on_pad", center_xy=False)
    assert res.plan.predicted_features() > 20
    assert not [f for f in res.plan.flags if f.code == "SUPPORT"]


@pytest.mark.parametrize("angle", [45, 50])
def test_a3_leaning_50um_wall_is_one_closed_ring(prof_v02, angle):
    """A3: a cone wall 50 µm thick normal to the wall slices 50/sin θ wide (70.7 / 65.3 µm > 2 droplets);
    un-tilted by its lean (true width = slice width × sin θ = 50 µm ≤ 60 µm) it is ONE closed ring per layer,
    offset δ = clamp(2d − w/2, d/2, w/2) into the wall from the down-facing (outer) contour."""
    w = 50.0 / math.sin(math.radians(angle))
    res = pipeline.slice_mesh_obj(_cone(angle, w), prof_v02, name="cone", center_xy=False)
    assert len(res.plan.paths) == 50 and all(p.kind == "wall" and p.closed for p in res.plan.paths)
    assert res.classify_counts["leaning_ring_wall"] == 50 and not _support_fail_ks(res)
    p = sorted(res.plan.paths, key=lambda p: p.k)
    r0 = float(np.hypot(*np.asarray(p[0].vertices).T).max()) * 1000
    delta = min(max(60.0 - w / 2.0, 27.5), w / 2.0)       # v1.6 D3: the floor is half the 55 µm line (was d/2 = 15)
    outer0 = 300.0 + w + 1.0 / math.tan(math.radians(angle))              # outer radius at z = 1 µm
    assert r0 == pytest.approx(outer0 - delta, abs=0.05)


def test_a3_vertical_and_plate_sections_are_not_rings(prof_v02):
    """No lean → no un-tilt: a vertical 90 µm tube stays a thick wall (chained rings); so does a flat plate.
    v0.4.1 (parent): 80 → 90 µm — a one-hole wall ≤ 1.5 line widths (82.5 µm) is now ONE ring (test_v041.py)."""
    tube = trimesh.creation.annulus(r_min=0.3, r_max=0.39, height=0.02, sections=128)
    res = pipeline.slice_mesh_obj(tube, prof_v02, name="tube")
    assert res.classify_counts["leaning_ring_wall"] == 0 and res.classify_counts["thick_wall"] == 10


def test_a5_subtrace_hole_is_printed_over(prof_v02):
    """A5: a 6 µm hole in a Ø400 µm pad is narrower than the 30 µm min trace — filled, counted, noted."""
    pad = _revolve([(0.003, 0.0), (0.2, 0.0), (0.2, 0.01), (0.003, 0.01)], 96)
    res = pipeline.slice_mesh_obj(pad, prof_v02, name="pad_hole", center_xy=False)
    s = res.summary()
    assert s["closed_subtrace_holes"] == 5 and s["closed_subtrace_hole_area_mm2"] == pytest.approx(5 * math.pi * 0.003 ** 2, rel=0.01)
    assert not [p for p in res.plan.paths if p.id.startswith("H")]          # no hole outline
    assert s["predicted_features"] == 10                                    # outline + spiral per layer
    assert any("5 hole(s) narrower than the 30 µm min trace were printed over" in n for n in s["notes"])
    wide = _revolve([(0.05, 0.0), (0.2, 0.0), (0.2, 0.01), (0.05, 0.01)], 96)          # 100 µm hole: kept
    s2 = pipeline.slice_mesh_obj(wide, prof_v02, name="pad_hole", center_xy=False).summary()
    assert s2["closed_subtrace_holes"] == 0


@pytest.mark.parametrize("stem, name", [("pièce", "piece"), ("Größe 2", "Grosse_2"), ("60µm pillar", "M_60um_pillar"),
                                        ("2D part", "M_2D_part"), ("my-part v2", "my_part_v2"), ("Pad_2D", "Pad_2D"),
                                        ("東京", "Sliced_part"), ("ÆØ-1", "AEO_1")])
def test_a6_safe_command_name_folds_to_ascii(stem, name):
    from ajslice.rules.constraints import validate_name
    assert pipeline.safe_command_name(stem) == name
    validate_name(name)                                                     # raises on an illegal name


def test_bowl_tip_widening_strut_starts_a_new_column(prof_v02):
    """A compact section that widens faster than the critical angle allows (Ø60 → Ø104 µm in one 2 µm layer,
    the tip of a bowl) is not one strut: the wider drop starts a new column, ArcR 45 µm on ArcR 30 µm below
    → SUPPORT FAIL.  v0.4: SUPPORT judges the cross-sections (routing-independent), so the step quoted is the
    design's — the Ø104 µm section reaches 52 − 30 = 22 µm beyond the Ø60 µm one (v0.2–v0.3 quoted the drops'
    15 µm ArcR difference).  A gently tapering strut stays one."""
    prof = [(1e-4, 0.0), (0.030, 0.0), (0.030, 0.002), (0.052, 0.002), (0.052, 0.004), (1e-4, 0.004)]
    res = pipeline.slice_mesh_obj(_revolve(prof, 64), prof_v02, name="tip", center_xy=False)
    # v1.6 D1 (2026-11-10; process rule): ArcR = d/2 + (D − line)/2 so each drop prints its section — Ø60 µm
    # → ArcR 17.5 µm, Ø104 µm → 39.5 µm (was 30 / 45 µm); still a widening break and one SUPPORT FAIL on P001 at k = 1:
    # its first drop (printed Ø104 µm) reaches 52 − 30 = 22 µm past P000's printed Ø60 µm drop in one layer, past three
    # allowed steps (was ≈7.0 µm: 1.5's drops printed 15 µm wider than their section)
    assert [len(c.centers) for c in res.plan.columns] == [1, 1]
    assert [round(c.radius_mm * 1000, 1) for c in res.plan.columns] == [17.5, 39.5]
    sup = [f for f in res.plan.flags if f.code == "SUPPORT"]
    assert len(sup) == 1 and sup[0].k == 1 and sup[0].feature_id == "P001" and "≈22.0" in sup[0].message
    assert sup[0].severity == Severity.FAIL
    taper = _revolve([(1e-4, 0.0), (0.04, 0.0), (0.03, 0.04), (1e-4, 0.04)], 64)        # narrows upward
    assert len(pipeline.slice_mesh_obj(taper, prof_v02, name="taper").plan.columns) == 1


def test_overhang_at_exactly_critical_is_not_counted(prof_v02):
    """The mesh check uses the same float-noise rule as ANGLE / SUPPORT (model.ANGLE_EPS_DEG)."""
    from ajslice.slicer.overhang import mesh_overhang
    m = _cone(40, 50)
    inner_down = mesh_overhang(m, 40.0, prof_v02)
    assert inner_down.fraction_below == 0.0
    assert mesh_overhang(m, 40.5, prof_v02).fraction_below > 0
