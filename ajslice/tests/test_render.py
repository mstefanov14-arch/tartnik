"""
Tests for ajslice.render (v0.4): the render scene (no bpy) and the Blender build script
(through the bpy module when it is installed; skipped otherwise).

Geometry here is synthetic (trimesh-built or the committed SYNTH_ fixtures) — test fixtures, not data.
The arcs in the scene are checked against the .lsp the emitter writes, the geometry against the app's 3D
build-up view (preview.buildup), the layer status against SliceResult.layer_status(), the explanations against
the real SliceResult.explain_layer() (v0.4).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from ajslice.explain import LayerExplain, OverhangSpot
from ajslice.generators import pad_2d, pillar_grid, wavy_wall
from ajslice.model import ProcessProfile
from ajslice.render import scene_json as sj
from ajslice.rules.constraints import run_all_checks

REPO = Path(__file__).resolve().parents[2]
HAS_BPY = importlib.util.find_spec("bpy") is not None
needs_bpy = pytest.mark.skipif(not HAS_BPY, reason="bpy not installed (pip install bpy==5.2.2)")


def _prof() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _grid_plan():
    """Two columns: vertical (90°) and leaning 30° (< 40° critical → ANGLE FAIL from layer 1 on)."""
    plan = pillar_grid(_prof(), layers=6, cell_gap_mm=0.3, rows=1, col_angles_deg=[90.0, 30.0], name="GRID_TEST")
    run_all_checks(plan)
    return plan


# --------------------------------------------------------------------------- #
# arcs, status, bead — parametric plan
# --------------------------------------------------------------------------- #
def test_grid_scene_arcs_status_bead():
    plan = _grid_plan()
    S = sj.plan_to_scene(plan)
    assert sj.validate_scene(S) == []
    assert S["format"] == sj.SCENE_FORMAT and S["version"] == sj.SCENE_VERSION and S["units"] == "um"
    assert S["n_layers"] == 6 and S["n_arcs"] == 12 and S["n_paths"] == 0
    assert S["bead"]["radius_um"] == 15.0 and S["bead"]["height_um"] == 2.0 and "[ASSUMED]" in S["bead"]["note"]
    assert "droplet / 2" in S["bead"]["radius_note"]
    # One trace = 50-60 µm (preset 55 µm); a pillar layer = disc of outer diameter 2·ArcR
    assert S["line_width_um"] == 55.0 and S["profile"]["line_width_um"] == 55.0
    assert S["pillar"]["model"] == "disc" and S["pillar"]["height_um"] == 2.0 and "2R" in S["pillar"]["note"]
    assert "parametric" in S["status_source"]
    dx_um = 2.0 / math.tan(math.radians(30.0))
    for k, L in enumerate(S["layers"]):
        assert L["z_um"] == pytest.approx((k + 0.5) * 2.0)
        a0 = (k * 90.0) % 360.0
        for a in L["arcs"]:
            assert a["a0"] == pytest.approx(a0) and a["a1"] == pytest.approx(a0 + 350.0)
            assert a["r"] == pytest.approx(15.0)
        lean = next(a for a in L["arcs"] if a["id"] == "C1R0")
        assert lean["c"][0] == pytest.approx(300.0 + k * dx_um, abs=1e-3)
        # ANGLE counts on the upper layer of each step: layer 0 ok, layers 1..5 fail
        assert L["status"] == ("ok" if k == 0 else "fail")
        assert ("ANGLE" in L["codes"]) == (k > 0)
    json.loads(json.dumps(S))                                       # plain JSON types only


def test_grid_arcs_equal_the_emitted_lsp(tmp_path):
    """The scene's arcs are the .lsp's Arc entities: same count, centres, radius and angles."""
    from ajslice.lisp.emit import emit_lisp
    plan = _grid_plan()
    lsp = emit_lisp(plan, tmp_path).path.read_text(encoding="ascii")
    rx = re.compile(r'\(cons 0 "Arc"\) \(cons 10 \(list ([-\d.]+) ([-\d.]+) 0\)\) \(cons 40 ([-\d.]+)\) '
                    r'\(cons 50 ([-\d.]+)\) \(cons 51 ([-\d.]+)\)')
    lsp_arcs = sorted((round(float(x) * 1000, 1), round(float(y) * 1000, 1), round(float(r) * 1000, 2),
                       round(math.degrees(float(a0)), 2), round(math.degrees(float(a1)), 2))
                      for x, y, r, a0, a1 in rx.findall(lsp))
    S = sj.plan_to_scene(plan)
    scene_arcs = sorted((round(a["c"][0], 1), round(a["c"][1], 1), round(a["r"], 2), round(a["a0"], 2),
                         round(a["a1"], 2)) for L in S["layers"] for a in L["arcs"])
    assert len(lsp_arcs) == 12
    assert scene_arcs == lsp_arcs


# --------------------------------------------------------------------------- #
# bulges
# --------------------------------------------------------------------------- #
def test_bulge_circle_outline_is_expanded_on_the_circle():
    plan = pad_2d(0.5, 1, _prof())                                  # outline = 2 vertices, bulge 1 → full circle
    S = sj.plan_to_scene(plan)
    outline = next(p for p in S["layers"][0]["paths"] if p["kind"] == "outline")
    pts = np.asarray(outline["pts"])
    assert outline["closed"] is True
    assert not np.allclose(pts[0], pts[-1])                         # a closed path does not repeat its start
    assert len(pts) >= 48                                           # path_polyline: 12 points per 90° of arc
    assert np.allclose(np.hypot(pts[:, 0], pts[:, 1]), 250.0, atol=2e-3)


def test_bulge_sign_matches_autocad():
    """bulge +1 from (0,0) to (1,0) mm is a counter-clockwise semicircle → passes (500, -500) µm."""
    from ajslice.model import BuildPlan, PathFeature
    plan = BuildPlan(name="SIGN", profile=_prof())
    plan.paths = [PathFeature(k=0, kind="wall", vertices=[(0.0, 0.0), (1.0, 0.0)], bulges=[1.0, 0.0], id="pos"),
                  PathFeature(k=0, kind="wall", vertices=[(0.0, 2.0), (1.0, 2.0)], bulges=[-1.0, 0.0], id="neg")]
    S = sj.plan_to_scene(plan)
    pos, neg = (np.asarray(p["pts"]) for p in S["layers"][0]["paths"])
    assert np.allclose(pos[0], (0, 0)) and np.allclose(pos[-1], (1000, 0))
    assert pos[:, 1].min() == pytest.approx(-500.0, abs=1e-3) and pos[:, 1].max() <= 1e-9
    assert neg[:, 1].max() == pytest.approx(2500.0, abs=1e-3)


def _app_features(data, k):
    """preview.buildup data → the features of layer k as (n, 2) arrays (NaN rows separate them)."""
    blk = data.pts[data.off[k]:data.off[k + 1]]
    out, cur = [], []
    for row in blk:
        if np.isnan(row[0]):
            out.append(np.asarray(cur, dtype=float))
            cur = []
        else:
            cur.append(row[:2])
    return out


@pytest.mark.parametrize("which", ["wavy", "grid", "pad"])
def test_geometry_identical_to_the_app_buildup_view(which):
    """G2: the render scene draws exactly the polylines of the app's 3D build-up view (preview.buildup), in xy:
    paths from frames.path_polyline, Arcs sampled like buildup.ring_points with the same segment count."""
    from ajslice.preview.buildup import RING_SEGMENTS, build_buildup_data, ring_points
    plan = {"wavy": lambda: wavy_wall(1.0, 1, _prof()), "grid": _grid_plan, "pad": lambda: pad_2d(0.5, 1, _prof())}[which]()
    S = sj.plan_to_scene(plan)
    assert S["ring_segments"] == RING_SEGMENTS
    data = build_buildup_data(plan, tol_um=0.0)                     # no display simplification
    for k, L in enumerate(S["layers"]):
        ours = [np.asarray(sj.arc_points(a["c"][0], a["c"][1], a["r"], a["a0"], a["a1"], n=S["ring_segments"]))
                for a in L["arcs"]]
        ours += [np.vstack([p["pts"], p["pts"][:1]]) if p["closed"] else np.asarray(p["pts"]) for p in L["paths"]]
        app = _app_features(data, k)
        assert len(ours) == len(app)
        for a, b in zip(ours, app):
            assert a.shape == b.shape
            assert np.abs(a - b).max() < 2e-3                       # µm: the app stores float32
    # and the ring formula itself
    a = np.asarray(sj.arc_points(0.1, -0.2, 0.015, 270.0, 620.0, n=RING_SEGMENTS))
    assert np.abs(a - ring_points(0.1, -0.2, 0.015, 270.0, 350.0, RING_SEGMENTS)).max() < 1e-15


# --------------------------------------------------------------------------- #
# a sliced model: status from SliceResult.layer_status(), closed rings, z
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bowl_result(synth):
    # (2026-11-14): the 30° bowl is one cached slice shared with test_pipeline.py and
    # test_support.py (`test_v17_t2.sliced_bowl30`: one worker, as there; one and two workers give the same file)
    from ajslice.tests.test_v17_t2 import sliced_bowl30
    return sliced_bowl30(synth, _prof())


def test_slice_result_scene_matches_layer_status(bowl_result):
    res = bowl_result
    S = sj.plan_to_scene(res)
    assert sj.validate_scene(S) == []
    assert "SliceResult.layer_status()" in S["status_source"]
    st = res.layer_status()
    assert len(S["layers"]) == len(st) == res.plan.n_layers
    for L, s in zip(S["layers"], st):
        assert L["severity"] == s.severity
        assert L["status"] == ("ok" if s.severity in ("ok", "info") else s.severity)
        assert L["codes"] == list(s.codes)
        assert L["z_um"] == pytest.approx(s.z_mm * 1000.0, abs=1e-3)
    assert S["n_paths"] == len(res.plan.paths)
    assert S["status_counts"]["fail"] == res.layer_status_counts()["fail"] > 0       # the 30° bowl fails SUPPORT
    rings = [p for L in S["layers"] for p in L["paths"] if p["closed"]]
    assert rings and all(p["pts"][0] != p["pts"][-1] for p in rings)
    assert S["summary"]["layers"] == res.plan.n_layers
    lo, hi = S["deposit_bounds_um"]["min"], S["deposit_bounds_um"]["max"]
    assert lo[2] == pytest.approx(0.0, abs=1e-6) and hi[2] == pytest.approx(res.plan.n_layers * 2.0, abs=1e-6)


def test_plan_without_result_uses_flags_only(bowl_result):
    S = sj.plan_to_scene(bowl_result.plan)                          # a BuildPlan with slice layers, no result
    assert "mesh=None" in S["status_source"]
    rank = {"ok": 0, "info": 1, "warn": 2, "fail": 3}
    for L, s in zip(S["layers"], bowl_result.layer_status()):       # flags only: never worse, never OVERHANG
        assert rank[L["severity"]] <= rank[s.severity]
        assert set(L["codes"]) <= set(s.codes) and "OVERHANG" not in L["codes"]
    assert S["status_counts"]["fail"] > 0                           # the SUPPORT FAILs are flags: still there


def test_write_load_roundtrip(tmp_path):
    S = sj.plan_to_scene(_grid_plan())
    p = sj.write_scene(S, tmp_path / "g_scene.json")
    assert sj.load_scene(p) == json.loads(json.dumps(S))
    lines = p.read_text(encoding="utf-8").splitlines()
    assert sum(1 for ln in lines if ln.lstrip().startswith('{"k":')) == S["n_layers"]   # one layer per line


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mutate,expect", [
    (lambda S: S.update(format="other"), "format"),
    (lambda S: S.update(version=99), "version"),
    (lambda S: S.update(units="mm"), "units"),
    (lambda S: S["bead"].update(radius_um=0), "bead.radius_um"),
    (lambda S: S["layers"][2].update(status="red"), "status"),
    (lambda S: S["layers"][3].update(z_um=S["layers"][2]["z_um"]), "does not increase"),
    (lambda S: S["layers"][4].update(k=7), "without gaps"),
    (lambda S: S["layers"][1]["arcs"][0].update(r=-1.0), "bad arc"),
    (lambda S: S["layers"][1]["arcs"][0].update(a1=S["layers"][1]["arcs"][0]["a0"]), "bad arc"),
    (lambda S: S["layers"][0]["paths"].append({"id": "x", "pts": []}), "no valid pts"),
    (lambda S: S.update(ghost={"stl": "missing.stl", "units": "mm"}), "not found"),
    (lambda S: S.update(layers=[]), "non-empty"),
    (lambda S: S.update(ring_segments=2), "ring_segments"),
    (lambda S: S.update(line_width_um=0), "line_width_um"),
])
def test_validate_scene_reports_problems(tmp_path, mutate, expect):
    S = json.loads(json.dumps(sj.plan_to_scene(_grid_plan())))
    mutate(S)
    probs = sj.validate_scene(S, scene_dir=tmp_path)
    assert any(expect in p for p in probs), probs


# --------------------------------------------------------------------------- #
# pure helpers shared with the Blender script
# --------------------------------------------------------------------------- #
def test_bounds_use_disc_radius_and_half_line_width():
    """Pillar layers reach their printed radius from their centre (v1.6; was ArcR); paths reach half the line width."""
    from ajslice.model import BuildPlan, Column, PathFeature
    prof = ProcessProfile(arc_diameter_um=30.0, layer_height_um=2.0, line_width_um=50.0)
    plan = BuildPlan(name="B", profile=prof)
    plan.columns = [Column(id="P0", centers=[(0, 0.0, 0.0), (1, 0.0, 0.0)], radius_mm=0.040)]
    plan.paths = [PathFeature(k=1, kind="wall", vertices=[(0.2, 0.0), (0.3, 0.0)], bulges=[0.0, 0.0], id="w")]
    S = sj.plan_to_scene(plan)
    lo, hi = S["deposit_bounds_um"]["min"], S["deposit_bounds_um"]["max"]
    # v1.6 (draw as printed): the disc the drop PRINTS (M1: stroke / 2 + ArcR − droplet / 2
    # = 25 + 40 − 15 = 50 µm with a 50 µm line), was the Arc's own radius 40 µm
    assert lo[0] == pytest.approx(-50.0) and lo[1] == pytest.approx(-50.0)
    assert hi[0] == pytest.approx(325.0) and hi[1] == pytest.approx(50.0)         # the wall end + 25 µm
    assert lo[2] == pytest.approx(0.0) and hi[2] == pytest.approx(4.0)


def test_frame_layers():
    f = sj.frame_layers(100, 60)
    assert len(f) == 60 and f[0] == 0 and f[-1] == 99 and all(b > a for a, b in zip(f, f[1:]))
    assert sj.frame_layers(16, 60) == list(range(16))               # capped: one frame per layer
    assert sj.frame_layers(1, 60) == [0] and sj.frame_layers(0, 60) == []


def test_nice_length():
    assert sj.nice_length(137.1) == 100.0
    assert sj.nice_length(7.5) == 5.0
    assert sj.nice_length(1.0) == 1.0
    assert sj.nice_length(0.0042) == pytest.approx(0.002)
    with pytest.raises(ValueError):
        sj.nice_length(0.0)


@pytest.mark.parametrize("az,el", [(-60, 30), (30, 15), (135, 60), (-120, 5), (0, 89)])
def test_ortho_framing_keeps_the_box_in_the_free_area(az, el):
    lo, hi = (-228.5, -112.6, 0.0), (228.5, 112.6, 201.7)
    pads = (0.0, 0.0, 0.12, 0.22)
    fr = sj.ortho_framing(lo, hi, az, el, aspect=9 / 16, margin=0.04, pad_px_frac=pads)
    corners = sj.box_corners(lo, hi)
    assert sj.in_frame(corners, fr)
    cu, cv = fr["centre_uv"]
    W, H = 2 * fr["half_w"], 2 * fr["half_h"]
    for u, v in sj.project(corners, fr["direction"]):
        assert -W / 2 * (1 - 0.08) - 1e-6 <= u - cu <= W / 2 * (1 - 0.08) + 1e-6
        assert -H / 2 + H * (0.04 + 0.12) - 1e-6 <= v - cv <= H / 2 - H * (0.04 + 0.22) + 1e-6
    # the frame is tight on at least one axis (no needless zoom-out)
    us = [u for u, _ in sj.project(corners, fr["direction"])]
    vs = [v for _, v in sj.project(corners, fr["direction"])]
    assert (max(us) - min(us)) / W == pytest.approx(0.92, abs=1e-6) or \
           (max(vs) - min(vs)) / H == pytest.approx(1 - 0.08 - 0.34, abs=1e-6)


def test_simplify_polyline_stays_within_tolerance():
    from shapely.geometry import LineString, Point
    t = np.linspace(0, 2 * np.pi, 721)[:-1]
    ring = np.column_stack([100 * np.cos(t), 100 * np.sin(t)])
    s = sj.simplify_polyline(ring, 0.5, closed=True)
    assert 10 < len(s) < len(ring)
    line = LineString(np.vstack([s, s[:1]]))
    assert max(line.distance(Point(p)) for p in ring) <= 0.5 + 1e-9
    arc = ring[:200]
    s2 = sj.simplify_polyline(arc, 0.5)
    assert np.allclose(s2[0], arc[0]) and np.allclose(s2[-1], arc[-1])


def test_fit_note_respects_the_png_limit():
    info = {"script": "ajslice.render.blender_build 0.4.0", "scene": "A" * 90 + "_scene.json", "scene_sha256": "f" * 64,
            "bead": "[ASSUMED] ellipse 30x2 um", "helpers": "x" * 50, "res": "960x540", "simplify_um": 0.669}
    out = sj.fit_note(info, limit=260, drop_order=("helpers", "simplify_um", "res"))
    assert len(json.dumps(out, separators=(",", ":"))) <= 260
    assert out["scene_sha256"] == "f" * 64 and out["bead"] == info["bead"] and len(out["scene"]) == 60
    assert "helpers" not in out and "simplify_um" not in out and "res" in out      # dropped in order, only as needed
    assert set(sj.fit_note(info, limit=1000, drop_order=("helpers",))) == set(info)
    assert sj.PNG_NOTE_LIMIT == 511


def test_read_binary_stl_roundtrip(tmp_path):
    m = trimesh.creation.cylinder(radius=0.03, height=0.1, sections=24)
    p = tmp_path / "c.stl"
    m.export(str(p), file_type="stl")
    v, f = sj.read_binary_stl(p)
    back = trimesh.Trimesh(v, f, process=False)
    assert len(f) == len(m.faces)
    assert back.volume == pytest.approx(m.volume, rel=1e-5)
    assert np.allclose(back.bounds, m.bounds, atol=1e-6)
    (tmp_path / "a.stl").write_text("solid x\nendsolid x\n", encoding="ascii")
    with pytest.raises(ValueError):
        sj.read_binary_stl(tmp_path / "a.stl")


def test_scene_json_imports_without_ajslice_package():
    """Blender loads scene_json.py by file path: it must import with the standard library alone."""
    code = ("import importlib.util, sys\n"
            "spec = importlib.util.spec_from_file_location('sj_alone', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "bad = sorted(k for k in sys.modules if k.split('.')[0] in ('ajslice', 'trimesh', 'shapely', 'numpy'))\n"
            "print('BAD', bad) if bad else print('OK', m.SCENE_VERSION)\n")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(Path(sj.__file__))], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.startswith("OK"), out.stdout + out.stderr


# --------------------------------------------------------------------------- #
# v0.4 explanations (contract stub: ajslice/explain.py)
# --------------------------------------------------------------------------- #
def test_explain_blocks_from_the_real_explain_layer(bowl_result):
    """G3: v0.4's SliceResult.explain_layer() — text, other lines and overhang spots land on every flagged layer."""
    res = bowl_result
    assert hasattr(res, "explain_layer")
    S = sj.plan_to_scene(res)
    json.dumps(S, allow_nan=False)                                  # strict JSON: no Infinity / NaN anywhere
    flagged = [k for k, L in enumerate(S["layers"]) if L["status"] in ("warn", "fail")]
    assert flagged and all("explain" in S["layers"][k] for k in flagged)
    assert all("explain" not in L for L in S["layers"] if L["status"] == "ok")
    n_spots = 0
    for k in flagged:
        ex, blk = res.explain_layer(k), S["layers"][k]["explain"]
        assert blk["text"] == ex.text and blk["other"] == list(ex.other)
        assert blk["severity"] == ex.severity == S["layers"][k]["severity"]
        assert blk["allowed_step_um"] == pytest.approx(ex.allowed_step_um, abs=1e-3)
        assert len(blk["spots"]) == len(ex.spots)
        for sp, o in zip(blk["spots"], ex.spots):
            assert sp["xy_um"] == pytest.approx([o.xy_mm[0] * 1000, o.xy_mm[1] * 1000], abs=1e-3)
            assert sp["slope_deg"] == pytest.approx(o.slope_deg, abs=0.01)
            assert sp["outline_um"] and len(sp["outline_um"]) >= 3
            n_spots += 1
    assert n_spots > 0                                              # the 30° bowl overhangs: SUPPORT spots exist


def test_explain_floating_spot_is_strict_json():
    """A spot with nothing below (protrusion = inf in the contract) is stored as None + floating: true."""
    from shapely.geometry import box
    ex = LayerExplain(k=3, z_mm=0.007, severity="fail", codes=("SUPPORT",), text="mid-air",
                      spots=[OverhangSpot(xy_mm=(0.1, 0.0), protrusion_um=math.inf, beyond_allowed_um=math.inf,
                                          slope_deg=0.0, edge_len_um=40.0, area_um2=200.0, polygon=box(0, 0, 1e-2, 1e-2))],
                      allowed_step_um=2.38, layer_height_um=2.0)
    blk = sj.explain_entry(ex)
    sp = blk["spots"][0]
    assert sp["floating"] is True and sp["protrusion_um"] is None and sp["beyond_allowed_um"] is None
    json.dumps(blk, allow_nan=False)


def test_explain_errors_are_reported_not_fatal(bowl_result, monkeypatch):
    res = bowl_result
    flagged = [s.k for s in res.layer_status() if s.severity in ("warn", "fail")]
    bad_k = flagged[1]
    real = res.explain_layer

    def flaky(k):
        if k == bad_k:
            raise RuntimeError("boom")
        return real(k)
    monkeypatch.setattr(res, "explain_layer", flaky)
    S = sj.plan_to_scene(res)
    assert "explain" in S["layers"][flagged[0]] and "explain" not in S["layers"][bad_k]
    assert any(f"explain_layer({bad_k}) failed" in n for n in S["notes"])
    monkeypatch.undo()
    S2 = sj.plan_to_scene(res, explain=False)
    assert all("explain" not in L for L in S2["layers"])


# --------------------------------------------------------------------------- #
# CLI: export, render command
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """SYNTHETIC Ø60 µm × 60 µm pillar → export (30 layers)."""
    from ajslice.render.__main__ import main
    d = tmp_path_factory.mktemp("render_export")
    stl = d / "SYNTH_pillar_d60_h60.stl"
    trimesh.creation.cylinder(radius=0.03, height=0.06, sections=48).export(str(stl))
    out = d / "out"
    rc = main(["export", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
               "--out", str(out)])
    return rc, stl, out


def test_export_writes_scene_ghost_provenance(exported):
    rc, stl, out = exported
    assert rc == 0
    sp = out / "SYNTH_pillar_d60_h60_scene.json"
    gp = out / "SYNTH_pillar_d60_h60_ghost.stl"
    assert sp.is_file() and gp.is_file() and (out / "SYNTH_pillar_d60_h60_scene.provenance.json").is_file()
    S = sj.load_scene(sp)
    assert sj.validate_scene(S, scene_dir=out) == []
    assert S["n_layers"] == 30 and S["n_arcs"] == 30 and S["status_counts"]["fail"] == 0
    assert S["ghost"]["stl"] == gp.name and S["ghost"]["units"] == "mm"
    v, _ = sj.read_binary_stl(gp)
    assert np.allclose(v.min(axis=0) * 1000, S["ghost"]["bounds_um"]["min"], atol=1e-2)
    assert S["scale"]["factor"] == 1.0
    prov = json.loads((out / "SYNTH_pillar_d60_h60_scene.provenance.json").read_text(encoding="utf-8"))
    assert prov["subcommand"] == "export" and prov["inputs"][0]["sha256"]


def test_export_refuses_non_empty_out(exported, capsys):
    from ajslice.render.__main__ import main
    _, stl, out = exported
    rc = main(["export", str(stl), "--droplet", "30", "--layer", "2", "--crit", "40", "--out", str(out)])
    assert rc == 2 and "not empty" in capsys.readouterr().err


def test_blender_command_selection(monkeypatch):
    from ajslice.render import __main__ as rm
    cmd = rm.blender_command(["--scene", "x.json"], blender="E:/blender.exe")
    assert cmd[:5] == ["E:/blender.exe", "--factory-startup", "-b", "-P", str(rm.BUILD_SCRIPT)]
    assert cmd[5:] == ["--", "--scene", "x.json"]
    monkeypatch.delenv("AJSLICE_BLENDER", raising=False)
    monkeypatch.setattr(rm.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(rm.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError):
        rm.blender_command(["--scene", "x.json"])


# --------------------------------------------------------------------------- #
# the Blender build script itself (bpy module; skipped without it)
# --------------------------------------------------------------------------- #
def _render(*args, timeout=600):
    env = dict(os.environ, PYTHONPATH=str(REPO))
    env.pop("WORKSPACE_ROOT", None)
    return subprocess.run([sys.executable, "-m", "ajslice.render", "render", *map(str, args)], capture_output=True,
                          text=True, timeout=timeout, env=env, cwd=str(REPO))


@needs_bpy
def test_blender_check_only(exported):
    _, _, out = exported
    r = _render("--scene", out / "SYNTH_pillar_d60_h60_scene.json", "--check-only", "--preview", "--no-workspace")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "check-only: OK" in r.stdout and "in frame: True" in r.stdout and "internal fallback" in r.stdout
    assert not list(out.glob("*.png"))                              # check-only writes nothing
    # the drawn pillar layer, read back from Blender: a disc of 2·ArcR (Ø 60 µm pillar → ArcR 30 µm), one layer tall
    # v1.6 D1 with M1: ArcR = droplet / 2 + (W − line) / 2 ≈ 17.46 µm for the 48-gon's
    # area-equivalent W ≈ 59.91 µm (it prints ≈ 29.96 µm); the scene draws the Arc the .lsp draws
    geo = json.loads(r.stdout.split("check-only geometry:", 1)[1].split("measured ", 1)[1].splitlines()[0])
    # v1.6 (draw as printed): the disc is the drop as it PRINTS ("rp", M1), not the Arc's own
    # radius — a Ø 60 µm pillar renders Ø ≈ 59.9 µm again (it rendered Ø 34.9 µm after D1)
    assert geo["disc_d_um"] == pytest.approx(2 * geo["disc_rp_um"], abs=1e-3)
    assert geo["disc_rp_um"] == pytest.approx(29.957, abs=0.1)     # printed: stroke / 2 + ArcR − droplet / 2
    assert geo["disc_arcr_um"] == pytest.approx(17.457, abs=0.1)   # from the area-equivalent width of the 48-gon
    assert geo["disc_h_um"] == pytest.approx(2.0, abs=1e-3)
    # Blender's own camera (world_to_camera_view) agrees with the overlay maths, landscape and portrait alike
    for res in ("960x540", "540x960"):
        r = _render("--scene", out / "SYNTH_pillar_d60_h60_scene.json", "--check-only", "--res", res, "--no-workspace")
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        dev = float(re.search(r"projection vs ours ≤ ([\d.]+) px", r.stdout).group(1))
        assert "Blender camera: True" in r.stdout and dev < 0.01, (res, dev)


@needs_bpy
def test_blender_upto_shows_the_real_explanation(bowl_result, tmp_path):
    """G3 in Blender: --upto K on a flagged layer puts explain_layer(K)'s text and its spot rings in the overlay."""
    S = sj.plan_to_scene(bowl_result)
    k = next(i for i, L in enumerate(S["layers"]) if L["status"] == "fail" and L["explain"]["spots"])
    p = sj.write_scene(S, tmp_path / "bowl_scene.json")
    r = _render("--scene", p, "--check-only", "--preview", "--upto", k, "--no-workspace")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith(f"check-only --upto {k}:"))
    assert f"layer k = {k} of" in line and "FAIL" in line
    assert S["layers"][k]["explain"]["text"][:40] in line
    assert f"spot markers shown: 1" in line                       # one marker object (all spots of layer k)
    # the drawn path bead, read back from Blender: line width (55 µm preset) × layer height
    r2 = _render("--scene", p, "--check-only", "--preview", "--simplify-um", "0", "--no-workspace")
    geo = json.loads(r2.stdout.split("check-only geometry:", 1)[1].split("measured ", 1)[1].splitlines()[0])
    assert geo["path_h_um"] == pytest.approx(2.0, abs=1e-3)
    assert geo["path_dx_um"] == pytest.approx(S["line_width_um"], abs=0.05)       # a ring's x-extreme: ± lw/2


@needs_bpy
def test_blender_rejects_a_bad_scene(tmp_path):
    S = json.loads(json.dumps(sj.plan_to_scene(_grid_plan())))
    S["layers"][1]["status"] = "red"
    p = sj.write_scene(S, tmp_path / "bad_scene.json")
    r = _render("--scene", p, "--check-only", "--no-workspace")
    assert r.returncode != 0 and "scene problem" in r.stdout


@needs_bpy
def test_blender_tiny_still_with_ghost(exported, tmp_path):
    _, _, out = exported
    r = _render("--scene", out / "SYNTH_pillar_d60_h60_scene.json", "--out", tmp_path, "--still-only", "--ghost",
                "--res", "192x108", "--samples", "1", "--no-denoise", "--theme", "white", "--no-workspace")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    png = tmp_path / "SYNTH_pillar_d60_h60_white_ghost_still.png"
    assert png.is_file()
    from PIL import Image
    im = Image.open(png)
    assert im.size == (192, 108)
    assert len(im.info.get("Note", "")) < sj.PNG_NOTE_LIMIT        # never truncated by Blender
    note = json.loads(im.info.get("Note", "{}"))
    assert note.get("scene_sha256") and note.get("ghost") is True and "[ASSUMED]" in note.get("bead", "")
    r2 = _render("--scene", out / "SYNTH_pillar_d60_h60_scene.json", "--out", tmp_path, "--still-only", "--ghost",
                 "--res", "192x108", "--samples", "1", "--theme", "white", "--no-workspace", "--check-only")
    assert r2.returncode == 0
    r3 = _render("--scene", out / "SYNTH_pillar_d60_h60_scene.json", "--out", tmp_path, "--still-only", "--ghost",
                 "--res", "192x108", "--samples", "1", "--theme", "white", "--no-workspace")
    assert r3.returncode != 0 and "--overwrite" in (r3.stdout + r3.stderr)   # never overwrites silently
