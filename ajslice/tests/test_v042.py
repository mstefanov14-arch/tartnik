"""
v0.4.1 / v0.4.2 (parent, 2026-10-25) — the verdict rules after re-checking Mike's models at the suggested sizes and
Mike's answers (2026-10-25 10:48):

1. "Overhang is basically an immediate failure" → every real spot past the allowed step FAILs (no WARN tier, no
   outline share); only facet-sized tessellation slivers are ignored.
2. "why did the hex scraper fail? … just a fillet on the outer edge … calculating 3D (2D fillets like the cable holder
   are fine) back to their traditional sharp geometry" → 3D edge fillets / chamfers at the bottom and top edges are
   squared off (`slicer.fillets`); the 1-droplet substrate allowance of v0.4.1 is gone.
3. The mesh OVERHANG check marks a layer amber at most (Mike: "fine").
4. A one-hole wall up to 1.5 printed line widths THICK (across the wall, not the ring's diameter) is ONE ring.
Also: a layer whose design is all narrower than the min trace is a FAIL (DROPPED), not a silent green layer.

Every mesh is SYNTHETIC geometry built here with trimesh (never a print or a measurement); Mike's models are not
referenced.  mm in meshes, µm in messages; 2 µm layers / 40° / 30 µm droplet / 55 µm line [ASSUMED] (`prof_v02`).
"""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import math

import numpy as np
import pytest
import shapely
import trimesh

from ajslice import pipeline
from ajslice.model import Flag, ProcessProfile, Severity
from ajslice.slicer import fillets as FI
from ajslice.slicer import support as S
from ajslice.tests.test_support import _cone, _extrude, _post_with_ledge, _revolve, _sup
from ajslice.tests.test_v17_t2 import FULL_LAYERS, SHORT_LAYERS, sliced_cone

C = importlib.import_module("ajslice.slicer.classify")


def _codes(res, code, sev=None):
    return sorted({f.k for f in res.plan.flags if f.code == code and (sev is None or f.severity.value == sev)})


def _frustum_foot(step_um: float = 100.0, foot_h_um: float = 2.0, h_um: float = 100.0) -> trimesh.Trimesh:
    """A 1.0 mm square block whose bottom `foot_h_um` widens from 1.0 − 2·step to 1.0 mm (a bottom chamfer, the
    hexScraper case): the convex hull of three squares."""
    a, b = 0.5 - step_um / 1000.0, 0.5
    pts = []
    for half, z in ((a, 0.0), (b, foot_h_um / 1000.0), (b, h_um / 1000.0)):
        pts += [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)]
    return trimesh.convex.convex_hull(np.asarray(pts))


def _filleted_post(R=0.3, h=0.1, r_bot=0.0, r_top=0.0, n=12):
    """A Ø2R post h tall with a quarter-round fillet of radius r_bot on its bottom edge and r_top on its top edge."""
    prof = [(1e-4, 0.0)]
    if r_bot > 0:
        for t in np.linspace(0.0, math.pi / 2, n + 1):
            prof.append((R - r_bot + r_bot * math.sin(t), r_bot - r_bot * math.cos(t)))
    else:
        prof.append((R, 0.0))
    if r_top > 0:
        for t in np.linspace(math.pi / 2, 0.0, n + 1)[0:]:
            prof.append((R - r_top + r_top * math.sin(t), h - r_top + r_top * math.cos(t)))
    else:
        prof.append((R, h))
    prof.append((1e-4, h))
    out = []
    for p in prof:                                    # drop exact duplicates (tangent points)
        if not out or abs(p[0] - out[-1][0]) > 1e-12 or abs(p[1] - out[-1][1]) > 1e-12:
            out.append(p)
    return _revolve(out, 128)


def _tube(wall_um: float, r_in: float = 0.4, h: float = 0.04) -> trimesh.Trimesh:
    return trimesh.creation.annulus(r_min=r_in, r_max=r_in + wall_um / 1000.0, height=h, sections=96)


def _paths_by_k(res):
    out: dict = {}
    for p in res.plan.paths:
        out.setdefault(p.k, []).append(p)
    return out


# --------------------------------------------------------------------------- #
# 1 — an overhang is an immediate failure
# --------------------------------------------------------------------------- #
def test_no_size_rule_constants_left():
    for name in ("SUPPORT_FAIL_TOL", "SUPPORT_EDGE_FRACTION", "SUPPORT_AREA_FRACTION", "SUBSTRATE_BAND_DROPLETS"):
        assert not hasattr(S, name), name


# T-a / T-d (process rule, design rule; changed 2026-11-14): the 39.8° cone is 20 layers tall (same angle, width and 2 µm
# layers), sliced once through the test cache (`test_v17_t2.sliced_cone`, the cone test_pipeline / test_support use);
# the layer explained is k = 10, the middle of the short cone, as k = 20 was of the 50-layer one; the 1.6.0 body at
# 50 layers is the `nightly` twin `..._50_layers`.
def _check_just_below_critical(res, n, k):
    assert _sup(res, "fail") == list(range(1, n)) and not _sup(res, "warn")
    ex = res.explain_layer(k)
    assert ex.severity == "fail" and "below the 40° critical angle" in ex.text and "over the last 5 layers" in ex.text


def test_a_cone_just_below_critical_fails_every_layer(prof_v02):
    """39.8° steps 2.40 µm vs the 2.38 µm limit (0.8 % past it): v0.4 called that WARN; now FAIL on every layer."""
    res = sliced_cone(prof_v02, 39.8, 50, SHORT_LAYERS, name="c398")
    _check_just_below_critical(res, SHORT_LAYERS, 10)


@pytest.mark.nightly
def test_a_cone_just_below_critical_fails_every_layer_50_layers(prof_v02):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    res = pipeline.slice_mesh_obj(_cone(39.8, 50), prof_v02, name="c398", center_xy=False, workers=1)
    _check_just_below_critical(res, FULL_LAYERS, 20)


@pytest.mark.parametrize("w, out, sev", [(200.0, 50.0, "fail"), (10.0, 10.0, "fail"), (4.0, 4.0, None)])
def test_small_real_ledge_fails_and_facet_slivers_are_ignored(prof_v02, w, out, sev):
    res = pipeline.slice_mesh_obj(_post_with_ledge(w, out), prof_v02, name="ledge", center_xy=False, workers=1)
    k = 25
    flags = [f for f in res.plan.flags if f.code == "SUPPORT"]
    if sev is None:
        assert not flags and res.support.layers[k].n_noise >= 1
    else:
        assert flags and all(f.severity.value == "fail" for f in flags) and {f.k for f in flags} == {k}
        assert res.layer_status()[k].severity == "fail"


def test_flat_and_angled_overhangs_are_told_apart(prof_v02):
    """Mike 2026-10-25 11:07: an overhang is a straight 90° jut of a corner (a bridge, a ledge) — FAIL at once; an
    angled strut is judged by its triangle over a run of layers (a branching tree within the angle is fine)."""
    # a bridge: two Ø120 µm posts 60 µm tall, then a 120 µm-wide deck spanning them (0.6 mm) — flat at k = 30
    posts = [_extrude(shapely.Point(x, 0).buffer(0.06, quad_segs=16), 0.0, 0.06) for x in (-0.3, 0.3)]
    deck = _extrude(shapely.box(-0.36, -0.06, 0.36, 0.06), 0.06, 0.08)
    res = pipeline.slice_mesh_obj(trimesh.util.concatenate(posts + [deck]), prof_v02, name="bridge",
                                  center_xy=False, workers=1)
    assert _sup(res, "fail") == [30] and res.support.layers[30].spot_kind[0] in ("flat", "floating")
    assert "flat overhang" in [f.message for f in res.plan.flags if f.code == "SUPPORT"][0] or \
        res.support.layers[30].spot_kind[0] == "floating"
    # a branching "tree": a vertical trunk splitting into two 60°-from-the-substrate branches (within 40°): no FAIL
    c = 1.0 / math.tan(math.radians(60.0))
    trunk = _extrude(shapely.box(-0.04, -0.04, 0.04, 0.04), 0.0, 0.04)
    branches = []
    for sgn in (-1, 1):
        prof = [(-0.04 * sgn, 0.0), (0.04 * sgn, 0.0)]
        verts = []
        for z in np.linspace(0.04, 0.12, 9):
            dx = sgn * (z - 0.04) * c
            verts.append(shapely.box(min(-0.04, 0.04 * sgn) * 0 + dx - 0.04, -0.04, dx + 0.04, 0.04))
        branches.append(verts)
    import itertools
    layers_mesh = [trunk]
    zs = np.linspace(0.04, 0.12, 41)
    for z0, z1 in zip(zs[:-1], zs[1:]):
        for sgn in (-1, 1):
            dx = sgn * (z0 - 0.04) * c
            layers_mesh.append(_extrude(shapely.box(dx - 0.04, -0.04, dx + 0.04, 0.04), float(z0), float(z1)))
    tree = trimesh.util.concatenate(layers_mesh)
    t = pipeline.slice_mesh_obj(tree, prof_v02, name="tree", center_xy=False, workers=1)
    assert not _sup(t, "fail"), [f.message for f in t.plan.flags if f.code == "SUPPORT"][:2]


def test_a_lean_starting_from_vertical_fails_once_its_triangle_is_below_critical(prof_v02):
    """A disc under a 100 µm wall leaning out at 30° from z = 7 µm: the first lean steps (3.46 µm > 2.38 µm) sit on a
    vertical run — the 5-layer triangle (k−5 → k) is still ≥ 40° at k = 4–6 (≤ 3 lean steps = 10.4 µm vs 5 × 2.38 =
    11.9 µm) — and FAIL from k = 7 on (4 steps = 13.9 µm)."""
    c = 1.0 / math.tan(math.radians(30))
    prof = [(1e-4, 0.0), (0.25, 0.0), (0.25, 0.007), (0.25 + 0.043 * c, 0.05), (0.15 + 0.042 * c, 0.05),
            (0.15, 0.008), (1e-4, 0.008)]
    res = pipeline.slice_mesh_obj(_revolve(prof), prof_v02, name="lean", center_xy=False, workers=1)
    f = _sup(res, "fail")
    assert f[:3] == [7, 8, 9] and not set(f) & {1, 2, 3, 4, 5, 6}
    assert res.support.layers[4].n_window_ok >= 1
    w = res.support.layers[10].spot_window[0]
    assert w[0] == 5 and w[2] == pytest.approx(30.0, abs=0.5)
    assert "over the last 5 layers" in res.explain_layer(10).text


def test_overlap_below_half_a_droplet_stays_a_warn_and_the_text_leads_with_the_verdict():
    """dz = 30 µm at 40°: a 45° cone steps 30 µm — within the angle but > droplet/2 → the v0.2 overlap WARN; a FAIL
    from another rule on that layer is said FIRST."""
    prof = ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=30.0, critical_angle_deg=40.0)
    res = pipeline.slice_mesh_obj(_cone(45, 100, h=0.6), prof, name="c45", center_xy=False, workers=1)
    k = 10
    assert res.support.layers[k].severity == "warn" and res.support.layers[k].spot_kind[0] == "overlap"
    res.plan.flags.append(Flag(Severity.FAIL, "CLEARANCE", f"k={k}: test gap 10 µm < 60 µm", k=k))
    res._cache.clear()
    ex = res.explain_layer(k)
    assert ex.severity == "fail" and ex.text.startswith(f"Layer {k} is FAIL because of CLEARANCE: test gap"), ex.text


# --------------------------------------------------------------------------- #
# 2 — 3D edge fillets squared off; no substrate allowance
# --------------------------------------------------------------------------- #
def test_bottom_chamfer_is_squared_off(prof_v02):
    res = pipeline.slice_mesh_obj(_frustum_foot(), prof_v02, name="foot", center_xy=False, workers=1)
    assert [f["kind"] for f in res.summary()["fillets"]] == ["bottom"]
    f = res.fillets[0]
    assert f.layers == [0] and (f.z1_mm - f.z0_mm) * 1000 == pytest.approx(2.0, abs=1e-6)
    assert res.section(0).area == pytest.approx(res.section(1).area, rel=1e-6)      # layer 0 = the full wall
    assert not _sup(res) and res.layer_status_counts()["fail"] == 0
    assert _codes(res, "FILLET", "info") == [0] and res.layer_status()[0].severity == "info"
    assert res.overhang.verdict == "printable"
    assert any("squared-off edge fillets ignored" in n for n in res.overhang.notes)
    assert "INFO — FILLET" in res.explain_layer(0).text
    assert any("bottom-edge fillet / chamfer" in n for n in res.notes)


def test_keep_fillets_restores_the_design_and_its_overhang(prof_v02):
    res = pipeline.slice_mesh_obj(_frustum_foot(), prof_v02, name="foot", center_xy=False, workers=1,
                                  square_fillets=False)
    assert res.fillets == [] and _sup(res, "fail") == [1]          # 70.7 µm past layer 0, 2 µm up: no allowance
    assert "support built into the part" in res.explain_layer(1).text


def test_round_bottom_and_top_fillets_are_squared_off(prof_v02):
    res = pipeline.slice_mesh_obj(_filleted_post(r_bot=0.02, r_top=0.01), prof_v02, name="fil", center_xy=False,
                                  workers=1)
    kinds = {f.kind: f for f in res.fillets}
    assert set(kinds) == {"bottom", "top"}
    # the round's last faces within 5° of vertical count as wall: the region ends a little below r (12 segments)
    assert 0.8 * 0.02 < (kinds["bottom"].z1_mm - kinds["bottom"].z0_mm) <= 0.02 + 1e-9
    kb, kt = kinds["bottom"].layers, kinds["top"].layers
    assert kb[0] == 0 and kb == list(range(len(kb))) and 7 <= len(kb) <= 10
    assert kt[-1] == 49 and kt == list(range(kt[0], 50)) and 3 <= len(kt) <= 5
    full = math.pi * 0.3 ** 2
    for k in (0, kb[-1], 25, kt[0], 49):
        assert res.section(k).area == pytest.approx(full, rel=2e-3), k     # the post's full section (128-gon)
    assert not _sup(res) and res.layer_status_counts()["fail"] == 0
    assert _codes(res, "FILLET") == kb + kt
    raw = pipeline.slice_mesh_obj(_filleted_post(r_bot=0.02, r_top=0.01), prof_v02, name="fil", center_xy=False,
                                  workers=1, square_fillets=False)
    assert _sup(raw, "fail") and min(_sup(raw, "fail")) <= 3        # the flat bottom of the round overhangs


# T-a / T-d (process rule, design rule; changed 2026-11-14): the 30° cone is 20 layers tall (same angle, width and 2 µm
# layers), sliced once through the test cache (`test_v17_t2.sliced_cone`, the cone test_pipeline / test_support use);
# the layer explained is k = 10, the middle of the short cone, as k = 20 was of the 50-layer one; the 1.6.0 body at
# 50 layers is the `nightly` twin `..._50_layers`.
def test_slopes_that_are_design_features_are_not_fillets(prof_v02):
    """A 30° cone wall (base to top face, no wall above it), a 30° chamfer 80 µm tall (> 2 droplets) under a wall,
    and a vertical rounded-corner prism (2D fillets) are left alone."""
    _check_slopes_are_not_fillets(prof_v02, sliced_cone(prof_v02, 30, 50, SHORT_LAYERS), SHORT_LAYERS)


@pytest.mark.nightly
def test_slopes_that_are_design_features_are_not_fillets_50_layers(prof_v02):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    cone = pipeline.slice_mesh_obj(_cone(30, 50), prof_v02, name="cone", center_xy=False, workers=1)
    _check_slopes_are_not_fillets(prof_v02, cone, FULL_LAYERS)


def _check_slopes_are_not_fillets(prof_v02, cone, n):
    assert cone.fillets == [] and _sup(cone, "fail") == list(range(1, n))
    c = 1.0 / math.tan(math.radians(30.0))
    tall = _revolve([(1e-4, 0.0), (0.3, 0.0), (0.3 + 0.08 * c, 0.08), (0.3 + 0.08 * c, 0.2), (1e-4, 0.2)], 128)
    t = pipeline.slice_mesh_obj(tall, prof_v02, name="tall", center_xy=False, workers=1)
    assert t.fillets == [] and _sup(t, "fail")
    rr = shapely.box(-0.3, -0.2, 0.3, 0.2).buffer(-0.05).buffer(0.05, quad_segs=16)   # rounded corners in XY
    p = pipeline.slice_mesh_obj(_extrude(rr, 0.0, 0.05), prof_v02, name="rr", center_xy=False, workers=1)
    assert p.fillets == [] and FI.find_edge_fillets(_extrude(rr, 0.0, 0.05), 0.03) == []


def test_fillet_limit_is_two_droplets():
    assert FI.FILLET_MAX_DROPLETS == 2.0
    m = _filleted_post(r_bot=0.05)                                    # 50 µm round ≤ 60 µm → a fillet
    assert [f.kind for f in FI.find_edge_fillets(m, 0.03)] == ["bottom"]
    m = _filleted_post(r_bot=0.07, h=0.2)                             # 70 µm > 60 µm → a design feature
    assert FI.find_edge_fillets(m, 0.03) == []


def test_cli_keep_fillets(tmp_path):
    from ajslice import cli
    stl = tmp_path / "SYNTH_foot.stl"
    _frustum_foot().export(str(stl))
    for extra, n_fil in (([], 1), (["--keep-fillets"], 0)):
        out = tmp_path / ("o" + str(n_fil))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["slice", str(stl), "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40",
                      "--workers", "1", "--summary-json", "--out", str(out), *extra])
        s = json.loads((out / "SYNTH_foot_summary.json").read_text())
        assert len(s["fillets"]) == n_fil


# --------------------------------------------------------------------------- #
# DROPPED — a layer narrower than the min trace is not a silent green layer
# --------------------------------------------------------------------------- #
def test_all_subtrace_layers_fail_dropped(prof_v02):
    wall = _extrude(shapely.box(0, 0, 0.5, 0.02), 0.0, 0.02)          # 20 µm wall < 30 µm min trace
    res = pipeline.slice_mesh_obj(wall, prof_v02, name="thin", center_xy=False, workers=1, thin="drop")  # v0.6: the v0.5 drop mode (default now widens, process rule)
    assert res.plan.predicted_features() == 0
    assert _codes(res, "DROPPED", "fail") == list(range(10))
    assert res.layer_status_counts()["fail"] == 10
    L = res.plan.layers[3]
    assert L.dropped_polygons and L.dropped_area_mm2 == pytest.approx(0.5 * 0.02, rel=1e-6)
    ex = res.explain_layer(3)
    assert ex.severity == "fail" and "nothing is printed here" in ex.text and "k=3" not in ex.text
    assert any(n.startswith("DROPPED: 10 layer(s) print nothing") for n in res.notes)


@pytest.mark.parametrize("fin_w, warn", [(0.4, True), (0.02, False)])
def test_partly_dropped_layer_warns_from_five_percent(prof_v02, fin_w, warn):
    """A 0.4 × 0.4 mm block and, 100 µm away, a separate 20 µm-thick fin: 0.6 mm long → 7 % of the layer's design
    (WARN); 0.05 mm → 0.6 % (no flag).  (A thin part ATTACHED to a wide polygon is not dropped — the filter is per
    contour.)"""
    fin_len = 0.6 if warn else 0.05
    block = shapely.box(0, 0, 0.4, 0.4)
    fin = shapely.box(0.5, 0.19, 0.5 + fin_len, 0.21)                  # 20 µm thick, separate contour
    mesh = trimesh.util.concatenate([_extrude(block, 0.0, 0.02), _extrude(fin, 0.0, 0.02)])
    res = pipeline.slice_mesh_obj(mesh, prof_v02, name="fin", center_xy=False, workers=1, thin="drop")  # v0.6: the v0.5 drop mode (default now widens, process rule)
    assert res.plan.predicted_features() > 0
    got = _codes(res, "DROPPED", "warn")
    assert (got == list(range(10))) is warn, got
    assert not _codes(res, "DROPPED", "fail")


# --------------------------------------------------------------------------- #
# 3 — the mesh OVERHANG check marks a layer amber at most
# --------------------------------------------------------------------------- #
# T-a / T-d (process rule, design rule; changed 2026-11-14): the 30° cone is 20 layers tall (same angle, width and 2 µm
# layers), sliced once through the test cache (`test_v17_t2.sliced_cone`, the cone test_pipeline / test_support use);
# the layer explained is k = 10, the middle of the short cone, as k = 20 was of the 50-layer one; the 1.6.0 body at
# 50 layers is the `nightly` twin `..._50_layers`.
def test_mesh_overhang_never_paints_a_layer_red(prof_v02):
    _check_overhang_never_red(sliced_cone(prof_v02, 30, 50, SHORT_LAYERS), 10)


@pytest.mark.nightly
def test_mesh_overhang_never_paints_a_layer_red_50_layers(prof_v02):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    _check_overhang_never_red(pipeline.slice_mesh_obj(_cone(30, 50), prof_v02, name="cone", center_xy=False,
                                                      workers=1), 20)


def _check_overhang_never_red(res, k_explain):
    assert res.overhang is not None and res.overhang.fraction_below > res.overhang.fail_fraction
    _, codes, _ = res._layer_ranks()
    oh = {k: c["OVERHANG"] for k, c in enumerate(codes) if "OVERHANG" in c}
    assert oh and set(oh.values()) == {2}
    fails = set(_sup(res, "fail"))
    for k in oh:
        assert res.layer_status()[k].severity == ("fail" if k in fails else "warn")
    line = next(x for x in res.explain_layer(k_explain).other if "OVERHANG" in x)
    assert line.startswith("WARN OVERHANG") and "judged on its cross-section" in line


# T-a / T-d (process rule, design rule; changed 2026-11-14): the 30° cone is 20 layers tall (same angle, width and 2 µm
# layers), sliced once through the test cache (`test_v17_t2.sliced_cone`, the cone test_pipeline / test_support use);
# the layer explained is k = 10, the middle of the short cone, as k = 20 was of the 50-layer one; the 1.6.0 body at
# 50 layers is the `nightly` twin `..._50_layers`.
# The patched OVERHANG_LAYER_MAX_RANK is read only when the ranks are asked for (`SliceResult._layer_ranks`, whose
# memo key holds it), never while slicing, so the stored slice is the slice under the patch too.
def test_mesh_overhang_rank_none_restores_v04(prof_v02, monkeypatch):
    monkeypatch.setattr(pipeline, "OVERHANG_LAYER_MAX_RANK", None)
    res = sliced_cone(prof_v02, 30, 50, SHORT_LAYERS)
    _, codes, _ = res._layer_ranks()
    assert 3 in {c.get("OVERHANG") for c in codes}


@pytest.mark.nightly
def test_mesh_overhang_rank_none_restores_v04_50_layers(prof_v02, monkeypatch):
    """The 1.6.0 test at 50 layers (T-a's nightly twin)."""
    monkeypatch.setattr(pipeline, "OVERHANG_LAYER_MAX_RANK", None)
    res = pipeline.slice_mesh_obj(_cone(30, 50), prof_v02, name="cone", center_xy=False, workers=1)
    _, codes, _ = res._layer_ranks()
    assert 3 in {c.get("OVERHANG") for c in codes}


# --------------------------------------------------------------------------- #
# 4 — one-hole walls up to 1.5 line widths THICK are ONE ring
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("wall_um", [70.0, 80.0])
def test_ring_wall_up_to_one_and_a_half_lines_thick_is_one_closed_ring(prof_v02, wall_um):
    assert C.RING_WALL_MAX_LINES == 1.5 and prof_v02.line_width_um == 55.0
    res = pipeline.slice_mesh_obj(_tube(wall_um), prof_v02, name="tube", center_xy=False, workers=1)
    by_k = _paths_by_k(res)
    assert sorted(by_k) == list(range(res.plan.n_layers))
    for k, ps in by_k.items():
        assert len(ps) == 1 and ps[0].closed and ps[0].kind == "wall", (k, [(p.kind, p.closed) for p in ps])
    r = np.hypot(*np.asarray(by_k[5][0].vertices).T)
    assert np.allclose(r, 0.4 + wall_um / 2000.0, atol=(wall_um - 55.0) / 2000.0 + 0.001)


def test_ring_wall_thicker_than_the_limit_stays_concentric(prof_v02):
    res = pipeline.slice_mesh_obj(_tube(100.0), prof_v02, name="tube", center_xy=False, workers=1)
    assert res.classify_counts["thick_wall"] == res.plan.n_layers and res.classify_counts["wall"] == 0


def test_ring_wall_limit_none_restores_v04(prof_v02, monkeypatch):
    monkeypatch.setattr(C, "RING_WALL_MAX_LINES", None)
    res = pipeline.slice_mesh_obj(_tube(70.0), prof_v02, name="tube", center_xy=False, workers=1)
    assert res.classify_counts["thick_wall"] == res.plan.n_layers


def test_wavy_ring_between_one_and_one_and_a_half_lines_is_one_ring(prof_v02):
    n = 720
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r_out = 0.5 + 0.0075 * (1 + np.cos(24 * t))
    outer = shapely.Polygon(np.column_stack([r_out * np.cos(t), r_out * np.sin(t)]))
    poly = outer.difference(shapely.Point(0, 0).buffer(0.44, quad_segs=64))
    res = pipeline.slice_mesh_obj(_extrude(poly, 0.0, 0.02), prof_v02, name="wavy", center_xy=False, workers=1)
    for k, ps in _paths_by_k(res).items():
        assert len(ps) == 1 and ps[0].closed, (k, len(ps))
