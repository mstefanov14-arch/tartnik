"""
v1.0 core-3D (builder B3): section stacks, pipeline.slice_sections, G1 widen_below / G2 trim_unsupported, metrics,
candidates, the `optimize` CLI.  SYNTHETIC fixtures only (fixtures/optimizer/synthetic, fixtures/synthetic, the Eiffel
fixture) — never Mike's models.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import shapely
import trimesh
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile, Severity
from ajslice.optimize import registry
from ajslice.optimize.contracts import (Candidate, Diagnosis, Metrics, OpReport, PillarSpec, Reason, SectionStack,
                                        check_operator)
from ajslice.optimize.envelope import RemovalNotAllowed, step_mm, trim_unsupported, widen_below
from ajslice.optimize.metrics import compare, heatmap, rotational_order, silhouette_mean
from ajslice.optimize.stack import (derive, layer_geometry, prepare_source, stack_from_mesh, stack_from_prepared,
                                    stack_to_mesh, volume_mm3)
from ajslice.pipeline import slice_mesh_obj, slice_sections

FIX = Path(__file__).resolve().parents[2] / "fixtures"
OPT = FIX / "optimizer" / "synthetic"
MESH_ONLY = ("OVERHANG", "FILLET", "OPEN_MESH")


@pytest.fixture(scope="module")
def lfp() -> ProcessProfile:
    return ProcessProfile.from_nozzle("300-LFP")


def _load(name: str):
    return trimesh.load(str(OPT / f"{name}.stl"))


def _fp(res, drop=()):
    return dict(n=res.plan.n_layers, features=res.plan.predicted_features(),
                flags=[(f.severity.value, f.code, f.k, f.message) for f in res.plan.flags if f.code not in drop],
                paths=[(f.k, f.kind, [tuple(np.round(v, 12)) for v in f.vertices]) for f in res.plan.paths],
                cols=[(c.id, c.centers, c.radius_mm) for c in res.plan.columns],
                status=[(s.k, s.severity, s.codes) for s in res.layer_status()])


def _boxes(x0: float, x1: float, n: int = 10, h: float = 0.002) -> SectionStack:
    return SectionStack([box(x0, 0.0, x1, 1.0)] * n, [(k + 0.5) * h for k in range(n)], h, "boxes")


# --------------------------------------------------------------------------- #
# stack round trip: stack_from_mesh → slice_sections == slice_mesh_obj
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,noz,kw", [("SYNTH_mushroom", "300-LFP", {"target_height_mm": 0.5}),
                                         ("SYNTH_link_pair", "300-LFP", {"target_height_mm": 0.2}),
                                         ("synthetic/SYNTH_open_cap_cyl_d60_h400", 300, {}),
                                         ("synthetic/SYNTH_strut_tilt20_d40_h200", "300-NMC", {})])
def test_stack_round_trip_equals_slice_mesh_obj(name, noz, kw):
    prof = ProcessProfile.from_nozzle(noz)
    m = trimesh.load(str(FIX / f"{name}.stl")) if name.startswith("synthetic/") else _load(name)
    r0 = slice_mesh_obj(m, prof, workers=1, name="RT", **kw)
    src = prepare_source(m, prof, **kw)
    st = stack_from_prepared(src, prof, name="RT")
    assert st.n_layers == r0.plan.n_layers
    assert np.allclose(st.z_mm, [L.z_mm for L in r0.plan.layers], rtol=0, atol=1e-15)
    r1 = slice_sections(st, prof, mesh=src.mesh, name="RT")        # with the source mesh: everything equal
    assert _fp(r1) == _fp(r0)
    assert r1.layer_status_counts() == r0.layer_status_counts()
    r2 = slice_sections(st, prof, name="RT")                       # sections only: the same but the mesh checks
    assert _fp(r2, MESH_ONLY)["flags"] == _fp(r0, MESH_ONLY)["flags"]
    assert _fp(r2)["features"] == _fp(r0)["features"] and _fp(r2)["paths"] == _fp(r0)["paths"]
    assert r2.mesh is None and r2.overhang is None
    assert any("sliced from design sections" in n for n in r2.notes)
    assert set(r2.plan.design) == {k for k in range(st.n_layers) if not st.sections[k].is_empty}


def test_stack_meta_scale_and_width_cap(lfp):
    m = _load("SYNTH_hex_lattice_disc")                 # 40 × 34.6 × 2 mm: 500 µm tall would be 10 mm wide
    st = stack_from_mesh(m, lfp, target_height_mm=0.5, max_width_mm=8.0, name="hex")
    assert st.meta["capped_by_width"] is True
    assert st.meta["scale"] == pytest.approx(8.0 / 40.0)
    assert max(st.meta["extents_mm"][:2]) == pytest.approx(8.0, rel=1e-9)
    assert st.meta["extents_mm"][2] == pytest.approx(0.4, rel=1e-6)
    assert st.n_layers == 200 and st.z_mm[0] == pytest.approx(0.001)
    st2 = stack_from_mesh(_load("SYNTH_mushroom"), lfp, target_height_mm=0.5, max_width_mm=8.0)
    assert st2.meta["capped_by_width"] is False and st2.meta["extents_mm"][2] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        stack_from_mesh(m, lfp, target_height_mm=0.5, scale=2.0)
    with pytest.raises(ValueError):
        stack_from_mesh(m, lfp, target_height_mm=-1.0)


def test_stack_to_mesh_watertight_volume_and_pillars(lfp):
    st = stack_from_mesh(_load("SYNTH_mushroom"), lfp, target_height_mm=0.5)
    me = stack_to_mesh(st)
    assert me.is_watertight and len(me.split(only_watertight=False)) == 1
    assert me.volume == pytest.approx(volume_mm3(st), rel=1e-6)
    assert len(me.faces) < 5000                         # identical layers are ONE prism (stem, cap)
    pil = PillarSpec("spire", 0, [(0.6, 0.0)] * 5 + [(0.6 + 0.001 * i, 0.0) for i in range(5)] + [None], 0.015)
    st2 = derive(st, pillars=[pil], op="widen_below", params={"test": True})
    assert st2.meta["ops"][-1]["op"] == "widen_below" and st.meta["ops"] == []      # derive never mutates
    me2 = stack_to_mesh(st2)
    drop = math.pi * 0.015 ** 2 * st.layer_height_mm
    assert me2.volume - me.volume == pytest.approx(10 * drop, rel=0.02)            # 10 drops, polygonal circles
    assert layer_geometry(st2, 3).area > layer_geometry(st, 3).area


def test_slice_sections_explicit_pillars_and_design(lfp):
    n, h = 20, lfp.layer_height_mm
    secs = [box(-0.2, -0.2, 0.2, 0.2) if k < 10 else shapely.Polygon() for k in range(n)]
    st = SectionStack(secs, [(k + 0.5) * h for k in range(n)], h, "pad_spire",
                      pillars=[PillarSpec("tip", 10, [(0.0, 0.0)] * 10, 0.015)])
    res = slice_sections(st, lfp)
    ids = [c.id for c in res.plan.columns]
    assert "XP_tip" in ids
    col = next(c for c in res.plan.columns if c.id == "XP_tip")
    assert [k for k, _, _ in col.centers] == list(range(10, 20)) and col.radius_mm == pytest.approx(0.015)
    assert sorted(res.plan.design) == list(range(20))
    assert res.plan.design[15].area == pytest.approx(math.pi * 0.015 ** 2, rel=0.05)
    assert res.layer_status_counts()["fail"] == 0
    with pytest.raises(ValueError):
        slice_sections(st, lfp, thin="nope")


# --------------------------------------------------------------------------- #
# G1 / G2
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def g1(lfp):
    """{name: (original stack, its slice, {mode: (candidate, report, slice)})} at 0.5 mm on 300-LFP."""
    out = {}
    for name, modes in (("SYNTH_mushroom", ("solid", "shell")), ("SYNTH_hull", ("solid",))):
        st = stack_from_mesh(_load(name), lfp, target_height_mm=0.5, max_width_mm=8.0, name=name)
        r0 = slice_sections(st, lfp)
        cands = {}
        for mode in modes:
            c, rep = widen_below(st, lfp, mode=mode)
            cands[mode] = (c, rep, slice_sections(c, lfp))
        out[name] = (st, r0, cands)
    return out


def _fail_layers(res, codes=("SUPPORT", "OVERHANG")):
    return [s.k for s in res.layer_status() if s.severity == "fail" and set(s.codes) & set(codes)]


@pytest.mark.parametrize("name,mode", [("SYNTH_mushroom", "solid"), ("SYNTH_mushroom", "shell"),
                                       ("SYNTH_hull", "solid")])
def test_g1_makes_fixtures_printable_and_keeps_the_footprint(g1, lfp, name, mode):
    st, r0, cands = g1[name]
    c, rep, res = cands[mode]
    assert _fail_layers(r0), "the fixture must fail before the operator"
    assert _fail_layers(res) == []
    assert res.layer_status_counts()["fail"] == 0
    assert volume_mm3(c) > volume_mm3(st) and rep.added_mm3 > 0 and rep.removed_mm3 == 0
    m = compare(st, c, profile=lfp, result=res)
    assert m.silhouette_iou["top"] == pytest.approx(1.0, abs=1e-3)    # the cap / deck footprint is kept
    assert m.removed_mm3 == pytest.approx(0.0, abs=1e-12) and m.fail_layers == 0
    assert m.elements["bodies"] == (1, 1)
    assert rep.op == "widen_below" and rep.summary and rep.details and rep.params["mode"] == mode
    assert c.meta["ops"][-1]["op"] == "widen_below"


def test_g1_never_removes_and_satisfies_c3(g1, lfp):
    st, _, cands = g1["SYNTH_mushroom"]
    for mode in ("solid", "shell"):
        c = cands[mode][0]
        for k in range(st.n_layers):
            assert st.sections[k].difference(c.sections[k]).area < 1e-12          # nothing of the design removed
        d = lfp.layer_height_mm / math.tan(math.radians(lfp.critical_angle_deg))  # the exact limit (no slack)
        tol = 0.25 * lfp.droplet_mm ** 2                                         # SUPPORT's noise area
        for k in range(1, c.n_layers):
            out = c.sections[k].difference(c.sections[k - 1].buffer(d, quad_segs=16))
            assert out.area < tol, (mode, k, out.area)
    # the solid skirt reaches the stem foot at 55°: 179 layers, one region
    c, rep, _ = cands["solid"]
    assert sum(1 for k in range(st.n_layers) if c.sections[k].area > st.sections[k].area + 1e-12) == 179
    assert rep.params["delta_um"] == pytest.approx(step_mm(lfp, lfp.layer_height_mm) * 1000.0, abs=1e-4)


def test_g1_shell_uses_less_material_than_solid(g1, lfp):
    st, _, cands = g1["SYNTH_mushroom"]
    solid, shell = cands["solid"][0], cands["shell"][0]
    assert volume_mm3(st) < volume_mm3(shell) < volume_mm3(solid)
    assert compare(st, shell, with_elements=False).volume_iou > compare(st, solid, with_elements=False).volume_iou
    # the cavity is closed at the top: the layer under the cap has no hole of its own
    k_cap = next(k for k in range(st.n_layers) if st.sections[k].area > 1.5 * st.sections[0].area)
    assert len(list(shapely.get_parts(shell.sections[k_cap - 1]))) <= 2


def test_g1_volume_cap_falls_back_to_shell(g1, lfp):
    st = g1["SYNTH_mushroom"][0]
    c, rep = widen_below(st, lfp, mode="solid", max_added_ratio=0.5)
    assert rep.params["mode"] == "shell" and rep.warnings
    assert any("cap" in w for w in rep.warnings)


def test_g2_refuses_without_allow_removal(g1, lfp):
    st = g1["SYNTH_mushroom"][0]
    with pytest.raises(RemovalNotAllowed):
        trim_unsupported(st, lfp)
    c, rep = trim_unsupported(st, lfp, allow_removal=True)
    assert rep.removed_mm3 > 0 and rep.added_mm3 == 0 and rep.warnings
    for k in range(st.n_layers):
        assert c.sections[k].difference(st.sections[k]).area < 1e-12             # only ever removes
    assert slice_sections(c, lfp).layer_status_counts()["fail"] == 0


def test_operators_registered():
    registry.load_all()
    for name in ("widen_below", "trim_unsupported"):
        assert registry.get(name) is not None and check_operator(registry.get(name)) == []


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_metrics_identities_and_known_box_iou(lfp):
    a, b = _boxes(0.0, 1.0), _boxes(0.5, 1.5)
    m = compare(a, a, profile=lfp)
    assert m.volume_iou == 1.0 and m.silhouette_iou == {"top": 1.0, "front": 1.0, "side": 1.0}
    assert m.mean_dist_um == 0.0 and m.max_dist_um == 0.0 and m.added_mm3 == 0 and m.removed_mm3 == 0
    assert m.volume_ratio == 1.0
    m = compare(a, b, profile=lfp)
    assert m.volume_iou == pytest.approx(1.0 / 3.0, abs=1e-9)
    assert m.silhouette_iou["top"] == pytest.approx(1.0 / 3.0, abs=0.01)          # raster, one bead / 4
    assert m.silhouette_iou["front"] == pytest.approx(1.0 / 3.0, abs=1e-9)        # exact intervals
    assert m.silhouette_iou["side"] == pytest.approx(1.0, abs=1e-9)
    assert m.added_mm3 == pytest.approx(0.5 * 0.02) and m.removed_mm3 == pytest.approx(0.5 * 0.02)
    assert 0 < m.mean_dist_um < 500 and m.max_dist_um == pytest.approx(500, abs=15)
    assert silhouette_mean(m) == pytest.approx((1 / 3 + 1 / 3 + 1) / 3, abs=0.01)
    assert np.allclose(heatmap(a, a), 0.0, atol=1e-6)
    h = heatmap(a, b)                          # b's corners at x = 1.5 are 500 µm out; at x = 0.5 on a's edge
    assert h.max() == pytest.approx(500.0, abs=1e-6) and h.min() == pytest.approx(0.0, abs=1e-6)
    small = SectionStack([box(0.25, 0.25, 0.75, 0.75)] * 10, a.z_mm, a.layer_height_mm, "small")
    assert np.allclose(heatmap(a, small), -250.0, atol=1e-6)     # every surface point 250 µm inside: removed


def test_metrics_elements_and_symmetry(lfp):
    star = shapely.Polygon([(math.cos(t) * (1 + 0.3 * math.cos(6 * t)), math.sin(t) * (1 + 0.3 * math.cos(6 * t)))
                            for t in np.linspace(0, 2 * math.pi, 721)[:-1]])
    st = SectionStack([star.difference(Point(0, 0).buffer(0.2))] * 4, [0.001, 0.003, 0.005, 0.007], 0.002, "star")
    m = compare(st, st, profile=lfp)
    assert m.elements["symmetry"] == (6, 6) and m.elements["holes"] == (1, 1) and m.elements["holes_top"] == (1, 1)
    from ajslice.optimize.metrics import top_raster

    def mask(g):
        return top_raster([SectionStack([g], [0.001], 0.002, "m")], px=360)[0][0]
    disc = mask(Point(0, 0).buffer(1.0, quad_segs=64))
    rect = mask(box(-1.5, -0.6, 1.5, 0.6))
    assert rotational_order(disc) == 0 and rotational_order(rect) == 2
    two = SectionStack([shapely.MultiPolygon([box(0, 0, 0.2, 0.2), box(0.5, 0, 0.7, 0.2)])] * 3,
                       [0.001, 0.003, 0.005], 0.002, "two")
    assert compare(two, two).elements["bodies"] == (2, 2)


def test_metrics_result_scores(g1, lfp):
    st, r0, cands = g1["SYNTH_hull"]
    c, _, res = cands["solid"]
    m = compare(st, c, profile=lfp, result=res)
    assert m.fail_layers == 0 and m.features == res.plan.predicted_features() > 0
    assert m.print_time_s is not None and m.print_time_s > 0
    m0 = compare(st, st, profile=lfp, result=r0)
    assert m0.fail_layers > 0


# --------------------------------------------------------------------------- #
# diagnose (Eiffel 750 µm, 300-LFP) / optimize / save / CLI
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def eiffel_lfp(lfp):
    from ajslice import pipeline
    return pipeline.slice_stl(FIX / "eiffel_final.stl", lfp, target_height_mm=0.75, thin="drop", workers=1)


def test_diagnose_eiffel_names_support_and_angle(eiffel_lfp):
    from ajslice.optimize.candidates import diagnose
    d = diagnose(eiffel_lfp)
    assert isinstance(d, Diagnosis) and not d.printable
    codes = {r.code for r in d.reasons if r.severity == "fail"}
    # 2026-12-04 (1.8 F2, design rule triage item 4; found by the wave 3 gate's full test run): this slice had 4 ANGLE FAILs
    # (drop-column steps past the allowed step) until 1.8.2; with the warning band read on the printed drop each of
    # them passes (0 ANGLE flags of any severity here, ours), so the diagnosis names SUPPORT (58 FAIL flags) and
    # DROPPED and no longer ANGLE.  `test_v18_one_band` and `test_eiffel` hold the ANGLE rule itself.
    assert {"SUPPORT"} <= codes and "ANGLE" not in codes, codes
    sup = next(r for r in d.reasons if r.code == "SUPPORT")
    assert 0 <= sup.k0 <= sup.k1 < eiffel_lfp.plan.n_layers
    assert sup.detail["critical_angle_deg"] == 55.0 and sup.detail["allowed_step_um"] == pytest.approx(1.4, abs=0.01)
    assert sup.detail["plain"].startswith("Layers ") and "widen_below" in sup.suggested_ops
    assert d.suggested_ops[0] in ("abstract_members", "widen_below") or "widen_below" in d.suggested_ops
    assert d.reasons[0].severity == "fail"


@pytest.fixture(scope="module")
def mushroom_opt(lfp):
    from ajslice.progress import ProgressEvent
    events: list[ProgressEvent] = []
    # G1 only: the pattern operators no-op on the mushroom, and G3 / G4 / G5 are B4's (test_v10_abstraction) — the
    # explicit subset keeps this file to a few minutes on shared CPUs
    cands = __import__("ajslice.optimize.candidates", fromlist=["optimize"]).optimize(
        _load("SYNTH_mushroom"), lfp, intent="solid", progress=events.append, operators=("widen_below",))
    return cands, events


def test_optimize_mushroom_ranked_printable_candidates(mushroom_opt, lfp):
    cands, events = mushroom_opt
    assert 2 <= len(cands) <= 3
    for c in cands:
        assert isinstance(c, Candidate) and isinstance(c.metrics, Metrics) and c.intent == "solid"
        assert c.metrics.fail_layers == 0 and c.result.layer_status_counts()["fail"] == 0
        assert c.ops and all(isinstance(r, OpReport) for r in c.ops)
        assert c.mesh is not None and c.heat is not None and len(c.heat) == len(c.mesh.vertices)
        assert c.heat.max() > 0 and c.heat.min() > -1.0          # material only added
        assert any(line.startswith("optimized: widen_below(") for line in c.result.plan.extra_header)
    ious = [c.metrics.volume_iou for c in cands]
    assert ious == sorted(ious, reverse=True)                    # all printable → ranked by volume IoU
    fr = [e.fraction for e in events if e.fraction is not None]
    assert fr == sorted(fr) and fr[-1] == 1.0 and events[-1].stage == "done"
    assert {"load", "diagnose", "operators", "score", "done"} <= {e.stage for e in events}


def test_optimize_cancel_and_bad_intent(lfp):
    from ajslice.optimize.candidates import optimize
    from ajslice.progress import Cancelled, CancelToken
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(Cancelled):
        optimize(_load("SYNTH_link_pair"), lfp, intent="solid", cancel=tok)
    with pytest.raises(Cancelled):
        optimize(_load("SYNTH_link_pair"), lfp, intent="preserve", cancel=lambda: True)
    with pytest.raises(ValueError):
        optimize(_load("SYNTH_link_pair"), lfp, intent="bigger")


def test_save_candidate_files_and_source_guard(mushroom_opt, tmp_path):
    from ajslice.optimize.candidates import save_candidate
    c = mushroom_opt[0][0]
    paths = save_candidate(c, tmp_path / "c1")
    assert set(paths) == {"stl", "plan_json", "lsp", "summary_json"} and all(p.exists() for p in paths.values())
    assert "optimized: widen_below(" in paths["lsp"].read_text(encoding="utf-8")
    sj = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert sj["optimized"]["optimized"].startswith("optimized: ") and sj["optimized"]["metrics"]["fail_layers"] == 0
    pj = json.loads(paths["plan_json"].read_text(encoding="utf-8"))
    assert pj["optimized"]["ops"][0]["op"] == "widen_below"
    back = trimesh.load(str(paths["stl"]))
    assert back.is_watertight and back.volume == pytest.approx(volume_mm3(c.stack), rel=1e-4)
    with pytest.raises(FileExistsError):
        save_candidate(c, tmp_path / "c1")
    c.stack.meta["source_path"] = str(tmp_path / "c2" / paths["stl"].name)
    try:
        with pytest.raises(ValueError, match="source"):
            save_candidate(c, tmp_path / "c2", overwrite=True)
    finally:
        c.stack.meta.pop("source_path", None)


def test_cli_optimize_writes_candidates(mushroom_opt, tmp_path, monkeypatch, capsys):
    import ajslice.optimize.candidates as cand_mod
    from ajslice.cli import main
    seen = {}

    def fake_optimize(mesh, prof, **kw):                          # the real run is the fixture's (CPU budget)
        seen.update(kw, preset=prof.preset_label, crit=prof.critical_angle_deg)
        return mushroom_opt[0]
    monkeypatch.setattr(cand_mod, "optimize", fake_optimize)
    out = tmp_path / "opt"
    rc = main(["optimize", str(OPT / "SYNTH_mushroom.stl"), "--intent", "solid", "--height", "500",
               "--max-width", "8000", "--out", str(out)])
    assert rc == 0
    assert seen["intent"] == "solid" and seen["target_height_mm"] == pytest.approx(0.5)
    assert seen["max_width_mm"] == pytest.approx(8.0) and seen["allow_removal"] is False and seen["crit"] == 55.0
    folders = sorted(p for p in out.iterdir() if p.is_dir())
    assert len(folders) == len(mushroom_opt[0])
    for f in folders:
        assert {p.suffix for p in f.iterdir()} >= {".stl", ".lsp", ".json"}
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert [c["rank"] for c in summ["candidates"]] == list(range(1, len(folders) + 1))
    text = capsys.readouterr().out
    assert "volume match (IoU)" in text and "material" in text and "printable" in text
    rc = main(["optimize", str(OPT / "SYNTH_mushroom.stl"), "--intent", "solid", "--out", str(out)])
    assert rc == 2                                                # non-empty --out without --overwrite
    assert main(["optimize", str(OPT / "SYNTH_mushroom.stl"), "--intent", "solid", "--height", "-5",
                 "--out", str(tmp_path / "x")]) == 2


def test_pick_keeps_both_lattice_variants_and_names(lfp):
    from ajslice.optimize.candidates import _pick, candidate_name, lattice_variant
    st = _boxes(0.0, 1.0)

    def cand(name, variant, iou):
        ops = [OpReport(op="lattice_coarsen", params={"variant": variant})] if variant else []
        ops.append(OpReport(op="widen_below", params={"mode": "solid", "angle_deg": 55.0}))
        m = Metrics(volume_iou=iou, silhouette_iou={"top": 1, "front": 1, "side": 1}, mean_dist_um=0, max_dist_um=0,
                    volume_ratio=1, added_mm3=0, removed_mm3=0)
        return Candidate(name=name, intent="solid", ops=ops, stack=st, metrics=m)
    ranked = [cand("a", "utilization", 0.9), cand("b", "utilization", 0.8), cand("c", None, 0.7),
              cand("d", "fine", 0.6)]
    picked = _pick(ranked, 3)
    assert [c.name for c in picked] == ["a", "b", "d"]                 # the best "fine" one is kept, rank order
    assert {lattice_variant(c) for c in picked} == {"utilization", "fine"}
    assert [c.name for c in _pick(ranked[:3], 2)] == ["a", "b"]
    assert candidate_name(ranked[0].ops, lfp) == "Fewer, larger cells + solid support"
    assert candidate_name([OpReport(op="widen_below", params={"mode": "shell", "angle_deg": 60.0})], lfp) == \
        "Hollow support at 60°"


def test_element_guard_rejects_pattern_ops_that_delete(lfp):
    from ajslice.optimize.candidates import lost_elements
    plate = box(0, 0, 1, 1)
    holed = plate.difference(shapely.MultiPolygon([Point(0.3, 0.5).buffer(0.1), Point(0.7, 0.5).buffer(0.1)]))
    a = SectionStack([holed] * 4, [0.001, 0.003, 0.005, 0.007], 0.002, "holed")
    coarse = derive(a, sections=[plate.difference(Point(0.5, 0.5).buffer(0.2))] * 4)
    solid = derive(a, sections=[plate] * 4)
    assert lost_elements(a, coarse, "lattice_coarsen", lfp) == ""             # 2 → 1 larger hole: coarsening
    assert "openings" in lost_elements(a, solid, "lattice_coarsen", lfp)      # 2 → 0: deleted
    assert lost_elements(a, solid, "widen_below", lfp) == ""                  # filling a void is G1's job
    two = SectionStack([shapely.MultiPolygon([box(0, 0, 0.2, 0.2), box(0.5, 0, 0.7, 0.2)])] * 3,
                       [0.001, 0.003, 0.005], 0.002, "two")
    one = derive(two, sections=[box(0, 0, 0.7, 0.2)] * 3)
    assert "bodies" in lost_elements(two, one, "thicken_strokes", lfp)


# --------------------------------------------------------------------------- #
# fix round (parent 2026-10-31): bodies never fused, supports never end in mid-air, compare speed, ranking
# --------------------------------------------------------------------------- #
def _bodies_per_layer(stack):
    from ajslice.optimize.envelope import label_bodies
    parts, ids, nb = label_bodies(stack)
    per = []
    for k in range(stack.n_layers):
        d: dict = {}
        for q, b in zip(parts[k], ids[k]):
            d.setdefault(b, []).append(q)
        per.append({b: shapely.union_all(v) for b, v in d.items()})
    return per, nb


def test_g1_never_fuses_bodies_link_pair(lfp):
    from ajslice.optimize.envelope import body_gap_mm
    st = stack_from_mesh(_load("SYNTH_link_pair"), lfp, target_height_mm=0.5, name="link")
    before, nb0 = _bodies_per_layer(st)
    assert nb0 == 2
    gap = body_gap_mm(lfp, st.n_layers)
    for mode in ("solid", "shell"):
        c, rep = widen_below(st, lfp, mode=mode)
        after, nb1 = _bodies_per_layer(c)
        assert nb1 == 2, mode
        assert rep.elements_after["bodies"] == 2 and not any("joins" in w for w in rep.warnings)
        for k in range(st.n_layers):
            b0 = list(before[k].values())
            if len(b0) < 2:
                continue
            g_before = b0[0].distance(b0[1])
            b1 = list(after[k].values())
            assert len(b1) == 2, (mode, k)
            g_after = b1[0].distance(b1[1])
            assert g_after >= min(g_before, gap) - 1e-9, (mode, k, g_before, g_after)
            # every added piece keeps the gap from the OTHER body
            added = c.sections[k].difference(st.sections[k])
            for q in shapely.get_parts(added):
                if q.area < 1e-12:
                    continue
                near = [v for v in b0 if v.distance(q) <= 1e-9]
                far = [v for v in b0 if v.distance(q) > 1e-9]
                for v in far:
                    if near:
                        assert v.distance(q) >= gap - 1e-9, (mode, k, v.distance(q), gap)


def _unsupported_added(st, c, prof):
    """Added material of `c` that does not stand on the layer below: a part that touches nothing below, or a spot
    past dz/tan(θc) that the SUPPORT rule would see (thicker than δ/2, or larger than its noise area)."""
    d = prof.layer_height_mm / math.tan(math.radians(prof.critical_angle_deg))
    bad = []
    for k in range(1, c.n_layers):
        below = layer_geometry(c, k - 1)
        for p in shapely.get_parts(layer_geometry(c, k)):
            if p.geom_type != "Polygon":
                continue
            add = p.difference(layer_geometry(st, k))
            if add.area < 1e-12:
                continue
            if below.is_empty or p.intersection(below).area <= 1e-14:
                bad.append((k, "floating"))
                continue
            for q in shapely.get_parts(add.difference(below.buffer(d * 1.02, quad_segs=16))):
                if q.area >= 0.25 * prof.droplet_mm ** 2 or not q.buffer(-d / 4.0).is_empty:
                    bad.append((k, "reach", q.area))
    return bad


def test_g1_supports_reach_material_or_the_substrate(g1, lfp):
    n, h = 120, lfp.layer_height_mm
    z = [(k + 0.5) * h for k in range(n)]
    shapes = {"floating_plate": SectionStack([shapely.Polygon() if k < 100 else box(-0.1, -0.1, 0.1, 0.1)
                                              for k in range(n)], z, h, "fp"),
              "ledge_on_post": SectionStack([box(-0.02, -0.02, 0.02, 0.02) if k < 100 else box(-0.02, -0.02, 0.3, 0.02)
                                             for k in range(n)], z, h, "lp"),
              "dot_over_nothing": SectionStack([shapely.Polygon() if k < 60 else Point(0, 0).buffer(0.01)
                                                for k in range(n)], z, h, "dot"),
              "mushroom": g1["SYNTH_mushroom"][0], "hull": g1["SYNTH_hull"][0]}
    for name, st in shapes.items():
        for mode in ("solid", "shell"):
            c, _ = widen_below(st, lfp, mode=mode)
            assert _unsupported_added(st, c, lfp) == [], (name, mode)
            # the bottom of every support is on layer 0 or on the design: layer 0 holds material under the plate
            if name in ("floating_plate", "dot_over_nothing"):
                assert not c.sections[0].is_empty, (name, mode)


def test_compare_is_fast_on_all_distinct_layers(lfp, monkeypatch):
    # 2026-11-14, T-c (process rule, design rule: seconds become counts of work; seconds are reported): was
    # `assert dt < 45.0`.  Asserted now: the work compare does on 250 all-distinct layers — the exact, layer-by-layer
    # route (not the voxel fallback of two grids), one layer pair per layer (250), and two voxelizations; dt is printed.
    import time
    from ajslice.optimize import metrics as MT
    seen = {"segments": [], "exact": [], "voxelize": 0}
    real_segments, real_exact, real_vox = MT._segments, MT.exact_overlap, MT.voxelize

    def segments(*a, **k):
        out = real_segments(*a, **k)
        seen["segments"].append(len(out))
        return out

    def exact(*a, **k):
        out = real_exact(*a, **k)
        seen["exact"].append(out is not None)
        return out

    def vox(*a, **k):
        seen["voxelize"] += 1
        return real_vox(*a, **k)
    monkeypatch.setattr(MT, "_segments", segments)
    monkeypatch.setattr(MT, "exact_overlap", exact)
    monkeypatch.setattr(MT, "voxelize", vox)
    t = np.linspace(0, 2 * math.pi, 2000, endpoint=False)

    def layer(k, grow=0.0):
        r = 3.0 + 0.5 * k / 250 + 0.05 * np.sin(17 * t + 0.03 * k) + grow
        return shapely.Polygon(np.c_[r * np.cos(t), r * np.sin(t)]).difference(Point(0, 0).buffer(1.0 + 0.002 * k))
    h = lfp.layer_height_mm
    a = SectionStack([layer(k) for k in range(250)], [(k + 0.5) * h for k in range(250)], h, "a")
    b = SectionStack([layer(k, 0.01) for k in range(250)], a.z_mm, h, "b")
    t0 = time.perf_counter()
    m = compare(a, b, profile=lfp)
    dt = time.perf_counter() - t0
    assert 0.9 < m.volume_iou < 1.0 and m.silhouette_iou["top"] > 0.98
    print(f"compare took {dt:.1f} s (reported, not asserted; ≈4 s on an idle 2-CPU box)")
    assert seen["exact"] and all(seen["exact"]), seen["exact"]          # the exact route, never the voxel fallback
    assert seen["segments"] and set(seen["segments"]) == {250}, seen["segments"]
    assert seen["voxelize"] == 2, seen["voxelize"]


def _filled(g):
    return shapely.union_all([shapely.Polygon(p.exterior) for p in shapely.get_parts(g) if p.geom_type == "Polygon"])


def test_g1_shell_keeps_the_solid_outer_surface(g1, lfp):
    """The shell only hollows the inside of the solid support: trimming an unsupported spot at the cavity's ceiling
    instead had cascaded up the slope and cut the hull's stern corners away (15 SUPPORT FAIL layers)."""
    st = g1["SYNTH_hull"][0]
    solid = g1["SYNTH_hull"][2]["solid"][0]
    shell, rep = widen_below(st, lfp, mode="shell")
    for k in range(st.n_layers):
        s, h = solid.sections[k], shell.sections[k]
        if s is None or s.is_empty:
            continue
        assert h.difference(s).area < 1e-9, k                          # nothing outside the solid support
        assert s.difference(_filled(h)).area < 1e-9, k                 # and nothing of its outside taken away
    res = slice_sections(shell, lfp)
    assert res.layer_status_counts()["fail"] == 0 and _unsupported_added(st, shell, lfp) == []


def test_g1_truss_tower_lean_layers_and_printed_supports(lfp):
    """Truss tower (thin struts, a cone under every brace level): G1's layers stay small (65,000 vertices before —
    the slicer ran out of memory on them) and no support is left thinner than the min trace (the slicer read such
    a ring inside out: SUPPORT failures under every brace level)."""
    from ajslice.slicer.slice import is_thinner_than
    st = stack_from_mesh(_load("SYNTH_truss_tower"), lfp, target_height_mm=0.5, max_width_mm=8.0)
    c, rep = widen_below(st, lfp, mode="solid")
    nv = max(shapely.get_num_coordinates(g) for g in c.sections if g is not None)
    assert nv < 5000, nv
    assert not rep.warnings, rep.warnings
    for k in range(c.n_layers):
        for p in shapely.get_parts(c.sections[k]):
            sup = p.difference(st.sections[k]) if st.sections[k] is not None else p
            if sup.area > 0.01 * p.area:
                assert not is_thinner_than(p, lfp.min_trace_mm), (k, p.area)
    res = slice_sections(c, lfp)
    support_fail = [s.k for s in res.layer_status() if s.severity == "fail" and "SUPPORT" in s.codes]
    assert support_fail == []                          # the original fails 47 layers, SUPPORT among them


def test_ranking_never_puts_a_body_merge_first(lfp):
    from ajslice.optimize.candidates import _rank_key, merges_bodies
    st = _boxes(0.0, 1.0)

    def cand(name, bodies, fail, iou):
        m = Metrics(volume_iou=iou, silhouette_iou={"top": 1, "front": 1, "side": 1}, mean_dist_um=0, max_dist_um=0,
                    volume_ratio=1, added_mm3=0, removed_mm3=0, elements={"bodies": bodies}, fail_layers=fail)
        return Candidate(name=name, intent="preserve", ops=[], stack=st, metrics=m)
    fused = cand("fused, prints", (2, 1), 0, 0.95)
    kept = cand("kept, fails", (2, 2), 3, 0.80)
    single = cand("one body", (1, 1), 0, 0.9)
    assert merges_bodies(fused) and not merges_bodies(kept) and not merges_bodies(single)
    assert [c.name for c in sorted([fused, kept], key=_rank_key)] == ["kept, fails", "fused, prints"]


# --------------------------------------------------------------------------- #
# round 2: linked bodies, own patterns, the G3 gate, the silhouette guard
# --------------------------------------------------------------------------- #
def _diag(*codes):
    return Diagnosis(reasons=[Reason(code=c, k0=0, k1=3, severity="fail", detail={}, suggested_ops=()) for c in codes],
                     printable=False, suggested_ops=("lattice_coarsen", "widen_below", "lowpoly_rigid"))


def _ops_of(chains):
    return [[o for o, _ in c] for _, c in chains]


@pytest.fixture(scope="module")
def two_discs(lfp):
    """Two hex-lattice discs 2 mm apart: two separate designs (Mike's coasters: 9 of them), each with its pattern."""
    from shapely import affinity
    st = stack_from_mesh(_load("SYNTH_hex_lattice_disc"), lfp, target_height_mm=0.5, max_width_mm=4.0)
    d = st.sections[st.n_layers // 2]
    return SectionStack([shapely.union_all([d, affinity.translate(d, 6.0, 0.0)])] * 6, list(st.z_mm[:6]),
                        st.layer_height_mm, "two_discs")


def test_separate_bodies_keep_their_patterns_and_are_never_fused(two_discs, lfp):
    from ajslice.optimize.candidates import (_Cancel, _chains, _run_chain, available_ops, body_info,
                                             silhouette_envelope)
    from ajslice.optimize.metrics import bodies, holes_per_layer
    info = body_info(two_discs, lfp)
    assert info.bodies == 2 and info.linked == 0 and not info.articulated
    ops, _ = available_ops()
    for intent in ("solid", "preserve"):
        chains = _ops_of(_chains(intent, _diag("GAP", "SUPPORT"), ops, 55.0, False, info))
        assert any("lattice_coarsen" in c for c in chains), intent
        assert not any(o in ("lowpoly_rigid", "articulate_chevron") for c in chains for o in c), intent
    if "lattice_coarsen" in ops:                       # F2 really runs on both discs, and they stay two bodies
        out, reps, notes = _run_chain(two_discs, lfp, "solid", [("lattice_coarsen", {"variant": "utilization"})],
                                      ops, _Cancel(None), {}, silhouette_envelope(two_discs, lfp))
        assert [r.op for r in reps] == ["lattice_coarsen"], notes
        assert bodies(out) == 2
        assert 0 < max(holes_per_layer(out, 1e-6)) < max(holes_per_layer(two_discs, 1e-6))


def test_linked_bodies_get_chevron_joints_or_one_low_poly_body(lfp):
    from ajslice.optimize.candidates import _chains, available_ops, body_info
    st = stack_from_mesh(_load("SYNTH_link_pair"), lfp, target_height_mm=0.5)
    info = body_info(st, lfp)
    assert info.bodies == 2 and info.linked == 2 and info.links == 1 and not info.own_pattern
    ops, _ = available_ops()
    solid = _chains("solid", _diag("GAP", "SUPPORT"), ops, 55.0, False, info)
    keep = _chains("preserve", _diag("GAP", "SUPPORT"), ops, 55.0, False, info)
    # maintainer: two options — fused low-poly, or articulated; "solid" fuses first; no pattern operator on the joints
    # v1.2 (B2, 2026-11-05): the Solid body is the links bridged (lowpoly_rigid mode="bridge"), the low-poly remake
    # only its fallback; no support-only last resort ("exactly two outputs, Jointed and Solid body, every time" — a
    # half that cannot be made is a "not offered" entry).  Was: [G4, G5, LAST_RESORT] / [G5, G4, LAST_RESORT].
    from ajslice.optimize.candidates import JOINTED_FALLBACK_CHAIN, SOLID_BRIDGE_CHAIN, SOLID_FALLBACK_CHAIN
    # v1.3 (item 1, 2026-11-07), pinned chain list changed: the Jointed half gets its own fallback, every link loose
    # parts (JOINTED_FALLBACK_CHAIN, G5 loose_only).  Was: [G4b, G4, G5] / [G5, G4b, G4], three chains each.
    # 2026-11-13, B-14 (work-package, coordinator's merge review: nothing 1.6.0 offered is lost), pinned chain list changed:
    # the pin chain's own fallback — its loose links cut apart in place as 1.6.0 did (JOINTED_INPLACE_CHAIN), run only
    # when laying them apart gives no printable design.  Was four chains each, G5 twice.
    assert [c[0] for c in _ops_of(solid)] == ["lowpoly_rigid", "lowpoly_rigid", "articulate_chevron",
                                              "articulate_chevron", "articulate_chevron"]
    assert [c[0] for c in _ops_of(keep)] == ["articulate_chevron", "articulate_chevron", "articulate_chevron",
                                             "lowpoly_rigid", "lowpoly_rigid"]
    assert [n for n, _ in solid][:2] == [SOLID_BRIDGE_CHAIN, SOLID_FALLBACK_CHAIN]
    assert dict(solid)[SOLID_BRIDGE_CHAIN] == [("lowpoly_rigid", {"mode": "bridge"})]
    # 2026-11-15 (work-package, maintainer 14:55 on a part that can leave one way: "separate parts"): G5 reads a link the
    # original only hooks as separate parts (``join_hooked`` False).  Was {"loose_only": True}.
    assert dict(keep)[JOINTED_FALLBACK_CHAIN] == [("articulate_chevron", {"loose_only": True, "join_hooked": False})]
    # G4 / G5 run their own support pass; a G1 pass after them filled Benchy's door and left a ledge at a manta joint
    assert all(c == ["lowpoly_rigid"] or c == ["articulate_chevron"] for c in _ops_of(solid) + _ops_of(keep))
    assert len(solid) == len(keep) == 5                      # user/process two options (each half's fallbacks inside)
    assert not any(o in ("lattice_coarsen", "contour_harmonics", "thicken_strokes", "abstract_members")
                   for c in _ops_of(solid) + _ops_of(keep) for o in c)


def test_g3_only_on_a_truss(lfp):
    from ajslice.optimize.candidates import truss_found
    registry.load_all()
    if registry.OPERATORS.get("abstract_members") is None:
        pytest.skip("G3 is not in this build")
    assert truss_found(stack_from_mesh(_load("SYNTH_truss_tower"), lfp, target_height_mm=0.5, max_width_mm=8.0), lfp)
    assert not truss_found(stack_from_mesh(_load("SYNTH_link_pair"), lfp, target_height_mm=0.5), lfp)
    assert not truss_found(stack_from_mesh(_load("SYNTH_mushroom"), lfp, target_height_mm=0.5), lfp)


def test_silhouette_guard_rejects_an_operator_that_sticks_out(lfp):
    from ajslice.optimize.candidates import _Cancel, _run_chain, silhouette_envelope, sticks_out
    st = stack_from_mesh(_load("SYNTH_mushroom"), lfp, target_height_mm=0.5)
    env = silhouette_envelope(st, lfp)
    c, _ = widen_below(st, lfp, mode="solid")
    assert sticks_out(env, st) == "" and sticks_out(env, c) == ""     # a G1 slope stays under the design
    n, h = 60, lfp.layer_height_mm                                    # a plate 40 µm thick in a 120 µm frame
    plate = SectionStack([box(-0.5, -0.5, 0.5, 0.5) if k < 20 else shapely.Polygon() for k in range(n)],
                         [(k + 0.5) * h for k in range(n)], h, "plate")

    def spike(stack, profile, **kw):                                  # G3's "solid legs" on the manta, in small
        pil = PillarSpec("spike", 10, [(0.3, 0.0)] * (n - 10), 0.02)
        return derive(stack, pillars=[pil], op="spike"), OpReport(op="spike", summary="a spike")

    def thicker(stack, profile, **kw):                                # a little wider, not taller: kept
        return derive(stack, sections=[s.buffer(0.02) if not s.is_empty else s for s in stack.sections],
                      op="thicker"), OpReport(op="thicker", summary="thicker")
    out, reps, notes = _run_chain(plate, lfp, "preserve", [("spike", {}), ("thicker", {})],
                                  {"spike": spike, "thicker": thicker}, _Cancel(None), {},
                                  silhouette_envelope(plate, lfp))
    assert [r.op for r in reps] == ["thicker"]
    assert any("spike would stick out of the original's front view" in m for m in notes), notes
    # a chevron joint's arch roofs over the part it captures: kept, and its report says how far it rises
    out, reps, notes = _run_chain(plate, lfp, "preserve", [("articulate_chevron", {})], {"articulate_chevron": spike},
                                  _Cancel(None), {}, silhouette_envelope(plate, lfp))
    assert [r.op for r in reps] == ["spike"] and any("joint roofs rise out" in m for m in notes), notes


def test_slivers_are_not_bodies(lfp):
    """The Eiffel at 500 µm: one body and 3,310 slivers of thin braces; they are not bodies (articulation, G1's
    clearance zones, the merge ranking), while equal pieces all are."""
    from ajslice.optimize.candidates import body_info
    from ajslice.optimize.envelope import label_bodies
    from ajslice.optimize.metrics import bodies
    n, h = 20, lfp.layer_height_mm
    z = [(k + 0.5) * h for k in range(n)]
    slivers = [box(0.6 + 0.01 * k, 0.0, 0.602 + 0.01 * k, 0.002) for k in range(n)]   # 2 µm squares, none touching
    st = SectionStack([shapely.union_all([box(-0.5, -0.5, 0.5, 0.5), slivers[k]]) for k in range(n)], z, h, "slivers")
    assert bodies(st) == 1 and label_bodies(st)[2] == 1 and body_info(st, lfp).bodies == 1
    two = SectionStack([shapely.union_all([box(-0.5, -0.5, 0.5, 0.5), box(1.5, -0.5, 2.5, 0.5)])] * n, z, h, "two")
    assert bodies(two) == 2 and label_bodies(two)[2] == 2 and body_info(two, lfp).bodies == 2


def test_g1_adds_no_skirt_under_a_straight_thin_wall(lfp):
    """QA m9: the scalloped cup prints as it is (0 FAIL / 0 WARN); its straight thin wall stands bead on bead on the
    floor and on itself — G1 must not grow a skirt (it added +37 % top area)."""
    st = stack_from_mesh(_load("SYNTH_scalloped_cup"), lfp, target_height_mm=0.5, max_width_mm=8.0)
    c, rep = widen_below(st, lfp, mode="shell")
    top = lambda s: shapely.union_all([g for g in s.sections if g is not None and not g.is_empty]).area
    assert top(c) == pytest.approx(top(st), rel=1e-6) and rep.added_mm3 == pytest.approx(0.0, abs=1e-12)


def test_chain_budget_stops_an_operator_that_never_polls():
    """QA B2: G4 / G5 on FlyinProp polled cancel so rarely that a 180 s budget ran 268 s and 2.2 GB; the watchdog
    stops a chain at its next Python step, and a chain that ends in time is never stopped afterwards."""
    import time
    from ajslice.optimize.candidates import _Budget, _Cancel
    from ajslice.progress import Cancelled
    b = _Budget(_Cancel(None), 0.6, 1e9)
    t = time.monotonic()
    with pytest.raises(Cancelled):
        try:
            while True:
                sum(range(100))
        except Cancelled:
            b.close(settle=False)
            raise
    assert time.monotonic() - t < 3.0 and "time budget" in b.why
    ok = _Budget(_Cancel(None), 5.0, 1e9)
    time.sleep(0.1)
    ok.close()
    time.sleep(1.2)                                    # the watch has ended: nothing lands here
    u = _Budget(_Cancel(lambda: True), 60.0, 1e9)
    with pytest.raises(Cancelled):                     # the user's cancel still goes through check()
        u.check()
    u.close(settle=False)                              # (an unclosed 60 s watch fired Cancelled into a later test)


def test_chain_memory_budget_is_the_chains_growth_and_a_dropped_budget_never_fires():
    """Full suite 2026-10-31 (parent): an absolute 1,300 MB limit stopped every chain in a 2.7 GB test process (the
    desktop app can sit that high too), and a budget left unclosed fired Cancelled into an unrelated test 60 s later."""
    import gc
    import time
    from ajslice.optimize import candidates as C
    b = C._Budget(C._Cancel(None), 60.0, 50.0)
    assert b._over() is None                           # the process's own size is not the chain's
    b.rss0 -= 100.0                                    # as if the chain had grown by 100 MB
    assert "memory budget" in (b._over() or "")
    b.close(settle=False)
    C._Budget(C._Cancel(None), 0.3, 1e9)              # dropped at once: its watch must end, not fire
    gc.collect()
    time.sleep(1.2)                                    # a fired watch would raise Cancelled here
