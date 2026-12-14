"""Tartnik 1.9: a wall's start end alternates between layers; an optional lead-in on closed paths (`lisp.order`).

Both switches (`BuildPlan.alternate_starts`, `BuildPlan.lead_in`; `--alternate-starts`, `--lead-in`) are off by
default until a print confirms them [VERIFY by a print].  Asserted here, at preset 300-LFP and at preset 300:

* on consecutive layers each open path's first vertex alternates between its two ends and each closed path's seam
  moves to the vertex half its length round; the entities, every entity's vertex set and the feature count equal the
  order's with the switch off — in each order (rows, nearest, chain), with bands and with copy passes (drawn out);
* off, the .lsp body equals the base program's byte for byte (hashes recorded from the base program, tree 79b279e, for
  two generator files and two slices) and the header names neither switch;
* the lead-in lies on the drawn path (every vertex on the loop, the registered length printed twice), changes no count,
  and is drawn neither on open paths nor on short loops;
* the command line, the slice result and the app's slice call carry the switches; a slice's flags do not change.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ajslice.cli import main
from ajslice.lisp import order as O
from ajslice.lisp.emit import count_entities, emit_lisp, header_predicted_features
from ajslice.model import BandSpec, BuildPlan, Column, PathFeature, ProcessProfile, deposit_mm

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
WALL = FIXTURES / "synthetic" / "SYNTH_wall_w100_l1000_h100.stl"

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]
ORDERS = [pytest.param("rows", id="rows"), pytest.param("nearest", id="nearest"), pytest.param("chain", id="chain")]

#: sha256 of the .lsp body (from the first code line; the header block left out) written with both switches off by
#: the base program (tree 79b279e) — `_golden_plan` builds each case
BASE_BODY = {
    "300-LFP": {"wavy_copy_rows": "77cc29a7af5a9739f02291a73df511d7cb9b47789c440a1c724f463516d44aee",
                "pad_layers_nearest": "c56ac1973d03394a6d16df308e55f4bdf8e9ebcb85299881724d97a098f67280",
                "slice_wall_nearest": "9c09b48c0fe8025bc76862a721ca8622b32465f2bad6c8e0ebdabb00428a6b35",
                "box_nearest": "7ba09ab3ee8e51255c76f497916d3623a4c0e125d63e5f379caa1ce501c19952"},
    "300": {"wavy_copy_rows": "38b1d8598285290b954b724de668093621da5dd4f0ceedf875cafd9bf75e1790",
            "pad_layers_nearest": "6c890445125957b5aa1b2ccab6df9d6452e7ee68feda1cb80f744a170741e1c1",
            "slice_wall_nearest": "c6b381ee6faae8c84d17483908608e2f4ddd55775449bdf01108183b50cbf5aa",
            "box_nearest": "adeb929048192a0854c509cbbb14dcb991e8b42f9a2b01342f6133a3e6f262f8"},
}


def _prof(preset: str) -> ProcessProfile:
    """Preset 300 with the values the user types (30 µm, 2 µm, 40°); 300-LFP as the table holds it."""
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def _typed(preset: str) -> list:
    return ["--nozzle", preset] + (["--arc-diameter", "30", "--layer", "2", "--crit", "40"] if preset == "300" else [])


def _walls_plan(prof: ProcessProfile, layers: int = 6) -> BuildPlan:
    """The same layer `layers` times: a wavy wall (semicircles, bulges ±1), a straight wall along y, a bent wall, a
    closed square, a closed circle of two semicircles and a pillar column."""
    plan = BuildPlan(name="AltWalls", profile=prof, cal_box_mm=None)
    for k in range(layers):
        plan.paths += [
            PathFeature(k=k, kind="wall", vertices=[(0.1 * i, 0.0) for i in range(9)],
                        bulges=[1.0 if i % 2 == 0 else -1.0 for i in range(8)] + [0.0], layer_name="PATH",
                        id=f"wavy@{k}"),
            PathFeature(k=k, kind="wall", vertices=[(1.2, 0.0), (1.2, 0.6)], bulges=[0.0, 0.0], layer_name="PATH",
                        id=f"vert@{k}"),
            PathFeature(k=k, kind="wall", vertices=[(0.0, 0.3), (0.4, 0.7), (0.8, 0.9)], bulges=[0.0, 0.3, 0.0],
                        layer_name="PATH", id=f"bent@{k}"),
            PathFeature(k=k, kind="outline", vertices=[(1.5, 0.0), (1.9, 0.0), (1.9, 0.4), (1.5, 0.4)],
                        bulges=[0.0] * 4, closed=True, layer_name="OUTLINE", id=f"square@{k}"),
            PathFeature(k=k, kind="outline", vertices=[(2.2, 0.2), (2.6, 0.2)], bulges=[1.0, 1.0], closed=True,
                        layer_name="OUTLINE", id=f"ring@{k}")]
    plan.columns.append(Column(id="P", centers=[(k, 0.5, -0.3) for k in range(layers)], radius_mm=0.015,
                               layer_name="PILLAR_1"))
    return plan


def _layers(plan: BuildPlan, order: str, band=None, k0: int = 0, k1=None, **kw) -> list:
    """Every layer k0..k1−1 in print order, the head carried from layer to layer (as the .lsp writes them)."""
    start, cache = O.plan_start(plan), O.tour_cache(plan)
    pos, out = start, []
    for k in range(k0, plan.n_layers if k1 is None else k1):
        ents, _t, pos = O.layer_entities(plan, k, band, order=order, start=start, pos=pos, cache=cache, **kw)
        out.append(ents)
    return out


def _by_id(ents) -> dict:
    return {e.path.id.split("@")[0]: e for e in ents if e.kind == "path"}


def _drawn(plan: BuildPlan, k: int, pid: str) -> PathFeature:
    return next(pf for pf in plan.paths if pf.k == k and pf.id.split("@")[0] == pid)


def _body(text: str) -> str:
    """The .lsp from its first code line (the header block — leading comment and blank lines — left out)."""
    lines = text.splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.strip() and not ln.lstrip().startswith(";"))
    return "\n".join(lines[i:])


def _header(text: str) -> str:
    return text[: len(text) - len(_body(text))]


# --------------------------------------------------------------------------- #
# the order of one plan
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("preset", PRESETS)
def test_starts_alternate_and_nothing_else_changes(preset, order):
    plan = _walls_plan(_prof(preset))
    off = _layers(plan, order, alternate=False)
    on = _layers(plan, order, alternate=True)
    assert off == _layers(plan, order)                              # the plan's switch is off by default
    for k in range(plan.n_layers):
        a, b = _by_id(off[k]), _by_id(on[k])
        assert len(on[k]) == len(off[k]) and sorted(a) == sorted(b)
        for pid, e in b.items():
            assert set(e.vertices) == set(a[pid].vertices) and len(e.vertices) == len(a[pid].vertices)
            assert e.closed == a[pid].closed and e.fixed
        arcs = lambda ents: sorted((e.cx, e.cy, e.r, e.a0, e.a1) for e in ents if e.kind == "arc")
        assert arcs(on[k]) == arcs(off[k])                          # pillar Arcs as before (they turn by k)
    for k in range(1, plan.n_layers):
        prev, cur = _by_id(on[k - 1]), _by_id(on[k])
        for pid, e in cur.items():
            p = prev[pid]
            if not e.closed:                                        # the other end, the same path backwards
                assert e.vertices[0] == p.vertices[-1] and e.vertices[-1] == p.vertices[0], (k, pid)
                assert e.vertices == p.vertices[::-1]
                assert e.bulges[:-1] == pytest.approx([-x for x in reversed(p.bulges[:-1])])
            else:                                                   # the seam half the length round
                pf = _drawn(plan, k, pid)
                i_prev, i_cur = pf.vertices.index(p.vertices[0]), pf.vertices.index(e.vertices[0])
                assert i_cur != i_prev, (k, pid)
                if k % 2:
                    assert i_cur == O.opposite_vertex(pf.vertices, pf.bulges, i_prev)
                else:
                    assert i_prev == O.opposite_vertex(pf.vertices, pf.bulges, i_cur)


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_even_layers_keep_the_starts_the_order_gives(preset):
    """Even layers start every path where `nearest` with the switch off starts it from the plan's corner."""
    plan = _walls_plan(_prof(preset))
    start = O.plan_start(plan)
    for k in (0, 2, 4):
        nat = _by_id(O.layer_entities(plan, k, order="nearest", start=start, pos=start, alternate=False)[0])
        on = _by_id(O.layer_entities(plan, k, order="nearest", start=start, pos=start, alternate=True)[0])
        assert {p: e.vertices[0] for p, e in on.items()} == {p: e.vertices[0] for p, e in nat.items()}


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_travel_counts_the_alternated_order(preset):
    plan = _walls_plan(_prof(preset))
    plan.order = "nearest"
    off = O.plan_travel(plan)
    plan.alternate_starts = True
    on = O.plan_travel(plan)
    assert on["features"] == off["features"] == plan.predicted_features()
    start, total = O.plan_start(plan), 0.0                          # the layers walked one by one, head carried
    pos = start
    for k in range(plan.n_layers):
        _e, t, pos = O.layer_entities(plan, k, order="nearest", start=start, pos=pos)
        total += t
    assert on["travel_mm"] == pytest.approx(total, abs=1e-3)
    assert O.plan_travel(plan) == on                                # deterministic


@pytest.mark.parametrize("order", [pytest.param("nearest", id="nearest"), pytest.param("chain", id="chain")])
@pytest.mark.parametrize("preset", PRESETS)
def test_band_files_keep_the_starts_of_the_whole_file(preset, order, tmp_path):
    """k is global: a band file that starts on an odd layer starts its paths as the whole file does there."""
    p = _prof(preset)
    plan = _walls_plan(p)
    whole = _layers(plan, order, alternate=True)
    bands = [BandSpec(1, 0, 3, p.arc_diameter_um, p.scan_speed_mm_s, 0.0), BandSpec(2, 3, 6, p.arc_diameter_um,
                                                                          p.scan_speed_mm_s, 6.0)]
    for b in bands:
        got = _layers(plan, order, band=b, k0=b.k_start, k1=b.k_end, alternate=True)
        for k, ents in zip(range(b.k_start, b.k_end), got):
            assert {pid: e.vertices[0] for pid, e in _by_id(ents).items()} == \
                   {pid: e.vertices[0] for pid, e in _by_id(whole[k]).items()}
    plan.order, plan.alternate_starts = order, True
    for b in bands:
        r = emit_lisp(plan, tmp_path, band=b, n_bands=2, name=f"AltWalls_B{b.index}")
        assert "starts: alternate [VERIFY by a print]" in _header(r.text)
        assert r.predicted_features == plan.predicted_features(b.k_start, b.k_end)


@pytest.mark.parametrize("preset", PRESETS)
def test_copy_passes_are_drawn_out_and_alternate(preset, tmp_path):
    """A wavy wall of one drawn layer and three copy passes: with the switch on every pass is drawn, no AutoCAD
    copy, the same features; each row starts from the other end pass after pass (the DXF holds the same)."""
    from ajslice.generators import wavy_wall
    from ajslice.lisp.dxf import dxf_entities, dxf_entity_counts, emit_dxf
    p = _prof(preset)
    plan = wavy_wall(2.0, 4, p, name="WavyAlt")
    plan.order = "nearest"
    off = emit_lisp(plan, tmp_path / "off")
    d_off = dxf_entity_counts(emit_dxf(plan, tmp_path / "off"))
    plan.alternate_starts = True
    on = emit_lisp(plan, tmp_path / "on")
    d_on = emit_dxf(plan, tmp_path / "on")
    n_poly = len(plan.paths)
    assert count_entities(off.text)["copies"] == 3 and count_entities(on.text)["copies"] == 0
    assert count_entities(on.text)["LWPOLYLINE"] == count_entities(off.text)["LWPOLYLINE"] + 3 * n_poly
    assert header_predicted_features(on.text) == header_predicted_features(off.text) == 4 * n_poly
    assert "copy passes: the 4 passes are drawn out" in _header(on.text) and "._copy" not in _body(on.text)
    assert dxf_entity_counts(d_on)["geometry_features"] == d_off["geometry_features"] == 4 * n_poly
    polys = [e for e in dxf_entities(d_on) if e["type"] == "LWPOLYLINE" and e["layer"] != "CALIB_BOX"]
    passes = [polys[i * n_poly:(i + 1) * n_poly] for i in range(4)]
    for a, b in zip(passes, passes[1:]):
        rows_a = {frozenset((x, y) for x, y, _ in e["points"]): e["points"][0][:2] for e in a if not e["closed"]}
        rows_b = {frozenset((x, y) for x, y, _ in e["points"]): e["points"][0][:2] for e in b if not e["closed"]}
        assert rows_a.keys() == rows_b.keys() and all(rows_a[r] != rows_b[r] for r in rows_a)


@pytest.mark.tier0
def test_seq_layer_counts_every_printed_layer():
    assert [O.seq_layer(k, 0, 3, 2, r) for r in range(2) for k in range(3)] == [0, 1, 2, 3, 4, 5]
    assert O.seq_layer(5, 4, 8, 3, 0) == 13 and O.seq_layer(4, 4, 8, 3, 1) == 16     # 12 printed before


# --------------------------------------------------------------------------- #
# the pieces
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_opposite_vertex_is_half_the_length_round():
    sq = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert [O.opposite_vertex(sq, [0.0] * 4, m) for m in range(4)] == [2, 3, 0, 1]
    assert O.opposite_vertex([(0.0, 0.0), (2.0, 0.0)], [1.0, 1.0], 0) == 1               # a circle
    # a long thin rectangle with extra vertices on its long sides: lengths, not vertex counts, decide
    rect = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (4.0, 1.0), (0.0, 1.0)]
    assert O.opposite_vertex(rect, [0.0] * 7, 0) == 5                                   # 5 mm of 10 round
    assert O.opposite_vertex([(0.0, 0.0)], [0.0], 0) == 0                               # nothing to move to


@pytest.mark.tier0
def test_fixed_two_opt_is_a_permutation_and_never_longer():
    rng = np.random.default_rng(7)
    ents = []
    for i in range(40):
        a = tuple(rng.random(2) * 4.0)
        b = (a[0] + rng.normal(0, 0.3), a[1] + rng.normal(0, 0.3))
        e = O.Entity("path", "PATH", a, b, vertices=[a, b], bulges=[0.0, 0.0])
        e.fixed = True
        ents.append(e)
    near, picks = O._nearest(ents, (0.0, 0.0), with_picks=True)
    assert all(v == "as drawn" for (_i, v, _m) in picks)                          # a fixed entry is not re-picked
    o = O._two_opt_fixed(np.array([e.start for e in near]), np.array([e.end for e in near]))
    assert sorted(o.tolist()) == list(range(40)) and o[0] == 0
    better = [near[j] for j in o]
    assert O._travel(better, (0.0, 0.0))[0] <= O._travel(near, (0.0, 0.0))[0] + 1e-9
    assert O._two_opt_fixed(np.array([e.start for e in near]), np.array([e.end for e in near])).tolist() == o.tolist()


def _on_loop(pt, verts, bulges, tol=1e-9) -> bool:
    """Whether point `pt` lies on the closed polyline (straight segments and bulge arcs)."""
    n = len(verts)
    for i in range(n):
        p, q, b = verts[i], verts[(i + 1) % n], float(bulges[i])
        if abs(b) < 1e-12:
            cross = (q[0] - p[0]) * (pt[1] - p[1]) - (q[1] - p[1]) * (pt[0] - p[0])
            dot = (pt[0] - p[0]) * (q[0] - p[0]) + (pt[1] - p[1]) * (q[1] - p[1])
            if abs(cross) < tol and -tol <= dot <= math.dist(p, q) ** 2 + tol:
                return True
        else:
            c = math.dist(p, q)
            th = 4.0 * math.atan(b)
            r = c / (2.0 * abs(math.sin(th / 2.0)))
            h = c * (1.0 - b * b) / (4.0 * b)
            cx = (p[0] + q[0]) / 2 - (q[1] - p[1]) / c * h
            cy = (p[1] + q[1]) / 2 + (q[0] - p[0]) / c * h
            if abs(math.hypot(pt[0] - cx, pt[1] - cy) - r) < tol:
                a0 = math.atan2(p[1] - cy, p[0] - cx)
                a = math.atan2(pt[1] - cy, pt[0] - cx)
                sweep = (a - a0) % (2 * math.pi) if th > 0 else (a0 - a) % (2 * math.pi)
                if sweep <= abs(th) + tol:
                    return True
    return False


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_lead_in_stays_on_the_drawn_path(preset):
    p = _prof(preset)
    L = O.LEAD_IN_DEPOSITS * deposit_mm(p)
    assert L == pytest.approx(2.0 * p.arc_diameter_um / 1000.0)                       # two arc diameters (switch off)
    for verts, bulges in (([(0.0, 0.0), (0.4, 0.0), (0.4, 0.3), (0.0, 0.3)], [0.0] * 4),     # a rectangle
                          ([(0.0, 0.0), (0.5, 0.0)], [1.0, 1.0]),                             # a circle
                          # the closing segment shorter than the lead-in: it runs back over two segments
                          ([(0.0, 0.0), (0.4, 0.0), (0.4, 0.3), (0.0, 0.3), (0.0, 0.02)], [0.0, 0.5, 0.0, 0.0, 0.0])):
        e = O.Entity("path", "OUTLINE", verts[0], verts[0], vertices=list(verts), bulges=list(bulges), closed=True)
        q = O.lead_in_entity(e, L)
        n = len(verts)
        assert not q.closed and q.lead_in_mm == L
        assert q.vertices[-(n + 1):] == list(verts) + [verts[0]]                   # then once round from the seam
        assert q.bulges[-(n + 1):] == list(bulges) + [0.0]
        assert all(v in verts for v in q.vertices[1:])                            # every other vertex is the path's
        assert _on_loop(q.vertices[0], verts, bulges)                              # the lead-in start lies on it
        lead = sum(O._seg_len(q.vertices[i], q.vertices[i + 1], q.bulges[i]) for i in range(len(q.vertices) - n - 1))
        assert lead == pytest.approx(L, rel=1e-9, abs=1e-12)                       # printed twice: this long
        assert set(q.vertices) - set(verts) <= {q.vertices[0]}                     # at most one vertex added
    small = O.Entity("path", "OUTLINE", (0.0, 0.0), (0.0, 0.0), vertices=[(0.0, 0.0), (0.04, 0.0), (0.04, 0.04)],
                     bulges=[0.0] * 3, closed=True)
    assert O.lead_in_entity(small, L) is small                                    # a lead-in over a quarter of it: none
    opn = O.Entity("path", "PATH", (0.0, 0.0), (1.0, 0.0), vertices=[(0.0, 0.0), (1.0, 0.0)], bulges=[0.0, 0.0])
    assert O.lead_in_entity(opn, L) is opn                                        # open paths: none


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("preset", PRESETS)
def test_lead_in_changes_no_count(preset, order, tmp_path):
    plan = _walls_plan(_prof(preset))
    plan.order = order
    off = emit_lisp(plan, tmp_path / "off")
    plan.lead_in = True
    on = emit_lisp(plan, tmp_path / "on")
    assert count_entities(on.text) == count_entities(off.text)
    assert header_predicted_features(on.text) == header_predicted_features(off.text) == plan.predicted_features()
    L = O.LEAD_IN_DEPOSITS * deposit_mm(plan.profile)
    for k in range(plan.n_layers):
        ents = O.layer_entities(plan, k, order=order)[0]
        loops = [e for e in ents if e.kind == "path" and e.path.closed]
        assert len(loops) == 2 and all(not e.closed and e.lead_in_mm == L for e in loops)
        assert all(e.lead_in_mm == 0.0 for e in ents if e.kind == "path" and not e.path.closed)
    assert "lead-in [VERIFY by a print]: 12 closed path(s)" in _header(on.text)
    tr = O.plan_travel(plan)
    assert tr["lead_ins"] == 12 and tr["lead_in_mm"] == pytest.approx(12 * L)
    plan.alternate_starts = True                                                   # both: still the same counts
    both = emit_lisp(plan, tmp_path / "both")
    assert count_entities(both.text) == count_entities(off.text)


# --------------------------------------------------------------------------- #
# off: the base program's files
# --------------------------------------------------------------------------- #
def _golden_plan(case: str, p: ProcessProfile) -> BuildPlan:
    from ajslice.generators import pad_2d, wavy_wall
    from ajslice.pipeline import slice_mesh_obj, slice_stl
    if case == "wavy_copy_rows":
        plan = wavy_wall(2.0, 4, p, name="WavyGold")
        plan.order = "rows"
    elif case == "pad_layers_nearest":
        plan = pad_2d(1.0, 3, p, name="PadGold")
        plan.order = "nearest"
    elif case == "slice_wall_nearest":
        plan = slice_stl(WALL, p, workers=1, name="WallGold").plan
    else:
        import trimesh
        plan = slice_mesh_obj(trimesh.creation.box(extents=[0.4, 0.3, 0.012]), p, workers=1, name="BoxGold").plan
    return plan


@pytest.mark.parametrize("case", [pytest.param(c, id=c) for c in ("wavy_copy_rows", "pad_layers_nearest",
                                                                   "slice_wall_nearest", "box_nearest")])
@pytest.mark.parametrize("preset", PRESETS)
def test_off_the_lsp_is_the_base_programs(preset, case, tmp_path):
    plan = _golden_plan(case, _prof(preset))
    assert not plan.alternate_starts and not plan.lead_in
    r = emit_lisp(plan, tmp_path, name=f"G_{case}")
    assert hashlib.sha256(_body(r.text).encode()).hexdigest() == BASE_BODY[preset][case]
    assert "starts:" not in r.text and "lead-in" not in r.text and "copy passes:" not in r.text


# --------------------------------------------------------------------------- #
# command line, slice result, app call
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_command_line_switches(preset, tmp_path):
    base = ["gen", "wavy", "--dia", "2", "--layers", "4", "--order", "nearest", "--summary-json"] + _typed(preset)
    assert main(base + ["--out", str(tmp_path / "off")]) == 0
    assert main(base + ["--alternate-starts", "--lead-in", "--out", str(tmp_path / "on")]) == 0
    (off,), (on,) = sorted((tmp_path / "off").glob("*.lsp")), sorted((tmp_path / "on").glob("*.lsp"))
    t_off, t_on = off.read_text(), on.read_text()
    assert "starts:" not in t_off and "lead-in" not in t_off
    assert "starts: alternate [VERIFY by a print]" in t_on and "lead-in [VERIFY by a print]" in t_on
    assert header_predicted_features(t_on) == header_predicted_features(t_off)
    s_off = json.loads(next((tmp_path / "off").glob("*_summary.json")).read_text())
    s_on = json.loads(next((tmp_path / "on").glob("*_summary.json")).read_text())
    assert "starts" not in s_off and s_on["starts"] == {"alternate": True, "lead_in": True,
                                                        "verify": "[VERIFY by a print]"}
    assert s_on["print_time"]["lead_in_mm"] > 0 and "lead_in_mm" not in s_off["print_time"]
    assert s_on["predicted_features"] == s_off["predicted_features"]
    a_off = json.loads(next((tmp_path / "off").glob("*.provenance.json")).read_text())["args"]
    a_on = json.loads(next((tmp_path / "on").glob("*.provenance.json")).read_text())["args"]
    assert "alternate_starts" not in a_off and "lead_in" not in a_off                # off: the arguments as before
    assert a_on["alternate_starts"] is True and a_on["lead_in"] is True


@pytest.mark.parametrize("preset", PRESETS)
def test_a_slice_keeps_its_flags(preset, tmp_path):
    """The switches act on the print order only: the slice's flags, verdict and feature count do not move; each
    layer's wall starts from the other end than the layer below."""
    args = ["slice", str(WALL), "--workers", "1", "--summary-json"] + _typed(preset)
    assert main(args + ["--out", str(tmp_path / "off")]) == 0
    assert main(args + ["--alternate-starts", "--out", str(tmp_path / "on")]) == 0
    s_off = json.loads(next((tmp_path / "off").glob("*_summary.json")).read_text())
    s_on = json.loads(next((tmp_path / "on").glob("*_summary.json")).read_text())
    for key in ("flag_counts", "worst_flags", "layer_status_counts", "failure_ranges", "predicted_features", "layers"):
        assert key in s_off and s_on[key] == s_off[key], key
    assert s_on["starts"]["alternate"] is True and "starts" not in s_off
    from ajslice.pipeline import slice_stl
    plan = slice_stl(WALL, _prof(preset), workers=1).plan
    plan.alternate_starts = True
    walls = [e for k in range(plan.n_layers) for e in O.layer_entities(plan, k)[0] if e.kind == "path"]
    assert len(walls) == plan.n_layers == 50
    assert all(math.dist(b.vertices[0], a.vertices[-1]) < 1e-9 for a, b in zip(walls, walls[1:]))
    assert all(math.dist(b.vertices[0], a.vertices[0]) > 1e-3 for a, b in zip(walls, walls[1:]))  # two ends, apart


@pytest.mark.parametrize("preset", PRESETS)
def test_the_app_slice_call_sets_the_switches(preset):
    from ajslice.services import helpers as H
    p = _prof(preset)
    kw = dict(target_height_mm=None, passes=1, cal_box_mm=None, workers=1)
    off = H.run_pipeline(WALL, p, **kw)
    on = H.run_pipeline(WALL, p, alternate_starts=True, lead_in=True, **kw)
    assert not off.errors and not on.errors
    assert (off.plan.alternate_starts, off.plan.lead_in) == (False, False)
    assert (on.plan.alternate_starts, on.plan.lead_in) == (True, True)
    assert on.summary["flag_counts"] == off.summary["flag_counts"]
    doc = json.loads(H.plan_to_json(on.plan, include_geometry=False))
    assert doc["alternate_starts"] is True and doc["lead_in"] is True
    assert "alternate_starts" not in json.loads(H.plan_to_json(off.plan, include_geometry=False))
