"""
Check 2 — entity = feature (fact 1).  I parse the emitted .lsp text myself: count entmake Arc / LWPOLYLINE
entities and copy passes, compare with the header's predicted count, and run `prg-check --expect` on a
.prg I synthesise in the VMTools format with one feature per entity (the real VMTools run is not
available here).  Continuous paths must be ONE LWPOLYLINE with bulges, pillar layers ONE Arc each, never
merged; no (command "._pline" ...); parens balance.
"""
from __future__ import annotations

import math
import shutil
from collections import Counter

import pytest

from . import _bt

W = _bt.SCRATCH / "b02"


@pytest.fixture(scope="module")
def outputs():
    """A spread of structure types written by the CLI: parametric pad / wavy / grid (+bands), a sliced
    tilted strut, a sliced cone wall (rings), a sliced disc pad with 3 passes."""
    shutil.rmtree(W, ignore_errors=True)
    W.mkdir(parents=True)
    m = W / "meshes"
    _bt.write_mesh(_bt.tilted_cylinder(60), m / "BT_SYNTH_strut60.stl")
    _bt.write_mesh(_bt.cone_wall(60), m / "BT_SYNTH_cone60.stl")
    _bt.write_mesh(_bt.disc(400, 10), m / "BT_SYNTH_disc400.stl")
    U = ["--droplet", 30, "--layer", 2, "--crit", 40]
    runs = {
        # v1.0 (B2): the CLI defaults changed to a dense pad (--pitch auto) and trimmed wavy rows (--trim); the
        # reference reproduction these checks pin is now asked for explicitly
        "pad": _bt.cli("gen", "pad", "--dia", 4, "--passes", 8, "--pitch", "group", "--rotate", 0, *U,
                       "--out", W / "pad"),                    # v1.1 A5: rotated layers are the default now
        "pad_rot": _bt.cli("gen", "pad", "--dia", 4, "--passes", 8, "--pitch", "group", *U, "--out", W / "pad_rot"),
        "wavy": _bt.cli("gen", "wavy", "--dia", 4, "--passes", 20, "--no-trim", *U, "--out", W / "wavy"),
        "grid": _bt.cli("gen", "grid", "--angles", "90,80,70,60,50", "--rows", 4, "--cell", 500, "--layers", 200,
                        *U, "--bands", 4, "--name", "BT_grid", "--out", W / "grid"),
        "strut": _bt.cli("slice", m / "BT_SYNTH_strut60.stl", *U, "--bands", 3, "--out", W / "strut"),
        "cone": _bt.cli("slice", m / "BT_SYNTH_cone60.stl", *U, "--out", W / "cone"),
        "disc": _bt.cli("slice", m / "BT_SYNTH_disc400.stl", *U, "--passes", 3, "--cal-box", "--out", W / "disc"),
    }
    for k, r in runs.items():
        assert r.rc in (0, 1), f"{k}: rc={r.rc}\n{r.err}"
    return runs


def all_lsp():
    return sorted(W.glob("*/*.lsp"))


def test_every_lsp_header_count_equals_my_entity_count(outputs):
    files = all_lsp()
    assert len(files) >= 12
    for f in files:
        L = _bt.parse_lsp(f)
        assert L.header_predicted == L.entities, f"{f.name}: header {L.header_predicted} vs parsed {L.entities}"
        # the closing princ line repeats it
        assert f"predicted features {L.entities}" in L.text, f.name


def test_entities_and_bulges_per_structure(outputs):
    pad = _bt.parse_lsp(W / "pad" / "Pad_2D_4mm_x8.lsp")
    # outline + spiral, 7 copies → 16 features; the spiral is ONE polyline with (non-zero) bulge vertices
    geo = [p for p in pad.polys if p.layer != "CALIB_BOX"]
    assert len(geo) == 2 and pad.copies == 7 and pad.entities == 16
    spiral = max(geo, key=lambda p: len(p.verts))
    assert len(spiral.verts) > 1000 and spiral.n_decl == len(spiral.verts) == len(spiral.bulges)
    assert sum(1 for b in spiral.bulges if abs(b) > 1e-6) > 0.99 * len(spiral.bulges) - 1
    assert not pad.arcs
    wavy = _bt.parse_lsp(W / "wavy" / "WavyWall_4mm_x20.lsp")
    rows = [p for p in wavy.polys if p.layer == "PATH"]
    assert len(rows) == 22, "4 mm wavy wall must be 22 rows (reference)"
    assert all(set(abs(round(b, 3)) for b in p.bulges[:-1]) == {1.0} for p in rows), "semicircle chains = bulge ±1"
    assert wavy.copies == 19


def test_rotated_pad_is_drawn_layer_by_layer(outputs):
    """v1.1 A5: the default pad draws each of its 8 layers (outline + spiral), no copy pass, and each layer's
    outline starts at a different angle (the shutter's on / off point moves)."""
    pad = _bt.parse_lsp(W / "pad_rot" / "Pad_2D_4mm_x8.lsp")
    geo = [p for p in pad.polys if p.layer != "CALIB_BOX"]
    assert len(geo) == 16 and pad.copies == 0 and pad.entities == 16 and not pad.arcs
    assert sorted({p.k for p in geo}) == list(range(8))
    outl = sorted((p for p in geo if p.layer == "OUTLINE"), key=lambda p: p.k)
    assert len(outl) == 8
    starts = [round(math.degrees(math.atan2(p.verts[0][1], p.verts[0][0])) % 360.0, 1) for p in outl]
    assert len(set(starts)) == 8, starts


def test_pillar_layers_are_one_arc_each_never_merged(outputs):
    for f, n_pillars, n_layers in [(W / "grid" / "BT_grid.lsp", 20, 200),
                                   (W / "strut" / "BT_SYNTH_strut60.lsp", 1, 200)]:
        L = _bt.parse_lsp(f)
        assert L.arcs and not [p for p in L.polys if p.layer != "CALIB_BOX"]
        per_k = Counter(a.k for a in L.arcs)
        assert set(per_k) == set(range(n_layers)), f"{f.name}: a layer without its Arc"
        assert set(per_k.values()) == {n_pillars}, f"{f.name}: each pillar must get exactly one Arc per layer"
        # no two arcs of one layer at the same centre (that would be a duplicated / merged deposit)
        for k in range(n_layers):
            cs = {(round(a.x, 5), round(a.y, 5)) for a in L.arcs if a.k == k}
            assert len(cs) == n_pillars
        assert len(L.arcs) == n_pillars * n_layers


def test_ring_wall_is_one_closed_lwpolyline_per_layer(outputs):
    L = _bt.parse_lsp(W / "cone" / "BT_SYNTH_cone60.lsp")
    geo = [p for p in L.polys if p.layer != "CALIB_BOX"]
    per = Counter(p.k for p in geo)
    assert set(per.values()) == {1} and len(per) == 50
    assert all(p.closed for p in geo), "a thin annular wall must be ONE closed ring per layer"


def test_sliced_fill_with_passes_counts_copies(outputs):
    L = _bt.parse_lsp(W / "disc" / "BT_SYNTH_disc400.lsp")
    assert L.copies == 2 and L.calib_boxes == 1
    geo = [p for p in L.polys if p.layer != "CALIB_BOX"]
    assert len(geo) >= 2 * 5, "outline + fill on each of the 5 layers"
    assert L.header_predicted == 3 * len(geo)
    # CALIB_BOX is not inside the copy selection
    m = [ln for ln in L.text.splitlines() if 'ssget "_X"' in ln]
    assert m and "CALIB_BOX" not in m[0] and "LABEL" not in m[0]


def test_bands_sum_to_whole_file(outputs):
    for stem, n in (("grid/BT_grid", 4), ("strut/BT_SYNTH_strut60", 3)):
        whole = _bt.parse_lsp(W / f"{stem}.lsp")
        parts = [_bt.parse_lsp(W / f"{stem}_B{i}.lsp") for i in range(1, n + 1)]
        assert sum(p.entities for p in parts) == whole.entities
        assert [(a.x, a.y, a.r, a.a0, a.a1) for p in parts for a in p.arcs] == \
               [(a.x, a.y, a.r, a.a0, a.a1) for a in whole.arcs], f"{stem}: bands != whole file"


def test_no_pline_command_only_entmake_and_parens_balance(outputs):
    for f in all_lsp():
        t = f.read_text(encoding="ascii")
        assert '"._pline"' not in t.lower() and '"_pline"' not in t.lower() and "._rectangle" not in t.lower()
        assert "(command \"._pline" not in t
        depth, mind = _bt.paren_balance(t)
        assert depth == 0 and mind >= 0, f"{f.name}: paren depth {depth}, min {mind}"
        assert t.isascii()
        # every geometry entity is an entmake
        assert t.count('(cons 0 "Arc")') == t.count('(entmake (list (cons 0 "Arc")')


@pytest.mark.parametrize("stem", ["grid/BT_grid_B2", "strut/BT_SYNTH_strut60", "pad/Pad_2D_4mm_x8",
                                  "wavy/WavyWall_4mm_x20", "cone/BT_SYNTH_cone60", "disc/BT_SYNTH_disc400"])
def test_prg_check_expect_agrees_with_header(outputs, stem):
    """Round trip on a synthesised .prg (one feature per entity, VMTools layout): --expect <header> → exit 0;
    off by one → exit 1; CALIB_BOX kept → exit 0 only with --cal-box-kept."""
    L = _bt.parse_lsp(W / f"{stem}.lsp")
    prg = W / f"{stem}.prg"
    n = _bt.synth_prg(L, prg)
    assert n == L.header_predicted
    ok = _bt.cli("prg-check", prg, "--expect", L.header_predicted)
    assert ok.rc == 0 and "OK" in ok.out, ok.both
    bad = _bt.cli("prg-check", prg, "--expect", L.header_predicted + 1)
    assert bad.rc == 1 and "MISMATCH" in bad.out
    if L.calib_boxes:
        prg2 = W / f"{stem}_calkept.prg"
        _bt.synth_prg(L, prg2, include_cal_box=True)
        assert _bt.cli("prg-check", prg2, "--expect", L.header_predicted).rc == 1
        r = _bt.cli("prg-check", prg2, "--expect", L.header_predicted, "--cal-box-kept")
        assert r.rc == 0, r.both


def test_prg_check_on_reference_r15_array():
    """The colleague's VMTools PRG (ground truth): 81 pillars × 30 arcs = 2430 features, r = 15 µm."""
    prg = _bt.REPO / "fixtures" / "reference_prg" / "Pillar_arrary_4mm_x_4_mm_R15.prg"
    if not prg.exists():
        pytest.skip("Lab reference .prg fixtures excluded from public repository")
    if not prg.exists():
        pytest.skip("Lab reference .prg fixtures excluded from public repository")
    if not prg.exists():
        pytest.skip("Lab reference .prg fixtures excluded from public repository")
    r = _bt.cli("prg-check", prg, "--expect", 2430)
    assert r.rc == 0 and "2430" in r.out and "0.0150" in r.out
    assert _bt.cli("prg-check", prg, "--expect", 2429).rc == 1


def test_generators_reproduce_reference_lsp(outputs):
    """Golden (A.4): the pad spiral has the reference's vertex count; the 4 mm wavy wall has the reference's
    22 rows with the same vertex count per row."""
    import re
    ref = (_bt.REPO / "fixtures" / "reference_lsp" / "Pad_2D_4mm_x8.lsp").read_text()
    ref_n = [int(n) for n in re.findall(r"\(cons 90 (\d+)\)", ref)]
    pad = _bt.parse_lsp(W / "pad" / "Pad_2D_4mm_x8.lsp")
    assert max(len(p.verts) for p in pad.polys) == max(ref_n) == 2399
    refw = (_bt.REPO / "fixtures" / "reference_lsp" / "WavyWall_4mm_x20.lsp").read_text()
    ref_rows = sorted(int(n) for n in re.findall(r"\(cons 90 (\d+)\)", refw) if int(n) != 4)
    wavy = _bt.parse_lsp(W / "wavy" / "WavyWall_4mm_x20.lsp")
    rows = sorted(len(p.verts) for p in wavy.polys if p.layer == "PATH")
    assert rows == ref_rows


def test_classification_wall_fill_hole_and_100um_wall(tmp_path):
    """A.2: a 40 µm wall → one centreline polyline per layer along its axis; a 100 µm wall (A.1 synthetic)
    → paths, no FAIL; a 600 µm square plate with a 200 µm square hole → outline + hole outline + fill,
    and no fill segment crosses the hole."""
    import trimesh
    from shapely.geometry import LineString, Polygon
    thin = trimesh.creation.box(extents=[1.0, 0.04, 0.02])
    thin.apply_translation([0, 0, 0.01])
    res = _bt.run_pipeline(thin)
    assert not res.plan.columns and len(res.plan.paths) == 10
    for p in res.plan.paths:
        ys = [y for _, y in p.vertices]
        xs = [x for x, _ in p.vertices]
        assert p.kind == "wall" and not p.closed and max(abs(y) for y in ys) < 1e-3
        assert max(xs) - min(xs) > 0.9, "centreline must run the wall's length"
    wall = trimesh.creation.box(extents=[1.0, 0.1, 0.1])
    wall.apply_translation([0, 0, 0.05])
    res = _bt.run_pipeline(wall)
    per = Counter(p.k for p in res.plan.paths)
    assert len(per) == 50 and not [f for f in res.plan.flags if f.severity.value == "fail"]
    hole = Polygon([(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)])
    # square plate with a square hole = a 4-section solid of revolution, rotated 45° to be axis-aligned
    sq = _bt.revolve([(0.1 * math.sqrt(2), 0.0), (0.3 * math.sqrt(2), 0.0), (0.3 * math.sqrt(2), 0.01),
                      (0.1 * math.sqrt(2), 0.01)], n_sec=4)
    sq.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 4, [0, 0, 1]))
    res = _bt.run_pipeline(sq)
    kinds = Counter(p.kind for p in res.plan.paths if p.k == 0)
    assert kinds["outline"] == 2 and kinds["fill"] >= 1, kinds
    shrunk = hole.buffer(-0.002)
    for p in res.plan.paths:
        if p.kind == "fill" and len(p.vertices) > 1:
            assert LineString(p.vertices).intersection(shrunk).length < 1e-9, "fill crosses the hole"
