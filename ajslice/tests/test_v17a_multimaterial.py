"""Tartnik 1.7a A8 (Mike 2026-11-21 12:08; `docs/v1.7/MULTIMATERIAL_PLAN.md` route 2): multi-material by layer range,
the acceptance test of the brief on the module taken from the AJentic track (`ajslice/multimat.py`, `ajslice multi`).

Every shape is SYNTHETIC (made here, in the test's tmp folder); the presets are rows of the existing table, used to
check the arithmetic, not as a printable pair of inks.  Every number is ours (computed from the presets' own values)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import trimesh

from ajslice import multimat as MM
from ajslice.cli import main
from ajslice.lisp import emit as E
from ajslice.lisp.emit import command_name
from ajslice.model import NOZZLE_PRESETS, Severity
from ajslice.rules.constraints import validate_name

from .test_v17a_writer import assert_same_drawing, drawing_steps

FIX = Path(__file__).resolve().parents[2] / "fixtures"


def _h(ref):
    return float(NOZZLE_PRESETS[int(ref) if str(ref).isdigit() else ref]["layer_height_um"])


def _box(x0, x1, y0, y1, z0, z1):
    """A box in µm → mm."""
    b = trimesh.creation.box([(x1 - x0) / 1000, (y1 - y0) / 1000, (z1 - z0) / 1000])
    b.apply_translation([(x0 + x1) / 2000, (y0 + y1) / 2000, (z0 + z1) / 2000])
    return b


def _union(*ms):
    m = trimesh.boolean.union(list(ms), engine="manifold")
    m.merge_vertices()
    return m


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    """SYNTH: a block 300 × 300 × 80 µm; a stepped block (300 wide to 40 µm, then 200 wide, the step on +x: the upper
    part stands inside the lower); the same step turned over (200 wide to 40 µm, then 300: the upper part overhangs the
    lower by 100 µm on +x); a row of three round pillars 24 µm across, 80 µm tall (drop columns: one Arc per layer)."""
    d = tmp_path_factory.mktemp("a8_shapes")
    out = {}
    out["block"] = _box(-150, 150, -150, 150, 0, 80)
    out["stepped"] = _union(_box(-150, 150, -150, 150, 0, 40), _box(-150, 50, -150, 150, 40, 80))
    out["overhang"] = _union(_box(-150, 50, -150, 150, 0, 40), _box(-150, 150, -150, 150, 40, 80))
    cols = []
    for x in (-0.1, 0.0, 0.1):
        c = trimesh.creation.cylinder(radius=0.012, height=0.08, sections=32)
        c.apply_translation([x, 0, 0.04])
        cols.append(c)
    out["pillars"] = trimesh.util.concatenate(cols)
    paths = {}
    for k, m in out.items():
        p = d / f"SYNTH_a8_{k}.stl"
        m.export(p)
        paths[k] = str(p)
    return paths


def _run(stl, text, name="X"):
    specs = MM.parse_segments(text)
    prepared = MM.prepared_model(trimesh.load(stl))
    H = float(prepared[0].extents[2]) * 1000.0
    segs, notes = MM.plan_segments(specs, H)
    res = MM.slice_segments(stl, segs, name=name, settings={}, workers=1, prepared=prepared)
    return segs, res, MM.check_interfaces(res), H


_NEG0 = re.compile(r"-(0\.0+)(?![0-9])")


def _geometry(text: str) -> list:
    """The file's drawing steps from its geometry comment to the closing layer reset: every entity with the layer it
    is drawn on, and the "; k=" lines, in order (a file sets its first layer itself, so a layer switch is read as the
    layer of the entities after it, not as a step), label text left out (it names the file), a printed "-0.00000"
    read as the number it is (0)."""
    steps, _ = drawing_steps(text)
    i0 = next(i for i, (_k, f) in enumerate(steps) if "---- geometry" in f)
    i1 = max(i for i, (_k, f) in enumerate(steps) if f == '(command "._-layer" "_s" "0" "")')
    out, layer = [], None
    for k, f in steps[i0 + 1:i1]:
        m = re.fullmatch(r'\(command "\._-layer" "_s" "(\S+)" ""\)', f)
        if m:
            layer = m.group(1)
            continue
        out.append((k, _NEG0.sub(r"\1", f) if k == "comment" else f"{layer}: " + _NEG0.sub(r"\1", f)))
    return out


# --------------------------------------------------------------------------- the interfaces = sum(n_j * t_j)
def test_interfaces_equal_the_sum_of_layers_times_layer_height(shapes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = "300-NMC:7,300-LFP:9,300:top"
    assert main(["multi", shapes["block"], "--segments", text, "--out", "o", "--name", "Blk"]) == 0
    d = json.loads((tmp_path / "o" / "multimat_summary.json").read_text(encoding="utf-8"))
    refs, ns = [s["profile"] for s in d["segments"]], [s["n_layers"] for s in d["segments"]]
    assert refs == ["300-NMC", "300-LFP", "300"] and ns[:2] == [7, 9]
    z = 0.0
    for i, s in enumerate(d["segments"]):
        assert s["z_start_um"] == pytest.approx(z, abs=1e-6) and s["z_raise_um"] == s["z_start_um"]
        if i:
            assert d["interfaces"][i - 1]["z_um"] == pytest.approx(z, abs=1e-6)
        z += s["n_layers"] * _h(s["profile"])                    # sum over the segments below of n_j * t_j (ours)
        assert s["z_end_um"] == pytest.approx(z, abs=1e-6)
    # the last runs to the top: every whole 300 layer under 80 µm (ours: floor((80 - 7·t_NMC - 9·t_LFP) / t_300))
    assert ns[2] == int(np.floor((80.0 - 7 * _h("300-NMC") - 9 * _h("300-LFP")) / _h(300) + 1e-3))
    assert [s["k_start_global"] for s in d["segments"]] == [0, 7, 16]


# --------------------------------------------------------------------------- same ink in both = the single plan
@pytest.mark.parametrize("key", ["block", "stepped", "pillars"])
def test_same_preset_in_both_segments_draws_the_single_plan(key, shapes, tmp_path, monkeypatch):
    """21 layers below (not a multiple of 360 / 90°): the upper file's arcs start where one plan's layer 21 does."""
    monkeypatch.chdir(tmp_path)
    assert main(["slice", shapes[key], "--nozzle", "300-LFP", "--out", "w", "--name", "W"]) == 0
    assert main(["multi", shapes[key], "--segments", "300-LFP:21,300-LFP:top", "--out", "m", "--name", "M"]) == 0
    whole = _geometry((tmp_path / "w" / "W.lsp").read_text(encoding="ascii"))
    s1 = (tmp_path / "m" / "M_S1.lsp").read_text(encoding="ascii")
    s2 = (tmp_path / "m" / "M_S2.lsp").read_text(encoding="ascii")
    both = _geometry(s1) + _geometry(s2)
    assert len(whole) > 40 and both == whole                    # same entities, layer switches, "; k=" lines, order
    assert "; k=21" in s2 and "; k=0" not in s2 and "; k=20" in s1
    if key == "pillars":
        arcs = [f for _k, f in both if '"Arc"' in f]
        assert len(arcs) == 3 * 40                              # 3 drops per layer, 40 layers of 2 µm in 80 µm


def test_one_segment_writes_the_slice_file_byte_for_byte(shapes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("stepped", "pillars"):
        assert main(["slice", shapes[key], "--nozzle", "300-NMC", "--out", f"s_{key}", "--name", "P_S1"]) == 0
        assert main(["multi", shapes[key], "--segments", "300-NMC:top", "--out", f"m_{key}", "--name", "P"]) == 0
        a = (tmp_path / f"s_{key}" / "P_S1.lsp").read_bytes()
        assert a == (tmp_path / f"m_{key}" / "P_S1.lsp").read_bytes(), key


# --------------------------------------------------------------------------- different layer heights
def test_upper_first_slice_sits_where_the_formula_says(shapes):
    segs, res, itfs, _H = _run(shapes["block"], "300-NMC:9,300-LFP:top")
    t1, t2 = _h("300-NMC"), _h("300-LFP")
    assert t1 != t2
    z_int = 9 * t1                                                   # the interface (ours)
    first = res[1].plan.layers[0]
    # the upper segment's first slice: its own base + half ITS layer height, from the interface
    assert z_int + first.z_mm * 1000.0 == pytest.approx(z_int + t2 / 2.0, abs=1e-6)
    # every upper slice: z_int + (k + 1/2) · t2
    zs = [z_int + L.z_mm * 1000.0 for L in res[1].plan.layers]
    assert np.allclose(zs, z_int + (np.arange(len(zs)) + 0.5) * t2, atol=1e-6)
    # the file is written with global k and absolute heights
    fp = MM.file_plan(res[1], 2)
    real = [L for L in fp.layers if L.k >= 9]
    assert [L.k for L in real] == list(range(9, 9 + res[1].plan.n_layers))
    assert real[0].z_mm * 1000.0 == pytest.approx(z_int + t2 / 2.0, abs=1e-6)
    assert res[1].plan.layers[0].k == 0                              # the checked plan itself is not changed
    assert itfs[0].z_um == pytest.approx(z_int) and itfs[0].k_upper_global == 9


# --------------------------------------------------------------------------- an overhang at the interface
def test_upper_segment_overhanging_is_flagged_at_the_interface(shapes, tmp_path, monkeypatch):
    t1, t2 = _h("300-LFP"), _h("300-NMC")
    n1 = int(round(40.0 / t1))                                         # the narrow part, 40 µm, in LFP layers
    segs, res, itfs, _H = _run(shapes["overhang"], f"300-LFP:{n1},300-NMC:top")
    i = itfs[0]
    fails = [f for f in i.findings if f.severity == Severity.FAIL]
    assert fails and all(f.code == "INTERFACE" and f.k == n1 for f in fails)
    assert all(f.xy_mm[0] * 1000.0 == pytest.approx(150.0, abs=1.0) for f in fails)     # the ledge, at x = +150 µm
    assert i.unsupported_area_um2 == pytest.approx(100.0 * 300.0, rel=0.01)           # 100 × 300 µm with nothing under
    assert all(r.plan.worst_flag() != Severity.FAIL for r in res)        # each piece alone prints
    # the supported step (upper part inside the lower) is not flagged
    _s, _r, ok, _H = _run(shapes["stepped"], f"300-LFP:{n1},300-NMC:top")
    assert ok[0].worst == "ok" and ok[0].findings == []
    monkeypatch.chdir(tmp_path)
    assert main(["multi", shapes["overhang"], "--segments", f"300-LFP:{n1},300-NMC:top", "--out", "o",
                 "--name", "Ovh"]) == 1                                   # a FAIL at the interface: exit 1, as slice
    d = json.loads((tmp_path / "o" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert d["interfaces"][0]["verdict"] == "fail"


# --------------------------------------------------------------------------- the run sheet
def test_run_sheet_names_ink_layers_height_z_start_and_the_measuring_step(shapes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["multi", shapes["block"], "--segments", "300-NMC:9,300-LFP:top", "--out", "o", "--name", "RS"]) == 0
    sheet = (tmp_path / "o" / "RS_multimat_runsheet.md").read_text(encoding="utf-8")
    d = json.loads((tmp_path / "o" / "multimat_summary.json").read_text(encoding="utf-8"))
    head = next(ln for ln in sheet.splitlines() if ln.startswith("| order |"))
    cols = [c.strip() for c in head.split("|")[1:-1]]
    for want in ("file", "ink / profile", "layers", "start height µm (ours)", "planned height µm (ours)",
                 "RAISE Z before it µm (ours)", "measured height of the stack before it µm"):
        assert want in cols, want
    for s in d["segments"]:
        row = next(ln for ln in sheet.splitlines() if ln.startswith(f"| {s['index']} |"))
        cells = dict(zip(cols, [c.strip() for c in row.split("|")[1:-1]]))
        assert cells["file"] == s["file"] and cells["ink / profile"].startswith(s["profile"])
        assert cells["layers"] == f"{s['n_layers']} × {s['layer_height_um']:g} µm"
        assert float(cells["start height µm (ours)"]) == pytest.approx(s["z_start_um"], abs=1e-3)
        assert float(cells["planned height µm (ours)"]) == pytest.approx(s["n_layers"] * s["layer_height_um"],
                                                                         abs=1e-3)
        assert cells["RAISE Z before it µm (ours)"] == f"+{s['z_start_um']:g}"
    assert "3) MEASURE the built height of the stack so far (files 1-1)" in sheet
    assert MM.ORDER_RULE in sheet
    assert f"planned {d['segments'][1]['z_start_um']:g} µm (ours)" in sheet
    s2 = (tmp_path / "o" / "RS_S2.lsp").read_text(encoding="ascii")
    assert "MULTI-MATERIAL segment S2 of 2: ink 300-LFP" in s2 and "global layers 9-" in s2
    assert f"planned Z start +{d['segments'][1]['z_start_um']:g} um" in s2


# --------------------------------------------------------------------------- file stems = commands (A7)
def test_file_stems_are_legal_command_names(shapes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["multi", shapes["stepped"], "--segments", "300-NMC:5,300-LFP:7,300:top", "--out", "o"]) == 0
    files = sorted((tmp_path / "o").glob("*.lsp"))
    assert [f.stem for f in files] == ["SYNTH_a8_stepped_S1", "SYNTH_a8_stepped_S2", "SYNTH_a8_stepped_S3"]
    for f in files:
        assert validate_name(f.stem) == [] and command_name(f.read_text(encoding="ascii")) == f.stem
    # a --name whose file stems would be too long: refused before slicing, with a --name that works
    long = "N" * 47
    assert main(["multi", shapes["block"], "--segments", "300-NMC:5,300-LFP:top", "--out", "r", "--name", long]) == 2
    assert not (tmp_path / "r").exists()


def test_long_name_refusal_offers_a_legal_name(shapes, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    long = "N" * 47
    assert main(["multi", shapes["block"], "--segments", "300-NMC:5,300-LFP:top", "--out", "r", "--name", long]) == 2
    m = re.search(r"try --name (\S+)", capsys.readouterr().err)
    assert m and len(m.group(1)) == 45
    assert main(["multi", shapes["block"], "--segments", "300-NMC:5,300-LFP:top", "--out", "r",
                 "--name", m.group(1)]) == 0
    for f in (tmp_path / "r").glob("*.lsp"):
        assert validate_name(f.stem) == [] and command_name(f.read_text(encoding="ascii")) == f.stem


def test_a_large_segment_file_is_cut_into_parts_and_draws_the_same(shapes, tmp_path, monkeypatch):
    """The writer's limit lowered for the test (the files here are small): each segment file is cut into
    `<stem>-part-NNN` functions that draw exactly what one function draws."""
    monkeypatch.chdir(tmp_path)
    args = ["multi", shapes["pillars"], "--segments", "300-LFP:21,300-NMC:top"]
    with monkeypatch.context() as m:
        m.setattr(E, "MAX_CALLS_PER_FUNCTION", 200)
        assert main(args + ["--out", "cut", "--name", "C"]) == 0
    with monkeypatch.context() as m:
        m.setattr(E, "MAX_CALLS_PER_FUNCTION", 10 ** 12)
        assert main(args + ["--out", "whole", "--name", "C"]) == 0
    files = sorted((tmp_path / "cut").glob("*.lsp"))
    assert [f.stem for f in files] == ["C_S1", "C_S2"]
    for f in files:
        cut, whole = f.read_text(encoding="ascii"), (tmp_path / "whole" / f.name).read_text(encoding="ascii")
        assert command_name(cut) == f.stem
        found = assert_same_drawing(cut, whole, limit=200)
        assert found["parts"] >= 2 and f"({f.stem}-part-001)" in cut


# --------------------------------------------------------------------------- same ink: the stack = the single plan
#: (fixture, --height µm or None, layers in the lower segment): every SYNTH_mm shape (the bar on two posts cut at 9
#: layers, the coordinator's case 2026-11-22: the posts' sections cross the interface) and three of fixtures/synthetic
#: with a feature crossing the interface (a leaning column, a bowl wall widening upward, two leaning struts)
SAME_INK = [("synthetic_mm/SYNTH_mm_bar_posts.stl", 80, 9), ("synthetic_mm/SYNTH_mm_gap.stl", None, 9),
            ("synthetic_mm/SYNTH_mm_stack.stl", None, 21), ("synthetic_mm/SYNTH_mm_hooks.stl", None, 41),
            ("synthetic/SYNTH_cyl_tilt60_d60_h400.stl", None, 101), ("synthetic/SYNTH_bowl60_w50_h100.stl", None, 25),
            ("synthetic/SYNTH_strut_cross_lean75_h100.stl", None, 25)]


def same_ink_counts(out: Path, rel: str, height, n1: int, ink: str = "300-LFP") -> dict:
    """`slice` and `multi <ink>:<n1>,<ink>:top` of one fixture: the drawing steps of the one file and of the two files
    together, and their Arc / LWPOLYLINE counts (ours)."""
    stl = str(FIX / rel)
    hh = [] if height is None else ["--height", str(height)]
    assert main(["slice", stl, "--nozzle", ink, *hh, "--out", str(out / "w"), "--name", "W"]) in (0, 1)
    assert main(["multi", stl, "--segments", f"{ink}:{n1},{ink}:top", *hh, "--out", str(out / "m"),
                 "--name", "M"]) in (0, 1)
    whole = _geometry((out / "w" / "W.lsp").read_text(encoding="ascii"))
    stack = []
    for f in ("M_S1.lsp", "M_S2.lsp"):
        stack += _geometry((out / "m" / f).read_text(encoding="ascii"))

    def n(steps, what):
        return sum(1 for _k, f in steps if what in f)
    return {"whole": whole, "stack": stack, "single": (n(whole, '"Arc"'), n(whole, '"LWPOLYLINE"')),
            "both": (n(stack, '"Arc"'), n(stack, '"LWPOLYLINE"'))}


@pytest.mark.parametrize("rel,height,n1", SAME_INK, ids=[Path(r).stem for r, _h, _n in SAME_INK])
def test_same_ink_stack_draws_the_single_plan_on_the_fixtures(rel, height, n1, tmp_path):
    r = same_ink_counts(tmp_path, rel, height, n1)
    assert r["both"] == r["single"] and sum(r["single"]) > 0
    assert_order_rule(rel, height, n1, r)               # every layer in order but the later file's first (a set)


def test_bar_on_posts_cut_at_9_layers_keeps_the_posts_class(tmp_path):
    """The orchestrator's read-back (2026-11-22): before, the upper file drew the posts as one Arc per layer (46 Arc +
    25 LWPOLYLINE in the two files against the single plan's 4 Arc + 65 LWPOLYLINE)."""
    r = same_ink_counts(tmp_path, "synthetic_mm/SYNTH_mm_bar_posts.stl", 80, 9)
    assert r["single"] == r["both"] == (4, 65)


#: three cut heights (early, middle, late) on each SYNTH_mm fixture (40, 20, 40 and 80 layers of 300-LFP), and the
#: coordinator's hooks case (2026-11-22: cut at 17, the order inside S1's layers started from S1's own corner)
CUTS = [(f"synthetic_mm/SYNTH_mm_{key}.stl", None, n1) for key, n in (("bar_posts", 40), ("gap", 20), ("stack", 40),
                                                                      ("hooks", 80))
        for n1 in (max(1, n // 8), n // 2, n - max(1, n // 8))] + [("synthetic_mm/SYNTH_mm_hooks.stl", 160, 17)]


def _by_layer(steps: list) -> dict:
    """{k: the layer's entity steps in order} from `_geometry` steps."""
    out, k = {}, None
    for kind, f in steps:
        if kind == "comment":
            m = re.fullmatch(r"; k=(\d+)", f)
            if m:
                k = int(m.group(1))
                out.setdefault(k, [])
            continue
        out[k].append(f)
    return out


_XY = re.compile(r"\(cons 10 \(list (-?[0-9.]+) (-?[0-9.]+)")


_VB = re.compile(r"\(cons 10 \(list (-?[0-9.]+) (-?[0-9.]+)\)\) \(cons 42 (-?[0-9.]+)\)")


def _entity(step: str):
    """One drawing step as the entity it draws: an Arc as written; a polyline as (layer, closed, its vertices with
    their bulges) from its lowest vertex (closed) or its lower end (open, the other way round with the bulges
    negated) — where the print order starts a path does not change the path."""
    if "LWPOLYLINE" not in step:
        return step
    layer = step.split(":", 1)[0]
    closed = "(cons 70 1)" in step
    v = [(float(x), float(y), float(bg)) for x, y, bg in _VB.findall(step)]
    if closed:
        i = min(range(len(v)), key=lambda j: (v[j][0], v[j][1]))
        return (layer, True, tuple(v[i:] + v[:i]))
    pts = [(x, y) for x, y, _b in v]
    bs = [bg for _x, _y, bg in v]
    rev = [(x, y, -bg) for (x, y), bg in zip(pts[::-1], bs[-2::-1] + [bs[-1]])]
    return (layer, False, min(tuple(v), tuple(rev)))


def assert_order_rule(rel, height, n1, r, ink="300-LFP"):
    """The rule of the order (orchestrator 2026-11-22): a later file is a new print after the ink change, so its first
    layer starts from the whole model's corner (not from where the file below ended).  Checked: every layer holds the
    single plan's entities on the same AutoCAD layers (as a set); the layers of the lower file equal the single plan's
    in order; the later file's layers are in the order the single plan's own tour gives them with the head AT the
    whole model's corner at the file's first layer (`lisp.order.layer_entities`, head carried layer to layer as the
    writer does) — so a layer whose tour does not depend on where the head stands equals the single plan's in order."""
    from ajslice.lisp.order import layer_entities, plan_start, tour_cache
    from ajslice.model import ProcessProfile
    from ajslice.pipeline import slice_stl
    W, M = _by_layer(r["whole"]), _by_layer(r["stack"])
    assert sorted(W) == sorted(M)
    for k in W:
        assert sorted(map(repr, map(_entity, M[k]))) == sorted(map(repr, map(_entity, W[k]))), k
        if k < n1:
            assert M[k] == W[k], k
    one = slice_stl(str(FIX / rel), ProcessProfile.from_nozzle(ink), name="W", workers=1,
                    target_height_mm=None if height is None else height / 1000.0)
    plan = one.plan
    start = plan_start(plan)
    pos, cache, n_same = start, tour_cache(plan), 0
    for k in sorted(x for x in M if x >= n1):
        paths = [pf for pf in plan.paths if pf.k == k]
        ents, _t, pos = layer_entities(plan, k, order=plan.order, paths=paths, start=start, pos=pos, cache=cache)
        want = [((e.cx, e.cy) if e.kind == "arc" else tuple(e.vertices[0])) for e in ents]
        got = [tuple(float(v) for v in _XY.search(f).groups()) for f in M[k]]
        assert len(got) == len(want) and all(abs(a - c) < 1.1e-5 and abs(b - d) < 1.1e-5
                                             for (a, b), (c, d) in zip(got, want)), k
        n_same += M[k] == W[k]
    return n_same


@pytest.mark.parametrize("rel,height,n1", CUTS, ids=[f"{Path(r).stem}-{n}" + ("-h" if h else "") for r, h, n in CUTS])
def test_same_ink_stack_follows_the_order_rule_at_any_cut(rel, height, n1, tmp_path):
    r = same_ink_counts(tmp_path, rel, height, n1)
    assert r["both"] == r["single"]
    assert_order_rule(rel, height, n1, r)
