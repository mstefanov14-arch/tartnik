"""
A reference set any print file can carry (`--reference-set`, off by default): one vertical pillar (P_REF, one Arc per
layer) and one one-trace wall (W_REF, one polyline per layer), on the file's own layers, on their own AutoCAD layer
REF_SET, outside the design at a clearance from it.  One complete set per file (the whole-plan file in slot 1, band i
and multi-material file i in slot i); counted in the predicted features and the time; named in the `.lsp` header and
listed in the summary JSON and the pending print record; a measurement sheet `<name>_reference.csv` beside the export.
The checks never judge it; its clearance to the design is checked.  Off: no file and no record changes.

Run at preset 300-LFP and at preset 300.  The models are built in the test (trimesh boxes) or by the generators; no
measured value is used.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path

import pytest

from ajslice import refset as RS
from ajslice.calibration import SHEET_COLUMNS
from ajslice.cli import main

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param("300", id="300")]


def _profile(preset: str):
    from ajslice.model import ProcessProfile
    return ProcessProfile.from_nozzle(int(preset) if preset.isdigit() else preset)
GEO = ["--crit", "40", "--layer", "2", "--arc-diameter", "30"]
_LAYER = re.compile(r'\(command "\._-layer" "_s" "([^"]+)" ""\)')
_ARC = re.compile(r'\(cons 0 "Arc"\) \(cons 10 \(list ([-\d.]+) ([-\d.]+) 0\)\) \(cons 40 ([-\d.]+)\)')
_VTX = re.compile(r"\(cons 10 \(list ([-\d.]+) ([-\d.]+)\)\)")


def _entities(text: str) -> list[tuple]:
    """(layer, k, kind, data) of every geometry entity of a .lsp, in file order (kind 'arc': (x, y, r); 'poly':
    vertices)."""
    out, layer, k, poly = [], None, None, None
    for ln in text.splitlines():
        s = ln.strip()
        m = _LAYER.search(s)
        if m:
            layer = m.group(1)
            continue
        if s.startswith("; k="):
            k = int(s[4:])
            continue
        m = _ARC.search(s)
        if m:
            out.append((layer, k, "arc", tuple(float(m.group(i)) for i in (1, 2, 3))))
            continue
        if '(cons 0 "LWPOLYLINE")' in s:
            poly = []
            continue
        if poly is not None:
            v = _VTX.search(s)
            if v:
                poly.append((float(v.group(1)), float(v.group(2))))
            elif s == "))":
                out.append((layer, k, "poly", tuple(poly)))
                poly = None
    return out


def _ref(ents):
    return [e for e in ents if e[0] == RS.REF_LAYER]


def _design(ents):
    return [e for e in ents if e[0] not in (RS.REF_LAYER, "CALIB_BOX")]


def _predicted(text: str) -> int:
    from ajslice.lisp.emit import header_predicted_features
    return header_predicted_features(text)


def _run(args) -> int:
    return main([str(a) for a in args])


def _gen_grid(out: Path, preset: str, *extra) -> int:
    return _run(["gen", "grid", "--angles", "90,70", "--rows", "2", "--layers", "30", "--nozzle", preset, *GEO,
                 "--summary-json", "--plan-json", "--out", out, *extra])


def _box_stl(path: Path, height_mm: float = 0.04) -> Path:
    """SYNTH: two boxes on the plate (a block and a thin post) — a small part to slice."""
    import trimesh
    a = trimesh.creation.box(extents=(0.30, 0.20, height_mm))
    a.apply_translation((0.0, 0.0, height_mm / 2.0))
    b = trimesh.creation.box(extents=(0.06, 0.06, height_mm))
    b.apply_translation((0.30, 0.0, height_mm / 2.0))
    trimesh.util.concatenate([a, b]).export(path)
    return path


def _slice(stl: Path, out: Path, preset: str, *extra) -> int:
    return _run(["slice", stl, "--height", "40", "--nozzle", preset, *GEO, "--summary-json", "--plan-json", "--out",
                 out, *extra])


def _footprint_gap_um(ref_ents, design_ents, ref_r_mm: float, ref_hw_mm: float, design_hw_mm: float, prof) -> float:
    """Edge gap (µm) between the set's entities and the design's, measured from the .lsp text alone (a separate route
    from `refset.clearance`): arcs as discs of their printed radius, polylines as bands of their half width."""
    from shapely.geometry import LineString, Point
    import shapely
    from ajslice.model import printed_arc_radius_for

    def geom(e, hw, r_print):
        if e[2] == "arc":
            return Point(e[3][0], e[3][1]).buffer(r_print(e[3][2]), 32)
        v = e[3]
        return (LineString(v) if len(v) > 1 else Point(v[0])).buffer(hw, 32)
    rp = lambda r: printed_arc_radius_for(prof, r)
    a = shapely.union_all([geom(e, ref_hw_mm, lambda r: ref_r_mm) for e in ref_ents])
    b = shapely.union_all([geom(e, design_hw_mm, rp) for e in design_ents])
    return a.distance(b) * 1000.0


# --------------------------------------------------------------------------- #
# a generator file
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_generator_file_carries_one_counted_set(tmp_path, preset):
    assert _gen_grid(tmp_path / "on", preset, "--reference-set") == 0
    assert _gen_grid(tmp_path / "off", preset) == 0
    on = (tmp_path / "on" / "PILLAR_GRID.lsp").read_text()
    off = (tmp_path / "off" / "PILLAR_GRID.lsp").read_text()
    e_on, e_off = _entities(on), _entities(off)
    ref = _ref(e_on)
    # once per file: one Arc and one polyline on each of the file's 30 layers, the Arc first
    assert [e[2] for e in ref] == ["arc", "poly"] * 30
    assert sorted({e[1] for e in ref}) == list(range(30))
    assert len({(e[3][0], e[3][1]) for e in ref if e[2] == "arc"}) == 1          # one vertical pillar
    assert len({e[3] for e in ref if e[2] == "poly"}) == 1                       # one wall, the same every layer
    # the design is untouched: the same entities in the same order
    assert _design(e_on) == _design(e_off) == e_off
    # counted: the header's count, the label, the summary, the plan json
    assert _predicted(on) == _predicted(off) + 60 == len(e_on)
    assert f"features {_predicted(on)}" in on
    s_on = json.loads((tmp_path / "on" / "PILLAR_GRID_summary.json").read_text())
    s_off = json.loads((tmp_path / "off" / "PILLAR_GRID_summary.json").read_text())
    assert s_on["predicted_features"] == s_off["predicted_features"] + 60
    assert s_on["predicted_features_with_cal_box"] == s_off["predicted_features_with_cal_box"] + 60
    pj = json.loads((tmp_path / "on" / "PILLAR_GRID_plan.json").read_text())
    assert pj["predicted_features"] == s_on["predicted_features"] and pj["reference_set"]["ids"] == ["P_REF", "W_REF"]
    # … and the time: the deposited length grows by exactly the set's (30 Arcs + 30 walls), the travel grows
    rs = s_on["reference_set"]["files"][0]
    arc_um = rs["features"][0]["arc_r_um"] * math.radians(350.0) * 30
    wall_um = rs["features"][1]["length_um"] * 30
    grow = (s_on["print_time"]["path_length_mm"] - s_off["print_time"]["path_length_mm"]) * 1000.0
    assert grow == pytest.approx(arc_um + wall_um, abs=30 * 0.05 + 0.01)    # the summary rounds the length to 0.1 µm
    assert s_on["print_time"]["travel_mm"] > s_off["print_time"]["travel_mm"]
    assert s_on["print_time"]["shutter_cycles"] == s_off["print_time"]["shutter_cycles"] + 60
    m_on = re.search(r"deposition ([\d,.]+) mm", on)
    m_off = re.search(r"deposition ([\d,.]+) mm", off)
    assert float(m_on.group(1).replace(",", "")) > float(m_off.group(1).replace(",", ""))
    # ids and layer named: the header, its own AutoCAD layer, the summary
    assert "REFERENCE SET on layer REF_SET" in on and "P_REF" in on and "W_REF" in on
    assert '(el-make-layer "REF_SET" 30)' in on
    assert rs["features"][0]["id"] == "P_REF" and rs["features"][1]["id"] == "W_REF"
    assert s_on["reference_set"]["layer"] == "REF_SET"
    # the checks never judged it: the same flags
    assert s_on["flag_counts"] == s_off["flag_counts"]
    # the pending print record lists it
    rec = json.loads((tmp_path / "on" / "PILLAR_GRID.print_record.json").read_text())
    assert rec["reference_set"]["ids"] == ["P_REF", "W_REF"] and rec["reference_set"]["layers"] == [0, 29]
    assert "reference_set" not in json.loads((tmp_path / "off" / "PILLAR_GRID.print_record.json").read_text())


@pytest.mark.parametrize("preset", PRESETS)
def test_clearance_kept_by_an_independent_measurement(tmp_path, preset):
    assert _gen_grid(tmp_path / "on", preset, "--reference-set") == 0
    text = (tmp_path / "on" / "PILLAR_GRID.lsp").read_text()
    s = json.loads((tmp_path / "on" / "PILLAR_GRID_summary.json").read_text())
    f = s["reference_set"]["files"][0]
    c = f["clearance"]
    assert c["ok"] and c["kept_um"] >= c["need_um"]
    p = _profile(preset)
    assert c["need_um"] == pytest.approx(max(p.leaning_clearance_um, p.clearance_at_um(30)))
    ents = _entities(text)
    gap = _footprint_gap_um(_ref(ents), _design(ents), f["features"][0]["printed_width_um"] / 2000.0,
                            f["features"][1]["bead_width_um"] / 2000.0, p.line_width_mm / 2.0, p)
    assert gap >= c["need_um"]
    # the set sits outside the design (+x), beyond every design entity
    xs = [e[3][0] for e in _design(ents)]
    assert all(e[3][0] > max(xs) for e in _ref(ents) if e[2] == "arc")


@pytest.mark.parametrize("preset", PRESETS)
def test_pad_and_wavy_generator_files(tmp_path, preset):
    for shape, extra in (("pad", ["--dia", "0.3", "--layers", "6"]), ("wavy", ["--dia", "0.6", "--layers", "5"])):
        out = tmp_path / shape
        assert _run(["gen", shape, *extra, "--nozzle", preset, *GEO, "--summary-json", "--out", out,
                     "--reference-set"]) == 0
        lsp = next(out.glob("*.lsp"))
        ents = _entities(lsp.read_text())
        n = len({e[1] for e in _design(ents)})
        assert len(_ref(ents)) == 2 * n and sorted({e[1] for e in _ref(ents)}) == sorted({e[1] for e in _design(ents)})
        passes = int(re.search(r"PREDICTED PRG FEATURES: .* x (\d+) =", lsp.read_text()).group(1))
        assert _predicted(lsp.read_text()) == len([e for e in ents if e[0] != "CALIB_BOX"]) * passes


# --------------------------------------------------------------------------- #
# a slice
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_slice_carries_one_counted_set(tmp_path, preset):
    stl = _box_stl(tmp_path / "SYNTH_two_boxes.stl")
    assert _slice(stl, tmp_path / "on", preset, "--reference-set") == _slice(stl, tmp_path / "off", preset)
    name = "SYNTH_two_boxes"
    on = (tmp_path / "on" / f"{name}.lsp").read_text()
    off = (tmp_path / "off" / f"{name}.lsp").read_text()
    e_on, e_off = _entities(on), _entities(off)
    s_on = json.loads((tmp_path / "on" / f"{name}_summary.json").read_text())
    n = s_on["layers"]
    assert len(_ref(e_on)) == 2 * n and _design(e_on) == e_off
    assert _predicted(on) == _predicted(off) + 2 * n == len(e_on)
    s_off = json.loads((tmp_path / "off" / f"{name}_summary.json").read_text())
    assert s_on["predicted_features"] == s_off["predicted_features"] + 2 * n
    assert s_on["flag_counts"] == s_off["flag_counts"]
    sheet = list(csv.DictReader(io.StringIO((tmp_path / "on" / f"{name}_reference.csv").read_text())))
    assert list(sheet[0]) == SHEET_COLUMNS
    assert [(r["feature_id"], r["group"], r["measure"]) for r in sheet] == [
        ("P_REF", "pillar", "height"), ("P_REF", "pillar", "diameter"), ("W_REF", "wall", "height"),
        ("W_REF", "wall", "width")]
    assert all(r["n_layers"] == str(n) and r["measured"] == "" and r["source"] == "" for r in sheet)
    # the same slice in two bands with the calibration square: each band file carries its own set on its layers
    assert _slice(stl, tmp_path / "bands", preset, "--reference-set", "--bands", "2", "--cal-box") == 0
    s_b = json.loads((tmp_path / "bands" / f"{name}_summary.json").read_text())
    for b in s_b["bands"]:
        text = (tmp_path / "bands" / b["file"]).read_text()
        ents = _entities(text)
        assert sorted({e[1] for e in _ref(ents)}) == list(range(b["k_start"], b["k_end"]))
        assert len(_ref(ents)) == 2 * b["layers"] and b["predicted_features"] == _predicted(text)
        assert ("CALIB_BOX" in [e[0] for e in ents]) == (b["index"] == 1)


# --------------------------------------------------------------------------- #
# several files: bands of different layer counts, copy passes, the calibration-square split
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_once_per_file_with_bands_passes_and_cal_square(tmp_path, preset):
    out = tmp_path / "on"
    assert _gen_grid(out, preset, "--reference-set", "--cal-box", "--layers-per-band", "12", "--passes", "2",
                     "--arc-diameters", "30,27,24") == 0
    s = json.loads((out / "PILLAR_GRID_summary.json").read_text())
    files = {f["file"]: f for f in s["reference_set"]["files"]}
    spans = {"PILLAR_GRID.lsp": (0, 30, 1), "PILLAR_GRID_B1.lsp": (0, 12, 1), "PILLAR_GRID_B2.lsp": (12, 24, 2),
             "PILLAR_GRID_B3.lsp": (24, 30, 3)}
    xy = {}
    for fname, (k0, k1, slot) in spans.items():
        text = (out / fname).read_text()
        ents = _entities(text)
        ref = _ref(ents)
        # exactly one set in each file, on that file's own layers (bands of 12, 12 and 6 layers)
        assert [e[2] for e in ref] == ["arc", "poly"] * (k1 - k0), fname
        assert sorted({e[1] for e in ref}) == list(range(k0, k1)), fname
        assert files[fname]["slot"] == slot and files[fname]["layers"] == [k0, k1 - 1]
        xy[fname] = {(e[3][0], e[3][1]) for e in ref if e[2] == "arc"}
        assert len(xy[fname]) == 1
        # the copy passes copy it with the file's geometry: its layer is in the copy's selection, counted x 2
        assert '(cons 8 "REF_SET")' in text and "(repeat 1" in text
        assert _predicted(text) == 2 * len([e for e in ents if e[0] != "CALIB_BOX"])
        assert files[fname]["predicted_features"] == 2 * 2 * (k1 - k0)
        # the calibration square: file 1 only (the whole file or band 1); the set: every file
        has_box = "CALIB_BOX" in [e[0] for e in ents]
        assert has_box == (fname in ("PILLAR_GRID.lsp", "PILLAR_GRID_B1.lsp")), fname
        # the band's arc diameter sets the pillar's ArcR
        r = {e[3][2] for e in ref if e[2] == "arc"}
        assert r == {round(RS.REF_ARC_R_DIAMETERS * (30, 27, 24)[slot - 1] / 1000.0, 5)} or fname == "PILLAR_GRID.lsp"
        assert files[fname]["clearance"]["ok"]
    # bands side by side; the whole file and band 1 share slot 1
    assert xy["PILLAR_GRID.lsp"] == xy["PILLAR_GRID_B1.lsp"]
    xs = [next(iter(xy[f]))[0] for f in ("PILLAR_GRID_B1.lsp", "PILLAR_GRID_B2.lsp", "PILLAR_GRID_B3.lsp")]
    assert xs[0] < xs[1] < xs[2]
    pitch = s["reference_set"]["placement"]["slot_pitch_um"] / 1000.0
    assert xs[1] - xs[0] == pytest.approx(pitch, abs=2e-5) and xs[2] - xs[1] == pytest.approx(pitch, abs=2e-5)
    # the bands' counts in the summary are their files'
    for b in s["bands"]:
        assert b["predicted_features"] == _predicted((out / b["file"]).read_text())
    sheet = list(csv.DictReader(io.StringIO((out / "PILLAR_GRID_reference.csv").read_text())))
    assert [r["feature_id"] for r in sheet if r["measure"] == "height"] == [
        "P_REF", "W_REF", "P_REF_B1", "W_REF_B1", "P_REF_B2", "W_REF_B2", "P_REF_B3", "W_REF_B3"]
    assert {r["n_layers"] for r in sheet if r["feature_id"].endswith("B3")} == {"12"}      # 6 layers x 2 passes
    assert "**Reference set:**" in (out / "PILLAR_GRID_runsheet.md").read_text()


def test_archive_dxf_draws_the_set_as_the_lsp_does(tmp_path):
    pytest.importorskip("ezdxf")
    from ajslice.lisp.dxf import dxf_entities
    out = tmp_path / "on"
    assert _gen_grid(out, "300-LFP", "--reference-set", "--dxf", "--layers-per-band", "20") == 0
    for stem, n in (("PILLAR_GRID", 30), ("PILLAR_GRID_B1", 20), ("PILLAR_GRID_B2", 10)):
        ents = dxf_entities(out / f"{stem}.dxf")
        ref = [e for e in ents if e.get("layer") == RS.REF_LAYER]
        assert len(ref) == 2 * n, stem
        lsp = _entities((out / f"{stem}.lsp").read_text())
        assert len([e for e in ents if e.get("layer") != "CALIB_BOX"]) == len([e for e in lsp if e[0] != "CALIB_BOX"])


def test_budget_bands_count_the_set(tmp_path):
    out = tmp_path / "on"
    assert _gen_grid(out, "300", "--reference-set", "--budget", "50") == 0
    s = json.loads((out / "PILLAR_GRID_summary.json").read_text())
    assert all(b["predicted_features"] <= 50 for b in s["bands"])
    assert sum(b["predicted_features"] for b in s["bands"]) == s["predicted_features"]


# --------------------------------------------------------------------------- #
# inks: one file per segment by height
# --------------------------------------------------------------------------- #
def test_multi_material_files_each_carry_a_set(tmp_path):
    import trimesh
    stl = tmp_path / "SYNTH_block.stl"
    m = trimesh.creation.box(extents=(0.3, 0.2, 0.06))
    m.apply_translation((0, 0, 0.03))
    m.export(stl)
    out = tmp_path / "mm"
    _run(["multi", stl, "--height", "60", "--segments", "300-NMC:10,300-LFP:top", "--reference-set", "--out", out])
    d = json.loads((out / "multimat_summary.json").read_text())
    files = d["reference_set"]["files"]
    assert [f["slot"] for f in files] == [1, 2]
    for seg, f in zip(d["segments"], files):
        text = (out / seg["file"]).read_text()
        ref = _ref(_entities(text))
        k0, k1 = f["layers"]
        assert sorted({e[1] for e in ref}) == list(range(k0, k1 + 1)) and len(ref) == 2 * (k1 - k0 + 1)
        assert seg["predicted_features"] == _predicted(text)
    assert files[0]["layers"][1] + 1 == files[1]["layers"][0]          # global layers, each file its own
    assert (out / "SYNTH_block_reference.csv").is_file()


# --------------------------------------------------------------------------- #
# off: nothing changes; the clearance check itself
# --------------------------------------------------------------------------- #
def test_off_writes_nothing_of_it(tmp_path):
    assert _gen_grid(tmp_path / "off", "300", "--layers-per-band", "10") == 0
    names = sorted(p.name for p in (tmp_path / "off").iterdir())
    assert not any("reference" in n for n in names)
    for p in (tmp_path / "off").iterdir():
        t = p.read_text(encoding="utf-8")
        assert "REF_SET" not in t and "P_REF" not in t and "reference_set" not in t, p.name


def test_flag_default_is_absent_from_the_recorded_arguments():
    from ajslice.cli import build_parser
    a = build_parser().parse_args(["gen", "grid", "--angles", "90"])
    assert not hasattr(a, "reference_set")
    a = build_parser().parse_args(["slice", "x.stl"])
    assert not hasattr(a, "reference_set")
    assert build_parser().parse_args(["slice", "x.stl", "--reference-set"]).reference_set is True


def test_clearance_check_fails_a_set_too_close():
    from dataclasses import replace
    from ajslice.generators import pillar_grid
    from ajslice.model import ProcessProfile, Severity
    plan = pillar_grid(ProcessProfile.from_nozzle(300), 10, 0.5, 2, col_angles_deg=[90, 90], name="SYNTH_G")
    rs = RS.attach(plan)
    assert rs.clearance[0]["ok"] and not [f for f in plan.flags if f.code == RS.REF_FLAG]
    near = replace(rs, x1_mm=rs.x1_mm - rs.gap_mm)          # moved onto the design's edge
    c, flags = RS.clearance(plan, near)
    assert not c[0]["ok"] and flags and flags[0].severity == Severity.FAIL and flags[0].code == RS.REF_FLAG
    assert flags[0].feature_ids == (RS.REF_PILLAR_ID, RS.REF_WALL_ID)


@pytest.mark.tier0
def test_registered_values():
    from ajslice.assumptions import find
    for nm in ("REF_ARC_R_DIAMETERS", "REF_WALL_BEADS", "REF_WALL_MIN_MM", "REF_GAP_CLEARANCES",
               "REF_INNER_CLEARANCES"):
        a = find(nm, "ajslice.refset")
        assert a is not None and "[ASSUMED]" in a.source, nm


@pytest.mark.parametrize("preset", PRESETS)
def test_placement_scales_with_the_preset(preset):
    from ajslice.generators import pillar_grid
    from ajslice.model import bead_width_at_mm
    p = _profile(preset)
    plan = pillar_grid(p, 40, 0.5, 2, col_angles_deg=[90, 90], name="SYNTH_G")
    rs = RS.place([plan])
    need = max(p.leaning_clearance_um, p.clearance_at_um(40)) / 1000.0
    assert rs.need_mm == pytest.approx(need) and rs.gap_mm == pytest.approx(RS.REF_GAP_CLEARANCES * need)
    assert rs.wall_len_mm == pytest.approx(max(RS.REF_WALL_MIN_MM, RS.REF_WALL_BEADS * bead_width_at_mm(p, 40)))
    box = RS.design_box(plan)
    assert rs.x1_mm - rs.width_mm / 2.0 == pytest.approx(box[2] + rs.gap_mm)
