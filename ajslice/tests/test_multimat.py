"""AJ-MM1 (Mike 2026-11-21, method 2): one solid model printed as segments of different inks by height.

Every shape here is SYNTHETIC (made in the test); the presets are the existing table rows, used to check the
arithmetic, not as a printable pair of inks.  Numbers are ours (hand-computed below)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from ajslice import multimat as MM
from ajslice.cli import main
from ajslice.model import NOZZLE_PRESETS, Severity
if "300-NMC" not in NOZZLE_PRESETS:
    pytest.skip("300-NMC preset excluded from public starter presets", allow_module_level=True)

LFP, NMC, P300 = NOZZLE_PRESETS["300-LFP"], NOZZLE_PRESETS["300-NMC"], NOZZLE_PRESETS[300]
H_LFP, H_NMC, H_300 = LFP["layer_height_um"], NMC["layer_height_um"], P300["layer_height_um"]
#: tolerance of the interface areas (ours): 1 % of the expected area — the sections of these boxes are exact up to the
#: mesh's float32 vertices; the support region's buffers do not enter the "nothing under it" area
AREA_TOL = 0.01


def _tee(path):
    """SYNTH: a stem 200 µm wide (X) under a cap 300 µm wide, both 300 µm deep (Y), 40 µm each (an unsupported ledge
    of 50 µm on both sides at z = 40 µm)."""
    prof = Polygon([(-0.1, 0), (0.1, 0), (0.1, 0.04), (0.15, 0.04), (0.15, 0.08), (-0.15, 0.08), (-0.15, 0.04),
                    (-0.1, 0.04)])
    m = trimesh.creation.extrude_polygon(prof, 0.3)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    m.export(path)
    return path


def _block(path):
    """SYNTH: a block 200 × 200 × 80 µm."""
    b = trimesh.creation.box([0.2, 0.2, 0.08])
    b.apply_translation([0, 0, 0.04])
    b.export(path)
    return path


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    d = tmp_path_factory.mktemp("mm_shapes")
    return {"tee": _tee(d / "SYNTH_mm_tee.stl"), "block": _block(d / "SYNTH_mm_block.stl")}


def _run(stl, text, name="X"):
    specs = MM.parse_segments(text)
    prepared = MM.prepared_model(trimesh.load(stl))
    H = float(prepared[0].extents[2]) * 1000.0
    segs, notes = MM.plan_segments(specs, H)
    res = MM.slice_segments(stl, segs, name=name, settings={}, workers=1, prepared=prepared)
    return segs, notes, res, MM.check_interfaces(res), H


# --------------------------------------------------------------------------- the arithmetic
def test_parse_segments_forms():
    s = MM.parse_segments("300-NMC:20, 300-LFP:40um,C:\\inks\\fit.json#A:top")
    assert [(x.profile_ref, x.layers, x.height_um, x.to_top) for x in s] == [
        ("300-NMC", 20, None, False), ("300-LFP", None, 40.0, False), ("C:\\inks\\fit.json#A", None, None, True)]
    for bad in ("300-LFP", "300-LFP:0", "300-LFP:x", "300-LFP:top,300-NMC:5", ":5", ""):
        with pytest.raises(MM.SegmentError):
            MM.parse_segments(bad)


def test_heights_hand_computed_unequal_layers():
    # H = 100 µm: 10 NMC layers (3.59) = 35.9; 20 µm of LFP (2.0) = 10 layers → 55.9; 300 to the top:
    # floor(44.1 / 2) = 22 layers → 99.9; k starts 0, 10, 20 (hand-computed)
    segs, notes = MM.plan_segments(MM.parse_segments("300-NMC:10,300-LFP:20um,300:top"), 100.0)
    assert (H_NMC, H_LFP, H_300) == (3.59, 2.0, 2.0)
    got = [(s.n_layers, round(s.z_start_um, 9), round(s.z_end_um, 9), s.k_start) for s in segs]
    assert got == [(10, 0.0, 35.9, 0), (10, 35.9, 55.9, 10), (22, 55.9, 99.9, 20)]
    assert segs[1].rounding_um == 0.0 and segs[0].rounding_um is None
    assert any("0.1 µm of the model" in n for n in notes)            # the part under one layer is said


def test_height_rounded_to_whole_layers_and_reported():
    # 21 µm of LFP = 10.5 layers → 11 (half up) = 22 µm, +1 µm; then NMC to the top of 60: floor(38 / 3.59) = 10
    segs, notes = MM.plan_segments(MM.parse_segments("300-LFP:21um,300-NMC:top"), 60.0)
    assert segs[0].n_layers == 11 and math.isclose(segs[0].rounding_um, 1.0)
    assert segs[1].n_layers == 10 and math.isclose(segs[1].z_end_um, 22.0 + 35.9)
    assert any("rounded to 11 layers" in n and "+1 µm" in n for n in notes)
    segs, notes = MM.plan_segments(MM.parse_segments("300-NMC:10um,300-LFP:top"), 60.0)   # 2.79 layers → 3
    assert segs[0].n_layers == 3 and math.isclose(segs[0].rounding_um, 3 * 3.59 - 10.0)


@pytest.mark.parametrize("text,H,why", [
    ("300-LFP:20", 30.0, "past the model's top"),                  # 40 µm > 30
    ("300-LFP:15,300-NMC:top", 30.0, "at or above the model's top"),
    ("300-LFP:10", 100.0, "would not print"),                       # stops at 20 of 100 µm
    ("300-LFP:0.5um,300-NMC:top", 30.0, "less than half"),
])
def test_impossible_segments_refused(text, H, why):
    with pytest.raises(MM.SegmentError, match=why):
        MM.plan_segments(MM.parse_segments(text), H)


def test_interval_only_when_every_profile_below_has_one(tmp_path):
    # SYNTH table: the 300-LFP row with an interval added for this test only (not an ink value)
    t = tmp_path / "SYNTH_table.json"
    a = dict(LFP, layer_height_interval_um=[1.9, 2.1])
    t.write_text(json.dumps({"presets": {"SYNTH_A": a, "SYNTH_B": dict(LFP)}}), encoding="utf-8")
    segs, _ = MM.plan_segments(MM.parse_segments(f"{t}#SYNTH_A:10,{t}#SYNTH_A:5,{t}#SYNTH_B:top"), 100.0)
    assert segs[0].profile.layer_height_um == 2.0 and segs[0].interval_um == (1.9, 2.1)
    assert MM.interface_interval(segs, 0) == pytest.approx((19.0, 21.0))       # 10 × [1.9, 2.1]
    assert MM.interface_interval(segs, 1) == pytest.approx((28.5, 31.5))       # 15 × [1.9, 2.1]
    assert MM.interface_interval(segs, 2) is None                              # SYNTH_B carries none
    segs, _ = MM.plan_segments(MM.parse_segments("300-NMC:10,300-LFP:top"), 100.0)
    assert segs[0].interval_um is None and MM.interface_interval(segs, 0) is None   # the presets: no interval
    with pytest.raises(MM.SegmentError, match="names one|holds 2"):
        MM.resolve_profile(str(t))


def test_threshold_registered():
    from ajslice import assumptions as A
    a = A.find("TOP_TOL_LAYERS", "ajslice.multimat")
    assert a is not None and a.value() == MM.TOP_TOL_LAYERS and "ajslice.multimat" in A._SELF_REGISTERING


# --------------------------------------------------------------------------- slicing and the interface
def test_one_segment_is_the_slice_file_byte_for_byte(shapes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("block", "tee"):
        stl = str(shapes[key])
        rs = main(["slice", stl, "--nozzle", "300-LFP", "--out", f"s_{key}", "--name", "X_S1"])
        rm = main(["multi", stl, "--segments", "300-LFP:top", "--out", f"m_{key}", "--name", "X"])
        assert rs == rm
        a = (tmp_path / f"s_{key}" / "X_S1.lsp").read_bytes()
        b = (tmp_path / f"m_{key}" / "X_S1.lsp").read_bytes()
        assert a == b, key


def test_same_profile_split_gives_the_whole_slice_sections(shapes):
    # second route for the heights: two segments of one ink = the whole slice, layer for layer (areas, ours)
    segs, _n, res, itfs, _H = _run(shapes["tee"], "300-LFP:15,300-LFP:top")
    from ajslice.pipeline import slice_stl
    from ajslice.model import ProcessProfile
    whole = slice_stl(shapes["tee"], ProcessProfile.from_nozzle("300-LFP"), workers=1)
    wa = [sum(p.area for p in L.polygons) for L in whole.plan.layers]
    sa = [sum(p.area for p in L.polygons) for r in res for L in r.plan.layers]
    assert len(wa) == len(sa) == 40 and np.allclose(wa, sa, rtol=1e-9, atol=1e-12)
    assert segs[1].z_start_um == 30.0 and not itfs[0].findings              # stem on stem: supported


def test_interface_supported(shapes):
    segs, _n, res, itfs, _H = _run(shapes["block"], "300-LFP:20,300-NMC:top")
    i = itfs[0]
    assert i.z_um == 40.0 and i.k_upper_global == 20 and i.worst == "ok" and i.findings == []
    assert i.upper_area_um2 == pytest.approx(200.0 * 200.0, rel=AREA_TOL)
    assert i.unsupported_area_um2 <= 1.0                                     # µm² (float noise only)


def test_interface_wider_upper_part_fails_with_the_area(shapes):
    segs, _n, res, itfs, _H = _run(shapes["tee"], "300-LFP:20,300-NMC:top")
    i = itfs[0]
    fails = [f for f in i.findings if f.severity == Severity.FAIL]
    assert fails and all(f.code == "INTERFACE" and f.k == 20 for f in fails)
    assert {round(abs(f.xy_mm[0]) * 1000.0) for f in fails} == {150}         # the two ledges, at x = ±150 µm
    # nothing under: the cap 300 × 300 less the stem 200 × 300 = 30 000 µm² (hand-computed)
    assert i.unsupported_area_um2 == pytest.approx(30000.0, rel=AREA_TOL)
    # past the upper ink's step (3.59 / tan 69.1° = 1.371 µm): 2 × 300 × (50 − 1.371) less the buffer's rounding
    step = 3.59 / math.tan(math.radians(69.1))
    assert i.allowed_step_um == pytest.approx(step, rel=1e-3)
    assert i.overhang_area_um2 == pytest.approx(2 * 300 * (50 - step), rel=AREA_TOL)
    # every check inside a segment is its own profile's: the stem and the cap alone print (no FAIL in either plan)
    assert all(r.plan.worst_flag() != Severity.FAIL for r in res)


def test_files_in_order_and_z_raise_is_the_height_below(shapes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = main(["multi", str(shapes["tee"]), "--segments", "300-LFP:20,300-NMC:top", "--out", "o", "--name", "Tee",
               "--demo-note", "SYNTHETIC shape; demonstration presets"])
    assert rc == 1                                                           # the interface FAILs
    o = tmp_path / "o"
    d = json.loads((o / "multimat_summary.json").read_text(encoding="utf-8"))
    assert d["files"] == ["Tee_S1.lsp", "Tee_S2.lsp", "Tee_multimat_runsheet.md", "multimat_summary.json"]
    s1, s2 = d["segments"]
    assert (s1["file"], s2["file"]) == ("Tee_S1.lsp", "Tee_S2.lsp")
    assert s1["z_raise_um"] == 0.0 and s2["z_raise_um"] == s1["z_end_um"] == 20 * 2.0
    assert s2["n_layers"] == 11 and s2["z_end_um"] == pytest.approx(40 + 11 * 3.59)     # floor(40 / 3.59) = 11
    assert d["interfaces"][0]["verdict"] == "fail" and d["interfaces"][0]["z_interval_text"] == "no interval"
    sheet = (o / "Tee_multimat_runsheet.md").read_text(encoding="utf-8")
    rows = [ln for ln in sheet.splitlines() if ln.startswith("| 1 |") or ln.startswith("| 2 |")]
    assert rows[0].split("|")[2].strip() == "Tee_S1.lsp" and rows[1].split("|")[2].strip() == "Tee_S2.lsp"
    assert rows[1].split("|")[7].strip() == "+40" and rows[0].split("|")[7].strip() == "+0"
    # AJ-F1 2026-11-21 (user/process answers of recorded date): the ink change is a plain caution, the Z raise absolute
    assert "SYNTHETIC shape; demonstration presets" in sheet and "[MISSING: Mike" not in sheet
    assert "(the plate) [VERIFY]" not in sheet
    assert "find the origin again; the software does not check registration between files" in sheet
    assert "RAISE Z is absolute from the plate" in sheet and d["ink_change"].startswith("change the ink as for any")
    assert "segment S2 of 2" in (o / "Tee_S2.lsp").read_text(encoding="ascii")
    assert "timings" not in json.dumps(d)                                    # no clock in the results


def test_cli_refuses_a_segment_past_the_top(shapes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["multi", str(shapes["block"]), "--segments", "300-LFP:50", "--out", "r"]) == 2
    assert not (tmp_path / "r").exists()
