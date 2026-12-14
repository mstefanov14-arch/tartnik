"""
Golden tests: the parametric generators + emit_lisp reproduce the hand-written
reference .lsp files (fixtures/reference_lsp), which are KNOWN GOOD on the AJ300.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from ajslice.generators import pad_2d, pillar_grid, wavy_wall
from ajslice.lisp import check_parens, command_name, count_entities, emit_bands, emit_lisp, make_bands
from ajslice.model import ProcessProfile
from ajslice.rules.constraints import dx_for_angle

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "fixtures" / "reference_lsp"

_ARC = re.compile(r'\(entmake \(list \(cons 0 "Arc"\) \(cons 10 \(list ([-\d.]+) ([-\d.]+) 0\)\) '
                  r'\(cons 40 ([-\d.]+)\) \(cons 50 ([-\d.]+)\) \(cons 51 ([-\d.]+)\)\)\)')
_LAYER = re.compile(r'\(command "\._-layer" "_s" "([^"]+)" ""\)')
_K = re.compile(r";\s*k=(\d+)\s*$")


def parse_arcs(text: str) -> list[dict]:
    """Arc entmakes in file order with their layer and k (from the `; k=N` comments)."""
    out, layer, k = [], None, None
    for line in text.splitlines():
        if m := _LAYER.search(line):
            layer = m.group(1)
        elif m := _K.search(line):
            k = int(m.group(1))
        elif m := _ARC.search(line):
            x, y, r, a0, a1 = map(float, m.groups())
            out.append(dict(x=x, y=y, r=r, a0=a0, a1=a1, layer=layer, k=k))
    return out


def parse_polylines(text: str) -> list[dict]:
    """LWPOLYLINE entmakes in file order: layer, closed flag, vertex list (x, y, bulge)."""
    out, layer = [], None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if m := _LAYER.search(lines[i]):
            layer = m.group(1)
        elif '(cons 0 "LWPOLYLINE")' in lines[i]:
            head = " ".join(lines[i:i + 6])
            n = int(re.search(r"\(cons 90 (\d+)\)", head).group(1))
            closed = re.search(r"\(cons 70 (\d)\)", head).group(1) == "1"
            pts = []
            j = i
            while len(pts) < n:
                j += 1
                pts += [(float(x), float(y), float(b)) for x, y, b in
                        re.findall(r"\(cons 10 \(list\s+([-\d.]+)\s+([-\d.]+)\)\)\s+\(cons 42 ([-\d.]+)\)", lines[j])]
            out.append(dict(layer=layer, closed=closed, n=n, points=pts))
            i = j
        i += 1
    return out


@pytest.fixture
def prof() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, layer_height_um=2.0)


# --------------------------------------------------------------------------- #
# pad
# --------------------------------------------------------------------------- #
def test_pad_2d_matches_reference(prof, tmp_path):
    plan = pad_2d(4, 8, prof, rotate_deg=0)             # v1.1: the reference is the unrotated copy-pass pad
    res = emit_lisp(plan, tmp_path)
    ents = count_entities(res.text)
    assert ents["LWPOLYLINE"] == 3                      # outline + spiral + cal box
    assert ents["Arc"] == 0 and ents["Circle"] == 0
    assert ents["copies"] == 7
    assert res.predicted_features == 16 == plan.predicted_features()
    assert check_parens(res.text) == 0
    assert command_name(res.text) == "Pad_2D_4mm_x8" == res.path.stem

    ref = (REF / "Pad_2D_4mm_x8.lsp").read_text()
    ref_spiral = max(int(n) for n in re.findall(r"\(cons 90 (\d+)\)", ref))
    ours = parse_polylines(res.text)
    spiral = max(ours, key=lambda p: p["n"])
    assert abs(spiral["n"] - ref_spiral) <= 3
    assert spiral["layer"] == "FILL" and not spiral["closed"]
    assert spiral["points"][0][2] == pytest.approx(math.tan(math.radians(3) / 4), abs=1e-6)
    assert spiral["points"][-1][2] == 0.0
    cal = [p for p in ours if p["layer"] == "CALIB_BOX"]
    assert len(cal) == 1 and cal[0]["closed"] and cal[0]["n"] == 4
    assert {(x, y) for x, y, _ in cal[0]["points"]} == {(-5, -5), (5, -5), (5, 5), (-5, 5)}


# --------------------------------------------------------------------------- #
# wavy wall
# --------------------------------------------------------------------------- #
def test_wavy_wall_matches_reference(prof, tmp_path):
    plan = wavy_wall(4, 20, prof)
    res = emit_lisp(plan, tmp_path)
    ents = count_entities(res.text)
    assert ents["copies"] == 19
    path_block = res.text.split('(command "._-layer" "_s" "PATH" "")', 1)[1].split("; repeat passes")[0]
    assert path_block.count("(cons 70 0)") == 22
    rows = [p for p in parse_polylines(res.text) if p["layer"] == "PATH"]
    assert len(rows) == 22 and not any(r["closed"] for r in rows)
    assert res.predicted_features == 23 * 20

    ref = (REF / "WavyWall_4mm_x20.lsp").read_text()
    ref_rows = [p for p in parse_polylines(ref) if not p["closed"]]
    assert len(ref_rows) == 22
    mid, rmid = rows[11], ref_rows[11]
    assert mid["points"][0][0] == pytest.approx(rmid["points"][0][0], abs=1e-3)
    assert mid["points"][-1][0] == pytest.approx(rmid["points"][-1][0], abs=1e-3)
    assert mid["points"][0][1] == pytest.approx(rmid["points"][0][1], abs=1e-3)
    # every row symmetric about x=0 and alternating ±1 bulges
    for r in rows:
        xs = [x for x, _, _ in r["points"]]
        assert xs[0] == pytest.approx(-xs[-1], abs=1e-6)
        assert [b for _, _, b in r["points"]][:-1] == [1.0 if i % 2 == 0 else -1.0 for i in range(r["n"] - 1)]


# --------------------------------------------------------------------------- #
# pillar grid in bands
# --------------------------------------------------------------------------- #
def test_pillar_grid_bands_match_reference(prof, tmp_path):
    angles = [90, 80, 70, 60, 50]
    plan = pillar_grid(prof, layers=200, cell_gap_mm=0.5, rows=4, col_angles_deg=angles, name="CritSweep")
    bands = make_bands(plan, n_bands=4, speeds=[0.15, 0.2, 0.25, 0.3], droplets_um=[30, 27, 24, 21])
    be = emit_bands(plan, tmp_path, bands)
    assert len(be) == 4 and [b.z_raise_um for b in bands] == [0, 100, 200, 300]
    b1, b2 = be[0], be[1]
    assert count_entities(b1.text)["Arc"] == 1000 and b1.predicted_features == 1000
    assert check_parens(b1.text) == 0 and command_name(b1.text) == "CritSweep_B1"

    a1, a2 = parse_arcs(b1.text), parse_arcs(b2.text)
    assert len(a1) == 1000 and a1[0]["k"] == 0 and a1[-1]["k"] == 49 and a2[0]["k"] == 50
    # continuity: col-4 / row-3 arc at k=50 is exactly one dx(50°) past the one at k=49
    last = [a for a in a1 if a["k"] == 49 and a["layer"] == "PILLAR_C4" and a["y"] == 1.5][0]
    first = [a for a in a2 if a["k"] == 50 and a["layer"] == "PILLAR_C4" and a["y"] == 1.5][0]
    dx = dx_for_angle(50, prof.layer_height_mm)
    assert dx == pytest.approx(0.0016782, abs=5e-8)                  # reference dx_list value
    assert first["x"] - last["x"] == pytest.approx(dx, abs=0.005e-3)  # 0.005 µm
    assert (first["a0"] - last["a0"]) % (2 * math.pi) == pytest.approx(math.pi / 2, abs=1e-4)
    assert first["a1"] - first["a0"] == pytest.approx(math.radians(350), abs=1e-4)
    # droplet taper 30 → 27 µm scales ArcR 0.0150 → 0.0135 mm
    assert {a["r"] for a in a1} == {0.015} and {a["r"] for a in a2} == {0.0135}
    assert ">>> RAISE NOZZLE Z: +100 um" in b2.text
    # layer-first boustrophedon: k=0 block is row0 L→R, row1 R→L ...
    k0 = [a for a in a1 if a["k"] == 0]
    assert [(a["x"], a["y"]) for a in k0[:5]] == [(i * 0.5, 0.0) for i in range(5)]
    assert [a["x"] for a in k0[5:10]] == [2.0, 1.5, 1.0, 0.5, 0.0]

    sheet = be.runsheet
    assert "RAISE" in sheet and be.runsheet_path.exists()
    assert sum(1 for ln in sheet.splitlines() if re.match(r"\|\s*[1-4]\s*\|", ln)) == 4
    assert "ORIGIN PRESERVED" in sheet and "CritSweep_B4.lsp" in sheet
    assert sum(r.predicted_features for r in be) == plan.predicted_features() == 4000


def test_reference_band_file_dx_values_agree(prof):
    """The dx table hard-coded in CriticalAngle_Sweep_B1.lsp equals dx_for_angle."""
    ref = (REF / "CriticalAngle_Sweep_B1.lsp").read_text()
    vals = [float(v) for v in re.search(r"dx_list \(list ([^)]+)\)", ref).group(1).split()]
    for v, ang in zip(vals, [90, 80, 70, 60, 50]):
        assert dx_for_angle(ang, prof.layer_height_mm) == pytest.approx(v, abs=5e-8)


# --------------------------------------------------------------------------- #
# v0.2 — 4-band continuity, parsed from the emitted .lsp TEXT (not the plan)
# --------------------------------------------------------------------------- #
from collections import defaultdict

import numpy as np

from ajslice.lisp.emit import (CAL_BOX_LINE, LAB_ROUTE, NO_CAL_BOX_LINE, Z_RAISE_DATUM, format_band_checklist,
                               header_predicted_features, to_ascii)

_RAISE = re.compile(r">>> RAISE NOZZLE Z: \+([\d.]+) um <<<  absolute from the band-1 datum \[VERIFY\]")
_P5 = 1.01e-5          # two values printed at 5 dp in mm: |difference error| ≤ 1e-5 mm (0.01 µm)


def test_four_band_continuity_every_boundary_every_pillar(prof, tmp_path):
    """At EVERY band boundary, for EVERY pillar: the first arc of band N+1 is exactly one dx
    step past the last arc of band N, its start angle is +90° (k global), XY is absolute
    (never re-centred), z_raise = k_start × layer height, and per-column dx is constant
    across bands while the droplet tapers 30/27/24/21 µm (fact 6).  dx is measured from the
    text and checked against the dx_list hard-coded in the known-good reference band file."""
    angles = [90, 80, 70, 60, 50]
    droplets = [30, 27, 24, 21]
    plan = pillar_grid(prof, layers=200, cell_gap_mm=0.5, rows=4, col_angles_deg=angles, name="Cont")
    bands = make_bands(plan, n_bands=4, speeds=[0.15, 0.2, 0.25, 0.3], droplets_um=droplets)
    be = emit_bands(plan, tmp_path, bands)
    ref = (REF / "CriticalAngle_Sweep_B1.lsp").read_text()
    ref_dx = [float(v) for v in re.search(r"dx_list \(list ([^)]+)\)", ref).group(1).split()]
    lh_um = prof.layer_height_um

    tracks: dict[tuple[str, float], list[tuple]] = defaultdict(list)
    k_starts, raises = [], []
    for bi, r in enumerate(be):
        text = r.path.read_text(encoding="ascii")            # what AutoCAD will load
        assert text.isascii() and check_parens(text) == 0
        assert f"BAND {bi + 1} of 4" in text
        arcs = parse_arcs(text)
        assert len(arcs) == 20 * 50 == header_predicted_features(text)
        k_starts.append(min(a["k"] for a in arcs))
        raises.append(float(_RAISE.search(text).group(1)))
        assert {a["r"] for a in arcs} == {droplets[bi] / 2000.0}  # ArcR tapers, nothing else does
        for a in arcs:
            tracks[(a["layer"], a["y"])].append((a["k"], a["x"], a["a0"], a["a1"], bi))
    assert k_starts == [0, 50, 100, 150]
    assert raises == [k * lh_um for k in k_starts] == [0, 100, 200, 300]

    assert len(tracks) == 20
    for (layer, y), t in tracks.items():
        t.sort()
        ks = [e[0] for e in t]
        assert ks == list(range(200))
        ci = int(layer.split("_C")[1])
        x = np.array([e[1] for e in t])
        steps = np.diff(x)
        dx = (x[-1] - x[0]) / 199.0                           # measured from the text
        assert dx == pytest.approx(ref_dx[ci], abs=1.5e-7)    # == reference dx_list (7 dp)
        assert np.all(np.abs(steps - dx) <= _P5)              # straight lean, no kink anywhere
        x0 = x[0]
        assert x0 == pytest.approx(ci * 0.5, abs=1e-9)        # base on the cell origin
        assert np.all(np.abs(x - (x0 + np.arange(200) * dx)) <= _P5)   # absolute XY, never re-centred
        band_of = np.array([e[4] for e in t])
        per_band_dx = [np.mean(steps[(band_of[1:] == b) & (band_of[:-1] == b)]) for b in range(4)]
        assert np.allclose(per_band_dx, dx, atol=1e-6)        # dx constant across bands (taper ≠ XY)
        for kb in (50, 100, 150):                             # every boundary
            last, first = t[kb - 1], t[kb]
            assert last[4] + 1 == first[4]                    # band N → band N+1
            assert first[1] - last[1] == pytest.approx(dx, abs=_P5)
            assert (first[2] - last[2]) % (2 * math.pi) == pytest.approx(math.pi / 2, abs=1e-4)
            assert first[2] == pytest.approx((kb * math.pi / 2) % (2 * math.pi), abs=1e-5)  # k GLOBAL
            assert first[3] - first[2] == pytest.approx(math.radians(350), abs=2e-5)


def _assert_route_header(text: str, plan, predicted: int) -> None:
    assert text.isascii() and check_parens(text) == 0
    assert to_ascii(LAB_ROUTE) in text
    assert "DXF" not in text.upper()
    assert "[ASSUMED] estimate" in text
    # 2026-12-11 (1.9): the header and the run sheet give the provenance lines with the arc diameter and the bead width named
    for ln in plan.profile.provenance_lines(named=True):
        assert to_ascii(ln) in text
    assert header_predicted_features(text) == predicted
    assert "(geometry only)" in text


def test_headers_pad_wavy_band(prof, tmp_path):
    pad = pad_2d(4, 8, prof)
    r = emit_lisp(pad, tmp_path)
    _assert_route_header(r.text, pad, pad.predicted_features())
    assert to_ascii(CAL_BOX_LINE) in r.text and pad.predicted_features(include_cal_box=True) == 17

    wavy = wavy_wall(4, 20, prof)
    r = emit_lisp(wavy, tmp_path)
    _assert_route_header(r.text, wavy, 460)
    assert to_ascii(CAL_BOX_LINE) in r.text

    grid = pillar_grid(prof, layers=200, cell_gap_mm=0.5, rows=4, col_angles_deg=[90, 80, 70, 60, 50], name="G")
    bands = make_bands(grid, n_bands=4)
    be = emit_bands(grid, tmp_path, bands)
    for b, res in zip(bands, be):
        _assert_route_header(res.text, grid, grid.predicted_features(b.k_start, b.k_end))
        assert to_ascii(NO_CAL_BOX_LINE) in res.text and to_ascii(CAL_BOX_LINE) not in res.text
        assert to_ascii(Z_RAISE_DATUM) in res.text
    # critical angle given vs defaulted is labelled
    assert "[ASSUMED: default, not user-supplied]" in be[0].text    # prof sets only layer_height_um
    p2 = ProcessProfile.from_nozzle(300, layer_height_um=2.0, critical_angle_deg=40, arc_diameter_um=30)
    r2 = emit_lisp(pad_2d(4, 8, p2), tmp_path / "p2")
    assert "[ASSUMED: default, not user-supplied]" not in r2.text
    assert "user-supplied values: layer_height_um, critical_angle_deg, droplet_um" in r2.text


def test_to_ascii_keeps_lsp_plain():
    assert to_ascii("0.2156 mm² below 40°") == "0.2156 mm2 below 40 deg"
    assert to_ascii(LAB_ROUTE) == "AutoCAD -> APPLOAD -> type the command -> VMTools extension -> .prg"
    assert to_ascii("Café µm ≤ 1 %") == "Cafe um <= 1 %"
    assert to_ascii("∑").isascii()


# --------------------------------------------------------------------------- #
# v0.2 fix round (2026-10-23, after the blind test): B2 the header states the ArcR the file
# DRAWS; B3 drops / holes / "(ours)" labels / checks; B6 one band file per new drawing.
# Plans are hand-built test fixtures (mm); a strut column with ArcR 30 µm stands in for a
# sliced Ø60 µm strut (decision (a): ArcR = D/2 clamped to [droplet/2, 3·droplet/2]).
# --------------------------------------------------------------------------- #
from ajslice.lisp.emit import ARC_R_RULE_NAMED, NEW_DRAWING_LINE, NEW_DRAWING_LINE_NO_COPY, drawn_arc_radii
from ajslice.model import BuildPlan, Column, SliceLayer


def _strut_plan(p, n=20, r=0.03, dropped=0):
    col = Column(id="P000", centers=[(k, k * 0.0011547, 0.0) for k in range(n)], radius_mm=r, layer_name="PILLAR_P000")
    plan = BuildPlan(name="Strut", profile=p, columns=[col], cal_box_mm=None, source_stl="SYNTH_strut.stl")
    plan.layers = [SliceLayer(k=k, z_mm=(k + 0.5) * 0.002, dropped_subtrace=dropped) for k in range(n)]
    return plan


def _arc_lines(text):
    return [ln for ln in text.splitlines() if ln.startswith(";") and "ArcR " in ln]


def test_header_states_the_drawn_arc_radius(tmp_path):
    p = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    plan = _strut_plan(p)
    r = emit_lisp(plan, tmp_path)
    assert {a["r"] for a in parse_arcs(r.text)} == {0.03}
    lines = _arc_lines(r.text)
    assert len(lines) == 1 and lines[0].split("ArcR ")[1].startswith("0.0300 mm drawn")
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it (the header's rule line)
    assert to_ascii(ARC_R_RULE_NAMED) in lines[0] and "[0.0150, 0.0450] mm" in lines[0]
    # band with a taper: drawn = 30 µm × 21/30
    bands = make_bands(plan, n_bands=2, droplets_um=[30, 21])
    be = emit_bands(plan, tmp_path / "b", bands)
    assert {a["r"] for a in parse_arcs(be[1].text)} == {0.021}
    l2 = _arc_lines(be[1].text)
    assert len(l2) == 1 and l2[0].split("ArcR ")[1].startswith("0.0210 mm") and "21/30 = 0.700" in l2[0]
    # mixed parametric radii → min-max; a paths-only file → n/a
    g = pillar_grid(p, layers=5, cell_gap_mm=0.5, rows=1, col_angles_deg=[90, 90], col_radius_mm=[0.0075, 0.015],
                    name="Mix")
    assert drawn_arc_radii(g) == (0.0075, 0.015)
    assert "ArcR 0.0075-0.0150 mm drawn" in emit_lisp(g, tmp_path / "g").text
    assert "ArcR n/a" in emit_lisp(pad_2d(1, 1, p), tmp_path / "p").text


def test_header_labels_ours_and_records_drops_and_checks(tmp_path):
    p = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=70.0)
    plan = _strut_plan(p, dropped=1)                                    # 60° strut checked at crit 70 → ANGLE FAIL
    from ajslice.rules.constraints import run_all_checks
    run_all_checks(plan)
    rep = {"subtrace_area_fraction": 0.25, "closed_subtrace_holes": 3}
    t = emit_lisp(plan, tmp_path, slice_report=rep).text
    assert "(geometry only) (ours)" in t and header_predicted_features(t) == 20
    flat = re.sub(r"\n;\s+", " ", t)
    assert "SLICE REPORT (ours" in t and "20 contour(s) narrower than the 30 um min trace were DROPPED" in flat
    assert "25.0% of the sliced contour area" in flat and "3 hole(s) narrower than the 30 um min trace" in flat
    assert "CHECKS (ours" in t and "FAIL 19 (ANGLE 19)" in t and "1 column(s) below the 70 deg critical" in flat
    assert "min layer-to-layer overlap" in t
    assert "min trace 30 um (preset - see PROVENANCE)" in t
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it
    assert "pillar max diam 120 um (= 4 x arc diameter, default [ASSUMED]" in t
    # without a slice report the drop count still comes from the layers
    t2 = emit_lisp(plan, tmp_path / "n").text
    assert "were DROPPED" in re.sub(r"\n;\s+", " ", t2) and "hole(s)" not in t2


def test_band_headers_say_new_drawing_without_touching_the_checklist(tmp_path):
    p = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    plan = _strut_plan(p)
    be = emit_bands(plan, tmp_path, make_bands(plan, n_bands=2))
    for r in be:
        flat = re.sub(r"\n;\s+", " ", r.text)
        assert to_ascii(NEW_DRAWING_LINE_NO_COPY) in flat                 # passes = 1: no copy pass
        assert to_ascii(format_band_checklist("Strut", 2)) in flat       # the confirmed sentence, unchanged
        assert "schedule (ours)" in flat
    pad = pad_2d(1, 3, p, rotate_deg=0)                 # v1.1: copy passes = the unrotated pad
    bp = emit_bands(pad, tmp_path / "pad", make_bands(pad, n_bands=1))
    assert to_ascii(NEW_DRAWING_LINE) in re.sub(r"\n;\s+", " ", bp[0].text)
    whole = emit_lisp(pad, tmp_path / "w").text
    assert "NEW DRAWING: Load this file into a NEW, empty drawing" in whole   # copy passes in a whole file too
    assert "NEW DRAWING" not in emit_lisp(_strut_plan(p), tmp_path / "s").text  # 1 pass, no band: nothing to say
