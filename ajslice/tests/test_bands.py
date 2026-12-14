"""Band splitting: equal splits, remainder handling, feature budgets, validation."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import pytest

from ajslice.generators import pad_2d, pillar_grid
from ajslice.lisp import emit_bands, make_bands, run_sheet, split_by_feature_budget, validate_bands
from ajslice.lisp.bands import BandEmit
from ajslice.model import ProcessProfile


@pytest.fixture
def prof() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, layer_height_um=2.0, scan_speed_mm_s=0.25)


@pytest.fixture
def grid(prof):
    # 2 cols × 2 rows = 4 pillars → 4 features per layer
    return pillar_grid(prof, layers=203, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 70], name="G")


def _contiguous(bands, n_layers):
    assert bands[0].k_start == 0 and bands[-1].k_end == n_layers
    assert all(a.k_end == b.k_start for a, b in zip(bands, bands[1:]))
    assert [b.index for b in bands] == list(range(1, len(bands) + 1))


def test_make_bands_equal_split_last_takes_remainder(grid, prof):
    bands = make_bands(grid, n_bands=4)
    _contiguous(bands, 203)
    assert [(b.k_start, b.k_end) for b in bands] == [(0, 50), (50, 100), (100, 150), (150, 203)]
    assert [b.z_raise_um for b in bands] == [0, 100, 200, 300]
    assert all(b.arc_diameter_um == prof.arc_diameter_um and b.scan_speed_mm_s == prof.scan_speed_mm_s for b in bands)
    assert validate_bands(grid, bands) == []


def test_make_bands_layers_per_band(grid):
    bands = make_bands(grid, layers_per_band=100)
    _contiguous(bands, 203)
    assert [(b.k_start, b.k_end) for b in bands] == [(0, 100), (100, 200), (200, 203)]


def test_make_bands_lists_scalars_and_flags(grid):
    bands = make_bands(grid, n_bands=3, speeds=[0.1, 0.2, 0.3], droplets_um=24, z_raise=False, notes=["a", "b", "c"])
    assert [b.scan_speed_mm_s for b in bands] == [0.1, 0.2, 0.3]
    assert {b.arc_diameter_um for b in bands} == {24.0}
    assert {b.z_raise_um for b in bands} == {0.0}
    assert [b.note for b in bands] == ["a", "b", "c"]


def test_make_bands_validation(grid):
    with pytest.raises(ValueError):
        make_bands(grid)                                   # neither
    with pytest.raises(ValueError):
        make_bands(grid, n_bands=2, layers_per_band=10)    # both
    with pytest.raises(ValueError):
        make_bands(grid, n_bands=3, speeds=[0.1, 0.2])     # wrong length
    with pytest.raises(ValueError):
        make_bands(grid, n_bands=3, droplets_um=[30, 0, 30])
    with pytest.raises(ValueError):
        make_bands(grid, n_bands=0)
    with pytest.raises(ValueError):
        make_bands(pad_2d(4, 8, grid.profile, rotate_deg=0), n_bands=2)  # single-layer plan cannot be split in 2
    # v1.1 A5: a rotated pad draws its 8 layers one by one, so it CAN be split
    assert len(make_bands(pad_2d(4, 8, grid.profile), n_bands=2)) == 2


def test_split_by_feature_budget_respects_budget(grid):
    budget = 90                       # 4 features/layer → 22 layers per band (88)
    bands = split_by_feature_budget(grid, budget)
    _contiguous(bands, 203)
    for b in bands:
        assert grid.predicted_features(b.k_start, b.k_end) <= budget
    # greedy: every band but the last is as full as it can be
    for b in bands[:-1]:
        assert grid.predicted_features(b.k_start, b.k_end + 1) > budget
    assert all(b.k_end - b.k_start == 22 for b in bands[:-1])
    assert sum(grid.predicted_features(b.k_start, b.k_end) for b in bands) == grid.predicted_features()
    assert [b.z_raise_um for b in bands][:3] == [0, 44, 88]


def test_split_by_feature_budget_large_budget_is_one_band(grid):
    bands = split_by_feature_budget(grid, 10 ** 6)
    assert len(bands) == 1 and (bands[0].k_start, bands[0].k_end) == (0, 203)


def test_split_by_feature_budget_too_small_keeps_single_layer_bands(grid, caplog):
    bands = split_by_feature_budget(grid, 1)        # a layer alone is 4 features
    _contiguous(bands, 203)
    assert len(bands) == 203 and all(b.k_end - b.k_start == 1 for b in bands)
    with pytest.raises(ValueError):
        split_by_feature_budget(grid, 0)


def test_emit_bands_files_and_runsheet(grid, tmp_path):
    bands = make_bands(grid, n_bands=2, speeds=[0.15, 0.2], droplets_um=[30, 27])
    be = emit_bands(grid, tmp_path, bands, name="GT")
    assert isinstance(be, BandEmit) and len(be) == 2
    assert [p.name for p in be.paths] == ["GT_B1.lsp", "GT_B2.lsp"]
    assert be.runsheet_path == tmp_path / "GT_runsheet.md" and be.runsheet_path.exists()
    assert be.predicted_features == grid.predicted_features() == 203 * 4
    assert be[1].k_start == 101 and be[1].predicted_features == 102 * 4
    txt = be.runsheet
    assert "RAISE" in txt and "ORIGIN PRESERVED" in txt
    assert "| 2 | GT_B2.lsp | 101–202 |" in txt
    assert "APPLOAD `GT_B2.lsp` → type `GT_B2`" in txt
    assert "set scan speed 0.2 mm/s" in txt and "+202 µm" in txt
    # run_sheet is a pure function of (plan, bands, results)
    assert run_sheet(grid, bands, be.results, name="GT") == txt


def test_validate_bands_reports_gaps(grid):
    bands = make_bands(grid, n_bands=2)
    bands[1].k_start += 1
    probs = validate_bands(grid, bands)
    assert any("gap/overlap" in p for p in probs)
    assert validate_bands(grid, []) == ["no bands"]


# --------------------------------------------------------------------------- #
# v0.2 run sheet: lab route, no other export route, [ASSUMED] layer height,
# provenance lines, CALIB_BOX line, Z-raise datum [VERIFY], ONE checklist constant.
# --------------------------------------------------------------------------- #
from ajslice.lisp.bands import BAND_CHECKLIST, format_band_checklist
from ajslice.lisp.emit import (BAND_CHECKLIST_MARKER, CAL_BOX_LINE, LAB_ROUTE, NO_CAL_BOX_LINE,
                               Z_RAISE_DATUM)


def test_band_checklist_wording_is_the_checkpoint_text():
    # CHECKPOINT1 / brief task 4, verbatim — guards accidental edits of the shared constant.
    assert BAND_CHECKLIST == (
        "B1 → Bn in order; origin 0,0 shared, k global, never re-centre. For each band: APPLOAD "
        "<name>_Bi.lsp → type <name>_Bi → VMTools extension → .prg → confirm feature count = predicted → "
        "set scan speed → raise Z by the run-sheet value (from the band-1 datum) → run.")
    s = format_band_checklist("Sweep", 4)
    assert s.startswith("B1 → B4 in order") and "APPLOAD Sweep_Bi.lsp → type Sweep_Bi" in s
    assert format_band_checklist() == BAND_CHECKLIST


def test_runsheet_route_provenance_markers(grid, tmp_path):
    bands = make_bands(grid, n_bands=3, speeds=[0.15, 0.2, 0.25])
    txt = emit_bands(grid, tmp_path, bands).runsheet
    assert LAB_ROUTE in txt and format_band_checklist("G", 3) in txt and BAND_CHECKLIST_MARKER in txt
    assert "DXF" not in txt.upper()
    assert "[ASSUMED] estimate" in txt
    # 2026-12-11 (1.9): the header and the run sheet give the provenance lines with the arc diameter and the bead width named
    for ln in grid.profile.provenance_lines(named=True):
        assert ln in txt
    assert Z_RAISE_DATUM in txt and NO_CAL_BOX_LINE in txt and CAL_BOX_LINE not in txt
    assert "[ASSUMED: default, not user-supplied]" in txt          # fixture profile has no critical angle
    # per-band steps follow the checklist order: APPLOAD → VMTools → confirm → speed → raise Z → run
    block = txt.split("### Band 2")[1].split("### Band 3")[0]
    order = [block.index(s) for s in ("APPLOAD", "VMTools extension", "confirm feature count",
                                      "set scan speed", "RAISE nozzle Z", "6) run")]
    assert order == sorted(order)
    assert bands[1].k_start == 67 and bands[1].z_raise_um == 67 * 2.0        # 203 // 3 = 67 layers per band
    assert "+134 µm — absolute from the band-1 datum [VERIFY]" in block


def test_runsheet_cal_box_line_when_present(prof, tmp_path):
    plan = pillar_grid(prof, layers=20, cell_gap_mm=0.5, rows=1, col_angles_deg=[90], name="CB")
    plan.cal_box_mm = 10.0
    be = emit_bands(plan, tmp_path, make_bands(plan, n_bands=2))
    # 2026-11-11 (M7: the calibration box prints, but the text does not): the run sheet's count
    # line says the box prints (predicted + 1) instead of CAL_BOX_LINE's "freeze CALIB_BOX before the VMTools run"
    from ajslice.lisp.bands import CAL_BOX_PRINTS_LINE
    assert CAL_BOX_PRINTS_LINE in be.runsheet and CAL_BOX_LINE not in be.runsheet and "--cal-box-kept" in be.runsheet
    assert all("CALIB_BOX" in r.text for r in be)


def test_validate_bands_checks_z_raise_datum(grid):
    bands = make_bands(grid, n_bands=2)
    assert validate_bands(grid, bands) == []
    bands[1].z_raise_um += 2.0                     # incremental / wrong datum
    assert any("Z raise" in p and "k_start" in p for p in validate_bands(grid, bands))
    assert validate_bands(grid, make_bands(grid, n_bands=2, z_raise=False)) == []


# --------------------------------------------------------------------------- #
# v0.2 fix round: the run sheet's ArcR column is the radius each file DRAWS (B2), our numbers are
# labelled "(ours)" with the checks / slice report (B3), and every band gets a NEW drawing (B6).
# --------------------------------------------------------------------------- #
from ajslice.lisp.emit import NEW_DRAWING_LINE, NEW_DRAWING_LINE_NO_COPY
from ajslice.model import BuildPlan, Column, SliceLayer


def _rows(txt):
    return [ln.split("|") for ln in txt.splitlines() if ln.startswith("| ") and ln.split("|")[1].strip().isdigit()]


def test_runsheet_arcr_is_the_drawn_radius(prof, tmp_path):
    col = Column(id="P000", centers=[(k, 0.0, 0.0) for k in range(20)], radius_mm=0.03, layer_name="PILLAR_P000")
    plan = BuildPlan(name="R30", profile=prof, columns=[col], cal_box_mm=None, source_stl="SYNTH.stl")
    plan.layers = [SliceLayer(k=k, z_mm=(k + 0.5) * 0.002, dropped_subtrace=1 if k < 5 else 0) for k in range(20)]
    be = emit_bands(plan, tmp_path, make_bands(plan, n_bands=2, droplets_um=[30, 24]),
                    slice_report={"subtrace_area_fraction": 0.1})
    rows = _rows(be.runsheet)
    assert [r[6].strip() for r in rows] == ["0.0300", "0.0240"]           # 30 µm × 24/30 in band 2
    txt = be.runsheet
    assert "predicted features (ours)" in txt and "RAISE Z µm (ours;" in txt and "(geometry only) (ours)" in txt
    assert "**Checks (ours)**" in txt and "**Slice report (ours):**" in txt
    assert "5 contour(s) narrower than the 30 µm min trace were DROPPED" in txt and "10.0% of the sliced" in txt
    assert f"**New drawing per band file:** {NEW_DRAWING_LINE_NO_COPY}." in txt
    assert txt.count("0) open a NEW, empty drawing for this band file") == 2


def test_runsheet_new_drawing_line_with_copy_passes(prof, tmp_path):
    pad = pad_2d(1, 4, prof, rotate_deg=0)        # v1.1 A5: copy passes only without rotation
    txt = emit_bands(pad, tmp_path, make_bands(pad, n_bands=1)).runsheet
    assert f"**New drawing per band file:** {NEW_DRAWING_LINE}." in txt
    assert [r[6].strip() for r in _rows(txt)] == ["n/a"]                   # a pad draws no pillar Arc
