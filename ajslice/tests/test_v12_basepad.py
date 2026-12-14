"""v1.2 (Mike 2026-11-05, item 6): a circular 4-layer 2D pad under every parametric study (wavy, grid; lattices
already have one). Function tests on tiny synthetic plans."""
import math

import pytest

from ajslice.generators import add_base_pad, pillar_grid, wavy_wall
from ajslice.model import ProcessProfile
from ajslice.preview.coverage import layer_coverage


@pytest.fixture(scope="module")
def prof():
    return ProcessProfile.from_nozzle("300-LFP")


def _pad_ks(plan):
    return sorted({pf.k for pf in plan.paths if pf.id.startswith("PAD_")})


def test_wavy_pad_is_below_and_covers(prof):
    w = wavy_wall(1.0, None, prof, y_spacing_mm=0.175, x_step_mm=0.1, layers=6)
    n_design = w.n_layers * max(1, w.passes)
    info = add_base_pad(w, prof)
    assert info["layers"] == 4
    assert _pad_ks(w) == [0, 1, 2, 3]
    assert min(pf.k for pf in w.paths if not pf.id.startswith("PAD_")) == 4
    assert w.passes == 1 and w.n_layers == n_design + 4
    for k in range(4):
        assert layer_coverage(w, k).coverage >= 0.95


def test_pad_circle_encloses_the_design_with_one_line_margin(prof):
    g = pillar_grid(prof, 30, 0.4, 2, col_angles_deg=[90, 70])
    pts = [(x, y) for c in g.columns for _k, x, y in c.centers]
    info = add_base_pad(g, prof, layers=4)
    cx, cy = info["center_mm"]
    R = info["diameter_um"] / 2000.0
    r_col = g.columns[0].radius_mm
    assert max(math.hypot(x - cx, y - cy) for x, y in pts) + r_col <= R - prof.line_width_mm + 1e-3   # within 1 µm (polygonal circles)
    assert min(k for c in g.columns for k, _x, _y in c.centers) == 4


def test_layers_bounds(prof):
    g = pillar_grid(prof, 5, 0.4, 1, col_angles_deg=[90])
    with pytest.raises(ValueError):
        add_base_pad(g, prof, layers=0)


def test_cli_without_flag_has_no_pad(tmp_path):
    from ajslice.cli import main
    rc = main(["gen", "wavy", "--dia", "1", "--layers", "3", "--out", str(tmp_path / "a")])
    assert rc == 0
    lsp = next((tmp_path / "a").glob("*.lsp")).read_text()
    assert "base pad" not in lsp


def test_cli_with_flag_writes_the_pad(tmp_path):
    from ajslice.cli import main
    rc = main(["gen", "grid", "--angles", "90", "--rows", "1", "--layers", "10", "--base-pad", "--out",
               str(tmp_path / "b")])
    assert rc == 0
    lsp = next((tmp_path / "b").glob("*.lsp")).read_text()
    assert "base pad" in lsp and "4 layer(s)" in lsp
