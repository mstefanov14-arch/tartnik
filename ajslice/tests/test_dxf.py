"""emit_dxf mirrors emit_lisp: same entities, same order, same flags/bulges."""
from __future__ import annotations

import math

import pytest

from ajslice.generators import pad_2d, pillar_grid, wavy_wall
from ajslice.lisp import count_entities, dxf_entities, dxf_entity_counts, emit_dxf, emit_lisp, make_bands
from ajslice.model import ProcessProfile

from .test_emit_golden import parse_arcs, parse_polylines


@pytest.fixture
def prof() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300, layer_height_um=2.0)


def _geometry_lsp_counts(text: str) -> tuple[int, int]:
    """(arcs, polylines) per pass, excluding the CALIB_BOX square."""
    c = count_entities(text)
    return c["Arc"], c["LWPOLYLINE"] - (1 if '"CALIB_BOX" ""' in text else 0)


def test_pad_counts_and_flags(prof, tmp_path):
    plan = pad_2d(4, 8, prof, rotate_deg=0)        # v1.1 A5: one layer + 7 copy passes
    lsp = emit_lisp(plan, tmp_path)
    dxf = emit_dxf(plan, tmp_path)
    assert dxf.name == "Pad_2D_4mm_x8.dxf"
    c = dxf_entity_counts(dxf)
    arcs, polys = _geometry_lsp_counts(lsp.text)
    assert c["ARC"] == arcs * 8 == 0
    assert c["LWPOLYLINE"] == polys * 8 + 1                 # ×passes + one cal box
    assert c["geometry_features"] == lsp.predicted_features == 16
    assert c["closed_polylines"] == 8 + 1                   # 8 outline copies + cal box
    assert c["TEXT"] == 2 and c["layers"]["CALIB_BOX"] == 1 and c["layers"]["LABEL"] == 2
    ents = dxf_entities(dxf)
    assert ents[0]["layer"] == "CALIB_BOX" and ents[0]["closed"]
    assert ents[1]["layer"] == "OUTLINE" and ents[1]["closed"] and ents[1]["points"][0][2] == 1.0
    assert ents[2]["layer"] == "FILL" and not ents[2]["closed"]
    assert len(ents[2]["points"]) == len(plan.paths[1].vertices)
    assert ents[2]["points"][0][2] == pytest.approx(math.tan(math.radians(3) / 4), abs=1e-6)
    # passes: block repeats exactly
    assert ents[3:5] == ents[1:3] and ents[-2:] == ents[1:3]


def test_rotated_pad_draws_each_layer(prof, tmp_path):
    """v1.1 A5 (Mike: "rotate the arc each layer due to the shutter of the nozzle"): the default pad draws its 8
    layers one by one (no copy pass), each layer's outline start turned by the rotation step."""
    plan = pad_2d(4, 8, prof)
    lsp = emit_lisp(plan, tmp_path)
    dxf = emit_dxf(plan, tmp_path)
    c = dxf_entity_counts(dxf)
    arcs, polys = _geometry_lsp_counts(lsp.text)
    assert arcs == 0 and polys == 16                        # 8 layers x (outline + spiral), drawn
    assert c["LWPOLYLINE"] == polys + 1                     # no copy pass + one cal box
    assert c["geometry_features"] == lsp.predicted_features == 16
    assert c["closed_polylines"] == 8 + 1                   # 8 outlines + cal box
    outl = [e for e in dxf_entities(dxf) if e["layer"] == "OUTLINE"]
    assert len(outl) == 8
    starts = [math.degrees(math.atan2(e["points"][0][1], e["points"][0][0])) for e in outl]
    steps = {round((b - a) % 360.0, 1) for a, b in zip(starts, starts[1:])}
    assert len(steps) == 1 and 0.0 not in steps             # one constant, non-zero turn per layer


def test_wavy_order_and_bulges(prof, tmp_path):
    plan = wavy_wall(4, 20, prof)
    lsp = emit_lisp(plan, tmp_path)
    dxf = emit_dxf(plan, tmp_path)
    c = dxf_entity_counts(dxf)
    arcs, polys = _geometry_lsp_counts(lsp.text)
    assert (arcs, polys) == (0, 23)
    assert c["LWPOLYLINE"] == 23 * 20 + 1 and c["geometry_features"] == 460 == lsp.predicted_features
    assert c["polylines_with_bulge"] == 460                  # every row + every outline copy
    assert c["closed_polylines"] == 20 + 1
    lsp_polys = parse_polylines(lsp.text)
    dxf_polys = [e for e in dxf_entities(dxf) if e["type"] == "LWPOLYLINE"]
    first_pass = dxf_polys[:len(lsp_polys)]
    for a, b in zip(lsp_polys, first_pass):                  # identical order, flags, vertices, bulges
        assert a["layer"] == b["layer"] and a["closed"] == b["closed"]
        assert len(a["points"]) == len(b["points"])
        for (x1, y1, b1), (x2, y2, b2) in zip(a["points"], b["points"]):
            assert (x1, y1, b1) == pytest.approx((x2, y2, b2), abs=1e-5)
    row = [e for e in first_pass if e["layer"] == "PATH"][11]
    assert [p[2] for p in row["points"]][:4] == [1.0, -1.0, 1.0, -1.0]


def test_pillar_band_arcs_match_lsp_order(prof, tmp_path):
    plan = pillar_grid(prof, 200, 0.5, 4, col_angles_deg=[90, 80, 70, 60, 50], name="CS")
    bands = make_bands(plan, n_bands=4, droplets_um=[30, 27, 24, 21])
    b2 = bands[1]
    lsp = emit_lisp(plan, tmp_path, name="CS_B2", band=b2)
    dxf = emit_dxf(plan, tmp_path, name="CS_B2", band=b2)
    c = dxf_entity_counts(dxf)
    assert c["ARC"] == count_entities(lsp.text)["Arc"] == 1000
    assert c["LWPOLYLINE"] == 0 and c["TEXT"] == 2            # grids have no cal box
    assert c["layers"]["PILLAR_C4"] == 200
    la = parse_arcs(lsp.text)
    da = [e for e in dxf_entities(dxf) if e["type"] == "ARC"]
    assert len(la) == len(da)

    def circ_diff_deg(a_deg: float, b_deg: float) -> float:
        return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)

    for a, d in zip(la, da):
        assert a["layer"] == d["layer"]
        assert (a["x"], a["y"]) == pytest.approx(d["center"], abs=1e-5)
        assert a["r"] == pytest.approx(d["radius"]) == pytest.approx(0.0135)
        assert circ_diff_deg(math.degrees(a["a0"]), d["start"]) < 1e-3
        assert circ_diff_deg(math.degrees(a["a1"]), d["end"]) < 1e-3
        assert (d["end"] - d["start"]) % 360 == pytest.approx(350.0, abs=1e-3)
    assert da[0]["start"] == pytest.approx((50 * 90) % 360)   # k GLOBAL: band 2 starts at k=50 → 180°
    assert da[5 * 4]["start"] == pytest.approx((51 * 90) % 360)   # next layer +90°


def test_bad_name_rejected(prof, tmp_path):
    with pytest.raises(ValueError):
        emit_dxf(pad_2d(4, 8, prof), tmp_path, name="2bad name")


def test_dxf_labels_shared_with_lsp_and_optional(prof, tmp_path):
    """The archive DXF carries the same two LABEL strings as the .lsp (one definition), and the
    .lsp never refers to DXF (it is not part of the lab route)."""
    import ezdxf

    from ajslice.lisp.emit import label_lines
    plan = pillar_grid(prof, 40, 0.5, 2, col_angles_deg=[90, 60], name="LB")
    bands = make_bands(plan, n_bands=2, droplets_um=[30, 27])
    for b in bands:
        lsp = emit_lisp(plan, tmp_path, name=f"LB_{b.label}", band=b, n_bands=2)
        dxf = emit_dxf(plan, tmp_path, name=f"LB_{b.label}", band=b)
        texts = [e.dxf.text for e in ezdxf.readfile(str(dxf)).modelspace() if e.dxftype() == "TEXT"]
        want = label_lines(plan, f"LB_{b.label}", b, lsp.predicted_features)
        assert texts == want
        for s in want:
            assert f'(cons 1 "{s}")' in lsp.text
        assert "DXF" not in lsp.text.upper()
