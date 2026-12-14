"""
v1.2, item A1 — lattice cells bottom to top (docs/PLAN_v1.2.md §4, docs/RESEARCH_v1.2.md §2 / §6).

The geometry comes from bottom to top: the struts converge to a node, then fan outward in the second half of each
unit cell; the first preloaded lattice (the x-truss) is replaced
by the node cell. Function tests on tiny SYNTHETIC lattices (seconds each), one measurable property each.

Presets: `300` = the values (droplet 30 µm, layer 2 µm, critical 40°); `300-LFP` = 55° [ASSUMED].
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest

from ajslice import lattice as L
from ajslice.model import ProcessProfile, Severity


@pytest.fixture(scope="module")
def p40():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                      # 55° [ASSUMED]


def _build(kind, cell, shape, prof, *, a_um=200.0, n=2, nz=2, angle=None):
    ang, step, _ = L.strut_angle(prof, angle)
    g = L._Grid(shape, a_um / 1000.0, n, n)
    res = L._build_struts(kind, cell, g, k_base=0, nz=nz, height_layers=None, step=step, dz=prof.layer_height_mm,
                          r_strut=prof.droplet_mm / 2, r_pillar=prof.droplet_mm / 2, node="plain",
                          dz_um=float(prof.layer_height_um))
    return g, res, ang, step


def _struts(res):
    return [c for c in res["cols"] if c.role == "strut"]


def _bounds(res):
    b = [0]
    for m in res["tiers"]:
        b.append(b[-1] + m)
    return b


# --------------------------------------------------------------------------- #
# node: corners → node at half height → corners
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_name", ["p40", "lfp"])
@pytest.mark.parametrize("kind", ["pillar_strut", "truss"])
@pytest.mark.parametrize("shape", ["square", "hex"])
@pytest.mark.parametrize("angle", [None, 60.0])
def test_node_struts_rise_to_the_node_at_half_height_then_fan_out(request, prof_name, kind, shape, angle):
    prof = request.getfixturevalue(prof_name)
    g, res, ang, step = _build(kind, "node", shape, prof, angle=angle)
    dz = prof.layer_height_mm
    b = _bounds(res)
    struts = _struts(res)
    assert struts
    for c in struts:
        (ax, ay, ka), (bx, by, kb) = c.ends
        assert kb > ka                                                  # bottom to top
        ks = sorted(c.pts)
        assert ks == list(range(ks[0], ks[-1] + 1)) and ks[0] == ka + 1  # one drop per layer, rising
        # the drops walk monotonically from end A to end B (distance to A never falls)
        dists = [math.hypot(c.pts[k][0] - ax, c.pts[k][1] - ay) for k in ks]
        assert all(d1 >= d0 - 1e-12 for d0, d1 in zip(dists, dists[1:]))
        span = math.hypot(bx - ax, by - ay)
        built = math.degrees(math.atan2((kb - ka) * dz, span))
        assert built >= ang - 1e-9 and built >= prof.critical_angle_deg - 1e-9
    for t in range(len(res["tiers"])):
        k0, k1 = b[t], b[t + 1]
        km = k0 + res["tiers"][t] // 2
        assert res["tiers"][t] % 2 == 0 and km - k0 == k1 - km           # the node at exactly half the tier
        for ci, (ids, ctr) in enumerate(g.cells):
            mine = [c for c in struts if c.id.startswith(f"S{t}C{ci:04d}_")]
            assert len(mine) == 2 * len(ids)                            # 2 × corners struts per cell
            low = [c for c in mine if c.id.endswith("u")]
            up = [c for c in mine if c.id.endswith("d")]
            assert len(low) == len(up) == len(ids)
            for c in low:                                               # lower struts: a corner at k0 → the node
                (ax, ay, ka), (bx, by, kb) = c.ends
                assert ka == k0 and kb == km and (bx, by) == pytest.approx(ctr)
            for c in up:                                                # upper struts: the node → a corner at k1
                (ax, ay, ka), (bx, by, kb) = c.ends
                assert ka == km and kb == k1 and (ax, ay) == pytest.approx(ctr)
        nodes = [c for c in res["cols"] if c.role == "node" and km in c.pts]
        assert len([c for c in nodes if any(c.pts[km] == pytest.approx(ctr) for _, ctr in g.cells)]) == len(g.cells)
    if kind == "pillar_strut":                                          # the vertical corner pillars are kept
        posts = [c for c in res["cols"] if c.role == "pillar"]
        assert len(posts) == len(g.pts) and all(len(c.pts) == b[-1] + 1 for c in posts)


# --------------------------------------------------------------------------- #
# diamond: ⟨111⟩ members, 4 per node, stretched to ≥ θc
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_name,s_min", [("p40", 1.187), ("lfp", 2.020)])
def test_diamond_members_along_111_four_per_node_and_stretched_to_theta_c(request, prof_name, s_min):
    prof = request.getfixturevalue(prof_name)
    a = 0.2
    g, res, ang, step = _build("truss", "diamond", "square", prof, a_um=a * 1000.0, n=3, nz=2)
    dz = prof.layer_height_mm
    struts = _struts(res)
    per_node: dict = {}
    for c in struts:
        (ax, ay, ka), (bx, by, kb) = c.ends
        assert abs(abs(bx - ax) - a / 4) < 1e-9 and abs(abs(by - ay) - a / 4) < 1e-9     # ⟨111⟩ projected
        assert math.degrees(math.atan2((kb - ka) * dz, math.hypot(bx - ax, by - ay))) >= prof.critical_angle_deg - 1e-9
        for end in c.ends:
            key = (round(end[0] * 1e7), round(end[1] * 1e7), end[2])
            per_node[key] = per_node.get(key, 0) + 1
    assert max(per_node.values()) == 4                                  # 2 up + 2 down
    interior = [v for (x, y, k), v in per_node.items()
                if 0 < k < _bounds(res)[-1] and abs(x) < 1e7 * (1.5 * a - a / 4 - 1e-9)
                and abs(y) < 1e7 * (1.5 * a - a / 4 - 1e-9)]
    assert interior and all(v == 4 for v in interior)
    # the z stretch of a cubic cell: h / a ≥ tan θc / tan 35.26° (1.187 at 40°, 2.020 at 55°; ours)
    h = res["tiers"][0] * dz
    assert h / a >= s_min - 1e-3
    assert h / a == pytest.approx(math.tan(math.radians(prof.critical_angle_deg)) / math.tan(math.atan(1 / math.sqrt(2))),
                                  abs=4 * dz / a + 1e-3)
    # nothing starts in mid-air: every node above the bottom has a strut from below
    ups = {(round(c.ends[1][0] * 1e7), round(c.ends[1][1] * 1e7), c.ends[1][2]) for c in struts}
    for c in res["cols"]:
        if c.role == "node":
            (k, (x, y)), = c.pts.items()
            assert k == 0 or (round(x * 1e7), round(y * 1e7), k) in ups


def test_diamond_needs_a_square_grid(p40):
    with pytest.raises(ValueError, match="square grid"):
        L.lattice("truss", p40, cell_um=200, nx=2, ny=2, cell="diamond", cell_shape="hex")
    with pytest.raises(ValueError, match="square grid"):
        L.lattice_limits("truss", p40, cell_um=200, cell="diamond", cell_shape="hex")


# --------------------------------------------------------------------------- #
# 3 × 3 × 2 of each new / kept cell: 0 FAIL at both presets
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_name", ["p40", "lfp"])
@pytest.mark.parametrize("kind,cell,shape", [("pillar_strut", "node", "hex"), ("truss", "node", "square"),
                                             ("truss", "diamond", "square"), ("pillar_strut", "x", "hex")])
def test_3x3x2_lattices_check_0_fail(request, prof_name, kind, cell, shape):
    prof = request.getfixturevalue(prof_name)
    plan = L.lattice(kind, prof, cell_um=200, nx=3, ny=3, nz=2, cell=cell, cell_shape=shape)
    flags = L.check_lattice(plan)
    assert not [f for f in flags if f.severity == Severity.FAIL]
    assert plan.lattice_support["layers_checked"] >= 1
    lo, hi = plan.lattice_info["strut_angle_built_deg"]
    assert lo >= prof.critical_angle_deg - 1e-6
    assert plan.lattice_info["cell"] == cell and f"_{cell.upper()}_" in plan.name


# --------------------------------------------------------------------------- #
# lattice_limits: the cell height from θc
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_name", ["p40", "lfp"])
@pytest.mark.parametrize("kind,cell,shape,factor,levels", [
    ("pillar_strut", "node", "square", math.sqrt(2.0), 2), ("pillar_strut", "node", "hex", 2 / math.sqrt(3.0), 2),
    ("truss", "node", "square", math.sqrt(2.0), 2), ("truss", "node", "hex", 2 / math.sqrt(3.0), 2),
    ("truss", "diamond", "square", math.sqrt(2.0), 4), ("pillar_strut", "x", "hex", 1.0, 1),
    ("pillar_strut", "x", "square", 1.0, 1)])
@pytest.mark.parametrize("cell_um", [200.0, 437.0])
def test_minimum_cell_height_matches_the_formula(request, prof_name, kind, cell, shape, factor, levels, cell_um):
    """h ≥ factor · tan θ · a, rounded up to whole layers per strut level: within one layer per level."""
    prof = request.getfixturevalue(prof_name)
    lim = L.lattice_limits(kind, prof, cell_um=cell_um, cell=cell, cell_shape=shape)
    h_formula = factor * math.tan(math.radians(prof.critical_angle_deg)) * cell_um
    dz = float(prof.layer_height_um)
    assert lim["cell_height_um"] == lim["tier_height_um"] == lim["tier_layers"] * dz
    assert lim["cell_height_min_um"] == pytest.approx(h_formula, rel=1e-9)
    assert h_formula - 1e-6 <= lim["cell_height_um"] < h_formula + levels * dz      # one layer per strut level
    assert lim["cell_height_um"] / levels - h_formula / levels < dz                 # each level within one layer
    assert lim["strut_levels"] == levels
    # the generator builds exactly that tier
    plan_tiers = L._build_struts(kind, cell, L._Grid(shape, cell_um / 1000.0, 1, 1), k_base=0, nz=1,
                                 height_layers=None, step=lim["step_per_layer_um"] / 1000.0,
                                 dz=prof.layer_height_mm, r_strut=0.015, r_pillar=0.015, node="plain",
                                 dz_um=dz)["tiers"]
    assert plan_tiers == [lim["tier_layers"]]


# --------------------------------------------------------------------------- #
# lattice_params: node first, bcc still accepted
# --------------------------------------------------------------------------- #
def test_node_is_the_first_cell_type_and_bcc_is_still_accepted(p40):
    for kind in ("pillar_strut", "truss"):
        ps = {p["name"]: p for p in L.lattice_params(kind)}
        assert ps["cell"]["choices"][0] == "node" and ps["cell"]["default"] == "node"
        assert L.CELL_TYPES[kind][0] == "node"
        assert "node" in ps["cell"]["help"] and ps["cell"]["help"].count(".") <= 1     # one short sentence
    assert "diamond" in L.CELL_TYPES["truss"]
    old = L.lattice("truss", p40, cell_um=200, nx=2, ny=2, cell="bcc", cell_shape="square")
    new = L.lattice("truss", p40, cell_um=200, nx=2, ny=2, cell="node", cell_shape="square")
    assert [c.centers for c in old.columns] == [c.centers for c in new.columns]
    assert old.lattice_info["cell"] == "node" and old.lattice_info["cell_asked"] == "bcc"
    assert L.canonical_cell("truss", "bcc") == "node" and L.canonical_cell("pillar_strut", None) == "node"
    with pytest.raises(ValueError):
        L.canonical_cell("pillar_strut", "bcc")                          # the alias is the truss's own


def test_card_shows_the_cell_height_hint(p40):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])                   # noqa: F841
    from ajslice.gui import lattice_page as LP
    page = LP.LatticePage()
    page.set_family("truss")
    page.set_profile(p40)
    from PySide6.QtWidgets import QLabel
    lim = LP.lattice_limits("truss", p40, page.values())
    assert page.values()["cell"] == "node"
    text = " ".join(w.text() for w in page.hints.findChildren(QLabel))  # the KeyValueList's labels
    assert "Cell height" in text and f"{lim['cell_height_um']:,.0f} µm" in text
    assert LP.CHOICE_TEXT["node"] == "Node"
    page.deleteLater()
