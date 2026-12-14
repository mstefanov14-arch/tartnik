"""
v1.2, item A3 — the *High surface area build* toggle: metrics, presets, sweep (docs/PLAN_v1.2.md §3,
docs/RESEARCH_v1.2.md §7.3 / §8.3–§8.5). Function tests, hand-computed values (ours) and the computed table's own
numbers (R3 C3, `config/hsa_lookup.json`).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ajslice import hsa
from ajslice.model import ProcessProfile


@pytest.fixture(scope="module")
def p40():
    return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")


def test_the_shipped_table_is_the_computed_one():
    shipped = json.loads(hsa.LOOKUP_PATH.read_text(encoding="utf-8"))
    research = Path(__file__).resolve().parents[2] / "research" / "2026-11-05_v120" / "c3" / "out" / "lookup.json"
    if research.exists():                                  # (the research folder is not in a wheel)
        assert shipped == json.loads(research.read_text(encoding="utf-8"))
    assert {"node_40", "node_55", "diamond_55", "x_55", "pillars", "hex", "square", "wavy"} <= set(shipped)


def test_table_values_interpolated_in_density_and_flagged_outside():
    L = hsa.lookup("node", 0.2, 55.0)                      # the brief's example: node 55° at ρ 0.2
    assert L["tau_z_pore"] == pytest.approx(1.145) and L["Deff_z_pore"] == pytest.approx(0.699)
    assert not L["flags"]
    mid = hsa.lookup("node", 0.15, 55.0)                   # linear in ρ between 0.1 and 0.2
    assert mid["tau_z_pore"] == pytest.approx((1.058 + 1.145) / 2)
    assert hsa.lookup("diamond", 0.2, 47.5)["tau_z_pore"] == pytest.approx((1.138 + 1.082) / 2)   # linear in angle
    out = hsa.lookup("node", 0.05, 55.0)
    assert out["flags"] and "outside the computed table" in out["flags"][0]
    assert out["a_over_d"] > hsa.lookup("node", 0.1, 55.0)["a_over_d"]          # still sensible (ρ^-1/2)
    assert hsa.lookup("bcc", 0.2, 55.0)["tau_z_pore"] == pytest.approx(1.145)   # the old name


def test_formulas_against_hand_values():
    # S_v of walls: t = 60 µm, ρ̄ = 0.54 → x = 1 − √0.46 = 0.3218 → 4 x (1 − x) / t = 14.55 mm⁻¹ (ours)
    assert hsa.sv_walls(60.0, 0.54) == pytest.approx(14.55, abs=0.01)
    # H*(ε 0.4, α 1.5, D₀ 3e-10, 1C) = √(3e-10 · 0.4^1.5 · 3600) = 522.7 µm (ours)
    assert hsa.h_star_um(3e-10 * 0.4 ** 1.5, 1.0) == pytest.approx(522.7, abs=0.5)
    # tier porosity ↔ density with ε_wall 0.27: a 5-point porosity step is a 6.85-point density step (ours)
    assert hsa.porosity_of_density(0.5) == pytest.approx(1 - 0.5 * 0.73)
    assert hsa.density_of_porosity(0.6) - hsa.density_of_porosity(0.65) == pytest.approx(0.05 / 0.73)
    assert hsa.EPS_WALL_DEFAULT == 0.27


def test_metrics_read_the_table_and_walls_use_their_formula(lfp):
    m = hsa.metrics({"cell": "node", "density": 0.2, "height_um": 300.0, "thickness_um": 55.0}, lfp)
    v = m["values"]
    assert v["tau_z"] == pytest.approx(1.145) and v["Deff_ratio"] == pytest.approx(0.699)
    assert v["Sv_mm"] == pytest.approx(0.691 / 0.055, rel=1e-3)          # S_v · d from the table
    assert v["loading_um"] == pytest.approx(60.0)
    w = hsa.metrics({"cell": "hex", "density": 0.2, "height_um": 300.0, "thickness_um": 55.0}, lfp)["values"]
    assert w["tau_z"] == 1.0 and w["Deff_ratio"] == pytest.approx(0.8) and w["Sv_mm"] == pytest.approx(
        hsa.sv_walls(55.0, 0.2))
    # every constant carries its source or [ASSUMED]
    assert all(src for _, src in m["constants"].values())
    assert "[ASSUMED]" in m["constants"]["D0"][1] and "FIB-SEM" in m["constants"]["eps_wall"][1]  # v1.2 (2026-11-05): no dates in app text (was "14:25")


def test_general_preset_has_no_c_rate(lfp):
    m = hsa.metrics({"cell": "diamond", "density": 0.2, "height_um": 300.0}, lfp, preset="general")
    assert not any("H_star" in k or "H_over" in k for k in m["values"])
    assert not any("C-rate" in t or "C/" in t for t in m["labels"].values())
    b = hsa.metrics({"cell": "diamond", "density": 0.2, "height_um": 800.0}, lfp, preset="battery")
    assert {"H_star_um_1C", "H_over_H_star_5C"} <= set(b["values"])
    assert b["values"]["H_over_H_star_5C"] > b["values"]["H_over_H_star_1C"]
    assert "5C" in b["values"]["warn"] and b["notes"]                    # 800 µm is past 0.8 H* at 5C


def test_battery_preset_tiers_fall_with_z_keep_the_mean_and_pass_the_clamp(lfp):
    from ajslice.optimize.infill import clamp_self_supporting
    for mean in (0.2, 0.3, 0.4):
        p = hsa.apply_preset({"density": mean}, "battery", profile=lfp)
        dens = [d for _, d in p["grade"]]
        assert len(dens) == 3 and all(a > b for a, b in zip(dens, dens[1:]))          # falling with z
        assert sum(dens) / 3 == pytest.approx(mean, abs=0.01)                          # the mean within 1 point
        assert list(clamp_self_supporting(dens, 0.002, 0.0014)) == pytest.approx(dens)  # the clamp keeps it
        eps = [hsa.porosity_of_density(d) for d in dens]
        assert eps[0] >= 0.3 - 1e-9
        assert all(0 < b - a <= 0.10 + 1e-9 for a, b in zip(eps, eps[1:]))            # ≤ 10-point steps
        assert eps[1] - eps[0] == pytest.approx(0.05)                                   # ~5-point steps
    assert p["cells"][:3] == ["pillars", "hex", "diamond"] and p["cell"] == "diamond"
    assert p["strut_drops"] == 1 and p["wall_um"] == pytest.approx(lfp.line_width_um)
    r = hsa.apply_preset({"density": 0.3}, "battery", profile=lfp, rescue=True)
    e = [hsa.porosity_of_density(d) for _, d in r["grade"]]
    assert e[1] - e[0] == pytest.approx(0.10) and any("rescue" in n for n in r["notes"])
    g = hsa.apply_preset({"density": 0.3, "cell": "node"}, "general", profile=lfp)
    assert g["grade"] is None and g["cell"] == "node"                                  # no grading unless asked


def test_sweep_one_row_per_value_and_printable_follows_the_self_check(lfp):
    rows = hsa.sweep({"cell": "node"}, "cell_um", [150.0, 250.0], profile=lfp)
    assert len(rows) == 2 and all(r["printable"] for r in rows)
    assert rows[0]["density"] > rows[1]["density"] and rows[0]["Sv_mm"] > rows[1]["Sv_mm"]
    assert {"loading_um", "H_over_H_star", "Sv_mm", "printable"} <= set(rows[0])
    # a height too low for one tier at the strut angle: lattice() refuses it (it would FAIL) → not printable
    bad = hsa.sweep({"cell": "node", "height_um": 20.0}, "cell_um", [250.0], profile=lfp)
    assert len(bad) == 1 and not bad[0]["printable"] and bad[0]["why"]
    walls = hsa.sweep({"cell": "hex", "height_um": 40.0, "thickness_um": 40.0}, "cell_um", [300.0], profile=lfp)
    assert not walls[0]["printable"]                                       # a wall thinner than one line
