"""
Check 6 — overspray clearance / convergence (fact 7): two leaning columns on a collision course are
warned (CONVERGE); diverging ones are not; pillars at 36 µm centre spacing are flagged (CLEARANCE).
Both parametric grids and sliced STLs of my own.
"""
from __future__ import annotations

import trimesh

from . import _bt


def _codes(flags, code, sev):
    return [f for f in flags if f.code == code and f.severity.value == sev]


def _grid_flags(tmp_path, *args, name="BT_g"):
    r = _bt.cli("gen", "grid", *args, "--droplet", 30, "--layer", 2, "--crit", 40, "--rows", 1,
                "--name", name, "--summary-json", "--out", tmp_path / name)
    assert r.rc in (0, 1), r.both
    return _bt.summary(tmp_path / name, name)["flag_counts"]


def test_grid_converging_warned_diverging_not(tmp_path):
    # 500 µm apart; col0 leans toward col1 at 2 µm/layer (45°) for 200 layers → closes to 100 µm centres
    # parent edit 2026-10-24: the default clearance is now 60 µm (maintainer); this case was built around 150 µm, so pin it
    conv = _grid_flags(tmp_path, "--dx", "2,0", "--cell", 500, "--layers", 200, "--clearance", 150, name="BT_conv")
    div = _grid_flags(tmp_path, "--dx", "0,2", "--cell", 500, "--layers", 200, "--clearance", 150, name="BT_div")
    assert conv.get("warn:CONVERGE", 0) == 1, conv
    assert div.get("warn:CONVERGE", 0) == 0 and div.get("warn:CLEARANCE", 0) == 0, div


def test_sliced_struts_converging_vs_diverging():
    """Two Ø60 µm struts leaning 60° toward / away from each other, bases 400 µm apart, 250 µm tall
    (each drifts 144 µm → the converging pair ends 111 µm apart centre to centre, still two sections)."""
    a = _bt.tilted_cylinder(60, h_um=250, x0_um=-200, direction_deg=0)
    b = _bt.tilted_cylinder(60, h_um=250, x0_um=200, direction_deg=180)
    res = _bt.run_pipeline(trimesh.util.concatenate([a, b]))
    assert len(res.plan.columns) == 2
    w = _codes(res.plan.flags, "CONVERGE", "warn")
    assert len(w) == 1 and set(w[0].feature_ids) == {c.id for c in res.plan.columns}
    a = _bt.tilted_cylinder(60, h_um=250, x0_um=-200, direction_deg=180)
    b = _bt.tilted_cylinder(60, h_um=250, x0_um=200, direction_deg=0)
    res = _bt.run_pipeline(trimesh.util.concatenate([a, b]))
    assert len(res.plan.columns) == 2
    assert not _codes(res.plan.flags, "CONVERGE", "warn") and not _codes(res.plan.flags, "CLEARANCE", "warn")


def test_36um_pillars_flagged_150um_gap_not(tmp_path):
    near = _grid_flags(tmp_path, "--angles", "90,90", "--cell", 36, "--layers", 20, name="BT_36")
    assert near.get("warn:CLEARANCE", 0) >= 1, near
    far = _grid_flags(tmp_path, "--angles", "90,90", "--cell", 200, "--layers", 20, name="BT_200")
    assert far.get("warn:CLEARANCE", 0) == 0, far          # edge gap 170 µm ≥ 150 µm


def test_sliced_36um_pillars_flagged():
    """Two vertical Ø32 µm pillars (above the 30 µm min trace) at 36 µm centre spacing."""
    a = _bt.tilted_cylinder(90, d_um=32, h_um=20, x0_um=-18)
    b = _bt.tilted_cylinder(90, d_um=32, h_um=20, x0_um=18)
    res = _bt.run_pipeline(trimesh.util.concatenate([a, b]))
    assert len(res.plan.columns) == 2, [c.id for c in res.plan.columns]
    assert _codes(res.plan.flags, "CLEARANCE", "warn")


def test_clearance_between_walls_and_pillar_to_wall():
    """clearance_um is 'the min edge-to-edge gap between separate features' (ProcessProfile / SPEC): two
    40 µm walls with a 6 µm gap, or a Ø60 µm pillar 20 µm from a wall, are an overspray-fuse risk too."""
    w1 = trimesh.creation.box(extents=[1.0, 0.04, 0.02])
    w1.apply_translation([0, -0.023, 0.01])
    w2 = trimesh.creation.box(extents=[1.0, 0.04, 0.02])
    w2.apply_translation([0, 0.023, 0.01])
    res = _bt.run_pipeline(trimesh.util.concatenate([w1, w2]))
    assert len(res.plan.paths) == 20
    walls = _codes(res.plan.flags, "CLEARANCE", "warn")
    p = _bt.tilted_cylinder(90, d_um=60, h_um=20, y0_um=70)
    w = trimesh.creation.box(extents=[1.0, 0.04, 0.02])
    w.apply_translation([0, 0, 0.01])
    res2 = _bt.run_pipeline(trimesh.util.concatenate([p, w]))
    mixed = _codes(res2.plan.flags, "CLEARANCE", "warn")
    assert walls and mixed, f"wall–wall gap 6 µm flagged: {bool(walls)}; pillar–wall gap 20 µm flagged: {bool(mixed)}"
