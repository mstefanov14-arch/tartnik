"""
Check 3 — angle convention + user critical angle (fact 2).  My own Ø60 µm × 400 µm cylinders tilted
30/45/60/75/90° from the substrate (90 = vertical), both as right cylinders (elliptical horizontal
sections) and as oblique (sheared) ones.  Reported lean within ±1°; ANGLE FAIL exactly when lean <
the critical angle I pass (40 and 50); the mesh-level overhang fraction from my own area-weighted face
normals agrees with the tool; the 1 % rule (D-076) decides OVERHANG FAIL vs WARN.
"""
from __future__ import annotations

import pytest

from . import _bt

ANGLES = (30, 45, 60, 75, 90)


def _flags(res, code, sev=None):
    return [f for f in res.plan.flags if f.code == code and (sev is None or f.severity.value == sev)]


@pytest.mark.parametrize("builder", ["tilted", "oblique"])
@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("crit", [40, 50])
def test_lean_and_angle_fail(builder, angle, crit):
    mesh = (_bt.tilted_cylinder if builder == "tilted" else _bt.oblique_cylinder)(angle)
    res = _bt.run_pipeline(mesh, critical_angle_deg=crit)
    s = res.summary()
    assert s["columns"] == 1 and s["paths"] == 0, "a Ø60 µm strut at any lean is one column of Arcs"
    row = s["lean"]["columns"][0]
    assert row["n_arcs"] == 200
    for key in ("min_lean_deg", "mean_lean_deg", "effective_lean_deg"):
        assert abs(row[key] - angle) <= 1.0, f"{key} {row[key]:.2f} vs {angle}"
    assert "[ASSUMED]" in s["lean"]["basis"]
    fails = _flags(res, "ANGLE", "fail")
    if angle < crit:
        assert len(fails) == 199, f"{angle}° < {crit}°: every step must FAIL"
        assert s["lean"]["n_below_critical"] == 1
    else:
        assert not fails, f"{angle}° ≥ {crit}°: no ANGLE FAIL expected"
        assert s["lean"]["n_below_critical"] == 0


@pytest.mark.parametrize("builder", ["tilted", "oblique"])
@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("crit", [40, 50])
def test_overhang_fraction_matches_independent(builder, angle, crit):
    mesh = (_bt.tilted_cylinder if builder == "tilted" else _bt.oblique_cylinder)(angle)
    res = _bt.run_pipeline(mesh, critical_angle_deg=crit)
    mine = _bt.overhang_fraction(res.mesh, crit)
    tool = res.summary()["overhang"]["fraction_below"]
    assert tool == pytest.approx(mine, abs=1e-9), f"tool {tool} vs mine {mine}"
    if angle >= crit:
        assert mine == 0.0
    else:
        assert mine > 0.01
    oh = _flags(res, "OVERHANG")
    if mine > 0.01:
        assert oh and oh[0].severity.value == "fail"
    elif mine > 0:
        assert oh and oh[0].severity.value == "warn"
    else:
        assert not oh


@pytest.mark.parametrize("ledge_um, expect", [(0.0, None), (2.0, "warn"), (60.0, "fail")])
def test_one_percent_rule(ledge_um, expect):
    """A block with one horizontal ledge (a 0° ceiling): no ledge → no OVERHANG flag; a ledge whose
    underside is ≤ 1 % of the surface → WARN (still printable, D-076); > 1 % → FAIL."""
    if ledge_um == 0.0:
        mesh = _bt.extrude_xz([(0, 200), (0, 0), (200, 0), (200, 200)], 200)
    else:
        mesh = _bt.ledge_block(ledge_um)
    mine = _bt.overhang_fraction(mesh, 40)
    if expect == "warn":
        assert 0 < mine <= 0.01
    if expect == "fail":
        assert mine > 0.01
    res = _bt.run_pipeline(mesh, critical_angle_deg=40)
    s = res.summary()
    assert s["overhang"]["fraction_below"] == pytest.approx(mine, abs=1e-9)
    oh = _flags(res, "OVERHANG")
    if expect is None:
        assert not oh and s["overhang"]["printable"]
    else:
        assert len(oh) == 1 and oh[0].severity.value == expect
        assert s["overhang"]["printable"] == (expect == "warn")
        # where: the worst face is the ledge ceiling at z = 100 µm
        assert s["overhang"]["worst"]["angle_deg"] == pytest.approx(0.0, abs=0.01)
        assert abs(s["overhang"]["worst"]["z_um"] - 100.0) < 1e-6


def test_cli_critical_angle_flows_to_header_and_exit_code(tmp_path):
    """User --crit reaches the header; slice exits 1 on FAIL, 0 otherwise; the default is announced."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(45), tmp_path / "BT_SYNTH_c45.stl")
    r40 = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--out", tmp_path / "o40")
    r50 = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 50, "--out", tmp_path / "o50")
    assert r40.rc == 0 and r50.rc == 1, (r40.both, r50.both)
    h40 = (tmp_path / "o40" / "BT_SYNTH_c45.lsp").read_text()
    h50 = (tmp_path / "o50" / "BT_SYNTH_c45.lsp").read_text()
    assert "critical angle 40 deg from the substrate" in h40 and "user-supplied" in h40
    assert "critical angle 50 deg from the substrate" in h50
    rdef = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--out", tmp_path / "odef")
    assert "critical angle 40" in rdef.err and "pass --crit" in rdef.err, "a default critical angle must be announced"
    assert "[ASSUMED" in (tmp_path / "odef" / "BT_SYNTH_c45.lsp").read_text().split("critical angle 40")[1][:120]


@pytest.mark.parametrize("builder", ["tilted", "oblique"])
@pytest.mark.parametrize("angle", [40, 50])
def test_lean_exactly_at_critical_does_not_fail(builder, angle):
    """FAIL exactly when lean < critical: a strut built at exactly the critical angle is not below it.  The
    mesh overhang agrees (0 %); the column check should too, not flip on floating-point noise."""
    mesh = (_bt.tilted_cylinder if builder == "tilted" else _bt.oblique_cylinder)(angle)
    res = _bt.run_pipeline(mesh, critical_angle_deg=angle)
    assert res.summary()["overhang"]["fraction_below"] == 0.0
    fails = _flags(res, "ANGLE", "fail")
    assert not fails, f"{len(fails)}/199 steps FAIL at lean = critical = {angle}°, e.g. '{fails[0].message}'"


def test_parametric_column_at_critical_does_not_fail(tmp_path):
    """The group's own critical-angle sweep (90…50°) checked at crit 50°: the 50° column is AT the limit."""
    r = _bt.cli("gen", "grid", "--angles", "90,80,70,60,50", "--rows", 1, "--layers", 200, "--droplet", 30,
                "--layer", 2, "--crit", 50, "--summary-json", "--name", "BT_eq", "--out", tmp_path / "o")
    n = _bt.summary(tmp_path / "o", "BT_eq")["flag_counts"].get("fail:ANGLE", 0)
    assert r.rc == 0 and n == 0, f"rc={r.rc}, {n} ANGLE FAILs on a column built at exactly 50°"
