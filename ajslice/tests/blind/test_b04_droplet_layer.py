"""
Check 4 — droplet / layer height (facts 3–4) and user decision (a) (SPEC v0.2): struts and pillars at
any lean are ONE Arc per layer at the section centroid with ArcR = D/2 clamped to
[droplet/2, 3 × droplet/2].  The user droplet always overrides the preset; the layer height appears as
an [ASSUMED] estimate in every .lsp header and every run sheet; the 150 µm preset values carry [VERIFY].
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import math

import pytest

from . import _bt

W = _bt.SCRATCH / "b04"


@pytest.mark.parametrize("nozzle, droplet", [(300, 20), (300, 45), (150, 40), (150, 15)])
def test_user_droplet_overrides_preset(tmp_path, nozzle, droplet):
    """A Ø20 µm strut → ArcR = clamp(10 µm, droplet/2, 3·droplet/2) of the USER droplet, whatever the
    preset says (the preset droplets are 30 and 15 µm)."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, d_um=20, h_um=20), tmp_path / "BT_SYNTH_thin.stl")
    r = _bt.cli("slice", stl, "--nozzle", nozzle, "--droplet", droplet, "--layer", 2, "--crit", 40,
                "--min-trace", 10, "--summary-json", "--out", tmp_path / "o")
    assert r.rc in (0, 1), r.both
    s = _bt.summary(tmp_path / "o", "BT_SYNTH_thin")
    assert s["profile"]["droplet_um"] == droplet
    L = _bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_thin.lsp")
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it (the header's PROCESS line; the notice names it so too)
    assert f"arc diameter {droplet:.1f} um" in L.text
    assert "arc diameter" not in r.err, "a typed droplet must not be announced as a preset value"
    # v1.6 D1 (2026-11-10): ArcR = droplet/2 + (D − line)/2, at least droplet/2 — a Ø20 strut is under every preset's
    # line (55 / 27.5 µm), so it is droplet/2 (was clamp(D/2): 10 µm with a 15 µm droplet, now 7.5)
    line_um = {300: 55.0, 150: 27.5}[nozzle]
    want_um = min(max(droplet / 2.0 + (20.0 - line_um) / 2.0, droplet / 2.0), 1.5 * droplet)
    assert L.arcs and all(abs(a.r * 1000 - want_um) < 0.05 for a in L.arcs), \
        f"Ø20 strut ArcR must be {want_um} µm with a {droplet} µm droplet, got {L.arcs[0].r*1000} µm"


@pytest.mark.parametrize("angle", [30, 60, 90])
# v1.6 D1 (2026-11-10; for the one-Arc limit, line + 2 d = 115 µm): ArcR = d/2 + (D − line)/2
# (line 55 µm), at least d/2: Ø40 → 15 (was 20), Ø60 → 17.5 (was 30), Ø100 → 37.5 (was 45, capped)
@pytest.mark.parametrize("d_um, expect_r_um", [(20.0, 15.0), (40.0, 15.0), (60.0, 17.5), (100.0, 37.5)])
def test_strut_arc_radius_rule_any_lean(angle, d_um, expect_r_um):
    """Decision (a): ArcR = D/2 clamped to [droplet/2, 3·droplet/2] (droplet 30 → [15, 45] µm), one Arc per
    layer at the section centroid, at ANY lean.  Min trace lowered to 10 µm so the Ø20 strut survives."""
    mesh = _bt.tilted_cylinder(angle, d_um=d_um, h_um=100.0, sections=96)
    res = _bt.run_pipeline(mesh, min_trace_um=10.0)
    cols = res.plan.columns
    assert len(cols) == 1 and not res.plan.paths, f"Ø{d_um} strut at {angle}° must be ONE column of Arcs"
    c = cols[0]
    assert len(c.centers) == 50
    # tilt-corrected diameter: the polygon area of a 96-gon is 0.07 % below the circle → 0.5 % tolerance
    assert c.radius_mm * 1000 == pytest.approx(expect_r_um, rel=5e-3), f"ArcR {c.radius_mm*1000:.2f} µm"
    cot = 0.0 if angle == 90 else 1.0 / math.tan(math.radians(angle))
    for k, x, y in c.centers:
        z = (k + 0.5) * 0.002
        assert abs(x - z * cot) < 1e-4 and abs(y) < 1e-4, f"Arc at k={k} not at the section centroid"
    w = res.summary()["strut_width"]
    assert w["min_arc_radius_um"] == pytest.approx(15.0) and w["max_arc_radius_um"] == pytest.approx(45.0)


def _header_layer_line(text: str) -> str:
    return next(ln for ln in text.splitlines() if ln.startswith(";") and "layer height" in ln)


@pytest.mark.parametrize("typed_layer", [True, False])
@pytest.mark.parametrize("nozzle", [300, 150])
def test_layer_height_assumed_in_every_header_and_runsheet(tmp_path, typed_layer, nozzle):
    stl = _bt.write_mesh(_bt.tilted_cylinder(60, h_um=40), tmp_path / "BT_SYNTH_s.stl")
    args = ["slice", stl, "--nozzle", nozzle, "--droplet", 30, "--crit", 40, "--bands", 2, "--out", tmp_path / "o"]
    if typed_layer:
        args += ["--layer", 2]
    r = _bt.cli(*args)
    assert r.rc in (0, 1), r.both
    lsps = sorted((tmp_path / "o").glob("*.lsp"))
    assert len(lsps) == 3
    for f in lsps:
        t = f.read_text()
        assert "[ASSUMED]" in _header_layer_line(t), f.name
    sheet = (tmp_path / "o" / "BT_SYNTH_s_runsheet.md").read_text()
    assert "layer height 2 µm **[ASSUMED] estimate**" in sheet
    assert "layer_height_um = 2.0 [ASSUMED]" in sheet
    # Z-raise basis is tied to the estimate
    assert "[ASSUMED]" in next(ln for ln in (tmp_path / "o" / "BT_SYNTH_s_B2.lsp").read_text().splitlines()
                              if "RAISE NOZZLE Z" in ln)
    if not typed_layer:
        assert "layer height 2" in r.err and "pass --layer" in r.err


def test_parametric_outputs_also_mark_layer_height(tmp_path):
    r = _bt.cli("gen", "grid", "--angles", "90,60", "--rows", 1, "--layers", 20, "--droplet", 30, "--layer", 2,
                "--crit", 40, "--bands", 2, "--out", tmp_path / "g")
    assert r.rc == 0, r.both
    for f in (tmp_path / "g").glob("*.lsp"):
        assert "[ASSUMED]" in _header_layer_line(f.read_text())
    r = _bt.cli("gen", "pad", "--dia", 1, "--passes", 2, "--droplet", 30, "--layer", 2, "--crit", 40,
                "--out", tmp_path / "p")
    assert "[ASSUMED]" in _header_layer_line((tmp_path / "p" / "Pad_2D_1mm_x2.lsp").read_text())


def test_150_preset_values_carry_verify(tmp_path):
    """Nozzle 150 with only the critical angle typed: every preset value used is printed with [VERIFY]
    (droplet, min trace scaled from 300 µm) in the header, the run sheet and on stderr."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, d_um=30, h_um=20), tmp_path / "BT_SYNTH_p150.stl")
    r = _bt.cli("slice", stl, "--nozzle", 150, "--crit", 40, "--bands", 2, "--out", tmp_path / "o")
    assert r.rc in (0, 1), r.both
    # 2026-12-11 (1.9): the notice and the header name the droplet the arc diameter (provenance key in brackets)
    assert "arc diameter 15" in r.err and "[VERIFY]" in r.err
    for f in sorted((tmp_path / "o").glob("*.lsp")) + [tmp_path / "o" / "BT_SYNTH_p150_runsheet.md"]:
        t = f.read_text()
        prov = [ln for ln in t.splitlines()
                if ln.lstrip(";- ").startswith(("arc diameter (droplet_um) =", "min_trace_um ="))]
        assert len(prov) == 2 and all("[VERIFY]" in ln for ln in prov), (f.name, prov)
    pr = _bt.cli("params", "--nozzle", 150, "--crit", 40)
    assert pr.rc == 0 and pr.out.count("[VERIFY]") >= 2


def test_header_and_runsheet_arcr_match_emitted_arcs(tmp_path):
    """Decision (a) makes a Ø60 µm strut ArcR = 30 µm.  The header's / run sheet's stated ArcR should be the
    radius the file actually draws (an operator reads the header, not 200 entmake lines)."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(60, d_um=60, h_um=40), tmp_path / "BT_SYNTH_r30.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--bands", 2, "--out", tmp_path / "o")
    assert r.rc == 0, r.both
    L = _bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_r30.lsp")
    radii_mm = {round(a.r, 4) for a in L.arcs}
    assert radii_mm == {0.0175}, radii_mm             # v1.6 D1 (2026-11-10): 15 + (60 − 55)/2 µm (was D/2 = 0.03)
    stated = {ln.split("ArcR ")[1].split(" mm")[0] for ln in L.header_lines if "ArcR " in ln}
    sheet = (tmp_path / "o" / "BT_SYNTH_r30_runsheet.md").read_text()
    sheet_r = {row.split("|")[6].strip() for row in sheet.splitlines() if row.startswith("| 1 |") or row.startswith("| 2 |")}
    assert stated <= {"0.0175"} and sheet_r <= {"0.0175"}, \
        f"header states ArcR {stated} mm and run sheet {sheet_r} mm, the file draws {radii_mm} mm"


def test_new_system_drops_in_via_preset_table(tmp_path):
    """'Build the nozzle/droplet presets as a config table so a rebuilt AJ300, a NanoJet-class head or
    another system drops in without code changes' — a new JSON row via $AJSLICE_NOZZLES."""
    import json
    table = {"presets": {"NJ50": {"label": "SYNTH test head (not a real system)", "arc_diameter_um": 12.0,
                                  "min_trace_um": 10.0, "layer_height_um": 1.0, "clearance_um": 60.0,
                                  "leaning_clearance_um": 200.0, "scan_speed_mm_s": 0.1, "focus_ratio": 3.0,
                                  "notes": {"arc_diameter_um": "[VERIFY] synthetic test row"}}}}
    f = tmp_path / "nozzles.json"
    f.write_text(json.dumps(table))
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, d_um=20, h_um=10), tmp_path / "BT_SYNTH_nj.stl")
    r = _bt.cli("slice", stl, "--nozzle", "NJ50", "--layer", 1, "--crit", 40, "--out", tmp_path / "o",
                env={"AJSLICE_NOZZLES": str(f)})
    assert r.rc == 0, r.both
    t = (tmp_path / "o" / "BT_SYNTH_nj.lsp").read_text()
    # 2026-12-11 (1.9): the droplet is called the arc diameter wherever the user meets it (the header and the notice; the old flag still works)
    assert "SYNTH test head" in t and "arc diameter 12.0 um" in t and "[VERIFY] synthetic test row" in t
    assert "arc diameter 12" in r.err and "pass --arc-diameter" in r.err


@pytest.mark.parametrize("angle", [20, 15, 10])
def test_strut_at_low_lean_is_still_arcs(angle):
    """Decision (a): struts at ANY lean are one Arc per layer.  A Ø40 µm strut at 20° / 15° / 10° from the
    substrate (sections 117 / 155 / 230 µm long) must still be one column — and FAIL ANGLE at 40°."""
    res = _bt.run_pipeline(_bt.tilted_cylinder(angle, d_um=40, h_um=40, sections=96))
    assert len(res.plan.columns) == 1 and not res.plan.paths, \
        f"{angle}° strut → {len(res.plan.columns)} columns, {len(res.plan.paths)} paths ({[p.kind for p in res.plan.paths][:3]})"
    assert [f for f in res.plan.flags if f.code == "ANGLE" and f.severity.value == "fail"]
    assert res.plan.columns[0].radius_mm * 1000 == pytest.approx(15.0, rel=0.01)   # v1.6 D1: under one line (was 20)


def test_as_printed_128um_pillar_needs_pillar_max(tmp_path):
    """Ø128 µm (as-printed pillar) > the 120 µm default: sliced as fill with a note
    telling the user to raise --pillar-max; with --pillar-max 130 it is one Arc per layer, ArcR capped at
    3 × droplet/2 = 45 µm and the cap reported (modelled vs printed width)."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(90, d_um=128, h_um=10), tmp_path / "BT_SYNTH_p128.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--summary-json", "--out", tmp_path / "a")
    s = _bt.summary(tmp_path / "a", "BT_SYNTH_p128")
    # v1.6 D1: one Arc prints a post to size up to one line + 2 droplets (115 µm), so the
    # Ø128 µm pillar prints outline + fill at its own size: over the 120 µm limit a fill, with --pillar-max 130 traced
    # — no near miss, no hint, no capped Arc (was: 5 near misses and the hint; with 130 one column of ArcR 45 µm)
    assert s["columns"] == 0 and s["compact_over_pillar_max"] == 0 and s["paths"] > 0
    assert not any("--pillar-max" in n for n in s["notes"])
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--pillar-max", 130, "--summary-json",
                "--out", tmp_path / "b")
    s = _bt.summary(tmp_path / "b", "BT_SYNTH_p128")
    assert s["columns"] == 0 and s["paths"] > 0
    L = _bt.parse_lsp(tmp_path / "b" / "BT_SYNTH_p128.lsp")
    assert not L.arcs
    assert s["strut_width"]["n_capped"] == 0 and not any("arc-radius cap" in n for n in s["notes"])
