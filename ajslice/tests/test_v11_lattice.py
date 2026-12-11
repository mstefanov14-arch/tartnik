"""
v1.1 Phase 2, builder L — parametric lattices (ajslice.lattice) and electrode metrics (ajslice.electrode).

Mike 2026-11-02: "make sure the parameterized build section includes building lattice structures if not included
already"; struts: "Strut angle should be based on critical angle of the given print (IE, if 40 degrees, than 40 degrees
or MORE as an angle.)"  Every generated plan checks to 0 FAIL with the profile it was made for, at Mike's app values
(preset 300, droplet 30 µm, layer 2 µm, critical 40°) and at 300-LFP (55° [ASSUMED]); a combination that would FAIL
raises ValueError naming the limit and the nearest valid value.  Only synthetic geometry.
"""
from __future__ import annotations

import inspect
import json
import math

import pytest
import shapely
from shapely.geometry import Point, box

from ajslice.model import ProcessProfile, Severity


@pytest.fixture(scope="module")
def p40():
    # user/process app values: preset 300, droplet 30 µm, layer 2 µm, critical 40°
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                      # 55° [ASSUMED]


_CACHE: dict = {}


def _plan(prof, kind, **kw):
    from ajslice.lattice import lattice
    key = (prof.nozzle_um, prof.critical_angle_deg, kind, tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = lattice(kind, prof, **kw)
    return _CACHE[key]


def _fails(plan) -> list:
    return [f for f in plan.flags if f.severity == Severity.FAIL]


def _lean_angles(plan) -> list:
    dz = plan.profile.layer_height_mm
    out = []
    for c in plan.columns:
        for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:]):
            h = math.hypot(x1 - x0, y1 - y0)
            if h > 1e-12:
                out.append((math.degrees(math.atan2((k1 - k0) * dz, h)), c.id))
    return out


# two sizes per family (small: the suite runs on 2 shared CPUs)
SIZES = {
    "pillar_strut": [dict(cell_um=200, nx=2, ny=2, cell_shape="square"), dict(cell_um=300, nx=3, ny=3)],
    "truss": [dict(cell_um=200, nx=2, ny=2, cell_shape="square"), dict(cell_um=300, nx=3, ny=3, cell_shape="hex",
                                                                         cell="octet")],
    "logpile": [dict(cell_um=62, nx=4, ny=4, nz=1), dict(cell_um=62, nx=8, ny=8, nz=2, rods_layers=2)],
    "cellular": [dict(cell_um=300, nx=3, ny=3, cell_shape="hex"), dict(cell_um=300, nx=5, ny=5, cell_shape="square",
                                                                         layers=30)],
}


# --------------------------------------------------------------------------- #
# the frozen API
# --------------------------------------------------------------------------- #
def test_frozen_api_signature_and_params():
    from ajslice import lattice as L
    assert L.LATTICE_KINDS == ("pillar_strut", "truss", "logpile", "cellular")
    sig = inspect.signature(L.lattice)
    names = list(sig.parameters)
    assert names[:2] == ["kind", "profile"]
    for n, d in (("nz", 1), ("height_um", None), ("strut_angle_deg", None), ("strut_drops", 1), ("node", "plain"),
                 ("base_pad", False), ("cap", False), ("trim_dia_um", None), ("wall_um", None),
                 ("cell_shape", "hex"), ("name", None)):
        assert sig.parameters[n].default == d, n
    assert all(sig.parameters[n].kind == inspect.Parameter.KEYWORD_ONLY for n in ("cell_um", "nx", "ny"))
    opts = {"cell", "pillar_drops", "rods_layers", "offset", "layers", "pad_layers", "pad_pitch", "cap_layers"}
    for kind in L.LATTICE_KINDS:
        ps = L.lattice_params(kind)
        assert ps and len({p["name"] for p in ps}) == len(ps)
        for p in ps:
            assert {"name", "label", "unit", "default", "min", "max", "help"} <= set(p), p
            assert p["name"] in sig.parameters or p["name"] in opts, p["name"]
            if p.get("type") == "choice":
                assert p["default"] in p["choices"]
    with pytest.raises(ValueError):
        L.lattice_params("sponge")


# --------------------------------------------------------------------------- #
# every family, two sizes, crit 40 and 55 → 0 FAIL; struts ≥ θc
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_name", ["p40", "lfp"])
@pytest.mark.parametrize("kind", ["pillar_strut", "truss", "logpile", "cellular"])
@pytest.mark.parametrize("size", [0, 1])
def test_family_zero_fail_at_40_and_55(request, prof_name, kind, size):
    prof = request.getfixturevalue(prof_name)
    plan = _plan(prof, kind, **SIZES[kind][size])
    assert not _fails(plan), [f.message for f in _fails(plan)][:3]
    assert plan.n_layers > 1 and plan.design
    assert getattr(plan, "lattice_support", {}).get("layers_checked", 0) >= 1      # SUPPORT really ran
    # the header states the kind, the cell, the counts and the (ours) numbers
    head = "\n".join(plan.extra_header)
    assert "lattice:" in head and f"{SIZES[kind][size]['cell_um']:g} µm" in head and "(ours)" in head
    assert "self-check: 0 FAIL" in head
    if kind in ("pillar_strut", "truss"):
        angs = _lean_angles(plan)
        assert angs and min(a for a, _ in angs) >= prof.critical_angle_deg - 1e-6
        assert f"critical angle {prof.critical_angle_deg:g}°" in head
        assert plan.lattice_info["strut_angle_asked_deg"] == pytest.approx(prof.critical_angle_deg)


def test_strut_angle_default_is_theta_c_and_user_may_raise_it(p40, lfp):
    for prof in (p40, lfp):
        plan = _plan(prof, "pillar_strut", cell_um=200, nx=2, ny=2, cell_shape="square")
        lo, hi = plan.lattice_info["strut_angle_built_deg"]
        assert prof.critical_angle_deg - 1e-6 <= lo <= hi < prof.critical_angle_deg + 1.0
    steep = _plan(p40, "pillar_strut", cell_um=200, nx=2, ny=2, cell_shape="square", strut_angle_deg=60)
    assert min(a for a, _ in _lean_angles(steep)) >= 60.0 - 1e-6               # the AJD figure's 60° legs
    assert steep.n_layers > _plan(p40, "pillar_strut", cell_um=200, nx=2, ny=2, cell_shape="square").n_layers


def test_every_strut_step_is_within_the_lean_limit(p40):
    plan = _plan(p40, "truss", cell_um=200, nx=2, ny=2, cell_shape="square")
    step = p40.layer_height_mm / math.tan(math.radians(p40.critical_angle_deg))
    for c in plan.columns:
        for (k0, x0, y0), (k1, x1, y1) in zip(c.centers, c.centers[1:]):
            assert math.hypot(x1 - x0, y1 - y0) / (k1 - k0) <= step * (1 + 1e-9)
    assert not any(f.code in ("ANGLE", "STEP") for f in plan.flags if f.severity == Severity.FAIL)


def test_measured_lean_step_steepens_the_default_and_refuses_a_shallower_angle():
    from ajslice.lattice import lattice, strut_angle
    nmc = ProcessProfile.from_nozzle("300-NMC")                           # lean step 1.155 µm per 3.59 µm drop
    ang, step, src = strut_angle(nmc)
    assert ang > nmc.critical_angle_deg and step == pytest.approx(nmc.max_lean_step_um / 1000.0)
    assert "lean step" in src
    plan = lattice("pillar_strut", nmc, cell_um=120, nx=1, ny=1, cell_shape="square")
    assert not _fails(plan)
    with pytest.raises(ValueError, match="lean step"):
        lattice("pillar_strut", nmc, cell_um=120, nx=1, ny=1, cell_shape="square", strut_angle_deg=70.0)


# --------------------------------------------------------------------------- #
# FAILing combinations raise with the limit named (never clamped)
# --------------------------------------------------------------------------- #
def test_failing_combinations_raise_with_the_limit(p40, lfp):
    from ajslice.lattice import lattice
    with pytest.raises(ValueError, match=r"below the critical angle 40° .*nearest valid: 40°"):
        lattice("pillar_strut", p40, cell_um=300, nx=2, ny=2, strut_angle_deg=35)
    with pytest.raises(ValueError, match=r"critical angle 55°"):
        lattice("truss", lfp, cell_um=300, nx=2, ny=2, strut_angle_deg=50)
    with pytest.raises(ValueError, match=r"bridge.*nearest valid: pitch ≤ 69\.2 µm"):
        lattice("logpile", p40, cell_um=90, nx=4, ny=4)
    with pytest.raises(ValueError, match=r"nearest valid: pitch ≤ 64\.6 µm"):
        lattice("logpile", lfp, cell_um=70, nx=4, ny=4)
    with pytest.raises(ValueError, match=r"too low for 2 tier.*nearest valid: height ≥"):
        lattice("pillar_strut", p40, cell_um=300, nx=2, ny=2, nz=2, height_um=200)
    with pytest.raises(ValueError, match=r"thinner than one printed trace.*nearest valid: 55 µm"):
        lattice("cellular", p40, cell_um=300, nx=2, ny=2, wall_um=40)
    with pytest.raises(ValueError, match=r"90° strut"):
        lattice("truss", p40, cell_um=300, nx=2, ny=2, strut_angle_deg=90)
    with pytest.raises(ValueError, match="unknown option"):
        lattice("truss", p40, cell_um=300, nx=2, ny=2, spongy=True)


def test_height_steepens_the_struts_and_never_goes_below_the_angle(p40):
    base = _plan(p40, "pillar_strut", cell_um=200, nx=2, ny=2, cell_shape="square")
    tall = _plan(p40, "pillar_strut", cell_um=200, nx=2, ny=2, cell_shape="square", nz=2, height_um=600)
    assert tall.lattice_info["height_um"] == pytest.approx(600.0, abs=2.0)
    assert min(a for a, _ in _lean_angles(tall)) >= min(a for a, _ in _lean_angles(base)) - 1e-6


def test_self_check_is_not_vacuous(p40):
    """A plan that is broken after the fact (a pillar's lower half removed, so it starts in mid-air) FAILs SUPPORT."""
    import copy
    from ajslice.lattice import check_lattice
    plan = copy.deepcopy(_plan(p40, "pillar_strut", cell_um=200, nx=2, ny=2, cell_shape="square"))
    post = next(c for c in plan.columns if c.layer_name == "PILLAR_POST" and abs(c.centers[0][1]) < 1e-9
                and abs(c.centers[0][2]) < 1e-9)                           # the centre pillar
    post.centers = post.centers[len(post.centers) // 2:]
    for c in plan.columns:                                                 # and the struts touching it below
        if c.layer_name == "PILLAR_STRUT":
            c.centers = [ctr for ctr in c.centers if ctr[0] >= post.centers[0][0] or
                         math.hypot(ctr[1], ctr[2]) > 0.06]
    plan.columns = [c for c in plan.columns if c.centers]
    check_lattice(plan)
    assert any(f.code == "SUPPORT" and f.severity == Severity.FAIL for f in plan.flags)


# --------------------------------------------------------------------------- #
# trim, pad, nodes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prof_name", ["p40", "lfp"])
@pytest.mark.parametrize("kind,kw", [
    ("pillar_strut", dict(cell_um=300, nx=5, ny=5)),
    ("truss", dict(cell_um=300, nx=5, ny=5, cell_shape="square")),
    ("logpile", dict(cell_um=62, nx=20, ny=20, nz=1, offset="half")),
    ("cellular", dict(cell_um=300, nx=6, ny=6, cell_shape="hex")),
])
def test_trim_leaves_nothing_outside_the_circle(request, prof_name, kind, kw):
    from ajslice.preview.coverage import bulge_polyline
    prof = request.getfixturevalue(prof_name)
    D = 1200.0
    plan = _plan(prof, kind, trim_dia_um=D, **kw)
    assert not _fails(plan)
    R = D / 2000.0
    for c in plan.columns:                     # each drop's outer edge inside the circle
        for (_, x, y) in c.centers:
            assert math.hypot(x, y) + c.radius_mm <= R + 1e-9
    half = prof.line_width_mm / 2.0
    for pf in plan.paths:                      # each bead's outer edge inside it (centre line inset by half a line)
        pts = bulge_polyline(pf.vertices, pf.bulges, pf.closed)
        assert max(math.hypot(*q) for q in pts) <= R - half + 1e-6, pf.id
    # partial cells kept: something reaches the circle (within one step / half a pitch)
    reach = max([math.hypot(x, y) + c.radius_mm for c in plan.columns for (_, x, y) in c.centers] +
                [max(math.hypot(*v) for v in pf.vertices) + half for pf in plan.paths])
    assert reach >= R - 0.05


def test_trim_of_a_trace_grid_needs_the_grid_to_cover_the_circle(p40):
    from ajslice.lattice import lattice
    with pytest.raises(ValueError, match=r"does not cover the 1200 µm trim circle.*nearest valid: nx ≥ 19"):
        lattice("logpile", p40, cell_um=62, nx=14, ny=14, trim_dia_um=1200)
    with pytest.raises(ValueError, match=r"does not cover the 1200 µm trim circle.*nearest valid: nx ≥"):
        lattice("cellular", p40, cell_um=300, nx=3, ny=3, cell_shape="hex", trim_dia_um=1200)


def test_rim_pillars_ground_struts_that_enter_the_circle(p40):
    plan = _plan(p40, "pillar_strut", cell_um=300, nx=5, ny=5, trim_dia_um=1200.0)
    assert plan.lattice_info["counts"]["rim_pillars"] > 0
    rim = [c for c in plan.columns if c.layer_name == "PILLAR_RIM"]
    assert rim and all(c.k_start == plan.lattice_info["body_layers"][0] for c in rim)


@pytest.mark.parametrize("prof_name", ["p40", "lfp"])
def test_base_pad_is_dense_and_rotated(request, prof_name):
    from ajslice.preview.coverage import is_dense, layer_coverage
    prof = request.getfixturevalue(prof_name)
    plan = _plan(prof, "truss", cell_um=200, nx=2, ny=2, cell_shape="square", base_pad=True)
    assert not _fails(plan)
    n_pad = plan.lattice_info["pad"]["layers"]
    assert plan.lattice_info["body_layers"][0] == n_pad
    for k in range(n_pad):
        assert is_dense(layer_coverage(plan, k)), k
    starts = [next(pf for pf in plan.paths if pf.k == k and pf.kind == "fill").vertices[0] for k in range(n_pad)]
    angs = {round(math.degrees(math.atan2(y, x)) % 360.0, 3) for x, y in starts}
    assert len(angs) == n_pad                                  # every layer's spiral starts elsewhere (shutter)
    assert min(c.k_start for c in plan.columns) == n_pad      # the lattice stands on the pad


def test_plain_nodes_share_the_crossing_drop_and_overlap_keeps_both(p40):
    # v1.2 (A1, 2026-11-05): node is the default cell now; this test pins the X cell explicitly
    plain = _plan(p40, "pillar_strut", cell_um=300, nx=3, ny=3, cell="x")
    over = _plan(p40, "pillar_strut", cell_um=300, nx=3, ny=3, node="overlap", cell="x")
    assert plain.lattice_info["counts"]["merged_crossing_drops"] > 0
    assert over.lattice_info["counts"]["merged_crossing_drops"] == 0
    assert sum(len(c.centers) for c in over.columns) > sum(len(c.centers) for c in plain.columns)
    assert not _fails(over)


@pytest.mark.parametrize("prof_name", ["p40", "lfp"])
def test_cap_closes_without_a_flat_step(request, prof_name):
    prof = request.getfixturevalue(prof_name)
    plan = _plan(prof, "cellular", cell_um=300, nx=3, ny=3, cell_shape="hex", cap=True)
    assert not _fails(plan)
    cap = plan.lattice_info["cap"]
    assert cap["angle_deg"] >= prof.critical_angle_deg
    top = max(plan.design)
    fp = plan.lattice_info["footprint"]
    assert plan.design[top].area == pytest.approx(fp.area, rel=1e-3)          # the top is closed


def test_footprint_above_8_mm_warns(p40):
    plan = _plan(p40, "logpile", cell_um=62, nx=140, ny=4, nz=1)
    assert plan.lattice_info["footprint_mm"][0] > 8.0
    assert any(f.code == "FOOTPRINT" and f.severity == Severity.WARN for f in plan.flags)
    assert not _fails(plan)


# --------------------------------------------------------------------------- #
# electrode metrics
# --------------------------------------------------------------------------- #
def _stack(sections, dz):
    from ajslice.optimize.contracts import SectionStack
    return SectionStack(sections=sections, z_mm=[(k + 0.5) * dz for k in range(len(sections))], layer_height_mm=dz)


def test_metrics_of_a_solid_cube(p40):
    from ajslice.electrode import electrode_metrics
    a, n = 0.2, 100                                            # 200 µm cube of 100 × 2 µm layers
    m = electrode_metrics(_stack([box(0, 0, a, a)] * n, p40.layer_height_mm), p40)
    assert m["solid_fraction"] == pytest.approx(1.0, abs=1e-9)
    assert m["porosity"] == pytest.approx(0.0, abs=1e-9)
    assert m["solid_volume_mm3"] == pytest.approx(a ** 3)
    assert m["height_um"] == pytest.approx(200.0)
    assert m["surface_area_mm2"] == pytest.approx(6 * a * a)
    assert m["surface_area_per_footprint"] == pytest.approx(6.0)
    assert m["areal_loading_mg_cm2"] is None and m["loading_status"].startswith("[MISSING]")
    assert all("(ours)" in ln or "MISSING" in ln for ln in m["lines"])


def test_metrics_of_a_known_cellular_grid_match_the_analytic_fraction(p40):
    """A square grid of n × n cells, pitch a, walls w: solid fraction 1 − ((a − w) / a)²."""
    from ajslice.electrode import electrode_metrics
    n, a, w = 5, 0.3, 0.06
    sec = box(0, 0, n * a, n * a)
    for i in range(n):
        for j in range(n):
            sec = sec.difference(box(i * a + w / 2, j * a + w / 2, (i + 1) * a - w / 2, (j + 1) * a - w / 2))
    m = electrode_metrics(_stack([sec] * 25, p40.layer_height_mm), p40)
    assert m["solid_fraction"] == pytest.approx(1.0 - ((a - w) / a) ** 2, rel=0.02)
    # the cellular lattice itself (one 55 µm trace per wall, round bead ends) against its analytic bead network
    plan = _plan(p40, "cellular", cell_um=300, nx=5, ny=5, cell_shape="square", layers=30)
    lw = p40.line_width_mm
    outer = (n * a + lw) ** 2 - lw * lw * (1 - math.pi / 4)
    f_an = 1.0 - n * n * (a - lw) ** 2 / outer
    mp = electrode_metrics(plan, p40)
    assert mp["solid_fraction"] == pytest.approx(f_an, rel=0.02)
    assert mp["height_um"] == pytest.approx(30 * 2.0)


def test_areal_loading_needs_the_ink_and_never_assumes_it(p40):
    from ajslice.electrode import electrode_metrics
    st = _stack([box(0, 0, 1.0, 1.0)] * 50, p40.layer_height_mm)       # 1 mm² × 100 µm = 0.1 mm³
    assert electrode_metrics(st, p40, ink={"dried_density_g_cm3": 3.6})["areal_loading_mg_cm2"] is None
    m = electrode_metrics(st, p40, ink={"dried_density_g_cm3": 3.6, "solids_fraction": 0.5, "active_fraction": 0.9,
                                       "name": "test ink"})
    # 0.1 mm³ × 3.6 g/cm³ × 0.5 = 0.18 mg on 0.01 cm² → 18 mg/cm²
    assert m["areal_loading_mg_cm2"] == pytest.approx(18.0)
    assert m["active_loading_mg_cm2"] == pytest.approx(16.2)
    assert m["loading_status"] == "ok"
    with pytest.raises(ValueError):
        electrode_metrics(st, p40, ink={"dried_density_g_cm3": 3.6, "solids_fraction": 1.5})


def test_metrics_on_any_plan_and_on_a_lattice(p40):
    from ajslice.electrode import electrode_metrics
    from ajslice.generators import pad_2d
    pad = pad_2d(1.0, None, p40, pitch="auto", layers=4)
    m = electrode_metrics(pad, p40)
    assert m["solid_fraction"] == pytest.approx(1.0, rel=0.02)
    plan = _plan(p40, "pillar_strut", cell_um=300, nx=3, ny=3)
    ml = plan.lattice_info["metrics"]
    assert 0.0 < ml["solid_fraction"] < 0.2 and ml["surface_area_per_footprint"] > 1.0
    assert ml["footprint_basis"].startswith("the plan's own footprint")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_gen_lattice_writes_lsp_and_summary(tmp_path):
    from ajslice.cli import main
    out = tmp_path / "lat"
    rc = main(["gen", "lattice", "--kind", "truss", "--cell", "200", "--nx", "2", "--ny", "2", "--grid", "square",
               "--nozzle", "300", "--droplet", "30", "--layer", "2", "--crit", "40", "--ink-density", "3.6",
               "--ink-solids", "0.5", "--out", str(out)])
    assert rc == 0
    lsp = list(out.glob("*.lsp"))
    js = list(out.glob("*_lattice.json"))
    assert len(lsp) == 1 and len(js) == 1
    text = lsp[0].read_text(encoding="ascii")
    assert "struts: angle asked 40.00" in text and "self-check: 0 FAIL" in text
    d = json.loads(js[0].read_text(encoding="utf-8"))
    assert d["flags"].get("fail:SUPPORT", 0) == 0 and d["electrode_metrics"]["areal_loading_mg_cm2"] > 0
    assert d["lattice"]["strut_angle_built_deg"][0] >= 40.0 - 1e-6


def test_cli_gen_lattice_refuses_a_failing_combination(tmp_path, capsys):
    from ajslice.cli import main
    out = tmp_path / "bad"
    rc = main(["gen", "lattice", "--kind", "pillar_strut", "--cell", "300", "--nx", "2", "--ny", "2", "--angle", "35",
               "--nozzle", "300", "--crit", "40", "--out", str(out)])
    assert rc == 2 and not out.exists()
    assert "critical angle 40°" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# v1.1 parent, after user/process answers (2026-11-02): designed junctions, log-pile not offered, print-time warning
# --------------------------------------------------------------------------- #
def _codes(plan, sev):
    return [f.code for f in plan.flags if f.severity == sev]


@pytest.mark.parametrize("kind,kw", [
    ("pillar_strut", dict(cell_um=300, nx=3, ny=3)),
    ("pillar_strut", dict(cell_um=300, nx=3, ny=3, nz=2, cell="pyramid", cell_shape="square")),
    ("truss", dict(cell_um=300, nx=3, ny=3, cell="bcc", cell_shape="square")),
    ("truss", dict(cell_um=300, nx=3, ny=3, cell="octet", cell_shape="square")),
])
def test_designed_junctions_are_not_warned_and_the_exemption_is_said(p40, kind, kw):
    # process rule: "Exempt designed junctions" — struts meeting their pillars / nodes or crossing on purpose
    plan = _plan(p40, kind, **kw)
    dj = plan.designed_junctions
    assert dj and all(a < b for a, b in dj)
    warns = _codes(plan, Severity.WARN)
    assert "CLEARANCE" not in warns and "CONVERGE" not in warns
    info = [f for f in plan.flags if f.severity == Severity.INFO and "designed junction" in f.message]
    assert len(info) == 1 and str(len(dj)) in info[0].message


def test_the_exemption_skips_only_the_designed_pairs(p40):
    # the same plan without its junction set warns as before: the check itself is unchanged
    import copy
    from ajslice.rules.constraints import run_all_checks
    # v1.2 (A1, 2026-11-05): node is the default cell now; this test pins the X cell explicitly
    plan = copy.copy(_plan(p40, "pillar_strut", cell_um=300, nx=3, ny=3, cell="x"))
    plan.designed_junctions = frozenset()
    flags = run_all_checks(plan)
    assert sum(1 for f in flags if f.severity == Severity.WARN and f.code in ("CLEARANCE", "CONVERGE")) > 100
    # a pair that only passes close (not joined on purpose) is still warned: drop ONE designed pair and it comes back
    # v1.2 (A1, 2026-11-05): node is the default cell now; this test pins the X cell explicitly
    full = _plan(p40, "pillar_strut", cell_um=300, nx=3, ny=3, cell="x")
    pair = sorted(full.designed_junctions)[0]
    plan.designed_junctions = full.designed_junctions - {pair}
    flags = run_all_checks(plan)
    # v1.5 (B1, 2026-11-09): it comes back as a CLEARANCE line — now the INFO "touching by design" one, since the
    # lattice's design (`plan.design`) joins the strut to its post where their beads overlap; it is not skipped
    from ajslice.rules.constraints import BY_DESIGN_TEXT
    hit = [f for f in flags if f.code == "CLEARANCE" and tuple(f.feature_ids or ()) == pair]
    assert hit and all(f.severity == Severity.WARN or BY_DESIGN_TEXT in f.message for f in hit)


def test_struts_that_only_pass_close_are_not_designed(p40):
    # two struts of an X cross on purpose; two struts that leave different pillars and never share a node are not joined
    # v1.2 (A1, 2026-11-05): node is the default cell now; this test pins the X cell explicitly
    plan = _plan(p40, "pillar_strut", cell_um=300, nx=3, ny=3, cell="x")
    dj = plan.designed_junctions
    assert ("S0E0000a", "S0E0000b") in dj
    struts = sorted(c.id for c in plan.columns if c.layer_name == "PILLAR_STRUT")
    ends = {c.id: {(round(x, 6), round(y, 6)) for (k, x, y) in (c.centers[0], c.centers[-1])} for c in plan.columns
            if c.layer_name == "PILLAR_STRUT"}
    far = [(a, b) for i, a in enumerate(struts) for b in struts[i + 1:]
           if (a, b) not in dj and a[:-1] != b[:-1]]
    assert far                                     # most strut pairs are NOT designed junctions


def test_sliced_and_other_generated_plans_have_no_designed_junctions(p40):
    from ajslice.generators import pad_2d
    plan = pad_2d(1.0, None, p40, layers=2)
    assert not getattr(plan, "designed_junctions", None)


def test_capped_lattice_has_no_clearance_warn_from_its_own_plate(p40):
    plan = _plan(p40, "pillar_strut", cell_um=300, nx=2, ny=2, cell_shape="square", cap=True, cap_layers=2)
    assert not _fails(plan)
    assert "CLEARANCE" not in _codes(plan, Severity.WARN)


def test_logpile_is_not_offered(tmp_path, capsys):
    # process rule: "Drop log-pile" (kept in the library, not offered by the app / CLI)
    from ajslice import lattice as L
    from ajslice.cli import main
    assert L.OFFERED_KINDS == ("pillar_strut", "truss", "cellular")
    assert set(L.OFFERED_KINDS) < set(L.LATTICE_KINDS)
    with pytest.raises(SystemExit):
        main(["gen", "lattice", "--kind", "logpile", "--cell", "62", "--nx", "4", "--ny", "4",
              "--out", str(tmp_path / "lp")])
    assert "invalid choice: 'logpile'" in capsys.readouterr().err


def test_long_print_warns_with_the_time_and_never_caps(p40):
    # process rule: "user should be able to specify cells, with a warning about the overall print time"
    from ajslice.lattice import LONG_PRINT_WARN_S, print_time_estimate
    small = _plan(p40, "truss", cell_um=200, nx=2, ny=2, cell_shape="square")
    pt = print_time_estimate(small)
    assert pt["seconds"] and pt["features"] == small.predicted_features()
    assert (pt["warn"] is None) == (pt["seconds"] <= LONG_PRINT_WARN_S)
    big = _plan(p40, "pillar_strut", cell_um=300, nx=3, ny=3)
    pb = big.lattice_info["print_time"]
    assert pb["seconds"] > LONG_PRINT_WARN_S and "long print" in pb["warn"] and "h (ours)" in pb["warn"]
    assert any(ln.startswith("print time (ours):") and "long print" in ln for ln in big.extra_header)
