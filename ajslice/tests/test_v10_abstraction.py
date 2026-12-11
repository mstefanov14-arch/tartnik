"""
v1.0 abstraction (builder B4): G3 abstract_members (Eiffel: solid legs, re-angled struts, a pointed spire pillar),
G4 lowpoly_rigid (manta option a), G5 articulate_chevron (manta option b: chevron joints), G6 the joint coupon.

Mike 2026-10-31: "remove individual truss elements and make solid printed legs, that build at the critical angle. The
tip would still have a failed angle, so it should make a pointed angled strut to make an equivalent look"; "a low
polygon design with angles sufficient for printing, which are joined instead of linked"; "angled struts, maybe
"chevron" style of linking bodies around eachother, so the supports have a hollow space below to link through, but are
still printable?"; "Sure, make a joint coupon for testing".  Only SYNTHETIC fixtures (fixtures/optimizer/synthetic) at
~500 µm tall / ≤ 8 mm wide with the 300-LFP preset.  The operator runs are module-scoped (computed once).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import shapely
import trimesh
from shapely.geometry import LineString

from ajslice.model import ProcessProfile
from ajslice.optimize import registry
from ajslice.optimize.contracts import OPERATOR_NAMES, check_operator
from ajslice.optimize.stack import EMPTY, as_section, section_parts, stack_from_mesh

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")


def _stack(name, prof):
    return stack_from_mesh(trimesh.load(str(SYN / f"{name}.stl")), prof, target_height_mm=0.5, max_width_mm=8.0,
                           name=name)


def _fails(result) -> int:
    return int(result.layer_status_counts().get("fail", 0))


@pytest.fixture(scope="module")
def tower(lfp):
    from ajslice.optimize.skeleton import abstract_members
    from ajslice.pipeline import slice_sections
    st = _stack("SYNTH_truss_tower", lfp)
    snap = [s.wkb for s in st.sections]
    new, rep = abstract_members(st, lfp)
    return {"stack": st, "snap": snap, "new": new, "rep": rep, "result": slice_sections(new, lfp)}


@pytest.fixture(scope="module")
def link(lfp):
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.pipeline import slice_sections
    st = _stack("SYNTH_link_pair", lfp)
    new, rep = articulate_chevron(st, lfp, material="ceramic")
    return {"stack": st, "new": new, "rep": rep, "result": slice_sections(new, lfp)}


@pytest.fixture(scope="module")
def hull(lfp):
    from ajslice.optimize.lowpoly import lowpoly_rigid
    from ajslice.pipeline import slice_sections
    st = _stack("SYNTH_hull", lfp)
    new, rep = lowpoly_rigid(st, lfp)
    return {"stack": st, "new": new, "rep": rep, "result": slice_sections(new, lfp)}


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def test_b4_operators_are_registered_and_usable():
    status = registry.load_all()
    for mod in ("skeleton", "lowpoly", "joints"):
        assert status[mod] == "ok", status
    for name in ("abstract_members", "lowpoly_rigid", "articulate_chevron"):
        assert name in OPERATOR_NAMES
        assert check_operator(registry.get(name)) == []


# --------------------------------------------------------------------------- #
# G3 — the truss tower (Eiffel)
# --------------------------------------------------------------------------- #
def test_g3_tower_keeps_four_solid_legs_in_the_lower_sections(tower, lfp):
    new, st = tower["new"], tower["stack"]
    L = lfp.line_width_mm
    lower = range(0, 40)                                   # 80 µm: below the first brace level
    for k in lower:
        parts = section_parts(new.sections[k])
        assert len(parts) == 4, (k, len(parts))
        # each leg is solid and at least one printed line wide (the 9 µm rod drawn at L)
        assert all(2 * shapely.maximum_inscribed_circle(p).length >= L * 0.98 for p in parts)
        # and stands where the original leg is
        for q in section_parts(st.sections[k]):
            assert any(p.contains(q.centroid) for p in parts)
    rep = tower["rep"]
    assert rep.elements_before["legs"] == 4 and rep.elements_after["legs"] == 4
    assert rep.elements_before["bodies"] == rep.elements_after["bodies"] == 1


def test_g3_spire_becomes_a_pointed_pillar_column(tower, lfp):
    from ajslice.optimize.skeleton import min_drop_r
    new = tower["new"]
    tips = sorted((p for p in new.pillars if p.id.startswith("G3_tip")), key=lambda p: p.k0)
    assert len(tips) >= 2
    radii = [p.radius_mm for p in tips]
    assert radii == sorted(radii, reverse=True) and radii[0] > radii[-1]          # tapers …
    assert radii[-1] == pytest.approx(min_drop_r(lfp))                             # … to the minimum drop
    assert 2 * radii[-1] * math.cos(math.pi / 24) > lfp.min_trace_mm               # never under the min trace
    assert radii[0] == pytest.approx(lfp.line_width_mm / 2.0, rel=0.02)
    for a, b in zip(tips, tips[1:]):                                               # one continuous column
        assert b.k0 == a.k0 + len(a.centers)
    assert tips[-1].k0 + len(tips[-1].centers) >= new.n_layers - 3                 # up to the top
    cents = [c for p in tips for c in p.centers]
    steps = np.linalg.norm(np.diff(np.array(cents), axis=0), axis=1)
    assert steps.max() <= lfp.max_dx_mm() + 1e-9                                   # lean clamped
    # the spire's own sections are gone from the stack (they are the pillar now), nothing above the platform is a section
    k_top_sec = max(k for k in range(new.n_layers) if not new.sections[k].is_empty)
    assert k_top_sec < tips[0].k0 + 2


def test_g3_braces_are_re_angled_not_deleted(tower, lfp):
    new, rep = tower["new"], tower["rep"]
    assert rep.elements_before["struts"] == 24                                     # 3 levels × 4 faces × 2 (X braces)
    assert rep.elements_after["struts"] == 24
    struts = [p for p in new.pillars if p.id.startswith("G3_strut")]
    assert struts
    h = lfp.layer_height_mm
    for p in struts:                                                               # every re-angled strut ≥ θc
        c = np.array(p.centers)
        dh = float(np.linalg.norm(c[-1] - c[0]))
        lean = math.degrees(math.atan2((len(c) - 1) * h, dh)) if dh > 0 else 90.0
        assert lean >= lfp.critical_angle_deg
    assert any(d.startswith("strut") and "° →" in d for d in rep.details) and "re-angled" in rep.summary


def test_g3_tower_prints_with_no_fail_layer_and_reports_volume_iou(tower):
    assert _fails(tower["result"]) == 0, tower["result"].layer_status_counts()
    iou = tower["rep"].params["volume_iou"]
    assert iou is not None and 0.0 < iou < 1.0
    assert tower["rep"].elements_after["pillars"] >= 3


def test_g3_then_g1_shell_prints_on_the_truss_tower(tower, lfp):
    # QA M2: the optimizer's "Solid legs + hollow support" candidates run G1 widen_below (shell) after G3.  G1 widens a
    # drop under the min trace to a whole bead and supported the spire's last drops with an inverted cone (DROPPED +
    # SUPPORT layers); G3's drops are never under the min trace now (`min_drop_r`) — 0 FAIL, the legs and the
    # 4-fold layout kept
    from ajslice.optimize.metrics import elements
    from ajslice.pipeline import slice_sections
    status = registry.load_all()
    fn = registry.OPERATORS.get("widen_below")
    if fn is None:
        pytest.skip(f"G1 widen_below not in this build ({status.get('envelope')})")
    for ang in (lfp.critical_angle_deg, lfp.critical_angle_deg + 5.0):
        w, _ = fn(tower["new"], lfp, intent="preserve", mode="shell", angle_deg=ang)
        assert _fails(slice_sections(w, lfp)) == 0, ang
    e0, e1 = elements(tower["stack"], profile=lfp), elements(w, profile=lfp)
    assert e0["symmetry"] == e1["symmetry"] == 4
    k = int(round(0.05 / lfp.layer_height_mm))
    legs = sorted(section_parts(w.sections[k]), key=lambda p: -p.area)[:4]        # the four legs, one per quadrant
    assert len(legs) == 4 and len({(p.centroid.x > 0, p.centroid.y > 0) for p in legs}) == 4


def test_g3_is_pure(tower):
    assert [s.wkb for s in tower["stack"].sections] == tower["snap"]
    assert tower["new"].meta["ops"][-1]["op"] == "abstract_members"


def _front_gaps(section, axis=0):
    """Gaps (mm) between the intervals of a section's projection on x (axis 0, the front view) or y (axis 1)."""
    iv = sorted((p.bounds[axis], p.bounds[axis + 2]) for p in section_parts(section))
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [b[0] - a[1] for a, b in zip(merged, merged[1:])]


def test_g3_tower_keeps_its_leg_openings_in_the_front_and_side_silhouettes(tower, lfp):
    # maintainer / coordinator: supports come down onto the legs only — the arch between the legs stays open in the front
    # and side views (a pointed arch the supports can stand around), still with 0 FAIL (test above)
    from ajslice.optimize.skeleton import silhouette_openings
    new, L = tower["new"], lfp.line_width_mm
    for axis in (0, 1):
        op = silhouette_openings(new, lfp, axis=axis)
        assert op and max(b - a for iv in op.values() for a, b in iv) >= 2 * L
        for z in (0.02, 0.06, 0.10):                         # open through the lower legs in the printed result
            k = int(round(z / lfp.layer_height_mm))
            assert max(_front_gaps(new.sections[k], axis), default=0.0) >= L, (axis, z)
    assert any("openings kept" in d for d in tower["rep"].details)


def test_g3_openings_widen_downward_within_the_step_limit(lfp):
    # an arch between two legs under a flat roof: the kept opening starts at a point under the middle of the roof and
    # widens by ≤ 0.68 δ per layer and side (so the supports beside it always stand on the layer below)
    from ajslice.optimize.skeleton import OPENING_SLOPE_FRACTION, silhouette_openings
    from ajslice.optimize.stack import derive, stack_from_mesh
    legs = [shapely.box(-0.30, -0.1, -0.10, 0.1), shapely.box(0.10, -0.1, 0.30, 0.1)]
    roof = shapely.box(-0.30, -0.1, 0.30, 0.1)
    secs = [shapely.union_all(legs)] * 60 + [roof] * 10
    base = stack_from_mesh(trimesh.creation.box(extents=(0.6, 0.2, 0.14)), lfp, target_height_mm=0.14,
                           max_width_mm=8.0, name="arch")
    st = derive(base, sections=[as_section(g) for g in secs[:base.n_layers]])
    op = silhouette_openings(st, lfp, axis=0)
    ks = sorted(op)
    assert ks and ks[0] == 0 and ks[-1] == 59
    step = OPENING_SLOPE_FRACTION * lfp.max_dx_mm()
    widths = [sum(b - a for a, b in op[k]) for k in ks]
    assert widths[-1] <= 2 * step + 1e-9                     # a point under the roof …
    assert all(w0 - w1 <= 2 * step + 1e-9 for w0, w1 in zip(widths, widths[1:]))   # … widening at the slope
    assert all(lo >= -0.10 - 1e-9 and hi <= 0.10 + 1e-9 for iv in op.values() for lo, hi in iv)   # inside the gap
    assert silhouette_openings(st, lfp, axis=1) == {}        # no opening in the side view


# --------------------------------------------------------------------------- #
# G5 — the link pair (articulated manta, option b)
# --------------------------------------------------------------------------- #
def _bodies_per_layer(stack):
    from ajslice.optimize.skeleton import section_bodies
    groups = section_bodies(stack.sections)
    parts = [section_parts(s) for s in stack.sections]
    out = []
    for g in groups:
        per = [[] for _ in range(stack.n_layers)]
        for k, i in g:
            per[k].append(parts[k][i])
        out.append([as_section(shapely.union_all(p)) if p else EMPTY for p in per])
    return out


def test_g5_keeps_two_bodies_apart_by_the_gap_on_every_layer(link, lfp):
    st, new, rep = link["stack"], link["new"], link["rep"]
    assert len(_bodies_per_layer(st)) == 2
    bodies = _bodies_per_layer(new)
    assert len(bodies) == 2 and rep.elements_after["bodies"] == 2
    g = rep.params["gap_um"] / 1000.0
    # ceramic: clearance at the part's height + half a line width (NMC data borrowed [ASSUMED])
    assert g == pytest.approx(lfp.clearance_at_mm(st.n_layers) + 0.5 * lfp.line_width_mm)
    n_shared = 0
    for a, b in zip(*bodies):
        if a.is_empty or b.is_empty:
            continue
        n_shared += 1
        assert a.distance(b) >= g * (1 - 1e-6)
    assert n_shared == new.n_layers
    assert "may fracture" in " ".join(rep.warnings)


def test_g5_flat_bridge_becomes_a_chevron_arch_at_the_critical_angle(link, lfp):
    new = link["new"]
    x = (8.5 / 6.0) - (22.0 / 6.0) / 2.0                    # through the original beam (centred stack)
    h, th = lfp.layer_height_mm, lfp.critical_angle_deg
    tongue_top = 1.2 / 6.0
    inner = []                                               # inner face of the arch's left strut, per layer above the tongue
    for k, z in enumerate(new.z_mm):
        if z <= tongue_top + h:
            continue
        cut = new.sections[k].intersection(LineString([(x, -0.6), (x, 0.0)]))
        ys = [c[1] for g in getattr(cut, "geoms", [cut]) if not g.is_empty for c in g.coords]
        inner.append((z, max(ys)))
    zs, ys = np.array(inner).T
    steps = np.diff(ys)
    assert steps.min() >= -1e-9                              # it only leans in (an inverted V) …
    assert steps.max() <= h / math.tan(math.radians(th)) * 1.001      # … never past the critical angle
    lean = math.degrees(math.atan2(zs[-1] - zs[0], ys[-1] - ys[0]))
    assert lean >= th
    # the original beam's flat underside is gone: no material straight above the tongue below the arch's ceiling, and
    # the arch still roofs part of the tongue (the tongue cannot lift out)
    assert ys[-1] > -1.0 / 6.0
    k_mid = int(round((tongue_top + 0.05) / h))
    assert new.sections[k_mid].intersection(shapely.box(x - 0.01, -0.1, x + 0.01, 0.1)).is_empty
    # v1.1.1 FIX11: the synthetic pair's original comes apart (body 2 slides out along +x), so the report keeps it
    # apart as in the original and claims no capture; only the hold check decides what holds
    details = " ".join(link["rep"].details)
    assert "separate parts, as in the original" in details
    assert "the original holds 0 of 2 parts, this design 0 of 2" in details


def test_g5_link_pair_prints_and_metal_is_thinner(link, lfp):
    from ajslice.optimize.joints import MATERIALS, articulate_chevron, joint_gap_mm
    assert _fails(link["result"]) == 0, link["result"].layer_status_counts()
    assert link["rep"].params["volume_iou"] > 0.9
    gm, _ = joint_gap_mm(lfp, "metal", n_layers=250)
    gc, _ = joint_gap_mm(lfp, "ceramic", n_layers=250)
    assert gm < gc
    assert MATERIALS["metal"]["strut_traces"] < MATERIALS["ceramic"]["strut_traces"]
    assert "rigid-fused" in MATERIALS["ceramic"]["label"] and "movable" in MATERIALS["metal"]["label"]
    measured = ProcessProfile.from_nozzle("300-LFP", joint_min_gap_um=90.0)
    g, how = joint_gap_mm(measured, "metal", n_layers=250)
    assert g == pytest.approx(0.090) and "measured" in how
    with pytest.raises(ValueError):
        articulate_chevron(link["stack"], lfp, material="glass")


def test_g5_uses_the_measured_arch_span(link, lfp):
    # QA m4: joint_max_span_um (the joint coupon's widest standing arch) constrains G5 — an arch that would span more
    # is fused with that reason; without it (the link fixture) the link pair keeps its captured joint
    from ajslice.optimize.joints import articulate_chevron
    assert link["rep"].elements_after["joints"] == 1
    span = next(d for d in link["rep"].details if d.startswith("link 1"))
    assert "arch span" in span
    narrow = ProcessProfile.from_nozzle("300-LFP", joint_max_span_um=100.0)
    new, rep = articulate_chevron(link["stack"], narrow)
    # v1.3 (item 1, 2026-11-06): the Jointed design never fuses a link — the too-wide arch is not a joint and the two
    # parts stay separate, as designed (they come apart in the original), with that reason in the link's Why.  Was:
    # joints == 0, fused_links == 1, "fused rigidly" in the summary
    assert rep.elements_after["moving_links"] == 0 and rep.elements_after["fused_links"] == 0
    assert rep.params["links"][0]["state"] == "separate" and rep.elements_after["bodies"] == 2
    assert rep.params["max_span_um"] == 100.0
    assert any("wider than the 100 µm the joint coupon measured" in d for d in rep.details)
    assert "fused" not in rep.summary


def test_g5_view_envelope_is_the_design_views_filled_down(lfp, link):
    # the arch struts stay within one line of the design's front / side views (the optimizer's silhouette guard),
    # except the rise a captured roof needs (reported per link)
    from ajslice.optimize.joints import VIEW_TOL_L, view_envelope
    st = link["stack"]
    env = view_envelope(st, lfp)
    assert len(env) == st.n_layers
    tol = VIEW_TOL_L * lfp.line_width_mm
    for k in (0, st.n_layers // 2, st.n_layers - 1):
        assert env[k].buffer(1e-9).contains(st.sections[k])                          # the design itself fits
    assert all(env[k + 1].difference(env[k].buffer(1e-9)).is_empty for k in range(0, st.n_layers - 1, 25))   # shrinks up
    x0, y0, x1, y1 = st.sections[0].bounds
    assert not env[0].contains(shapely.Point(x1 + 2 * tol, 0.5 * (y0 + y1)))     # nothing beyond the views
    for d in link["rep"].details:                                                # the link pair roofs inside its views
        assert "rises out" not in d or d.startswith("link")


def test_g4_counts_the_prism_faces_from_the_stack(lfp, link):
    # B3: G4 built the whole input mesh only to count its faces (≈ 20 s on the manta) — counted from the outlines now
    from ajslice.optimize.lowpoly import prism_faces
    from ajslice.optimize.stack import derive, stack_to_mesh
    st = link["stack"]
    f_mesh = len(stack_to_mesh(derive(st, pillars=[])).faces)
    assert 0.7 * f_mesh <= prism_faces(st) <= 1.3 * f_mesh, (prism_faces(st), f_mesh)


def test_g5_one_body_is_left_alone(lfp, tower):
    from ajslice.optimize.joints import articulate_chevron
    st = tower["stack"]
    new, rep = articulate_chevron(st, lfp)
    assert rep.elements_after["joints"] == 0 and [s.wkb for s in new.sections] == [s.wkb for s in st.sections]


# --------------------------------------------------------------------------- #
# G4 — the hull (low-poly rigid body)
# --------------------------------------------------------------------------- #
def test_g4_hull_has_fewer_faces_prints_and_reports_iou(hull):
    rep = hull["rep"]
    assert rep.params["faces_after"] < rep.params["faces_before"]
    assert rep.elements_after["faces"] == rep.params["faces_after"]
    assert _fails(hull["result"]) == 0, hull["result"].layer_status_counts()
    assert 0.3 < rep.params["volume_iou"] < 1.0
    assert rep.elements_after["bodies"] == 1
    assert "faces" in rep.summary and "volume kept" in rep.summary


def test_g4_fuse_joins_bodies_closer_than_the_clearance(lfp, link):
    from ajslice.optimize.lowpoly import fuse
    from ajslice.optimize.skeleton import section_bodies
    from ajslice.optimize.stack import derive
    st = link["stack"]
    # the link pair's tongue runs 83 µm beside the walls and 133 µm under the beam: both within the clearance for a
    # part this tall (133 µm at 250 layers, NMC widths borrowed) — the fuse joins the two bodies into one
    secs, info = fuse(st, lfp)
    assert len(section_bodies(st.sections)) == 2
    assert len(section_bodies(secs)) == 1
    assert info["closing_um"] == pytest.approx(lfp.clearance_at_um(st.n_layers) / 2.0)
    assert derive(st, sections=secs).n_layers == st.n_layers


def _horns_mesh():
    slab = trimesh.creation.box(extents=(3.0, 2.0, 0.6))
    slab.apply_translation((0, 0, 0.3))
    ms = [slab]
    for sx in (-1, 1):
        c = trimesh.creation.cylinder(radius=0.14, height=1.3, sections=24)
        c.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-sx * 20), (0, 1, 0)))
        c.apply_translation((sx * 1.0, 0.0, 1.15))
        ms.append(c)
    return trimesh.util.concatenate(ms)


def test_g4_compact_sections_print_without_fail(lfp):
    # a slab with two leaning horns ≈ 90 µm across: the slicer prints the horns as pillar columns judged at their
    # centroids — G4's slopes and the steady widening must keep those columns at ≥ θc (manta k=118, fix round 2)
    from ajslice.optimize.lowpoly import lowpoly_rigid
    from ajslice.pipeline import slice_sections
    st = stack_from_mesh(_horns_mesh(), lfp, target_height_mm=0.5, max_width_mm=8.0, name="horns")
    assert _fails(slice_sections(st, lfp)) > 0               # the leaning horns fail as designed
    new, rep = lowpoly_rigid(st, lfp)
    res = slice_sections(new, lfp)
    assert _fails(res) == 0, res.layer_status_counts()
    assert len(res.plan.columns) >= 2                        # the compact sections are pillar columns
    assert rep.params["volume_iou"] > 0.8


def test_g4_keeps_the_openings(lfp):
    # QA M4 (Benchy's windows, the manta's gill slits): a plate with three through-holes ≈ 90 µm across — narrower than
    # the clearance, so G4's fuse closes them — keeps all three after G4, and still prints
    from ajslice.optimize.lowpoly import lowpoly_rigid
    from ajslice.optimize.metrics import elements
    from ajslice.pipeline import slice_sections
    from ajslice.tests._extrude import extrude
    plate = shapely.box(-1.5, -1.0, 1.5, 1.0).difference(
        shapely.union_all([shapely.Point(x, 0).buffer(0.3) for x in (-0.9, 0.0, 0.9)]))
    st = stack_from_mesh(extrude(plate, 1.0), lfp, target_height_mm=0.15, max_width_mm=8.0, name="holes")
    e0 = elements(st, profile=lfp)
    assert e0["holes"] == 3 and e0["holes_top"] == 3
    closed, _ = lowpoly_rigid(st, lfp, keep_holes=False)
    assert elements(closed, profile=lfp)["holes"] < 3                   # what the QA saw (7 → 1 on Benchy)
    new, rep = lowpoly_rigid(st, lfp)
    e1 = elements(new, profile=lfp)
    assert e1["holes"] == 3 and e1["holes_top"] == 3, e1
    assert rep.elements_before["openings"] == rep.elements_after["openings"] == 3
    assert "openings kept (3 → 3" in rep.summary
    assert _fails(slice_sections(new, lfp)) == 0


# --------------------------------------------------------------------------- #
# shared support helper
# --------------------------------------------------------------------------- #
def test_support_below_carries_a_ledge_and_a_floating_part(lfp):
    from ajslice.optimize.skeleton import count_fail_layers, support_below
    post = shapely.box(-0.05, -0.05, 0.05, 0.05)
    ledge = shapely.box(-0.15, -0.05, 0.05, 0.05)            # sticks out 100 µm at layer 40
    floater = shapely.Point(0.4, 0.0).buffer(0.03)           # nothing under it from layer 40
    secs = [post] * 40 + [shapely.union_all([ledge, floater])] * 10
    assert count_fail_layers(secs, lfp)
    out, added = support_below(secs, lfp)
    assert count_fail_layers(out, lfp) == []
    assert sum(added) > 0
    for k in range(50):                                      # never less than the design
        assert out[k].buffer(1e-9).contains(secs[k])
    assert not out[0].intersection(shapely.Point(0.4, 0.0).buffer(0.01)).is_empty      # the floater stands on a core


def test_steady_compact_keeps_a_small_column_within_the_step_limit(lfp):
    from ajslice.optimize.skeleton import steady_compact
    lim = lfp.max_dx_mm()
    # a 60 µm drop column whose centre jumps 6 µm sideways at layer 10 (a shrinking off-centre cap)
    secs = [shapely.Point(0.0 if k < 10 else 0.006, 0.0).buffer(0.03) for k in range(20)]
    out, n = steady_compact(secs, lfp)
    assert n >= 1
    cs = [p.centroid for p in out]
    steps = [cs[k].distance(cs[k - 1]) for k in range(1, 20)]
    assert max(steps) <= lim + 1e-9
    assert all(out[k].buffer(1e-9).contains(secs[k]) for k in range(20))          # only material added
    # a 2 µm jump the part below can carry: the widening stays over the part below (the slicer checks a column's first
    # drop by its outline — manta G4 k=118, fix round 2)
    secs = [shapely.Point(0.0 if k < 10 else 0.002, 0.0).buffer(0.03) for k in range(20)]
    out, n = steady_compact(secs, lfp)
    assert n >= 1
    cs = [p.centroid for p in out]
    assert max(cs[k].distance(cs[k - 1]) for k in range(1, 20)) <= lim + 1e-9
    for k in range(1, 20):
        add = out[k].difference(secs[k])
        assert add.difference(out[k - 1].buffer(lim * 1.001)).area < 1e-12, k


def test_operators_stop_when_cancelled(lfp, link):
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.lowpoly import lowpoly_rigid
    from ajslice.optimize.skeleton import abstract_members
    from ajslice.progress import Cancelled
    st = link["stack"]
    for fn in (abstract_members, lowpoly_rigid, articulate_chevron):
        calls = []

        def cancel():
            calls.append(1)
            return len(calls) > 2                            # let the operator start, then cancel

        with pytest.raises(Cancelled):
            fn(st, lfp, cancel=cancel)


def test_g5_gap_buffer_covers_geos_input_simplification():
    # GEOS simplifies a ring by ~1 % of the buffer distance before it offsets it: a buffer of exactly g fell 0.33 µm
    # short of 161 µm at a small bump on user/process manta — `_outer` pads for it
    from ajslice.optimize.joints import QUAD, _outer
    g = 0.16115
    ring = shapely.Polygon([(0, 0), (0.5, 0), (0.5, 0.2), (0.2501, 0.2), (0.25, 0.2008), (0.2499, 0.2), (0, 0.2)])
    bf = ring.buffer(_outer(g), quad_segs=QUAD)
    pts = shapely.points(shapely.get_coordinates(shapely.segmentize(bf.boundary, 0.0002)))
    assert float(shapely.distance(pts, ring).min()) >= g


# --------------------------------------------------------------------------- #
# hardening: degenerate sections (non-watertight meshes: Benchy, 1,486 broken faces)
# --------------------------------------------------------------------------- #
def _wkb_polygon(rings):
    import struct
    b = struct.pack("<BI", 1, 3) + struct.pack("<I", len(rings))
    for r in rings:
        b += struct.pack("<I", len(r)) + b"".join(struct.pack("<dd", x, y) for x, y in r)
    return shapely.from_wkb(b)


def _degenerate():
    """(three-point polygon, square with a three-point hole, bow-tie, zero-area collinear polygon) — what a broken mesh
    can slice into.  GEOS's clip_by_rect raises on the first and the last when the window cuts them, its overlay on
    the bow-tie (the Benchy crash in support_below)."""
    tri3 = _wkb_polygon([[(0.10, 0.0), (0.40, 0.03), (0.10, 0.0)]])
    holed = _wkb_polygon([[(-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05), (-0.05, -0.05)],
                          [(0.0, 0.0), (0.01, 0.01), (0.0, 0.0)]])
    bowtie = shapely.Polygon([(0.20, -0.05), (0.30, 0.05), (0.30, -0.05), (0.20, 0.05)])
    flat = _wkb_polygon([[(0.10, 0.02), (0.25, 0.02), (0.40, 0.02), (0.10, 0.02)]])
    return tri3, holed, bowtie, flat


def test_sanitize_section_repairs_degenerate_rings():
    from ajslice.optimize.skeleton import sanitize_section
    tri3, holed, bowtie, flat = _degenerate()
    assert not tri3.is_valid and not holed.is_valid and not bowtie.is_valid and not flat.is_valid
    assert sanitize_section(tri3).is_empty and sanitize_section(flat).is_empty
    h = sanitize_section(holed)
    assert h.is_valid and h.geom_type == "Polygon" and not h.interiors and h.area == pytest.approx(0.01)
    b = sanitize_section(bowtie)
    assert b.is_valid and len(section_parts(b)) == 2 and b.area == pytest.approx(0.005)
    mixed = sanitize_section(shapely.MultiPolygon([holed, bowtie, tri3]))
    assert mixed.is_valid and mixed.area == pytest.approx(0.015)
    ok = shapely.box(0, 0, 1, 1)
    assert sanitize_section(ok) is ok                        # valid input: the same object (fast path)
    # a VALID section with a sub-nm tooth (a broken mesh slices into these): GEOS's clip_by_rect raises on it (the
    # Benchy crash); the operators' clip falls back, and the optional 1 nm snap removes the tooth
    from ajslice.optimize.skeleton import _clip, sanitize_stack
    tooth = shapely.Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (0.9999999999999987, 1.0000000000000024),
                             (0.9999999999999997, 1), (0, 1)])
    assert tooth.is_valid
    rect = (-1, -1, 0.9999999999999988, 3)
    with pytest.raises(Exception):
        shapely.clip_by_rect(tooth, *rect)
    c = _clip(tooth, *rect)
    assert c.is_valid and c.area == pytest.approx(1.0)
    from ajslice.optimize.stack import derive
    base = stack_from_mesh(trimesh.creation.box(extents=(2.0, 1.0, 0.02)), ProcessProfile.from_nozzle("300-LFP"),
                           target_height_mm=0.02, max_width_mm=8.0, name="tooth")
    snapped = sanitize_stack(derive(base, sections=[tooth] * base.n_layers), snap=True)
    assert all(shapely.clip_by_rect(g, *rect).area == pytest.approx(1.0) for g in snapped.sections)
    assert sanitize_section(None).is_empty and sanitize_section(LineString([(0, 0), (1, 0)])).is_empty


def test_g3_g4_g5_survive_degenerate_sections(lfp):
    # two posts (two bodies); every 10th layer carries a three-point polygon, a square with a three-point hole, a
    # bow-tie and a zero-area polygon, right under a ledge (so the supports clip that layer around the overhang):
    # every operator runs, returns valid sections and keeps the posts
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.lowpoly import lowpoly_rigid
    from ajslice.optimize.skeleton import abstract_members, support_below
    from ajslice.optimize.stack import derive
    from ajslice.pipeline import slice_sections
    tri3, holed, bowtie, flat = _degenerate()
    base = stack_from_mesh(trimesh.creation.box(extents=(0.8, 0.2, 0.05)), lfp, target_height_mm=0.05,
                           max_width_mm=8.0, name="degenerate")                # 25 layers, 2 degenerate ones
    post_a, post_b = shapely.box(-0.05, -0.05, 0.05, 0.05), shapely.box(-0.45, -0.05, -0.35, 0.05)
    ledge = shapely.box(-0.05, -0.05, 0.16, 0.05)
    secs = []
    for k in range(base.n_layers):
        if k % 10 == 3:
            secs.append(shapely.MultiPolygon([holed, bowtie, tri3, flat, post_b]))   # invalid on purpose
        elif k % 10 == 4:
            secs.append(shapely.MultiPolygon([ledge, post_b]))                       # an overhang over it
        else:
            secs.append(shapely.MultiPolygon([post_a, post_b]))
    st = derive(base, sections=secs)
    out, _ = support_below(st.sections, lfp)                 # the shared helper on its own
    assert all(g.is_valid for g in out)
    for fn in (abstract_members, lowpoly_rigid, articulate_chevron):
        new, rep = fn(st, lfp)
        assert all(g.is_valid for g in new.sections), fn.__name__
        assert new.n_layers == st.n_layers
        for g in new.sections[:3]:                           # the posts are kept
            assert g.intersection(post_b).area > 0.5 * post_b.area, fn.__name__
        slice_sections(new, lfp)                             # the slicer takes the result too


# --------------------------------------------------------------------------- #
# G6 — the joint coupon
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def coupon(lfp):
    from ajslice.joint_coupon import joint_coupon
    return joint_coupon(lfp)


def test_g6_coupon_has_the_sweep_controls_and_a_bounded_print_time(coupon):
    from ajslice.pipeline import print_time_block
    plan, feats = coupon
    joints = [f for f in feats if f.group == "joint"]
    assert {f.angle_deg for f in joints} == {55, 60, 70, 80}
    assert {f.gap_um for f in joints} == {40, 60, 80, 100, 120}
    assert {f.struts for f in joints} == {1, 2, 3}
    assert len(joints) == len({f.id for f in joints}) == 4 + 5 + 3 - 2          # one factor at a time
    assert sorted(f.gap_um for f in feats if f.group == "control") == [40, 60, 80, 100, 120]
    assert sum(1 for f in feats if f.group == "mark") == 1
    assert plan.design and set(plan.design) == set(range(plan.n_layers))
    assert print_time_block(plan)["seconds"] <= 75 * 60                           # ≈ 50 min (ours)


def test_g6_joint_geometry_gap_angle_and_meeting(coupon, lfp):
    from ajslice.joint_coupon import joint_layers
    plan, feats = coupon
    f = next(f for f in feats if f.id == "J60g80s2")
    lay = joint_layers(lfp, 60, 80)
    assert f.n_layers == lay["total"]
    L = lfp.line_width_mm
    by_k = {}
    for pf in plan.paths:
        if pf.id.startswith("J60g80s2"):
            by_k.setdefault(pf.k, {})[pf.id.split("_k")[0][-1]] = pf
    t0, a0 = by_k[0]["t"], by_k[0]["a"]
    edge = abs(a0.vertices[0][1] - t0.vertices[0][1]) - L                          # tongue ↔ strut, edge to edge
    assert edge * 1000 == pytest.approx(80.0, abs=1e-6)
    ys = [min(abs(v[1] - t0.vertices[0][1]) for v in by_k[k]["a"].vertices) for k in sorted(by_k)]
    steps = -np.diff(ys)
    assert steps.max() <= lfp.layer_height_mm / math.tan(math.radians(60)) + 1e-9   # leans in at 60°
    assert ys[-1] == pytest.approx(L * (1 - 0.15) / 2.0)                            # the struts meet over the tongue
    assert ys[0] == pytest.approx(0.080 + L)


def test_g6_emitted_counts_match_the_predicted_features(coupon, tmp_path):
    from ajslice.lisp.emit import count_entities, emit_lisp, header_predicted_features
    plan, feats = coupon
    res = emit_lisp(plan, tmp_path)
    text = Path(res.path).read_text()
    ent = count_entities(text)
    n = plan.predicted_features()
    assert ent["LWPOLYLINE"] + ent["Arc"] == n == header_predicted_features(text)
    assert sum(f.n_paths for f in feats) == n


def test_g6_small_coupon_slices_without_fail(lfp):
    from ajslice.joint_coupon import joint_coupon
    from ajslice.optimize.contracts import SectionStack
    from ajslice.pipeline import slice_sections
    plan, _ = joint_coupon(lfp, angles_deg=(55, 70), gaps_um=(60,), struts=(1, 3), controls=False)
    h = lfp.layer_height_mm
    st = SectionStack(sections=[as_section(plan.design.get(k, EMPTY)) for k in range(plan.n_layers)],
                      z_mm=[(k + 0.5) * h for k in range(plan.n_layers)], layer_height_mm=h, name="jc")
    assert _fails(slice_sections(st, lfp)) == 0                                     # every joint builds by our rules


def test_g6_sheet_map_fit_round_trip(coupon):
    import csv
    import io
    from ajslice.joint_coupon import fit_joint, fit_joint_report, joint_map_png, joint_sheet_csv, read_joint_sheet
    plan, feats = coupon
    text = joint_sheet_csv(feats)
    rows = read_joint_sheet(text)
    # v1.3 (H2, 2026-11-06): the default coupon has the pin-hinge row ("turns")
    assert {r["measure"] for r in rows} == {"gap_open", "arch_stood", "released", "turns"}
    assert all(r["measured"] == "" for r in rows)
    # a print where gaps ≥ 80 µm stayed open and released, and arches up to the 80 µm-gap span stood
    for r in rows:
        g = float(r["gap_um"])
        if r["measure"] in ("gap_open", "released"):
            r["measured"] = "yes" if g >= 80 else "no"
        elif r["measure"] == "arch_stood":
            r["measured"] = "yes" if g <= 80 else "no"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    fit = fit_joint(buf.getvalue())
    L = plan.profile.line_width_mm * 1000
    # v1.3 (H2, 2026-11-06): + "joint_fit_um" (the pin-hinge row; left empty here)
    assert fit == {"joint_min_gap_um": 80.0, "joint_max_span_um": pytest.approx(2 * 80 + L, abs=0.06),
                   "joint_fit_um": None}
    _, notes = fit_joint_report(rows)
    assert isinstance(notes, list)
    png = joint_map_png(plan, feats)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 10_000
    with pytest.raises(ValueError):
        fit_joint([])


def test_g6_cli_fits_the_joint_sheet_into_a_preset_table(tmp_path, capsys):
    # QA m3: `gen joint-coupon --fit SHEET --base PRESET --id NAME --out my_nozzles.json`, as calibrate-fit does
    import csv
    import io
    import json
    from ajslice.cli import main
    from ajslice.joint_coupon import joint_coupon, joint_sheet_csv
    _, feats = joint_coupon(ProcessProfile.from_nozzle("300-LFP"), angles_deg=[60, 80], gaps_um=[60, 100], struts=[1])
    rows = list(csv.DictReader(io.StringIO(joint_sheet_csv(feats))))
    for r in rows:                                  # 60 µm gaps closed, everything else open / standing
        r["measured"] = "no" if (r["measure"] == "gap_open" and float(r["gap_um"]) < 80) else "yes"
    sheet = tmp_path / "filled.csv"
    with sheet.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "my_nozzles.json"
    rc = main(["gen", "joint-coupon", "--fit", str(sheet), "--base", "300-LFP", "--id", "LFP-J", "--out", str(out)])
    assert rc == 0
    entry = json.loads(out.read_text(encoding="utf-8"))["presets"]["LFP-J"]
    assert entry["joint_min_gap_um"] == pytest.approx(100.0)
    assert entry["joint_max_span_um"] is not None
    assert "joint coupon" in entry["notes"]["joint_min_gap_um"]
    assert entry["line_width_um"] == ProcessProfile.from_nozzle("300-LFP").line_width_um       # the base preset's
    text = capsys.readouterr().out
    assert "joint gap (smallest open): 100 µm" in text and "AJSLICE_NOZZLES=" in text
    assert main(["gen", "joint-coupon", "--fit", str(tmp_path / "missing.csv")]) != 0


def test_g6_time_message_is_the_total_with_travel(tmp_path, capsys):
    # the coupon's own message (scale note, CLI line) gives the TOTAL print time — deposition + travel + shutter, as the
    # .lsp TIME line and the app — not the deposition alone ("≈ 50 min" vs "total ~61 min")
    import re
    from ajslice.cli import main
    from ajslice.joint_coupon import coupon_seconds, joint_coupon
    from ajslice.lisp.order import plan_travel
    from ajslice.pipeline import print_time_block
    plan, _ = joint_coupon(ProcessProfile.from_nozzle("300-LFP"), order="nearest")
    pt = print_time_block(plan, plan_travel(plan))
    assert pt["total_seconds"] > pt["seconds"]
    m = re.search(r"≈ (\d+) min of printing", plan.scale_note)
    assert m and int(m.group(1)) == round(pt["total_seconds"] / 60.0)
    assert coupon_seconds(plan) == pytest.approx(pt["total_seconds"])
    assert main(["gen", "joint-coupon", "--out", str(tmp_path / "jc")]) == 0
    out = capsys.readouterr().out
    m2 = re.search(r"≈ (\d+) min of printing", out)
    assert m2 and int(m2.group(1)) == int(m.group(1))                   # the CLI's default order is "nearest"


def test_g6_bad_parameters_are_errors(lfp):
    from ajslice.joint_coupon import joint_coupon
    for kw in (dict(angles_deg=(0,)), dict(gaps_um=(-5,)), dict(struts=(0,)), dict(layout="spiral"),
               dict(struts=(1.5,))):
        with pytest.raises(ValueError):
            joint_coupon(lfp, **kw)


def test_g6_cli_writes_the_coupon_sheet_and_map(tmp_path):
    from ajslice.cli import main
    rc = main(["gen", "joint-coupon", "--angles", "60,80", "--gaps", "60,100", "--struts", "1",
               "--out", str(tmp_path / "jc"), "--name", "JC_test"])
    assert rc == 0
    files = {p.name for p in (tmp_path / "jc").iterdir()}
    assert {"JC_test.lsp", "JC_test_joint_measurements.csv", "JC_test_joint_map.png"} <= files
    text = (tmp_path / "jc" / "JC_test.lsp").read_text()
    assert "Joint coupon" in text and "LFP" in text                                 # 300-LFP by default
