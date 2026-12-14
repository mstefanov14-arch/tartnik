"""
v1.1 Phase 1, builder J (joints + 2D generators) — Mike's 2026-11-01 notes 5, 6, 7 and his 2026-11-02 answers.

* A5 — multi-layer pads rotate each layer ("rotate the arc each layer due to the shutter of the nozzle, to prevent
  accidental peak build ups"); wavy walls get the same layer semantics; `gen pad / wavy --layers N --rotate DEG`.
* A6 — ONE printable-scallop rule for F1, the DETAIL reason and its suggested heights ("the trash bin (500 micron
  tall, and 640) both resulted in no redesign").
* A7 — articulated designs: every link a joint where a printed style captures — the chevron, else a strut bracket —
  else fused with the size at which it would joint ("a version where joints are POSSIBLE (using chevron style, or some
  other functional style of printed joining since spheres are difficult").  Struts at ≥ the ACTIVE profile's critical
  angle, tested at 40° and 55°.  v1.1.1 FIX11: the link pair and the lip over a bar come apart in the original (the
  tongue drops out): separate parts, as in the original — the gap kept as before, never called moving, never fused
  (test_v111_joints_hold.py has the links that hold).

Only SYNTHETIC geometry (fixtures/optimizer/synthetic or built here); Mike's own models are checked in scratch only.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import shapely
import trimesh
from shapely.geometry import LineString, Point

from ajslice.model import ProcessProfile
from ajslice.optimize.contracts import SectionStack

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "fixtures" / "optimizer" / "synthetic"


@pytest.fixture(scope="module")
def lfp():
    return ProcessProfile.from_nozzle("300-LFP")                      # 55° [ASSUMED]


@pytest.fixture(scope="module")
def p40():
    # user/process app values: preset 300, droplet 30 µm, layer 2 µm, critical 40°
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _fails(result) -> int:
    return int(result.layer_status_counts().get("fail", 0))


# --------------------------------------------------------------------------- #
# A5 — pads rotate each layer; wavy walls; the CLI
# --------------------------------------------------------------------------- #
def _angle(xy) -> float:
    return math.degrees(math.atan2(xy[1], xy[0])) % 360.0


def test_a5_pad_rotates_spiral_and_outline_start_by_the_golden_angle(p40):
    from ajslice.generators import PAD_ROTATE_DEFAULT_DEG, pad_2d
    assert PAD_ROTATE_DEFAULT_DEG == pytest.approx(137.5077640500378)    # 360 × (2 − φ)
    plan = pad_2d(1.0, 8, p40, pitch="auto")
    assert plan.passes == 1 and plan.n_layers == 8 and len(plan.paths) == 16
    assert plan.predicted_features() == 16                                # the same count as 8 copy passes
    starts = []
    for k in range(8):
        lay = [pf for pf in plan.paths if pf.k == k]
        out = next(pf for pf in lay if pf.kind == "outline")
        sp = next(pf for pf in lay if pf.kind == "fill")
        a = (k * PAD_ROTATE_DEFAULT_DEG) % 360.0
        assert _angle(sp.vertices[0]) == pytest.approx(a, abs=1e-6)                  # the spiral start …
        assert _angle(out.vertices[0]) == pytest.approx((a + 180.0) % 360.0, abs=1e-6)   # … and the outline's
        assert out.closed and out.bulges == [1.0, 1.0] and len(out.vertices) == 2   # one entity (one PRG feature)
        assert math.hypot(*sp.vertices[0]) == pytest.approx(0.5)                     # still on the rim
        starts.append(a)
        assert k in plan.design and not plan.design[k].is_empty
    s = sorted(starts)
    assert min(np.diff(s + [s[0] + 360.0])) > 30.0                        # no two layers share a start
    assert plan.pad_rotation["rotated"] and plan.pad_rotation["closest_starts_deg"] > 30.0
    assert any("rotated by n x 137.5 deg" in ln for ln in plan.extra_header)
    # a rotated layer is the same spiral turned: its vertices are layer 0's rotated
    v0, v3 = np.asarray(plan.paths[1].vertices), np.asarray([pf for pf in plan.paths if pf.k == 3][1].vertices)
    a3 = math.radians(3 * PAD_ROTATE_DEFAULT_DEG)
    rot = np.array([[math.cos(a3), -math.sin(a3)], [math.sin(a3), math.cos(a3)]])
    assert np.abs(v0 @ rot.T - v3).max() < 1e-12


def test_a5_rotate_zero_is_the_v10_copy_pass_pad(p40):
    from ajslice.generators import pad_2d
    old = pad_2d(4, 8, p40, rotate_deg=0)
    assert old.passes == 8 and old.n_layers == 1 and len(old.paths) == 2
    assert old.scale_note == "pad 4 mm, spiral pitch 100 um/rev, 2399 vertices"
    new = pad_2d(4, 8, p40)
    assert new.paths[1].vertices == old.paths[1].vertices                # layer 0 is the reference spiral
    assert any("NOT rotated" in ln for ln in old.extra_header)
    one = pad_2d(8, 1, p40, pitch_mm=0.05, name="Electrode_8mm")          # one layer: rotation changes nothing
    assert one.passes == 1 and len(one.paths) == 2 and not one.pad_rotation["rotated"]


def test_a5_layers_is_passes(p40):
    from ajslice.generators import pad_2d, wavy_wall
    a = pad_2d(1.0, None, p40, layers=4)
    assert a.n_layers == 4 and a.name == "Pad_2D_1mm_x4" and a.layer_count == 4
    with pytest.raises(ValueError):
        pad_2d(1.0, 4, p40, layers=5)
    w = wavy_wall(2.0, None, p40, layers=3)
    assert w.passes == 3 and w.layer_count == 3 and w.name == "WavyWall_2mm_x3"
    assert any(ln.startswith("layers: 3 = one drawn layer") for ln in w.extra_header)


@pytest.mark.parametrize("pre", ["300-LFP", "300-NMC"])
def test_a5_rotated_auto_pad_is_dense_on_every_layer(pre):
    """Each rotated layer's turns fall between the turns below: in the coverage model it is a 1-layer bead, so the auto
    pitch is the 1-layer dense pitch and every layer is dense by itself; rotate 0 keeps the N-layer pitch (v1.0)."""
    from ajslice.generators import auto_pad_pitch, pad_2d
    from ajslice.preview import coverage as COV
    prof = ProcessProfile.from_nozzle(pre)
    plan = pad_2d(1.0, 8, prof, pitch="auto")
    info = plan.pad_pitch_info
    assert info["rotated"] and info["bead_layers"] == 1 and info["layers"] == 8
    assert info["pitch_mm"] == pytest.approx(auto_pad_pitch(1.0, 1, prof)["pitch_mm"])
    for k in (0, 3, 7):
        assert COV.is_dense(COV.layer_coverage(plan, k)), k
    flat = pad_2d(1.0, 8, prof, pitch="auto", rotate_deg=0)
    assert flat.pad_pitch_info["pitch_mm"] == pytest.approx(auto_pad_pitch(1.0, 8, prof)["pitch_mm"])
    assert "rotated layers is its own 1-layer bead" in plan.scale_note


def test_a5_rotated_pad_emits_one_polyline_per_outline_and_spiral(p40, tmp_path):
    from ajslice.generators import pad_2d
    from ajslice.lisp.emit import emit_lisp, header_predicted_features
    from ajslice.tests.test_emit_golden import count_entities, parse_polylines
    plan = pad_2d(1.0, 5, p40)
    res = emit_lisp(plan, tmp_path)
    ents = count_entities(res.text)
    assert ents["LWPOLYLINE"] == 2 * 5 + 1 and ents["copies"] == 0           # + the cal box, no copy pass
    assert header_predicted_features(res.text) == 10 == plan.predicted_features()
    polys = [p for p in parse_polylines(res.text) if p["layer"] == "OUTLINE"]
    assert len(polys) == 5 and all(p["closed"] and p["n"] == 2 for p in polys)
    first = sorted(round(_angle(p["points"][0][:2]), 3) for p in polys)
    assert len(set(first)) == 5                                            # five different outline starts
    assert "layers: 5, drawn one by one" in res.text.replace("\n;     ", " ")


def test_a5_wavy_rotate_and_phase_are_off_by_default(p40):
    from ajslice.generators import wavy_wall
    from ajslice.tests.blind.test_v10_common import feature_points
    base = wavy_wall(2.0, 4, p40, trim=True)
    assert base.passes == 4 and base.n_layers == 1                          # a wall stacks on its own path
    ph = wavy_wall(2.0, 4, p40, trim=True, phase_deg=90)
    assert ph.passes == 1 and ph.n_layers == 4
    rt = 1.0 - p40.line_width_at_um(4) / 2000.0
    for pf in ph.paths:                                                     # slid rows are cut at the circle too
        if pf.kind != "wall":
            continue
        pts = feature_points(pf, 0.0005)
        assert np.hypot(pts[:, 0], pts[:, 1]).max() <= rt + 1e-6
    import re
    def residues(k):                                                         # per row: its arc ends' x, mod x_step
        out = {}
        for pf in ph.paths:
            if pf.k == k and pf.kind == "wall" and len(pf.vertices) > 2:
                row = re.match(r"row\d+", pf.id).group(0)
                out.setdefault(row, set()).update(np.round(np.asarray(pf.vertices)[1:-1, 0] % 0.1, 6).tolist())
        return out
    r0, r1 = residues(0), residues(1)
    assert set(r0) == set(r1)                                               # the same rows …
    for row in r0:                                                          # … each slid by 90° of the wave (50 µm)
        assert {round((x + 0.05) % 0.1, 6) % 0.1 for x in r0[row]} == {x % 0.1 for x in r1[row]}, row
    with pytest.raises(ValueError):
        wavy_wall(2.0, 4, p40, trim=False, phase_deg=90)
    tr = wavy_wall(2.0, 3, p40, trim=True, rotate_deg=90)
    rows = [pf for pf in tr.paths if pf.k == 1 and pf.kind == "wall"]
    v = np.asarray(max(rows, key=lambda pf: len(pf.vertices)).vertices)
    assert np.ptp(v[:, 0]) < np.ptp(v[:, 1])                                # layer 1's rows run along y


def test_a5_cli_layers_rotate_and_header(tmp_path, monkeypatch, capsys):
    from ajslice.cli import main
    from ajslice.lisp.emit import header_predicted_features
    typed = ["--droplet", "30", "--layer", "2", "--crit", "40"]
    monkeypatch.chdir(tmp_path)
    assert main(["gen", "pad", "--dia", "1", "--layers", "4", "--out", "p", *typed]) == 0
    out = capsys.readouterr().out
    assert "layers: 4, drawn one by one" in out and "≈ 8 µm tall at 2 µm per layer" in out
    t = (tmp_path / "p" / "Pad_2D_1mm_x4.lsp").read_text()
    assert header_predicted_features(t) == 8 and "rotated by n x 137.5 deg" in t.replace("\n;     ", " ")
    assert main(["gen", "pad", "--dia", "1", "--layers", "4", "--rotate", "0", "--out", "p0", *typed]) == 0
    t0 = (tmp_path / "p0" / "Pad_2D_1mm_x4.lsp").read_text()
    assert "repeat passes: copy every geometry entity 3x" in t0 and header_predicted_features(t0) == 8
    assert main(["gen", "pad", "--dia", "1", "--passes", "4", "--rotate", "45", "--out", "p45", *typed]) == 0
    assert "rotated by n x 45 deg" in (tmp_path / "p45" / "Pad_2D_1mm_x4.lsp").read_text().replace("\n;     ", " ")
    assert main(["gen", "pad", "--dia", "1", "--layers", "4", "--passes", "5", "--out", "px", *typed]) == 2
    assert main(["gen", "wavy", "--dia", "2", "--layers", "3", "--out", "w", *typed]) == 0
    assert "layers: 3 = one drawn layer" in capsys.readouterr().out
    assert main(["gen", "wavy", "--dia", "2", "--layers", "3", "--phase", "90", "--no-trim", "--out", "wx",
                 *typed]) == 2
    assert main(["gen", "wavy", "--dia", "2", "--layers", "3", "--phase", "90", "--out", "wp", *typed]) == 0
    tw = (tmp_path / "wp" / "WavyWall_2mm_x3.lsp").read_text()
    assert "slid by n x 90 deg" in tw.replace("\n;     ", " ")


# --------------------------------------------------------------------------- #
# A6 — one printable-scallop rule; the heights it suggests hold
# --------------------------------------------------------------------------- #
def _rounded_square(a: float, r_frac: float = 0.3):
    r = r_frac * a
    return shapely.box(-a + r, -a + r, a - r, a - r).buffer(r, quad_segs=64)


def _scalloped(base, N: int, depth_frac: float = 0.06):
    """A base outline with N scallops along its arc length (SYNTHETIC)."""
    ring = base.exterior
    P = ring.length
    s = np.linspace(0.0, P, 16 * N, endpoint=False)
    pts = np.array([ring.interpolate(x).coords[0] for x in s])
    nxt = np.array([ring.interpolate((x + 1e-4) % P).coords[0] for x in s])
    t = nxt - pts
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.column_stack([t[:, 1], -t[:, 0]])                             # outward for a CCW ring
    d = depth_frac * math.sqrt(base.area / math.pi) * 0.5 * (1 + np.cos(2 * math.pi * N * s / P))
    return shapely.Polygon(pts + nrm * d[:, None]).buffer(0)


def _prism(poly, n: int, h: float = 0.002) -> SectionStack:
    return SectionStack(sections=[poly] * n, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h,
                        name="SYNTH_scalloped_prism")


@pytest.mark.parametrize("which", ["lfp", "p40"])
def test_a6_every_suggested_height_rebuilds_the_promised_count(which, request):
    """For each height the diagnosis suggests ("Try N µm tall"), F1 at that height (same profile) keeps at least the
    promised number of scallops — the rounding never promises a height below the threshold (Mike's 640 µm)."""
    from shapely import affinity
    from ajslice.optimize import contour as C
    prof = request.getfixturevalue(which)
    a, n = 0.1, 60
    small = _prism(_scalloped(_rounded_square(a), 90), n)
    reasons = C.detail_reasons(small, prof)
    assert len(reasons) == 1
    d = reasons[0].detail
    assert d["suggestions"] and d["suggested_heights_um"] == [s["height_um"] for s in d["suggestions"]]
    assert d["profile"].endswith(f"at {prof.critical_angle_deg:g}°")
    height = n * small.layer_height_mm
    for sg in d["suggestions"]:
        H = sg["height_um"] / 1000.0
        f = H / height
        assert float(f"{H:.2g}") == pytest.approx(H)                        # the number shown is the number used
        big = _prism(affinity.scale(small.sections[0], f, f, origin=(0, 0)), int(round(f * n)))
        new, rep = C.contour_harmonics(big, prof)
        kept = rep.params.get("N_new", rep.elements_after.get("lobes"))
        assert kept is not None and kept >= sg["count"], (which, sg, rep.summary)
        assert "no printable scallop count" not in " ".join(rep.warnings)
    # the min suggestion is also what the GUI's "Try" button reads
    assert d["height_for_min_mm"] * 1000.0 == pytest.approx(d["suggestions"][0]["height_um"])


def test_a6_one_function_decides_f1_and_the_diagnosis(lfp):
    from ajslice.optimize import contour as C
    P, n = 1.96, 320                                                       # user/process trash bin rim at 640 µm (ours)
    ps = C.printable_scallops(90, P, n, lfp, sym=4)
    assert ps["too_fine"] and not ps["fits"] and ps["N_new"] == 8           # 245.0 µm < 245.6 µm: not at 640
    x = C.height_for_count(8, P, 0.64, n, lfp, N=90, sym=4)
    assert 0.640 < x < 0.643                                                # the threshold is just above 640 µm …
    sug = C.suggested_height_mm(8, P, 0.64, n, lfp, N=90, sym=4)
    assert sug == pytest.approx(0.65) and f"{sug:.2g}" == "0.65"            # … so the suggestion says 650, not 640
    f = sug / 0.64
    assert C.printable_scallops(90, f * P, round(f * n), lfp, sym=4)["fits"]
    assert C.round_up_sig(0.6404) == 0.65 and C.round_up_sig(7.204) == 7.3 and C.round_up_sig(0.65) == 0.65


# --------------------------------------------------------------------------- #
# A7 — joints: chevron, strut bracket, fused + size
# --------------------------------------------------------------------------- #
def _bodies(stack):
    from ajslice.optimize.joints import _body_sections
    from ajslice.optimize.skeleton import section_bodies
    return _body_sections(stack, section_bodies(stack.sections))


def _check_jointed(st, new, rep, prof, n_bodies: int):
    from ajslice.optimize.skeleton import count_fail_layers
    from ajslice.pipeline import slice_sections
    bodies = _bodies(new)
    assert len(bodies) == n_bodies and rep.elements_after["bodies"] == n_bodies
    g = rep.params["gap_um"] / 1000.0
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            for a, b in zip(bodies[i], bodies[j]):
                if not a.is_empty and not b.is_empty:
                    assert a.distance(b) >= g * (1 - 1e-6)                  # the gap on every layer
    assert rep.params["arch_angle_deg"] >= prof.critical_angle_deg          # struts at ≥ the active θc
    assert count_fail_layers(new.sections, prof, reach_check=True, slicer_noise=True) == []
    res = slice_sections(new, prof)
    assert _fails(res) == 0, res.layer_status_counts()
    return res


@pytest.fixture(scope="module")
def link_pair_stacks(lfp, p40):
    from ajslice.optimize.stack import stack_from_mesh
    m = trimesh.load(str(SYN / "SYNTH_link_pair.stl"))
    return {k: stack_from_mesh(m, p, target_height_mm=0.5, max_width_mm=8.0, name="SYNTH_link_pair")
            for k, p in (("lfp", lfp), ("p40", p40))}


@pytest.mark.parametrize("which", ["lfp", "p40"])
def test_a7_link_pair_keeps_two_bodies_apart_and_prints(which, request, link_pair_stacks):
    from ajslice.optimize.joints import articulate_chevron
    prof = request.getfixturevalue(which)
    st = link_pair_stacks[which]
    new, rep = articulate_chevron(st, prof)
    _check_jointed(st, new, rep, prof, 2)
    e = rep.params["links"][0]
    # v1.1.1 FIX11: the original's tongue drops out of the bridge — separate parts, as in the original (was: captured,
    # "Jointed (1 of 1 link move)")
    assert e["style"] == "chevron" and e["state"] == "separate" and not e["captured"] and not e["moves"]
    assert e["gap_um"] == pytest.approx(rep.params["gap_um"], abs=0.06)
    # v1.3 (item 3, 2026-11-06): the title is ≤ 6 words; 1.2's long name stays in params["jointed_long"]
    assert rep.params["jointed_long"] == "Jointed (0 of 1 link move: separate parts, as in the original)"
    # work-package item 2 (2026-11-13; TARTNIK_v1.7_INSTRUCTIONS §6, the plan maintainer approved recorded date): the title counts PARTS
    # where it says parts (2 parts, 1 link); was "Jointed · 1 separate part"
    lab = "Jointed · 2 separate parts"
    assert rep.params["jointed_label"] == lab and rep.summary.startswith(lab)


def lip_over_bar(n: int = 250, h: float = 0.002) -> SectionStack:
    """SYNTHETIC: body B = a tall post + a bar 60 µm tall (the tongue); body A = a block 100 µm tall with a flat lip
    over the bar's end.  A chevron cannot capture (A ends 40 µm above the bar; its roof at θa needs ~250 µm), a strut
    bracket can (it rises over the bar)."""
    post, bar = shapely.box(1.2, -0.3, 1.5, 0.3), shapely.box(0.3, -0.05, 1.2, 0.05)
    block, lip = shapely.box(-0.8, -0.4, -0.3, 0.4), shapely.box(-0.3, -0.4, 0.6, 0.4)
    secs = []
    for k in range(n):
        g = [post] + ([bar] if k < 30 else []) + ([block] if k < 50 else []) + ([lip] if 40 <= k < 50 else [])
        secs.append(shapely.union_all(g))
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h,
                        name="SYNTH_lip_over_bar", meta={"extents_mm": [2.3, 0.8, n * h]})


@pytest.mark.parametrize("which", ["lfp", "p40"])
def test_a7_bracket_captures_where_a_chevron_cannot(which, request):
    from ajslice.optimize.joints import articulate_chevron
    prof = request.getfixturevalue(which)
    st = lip_over_bar()
    new, rep = articulate_chevron(st, prof)
    _check_jointed(st, new, rep, prof, 2)
    e = rep.params["links"][0]
    # v1.1.1 FIX11: the bar drops out from under the lip in the original — the bracket keeps the gap printable as
    # v1.1 built it, but the link is separate parts, as in the original (was: captured, 1 moving link)
    assert e["style"] == "bracket" and e["state"] == "separate" and not e["captured"] and not e["moves"]
    assert rep.elements_after["bracket_joints"] == 0 and rep.elements_after["moving_links"] == 0   # (not a joint)
    assert e["top_um"] > 100.0 + 50.0                                      # the hood rises over the low arch body
    assert "strut bracket" in rep.details[3] and "separate parts, as in the original" in rep.details[3]
    # the struts lean at ≥ θc: every bit of material the joint added stands within the critical step of the layer
    # below (the slicer's SUPPORT rule is the full check, above)
    lim = prof.layer_height_mm / math.tan(math.radians(prof.critical_angle_deg)) * 1.02
    n_added = 0
    for k in range(1, new.n_layers):
        add = new.sections[k].difference(st.sections[k])
        if add.area < 1e-9:
            continue
        n_added += 1
        out = add.difference(new.sections[k - 1].buffer(lim))
        assert out.area < (0.5 * prof.droplet_mm) ** 2 * 0.25, (k, out.area)
    assert n_added > 50                                                    # the hood is many layers tall


def test_a7_fused_link_reports_the_size_at_which_it_would_joint(lfp):
    """Too low for any hood at 200 µm tall: fused, with the size at which a style captures — and at that size G5 does
    joint it (the estimate holds).  v1.1.1 FIX11: the bar drops out from under the lip in the original, so the link is
    loose by design: fused here only because no style keeps the parts apart and printable at this size (as 1.1.0
    did), said so; at the estimated size G5 keeps them apart — separate parts, never "moves" (was: "Jointed (0 of 1
    link move)", and 1 moving link at that size)."""
    from ajslice.optimize.joints import _scaled, articulate_chevron
    st = lip_over_bar(n=100)
    new, rep = articulate_chevron(st, lfp)
    # v1.3 (item 1, 2026-11-06): never fused any more — separate parts, as designed, laid apart (the lip rests on the
    # bar, so they cannot part in place; tests/test_v13_joints.py).  Was: fused, with the size at which a style keeps
    # them apart (the estimate 1.2 gave: ×2.0, a bracket) — that size is still checked below
    assert rep.elements_after["fused_links"] == 0 and rep.elements_after["moving_links"] == 0
    # work-package item 2 (2026-11-13; TARTNIK_v1.7_INSTRUCTIONS §6, the plan maintainer approved recorded date): the title counts PARTS
    # where it says parts (2 parts, 1 link); was "Jointed · 1 separate part"
    assert rep.params["jointed_label"] == "Jointed · 2 separate parts" and "fused" not in rep.summary
    e = rep.params["links"][0]
    assert e["state"] == "separate" and e["link"] == 1 and e["apart"] and "rests on the other" in e["text"]
    assert e["original_hold"] == "loose" and not e["moves"] and rep.elements_after["bodies"] == 2
    s = 2.0
    n2 = int(round(100 * s))
    box = (-10.0, -10.0, 10.0, 10.0)
    big = SectionStack(sections=_scaled(st.sections, s, n2, box), z_mm=[(k + 0.5) * 0.002 for k in range(n2)],
                       layer_height_mm=0.002, name="SYNTH_lip_over_bar_x", meta={"extents_mm": [2.3 * s, 0.8 * s, n2 * 0.002]})
    new2, rep2 = articulate_chevron(big, lfp)
    assert rep2.elements_after["separate_links"] == 1 and rep2.elements_after["bodies"] == 2
    assert rep2.elements_after["moving_links"] == 0 and rep2.elements_after["fused_links"] == 0


def test_a7_solid_version_is_still_g4(lfp, link_pair_stacks):
    """The 'solid bodied version' is G4 low-poly, unchanged: the bodies fused, the openings kept."""
    from ajslice.optimize.lowpoly import lowpoly_rigid
    st = link_pair_stacks["lfp"]
    new, rep = lowpoly_rigid(st, lfp)
    assert rep.elements_after["bodies"] == 1 and len(_bodies(new)) == 1
